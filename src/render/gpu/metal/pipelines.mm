#include "src/render/gpu/metal/device.h"

#include "src/render/gpu/layer.h"
#include "src/render/gpu/metal_shader.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace render::gpu::metal
{
    namespace
    {
        // The run-time compile gives the same precise math as the metallib build: Metal's default
        // fast math changes division and most transcendental functions, which the shaders and the
        // exact-value tests assume IEEE.
        MTLCompileOptions *compile_options()
        {
            MTLCompileOptions *const options = [[MTLCompileOptions alloc] init];
            options.languageVersion = MTLLanguageVersion3_0;
            if (@available(macOS 15.0, *))
            {
                options.mathMode = MTLMathModeSafe;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
            else
            {
// Deprecated in macOS 15, which takes the branch above; the warning appears only when the
// deployment target is 15 or later.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                options.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            return options;
        }

        // The library of an entry with baked variants is the one whose value the pipeline gives
        // for the baked constant.
        const MetalLibrary &choose_library(const MetalShader &shader, std::span<const SpecConstant> constants)
        {
            if (!shader.baked_constant)
            {
                return shader.library;
            }
            const auto given = std::ranges::find(constants, *shader.baked_constant, &SpecConstant::id);
            if (given == constants.end())
            {
                throw std::invalid_argument(
                    "the pipeline must give specialization constant " + std::to_string(*shader.baked_constant) +
                    ", which picks the shader's variant on Metal"
                );
            }
            const auto value = std::ranges::find(shader.variant_values, given->value);
            if (value == shader.variant_values.end())
            {
                throw std::invalid_argument(
                    "no variant of " + std::string(shader.function) + " has constant " + std::to_string(given->id) +
                    " at " + std::to_string(given->value)
                );
            }
            return shader.variants[static_cast<size_t>(value - shader.variant_values.begin())];
        }

        // Only the constants the library declares, typed as it declares them: Metal refuses values
        // for constants a function lacks.
        MTLFunctionConstantValues *constant_values(const MetalShader &shader, std::span<const SpecConstant> constants)
        {
            MTLFunctionConstantValues *const values = [[MTLFunctionConstantValues alloc] init];
            for (const SpecConstant &constant : constants)
            {
                const auto declared = std::ranges::find(shader.constants, constant.id, &MetalConstant::id);
                if (declared == shader.constants.end())
                {
                    continue;
                }
                if (declared->type == MetalConstantType::Bool)
                {
                    const bool flag = constant.value != 0;
                    [values setConstantValue:&flag type:MTLDataTypeBool atIndex:constant.id];
                }
                else
                {
                    [values setConstantValue:&constant.value type:MTLDataTypeUInt atIndex:constant.id];
                }
            }
            return values;
        }
    } // namespace

    id<MTLLibrary> MetalDevice::library(const MetalLibrary &source)
    {
        if (source.bytes.empty())
        {
            throw std::invalid_argument("the shader has no Metal library");
        }
        __strong id<MTLLibrary> &cached = m_libraries[source.bytes.data()];
        if (cached != nil)
        {
            return cached;
        }
        NSError *error = nil;
        if (source.metallib)
        {
            // The bytes are embedded in the binary and outlive the library, so nothing is copied
            // or freed.
            const dispatch_data_t data = dispatch_data_create(
                source.bytes.data(), source.bytes.size(), dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0),
                ^{
                }
            );
            cached = [m_device newLibraryWithData:data error:&error];
        }
        else
        {
            // The MSL is not NUL-terminated.
            NSString *const msl = [[NSString alloc] initWithBytes:source.bytes.data()
                                                           length:source.bytes.size()
                                                         encoding:NSUTF8StringEncoding];
            if (msl == nil)
            {
                throw std::runtime_error("the shader's MSL is not UTF-8");
            }
            cached = [m_device newLibraryWithSource:msl options:compile_options() error:&error];
        }
        if (cached == nil)
        {
            throw std::runtime_error("the Metal library failed to load: " + text(error.localizedDescription));
        }
        return cached;
    }

    PipelineHandle MetalDevice::create_pipeline(const ComputePipelineDesc &desc)
    {
        @autoreleasepool
        {
            if (desc.push_constant_bytes > MAX_PUSH_CONSTANT_BYTES)
            {
                throw std::invalid_argument("a pipeline's push constants exceed 128 bytes");
            }
            if (desc.shader.metal == nullptr)
            {
                throw std::invalid_argument("the shader has no Metal library");
            }
            const MetalShader &shader = *desc.shader.metal;
            const id<MTLLibrary> lib = library(choose_library(shader, desc.constants));
            NSError *error = nil;
            // Always with constant values: a pipeline made from a function created without them
            // aborts when the library declares function constants, validation or not.
            NSString *const name = [[NSString alloc] initWithBytes:shader.function.data()
                                                            length:shader.function.size()
                                                          encoding:NSUTF8StringEncoding];
            const id<MTLFunction> function = [lib newFunctionWithName:name
                                                       constantValues:constant_values(shader, desc.constants)
                                                                error:&error];
            if (function == nil)
            {
                throw std::runtime_error(
                    "Metal function " + std::string(shader.function) + ": " + text(error.localizedDescription)
                );
            }

            MTLComputePipelineDescriptor *const descriptor = [[MTLComputePipelineDescriptor alloc] init];
            descriptor.computeFunction = function;
            descriptor.label = label(desc.name);
            const id<MTLComputePipelineState> state =
                [m_device newComputePipelineStateWithDescriptor:descriptor
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&error];
            if (state == nil)
            {
                throw std::runtime_error(
                    "compute pipeline " + std::string(desc.name) + ": " + text(error.localizedDescription)
                );
            }
            const auto &threads = shader.threads;
            const uint64_t group = uint64_t{ threads[0] } * threads[1] * threads[2];
            if (group == 0 || group > state.maxTotalThreadsPerThreadgroup)
            {
                throw std::runtime_error(
                    "compute pipeline " + std::string(desc.name) + " needs " + std::to_string(group) +
                    " threads per group, and the GPU runs at most " +
                    std::to_string(state.maxTotalThreadsPerThreadgroup)
                );
            }

            Pipeline made{
                .state = state,
                .bindings = shader.bindings,
                .threads = MTLSizeMake(threads[0], threads[1], threads[2]),
                .push_constant_bytes = desc.push_constant_bytes,
            };
            for (const MetalBinding &binding : shader.bindings)
            {
                if (binding.role == MetalRole::PushConstants)
                {
                    made.push_index = binding.index;
                }
                made.reads_textures = made.reads_textures || binding.role == MetalRole::TextureTable;
            }
            m_pipelines.push_back(made);
            return PipelineHandle{ static_cast<uint32_t>(m_pipelines.size() - 1) };
        }
    }

    PipelineHandle MetalDevice::create_pipeline(const RasterPipelineDesc & /*desc*/)
    {
        throw std::logic_error("raster passes are not implemented on Metal yet");
    }
} // namespace render::gpu::metal
