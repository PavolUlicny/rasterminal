#include "src/render/gpu/metal/device.h"

#include "src/render/gpu/layer.h"
#include "src/render/gpu/metal_shader.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace render::gpu::metal
{
    namespace
    {
        // On macOS 15 and later the run-time compile gives the metallib build's math
        // (cmake/slang.cmake). Relaxed math with fast functions renders about twice as fast as
        // precise math on an M5 and keeps every shared formula within its tested bound, as full
        // fast math does too. Relaxed still honours infinity and NaN, which fast math may assume
        // away. Before macOS 15 the only choices are fast and precise, and precise is the one
        // whose semantics hold.
        MTLCompileOptions *compile_options()
        {
            MTLCompileOptions *const options = [[MTLCompileOptions alloc] init];
            options.languageVersion = MTLLanguageVersion3_0;
            if (@available(macOS 15.0, *))
            {
                options.mathMode = MTLMathModeRelaxed;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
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

        std::optional<uint32_t> push_index(std::span<const MetalBinding> bindings)
        {
            const auto row = std::ranges::find(bindings, MetalRole::PushConstants, &MetalBinding::role);
            return row != bindings.end() ? std::optional(row->index) : std::nullopt;
        }

        bool reads_textures(std::span<const MetalBinding> bindings)
        {
            return std::ranges::find(bindings, MetalRole::TextureTable, &MetalBinding::role) != bindings.end();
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

    // Always with constant values: a pipeline made from a function created without them aborts
    // when the library declares function constants, validation or not.
    id<MTLFunction> MetalDevice::function(const MetalShader &shader, std::span<const SpecConstant> constants)
    {
        const id<MTLLibrary> lib = library(choose_library(shader, constants));
        NSError *error = nil;
        NSString *const name = [[NSString alloc] initWithBytes:shader.function.data()
                                                        length:shader.function.size()
                                                      encoding:NSUTF8StringEncoding];
        const id<MTLFunction> made = [lib newFunctionWithName:name
                                               constantValues:constant_values(shader, constants)
                                                        error:&error];
        if (made == nil)
        {
            throw std::runtime_error(
                "Metal function " + std::string(shader.function) + ": " + text(error.localizedDescription)
            );
        }
        return made;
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
            MTLComputePipelineDescriptor *const descriptor = [[MTLComputePipelineDescriptor alloc] init];
            descriptor.computeFunction = function(shader, desc.constants);
            descriptor.label = label(desc.name);
            NSError *error = nil;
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

            const Pipeline made{
                .state = state,
                .bindings = shader.bindings,
                .threads = MTLSizeMake(threads[0], threads[1], threads[2]),
                .push_constant_bytes = desc.push_constant_bytes,
                .push_index = push_index(shader.bindings),
                .reads_textures = reads_textures(shader.bindings),
            };
            m_pipelines.push_back(made);
            return PipelineHandle{ static_cast<uint32_t>(m_pipelines.size() - 1) };
        }
    }

    PipelineHandle MetalDevice::create_pipeline(const RasterPipelineDesc &desc)
    {
        @autoreleasepool
        {
            if (desc.push_constant_bytes > MAX_PUSH_CONSTANT_BYTES)
            {
                throw std::invalid_argument("a pipeline's push constants exceed 128 bytes");
            }
            // A fragment shader without a Metal library would silently become a depth-only one.
            if (desc.vertex.metal == nullptr || (desc.fragment.metal == nullptr && !desc.fragment.code.empty()))
            {
                throw std::invalid_argument("the shader has no Metal library");
            }
            const MetalShader &vertex = *desc.vertex.metal;
            const MetalShader *const fragment = desc.fragment.metal;

            MTLRenderPipelineDescriptor *const descriptor = [[MTLRenderPipelineDescriptor alloc] init];
            descriptor.label = label(desc.name);
            descriptor.vertexFunction = function(vertex, desc.constants);
            if (fragment != nullptr)
            {
                descriptor.fragmentFunction = function(*fragment, desc.constants);
            }
            descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
            for (size_t i = 0; i < desc.color_formats.size(); i++)
            {
                MTLRenderPipelineColorAttachmentDescriptor *const color = descriptor.colorAttachments[i];
                color.pixelFormat = format_info(desc.color_formats[i]).format;
                if (desc.premultiplied_over)
                {
                    color.blendingEnabled = YES;
                    color.sourceRGBBlendFactor = MTLBlendFactorOne;
                    color.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    color.rgbBlendOperation = MTLBlendOperationAdd;
                    color.sourceAlphaBlendFactor = MTLBlendFactorOne;
                    color.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    color.alphaBlendOperation = MTLBlendOperationAdd;
                }
            }
            if (desc.depth_format)
            {
                descriptor.depthAttachmentPixelFormat = format_info(*desc.depth_format).format;
            }
            NSError *error = nil;
            const id<MTLRenderPipelineState> state = [m_device newRenderPipelineStateWithDescriptor:descriptor
                                                                                              error:&error];
            if (state == nil)
            {
                throw std::runtime_error(
                    "raster pipeline " + std::string(desc.name) + ": " + text(error.localizedDescription)
                );
            }

            MTLDepthStencilDescriptor *const depth = [[MTLDepthStencilDescriptor alloc] init];
            if (desc.depth_format)
            {
                // Reverse-Z. As in Vulkan, a disabled test also disables the write.
                depth.depthCompareFunction = desc.depth_test ? MTLCompareFunctionGreater : MTLCompareFunctionAlways;
                depth.depthWriteEnabled = desc.depth_test && desc.depth_write;
            }
            const id<MTLDepthStencilState> depth_state = [m_device newDepthStencilStateWithDescriptor:depth];
            if (depth_state == nil)
            {
                throw std::runtime_error("newDepthStencilStateWithDescriptor failed for " + std::string(desc.name));
            }

            const std::span<const MetalBinding> fragment_bindings =
                fragment != nullptr ? fragment->bindings : std::span<const MetalBinding>{};
            const Pipeline made{
                .render = state,
                .bindings = vertex.bindings,
                .fragment_bindings = fragment_bindings,
                .push_constant_bytes = desc.push_constant_bytes,
                .push_index = push_index(vertex.bindings),
                .fragment_push_index = push_index(fragment_bindings),
                .reads_textures = reads_textures(vertex.bindings) || reads_textures(fragment_bindings),
                .depth = depth_state,
                .cull = desc.cull == CullMode::Back ? MTLCullModeBack : MTLCullModeNone,
                .winding = desc.front_face == FrontFace::Clockwise ? MTLWindingClockwise : MTLWindingCounterClockwise,
                .depth_bias_constant = desc.depth_bias_constant,
                .depth_bias_slope = desc.depth_bias_slope,
                .writes_depth = desc.depth_write && desc.depth_format.has_value(),
            };
            m_pipelines.push_back(made);
            return PipelineHandle{ static_cast<uint32_t>(m_pipelines.size() - 1) };
        }
    }
} // namespace render::gpu::metal
