#include "src/render/gpu/metal/device.h"

#include "src/render/gpu/layer.h"
#include "src/render/gpu/metal_shader.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace render::gpu::metal
{
    namespace
    {
        // Timestamp samples per counter sample buffer: an even count, so an encoder's pair never
        // spans two buffers.
        constexpr uint32_t SAMPLES_PER_BUFFER = 512;

        // Whether a pass that declares `usage` changes what a later pass reads.
        bool writes(Usage usage)
        {
            switch (usage)
            {
            case Usage::StorageWrite:
            case Usage::StorageReadWrite:
            case Usage::ColorTarget:
            case Usage::DepthTarget:
            // A render pass stores its depth attachment even when it only tests against it.
            case Usage::DepthReadOnly:
            case Usage::TransferDst:
                return true;
            case Usage::Sampled:
            case Usage::StorageRead:
            case Usage::TransferSrc:
            case Usage::Indirect:
            case Usage::Index:
            case Usage::HostRead:
                break;
            }
            return false;
        }

        bool integer_format(Format format)
        {
            return format == Format::R8Uint || format == Format::R32Uint || format == Format::RG32Uint;
        }

        // Doubles hold every 32-bit integer exactly.
        template <class T> MTLClearColor clear_color(const std::array<T, 4> &clear)
        {
            return MTLClearColorMake(
                static_cast<double>(clear[0]), static_cast<double>(clear[1]), static_cast<double>(clear[2]),
                static_cast<double>(clear[3])
            );
        }

        MTLLoadAction load_action(LoadOp load)
        {
            switch (load)
            {
            case LoadOp::Load:
                return MTLLoadActionLoad;
            case LoadOp::Clear:
                return MTLLoadActionClear;
            case LoadOp::DontCare:
                break;
            }
            return MTLLoadActionDontCare;
        }

        bool valid_sample(uint64_t sample)
        {
            // Encoders that run no work sample 0.
            return sample != 0 && sample != MTLCounterErrorValue;
        }
    } // namespace

    // What a pass's record function calls. A pass with targets records into one render encoder,
    // opened before `record` runs since its clears are work even when nothing is drawn. Any other
    // pass records into compute and blit encoders opened on demand, switching when a command needs
    // the other kind. The first encoder of the pass waits for the passes it depends on, each later
    // one for the encoder before it, and every one updates the pass's fence when it ends. A command
    // against layer.h's rules throws before it reaches Metal.
    class Recorder final : public Commands
    {
      public:
        Recorder(
            MetalDevice &device,
            id<MTLCommandBuffer> commands,
            const Pass &pass,
            uint32_t index,
            std::span<const Access> accesses
        )
            : m_device(&device), m_commands(commands), m_pass(&pass), m_index(index), m_fence(device.m_fences[index]),
              m_raster(!pass.color_targets.empty() || pass.depth_target.has_value()),
              m_depth_read_only(pass.depth_target && pass.depth_target->read_only)
        {
            device.collect_waits(accesses, index, m_waits);
            if (m_raster)
            {
                open_render();
            }
        }

        ~Recorder() override = default;
        Recorder(const Recorder &) = delete;
        Recorder &operator=(const Recorder &) = delete;
        Recorder(Recorder &&) = delete;
        Recorder &operator=(Recorder &&) = delete;

        // In a pass without targets, bound state reaches an encoder before its first dispatch, so
        // an encoder opened after a blit gets it again. The one render encoder takes it at once.
        void bind(PipelineHandle pipeline) override
        {
            if (pipeline.index == 0 || pipeline.index >= m_device->m_pipelines.size())
            {
                throw std::invalid_argument("bind: not a pipeline");
            }
            const MetalDevice::Pipeline &bound = m_device->m_pipelines[pipeline.index];
            if ((bound.render != nil) != m_raster)
            {
                throw std::invalid_argument(
                    "bind: a raster pipeline needs a pass with targets, and a compute one a pass without"
                );
            }
            // The render pass stores its depth attachment, so the writes would land.
            if (bound.writes_depth && m_depth_read_only)
            {
                throw std::invalid_argument("bind: a pipeline that writes depth in a pass with read-only depth");
            }
            m_pipeline = pipeline.index;
            m_push_owed = bound.push_constant_bytes != 0;
            m_push_given = false;
            m_push_dirty = false;
            m_pipeline_dirty = true;
            if (m_raster)
            {
                apply_render();
            }
        }

        void push_constants(std::span<const std::byte> bytes) override
        {
            require_bind("push_constants");
            if (bytes.size() > MAX_PUSH_CONSTANT_BYTES || bytes.size() % 4 != 0)
            {
                throw std::invalid_argument("push_constants: at most 128 bytes, in whole words");
            }
            // The shader may read a whole struct the caller fills only in part; the rest reads 0.
            m_push.fill(std::byte{ 0 });
            std::ranges::copy(bytes, m_push.begin());
            m_push_owed = false;
            m_push_given = true;
            m_push_dirty = true;
            if (m_raster)
            {
                apply_render();
            }
        }

        void dispatch(uint32_t x, uint32_t y, uint32_t z) override
        {
            require_compute("dispatch");
            require_ready("dispatch");
            // Validation rejects a dispatch with a zero dimension.
            if (x == 0 || y == 0 || z == 0)
            {
                return;
            }
            const id<MTLComputeCommandEncoder> encoder = compute();
            apply(encoder);
            [encoder dispatchThreadgroups:MTLSizeMake(x, y, z)
                    threadsPerThreadgroup:m_device->m_pipelines[m_pipeline].threads];
        }

        void bind_index_buffer(BufferHandle buffer, uint64_t offset) override
        {
            m_index_buffer = m_device->buffer(buffer).buffer;
            m_index_offset = offset;
        }

        // Metal's indirect records have Vulkan's layout, and [[instance_id]] includes the base
        // instance as SV_VulkanInstanceID does. One Metal draw per record.
        void draw_indexed_indirect(BufferHandle arguments, uint64_t offset, uint32_t count) override
        {
            require_raster("draw_indexed_indirect");
            require_ready("draw_indexed_indirect");
            if (m_index_buffer == nil)
            {
                throw std::invalid_argument("draw_indexed_indirect: no bind_index_buffer earlier in the pass");
            }
            const id<MTLBuffer> records = m_device->buffer(arguments).buffer;
            for (uint32_t i = 0; i < count; i++)
            {
                [m_render drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                      indexType:MTLIndexTypeUInt32
                                    indexBuffer:m_index_buffer
                              indexBufferOffset:m_index_offset
                                 indirectBuffer:records
                           indirectBufferOffset:offset + (uint64_t{ i } * INDEXED_RECORD_BYTES)];
            }
        }

        void draw_indirect(BufferHandle arguments, uint64_t offset, uint32_t count) override
        {
            require_raster("draw_indirect");
            require_ready("draw_indirect");
            const id<MTLBuffer> records = m_device->buffer(arguments).buffer;
            for (uint32_t i = 0; i < count; i++)
            {
                [m_render drawPrimitives:MTLPrimitiveTypeTriangle
                          indirectBuffer:records
                    indirectBufferOffset:offset + (uint64_t{ i } * RECORD_BYTES)];
            }
        }

        // Validation rejects a scissor reaching past the attachments, which Vulkan allows.
        void set_scissor(uint32_t x, uint32_t y, uint32_t width, uint32_t height) override
        {
            require_raster("set_scissor");
            const uint32_t left = std::min(x, m_target_width);
            const uint32_t top = std::min(y, m_target_height);
            [m_render setScissorRect:MTLScissorRect{ .x = left,
                                                     .y = top,
                                                     .width = std::min(width, m_target_width - left),
                                                     .height = std::min(height, m_target_height - top) }];
        }

        void fill_buffer(BufferHandle buffer, uint64_t offset, uint64_t size, uint8_t value) override
        {
            require_compute("fill_buffer");
            if (offset % 4 != 0 || size % 4 != 0)
            {
                throw std::invalid_argument("fill_buffer: offset and size must be multiples of 4");
            }
            const id<MTLBuffer> target = m_device->buffer(buffer).buffer;
            [blit() fillBuffer:target range:NSMakeRange(offset, size) value:value];
        }

        void copy_buffer(
            BufferHandle source, uint64_t source_offset, BufferHandle target, uint64_t target_offset, uint64_t size
        ) override
        {
            require_compute("copy_buffer");
            const id<MTLBuffer> from = m_device->buffer(source).buffer;
            const id<MTLBuffer> to = m_device->buffer(target).buffer;
            [blit() copyFromBuffer:from
                      sourceOffset:source_offset
                          toBuffer:to
                 destinationOffset:target_offset
                              size:size];
        }

        void
        copy_texture_to_buffer(TextureHandle texture, uint32_t level, BufferHandle buffer, uint64_t offset) override
        {
            require_compute("copy_texture_to_buffer");
            const MetalDevice::Texture &t = m_device->texture(texture);
            const uint32_t bytes = format_info(t.desc.format).bytes;
            if (offset % bytes != 0)
            {
                throw std::invalid_argument("copy_texture_to_buffer: the offset is not a multiple of the texel size");
            }
            if (level >= t.desc.levels)
            {
                throw std::invalid_argument("copy_texture_to_buffer: the texture has no such level");
            }
            const id<MTLBuffer> to = m_device->buffer(buffer).buffer;
            const uint32_t width = level_size(t.desc.width, level);
            const uint32_t height = level_size(t.desc.height, level);
            // Rows are tightly packed, which Metal allows at any offset that is a multiple of the
            // texel size: R8 rows of odd width included.
            [blit() copyFromTexture:t.texture
                             sourceSlice:0
                             sourceLevel:level
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(width, height, 1)
                                toBuffer:to
                       destinationOffset:offset
                  destinationBytesPerRow:NSUInteger{ width } * bytes
                destinationBytesPerImage:NSUInteger{ width } * height * bytes];
        }

        // Ends the open encoder; whether the pass opened any.
        bool finish()
        {
            end_encoder();
            return m_opened;
        }

        // Ends the open encoder of a pass whose recording threw: the debug layer aborts on an
        // encoder released without endEncoding, and the command buffer is never committed.
        void abandon()
        {
            if (m_compute != nil)
            {
                [m_compute endEncoding];
                m_compute = nil;
            }
            if (m_blit != nil)
            {
                [m_blit endEncoding];
                m_blit = nil;
            }
            if (m_render != nil)
            {
                [m_render endEncoding];
                m_render = nil;
            }
        }

      private:
        // Pass code knows what every argument record holds; these are the sizes Vulkan reads.
        static constexpr uint32_t INDEXED_RECORD_BYTES = 20;
        static constexpr uint32_t RECORD_BYTES = 16;

        void require_raster(const char *command) const
        {
            if (!m_raster)
            {
                throw std::invalid_argument(std::string(command) + ": only in a pass with targets");
            }
        }

        void require_compute(const char *command) const
        {
            if (m_raster)
            {
                throw std::invalid_argument(std::string(command) + ": only in a pass without targets");
            }
        }

        void require_bind(const char *command) const
        {
            if (m_pipeline == 0)
            {
                throw std::invalid_argument(std::string(command) + ": no bind earlier in the pass");
            }
        }

        // A draw or dispatch: after a bind, with the push constants its pipeline declares.
        void require_ready(const char *command) const
        {
            require_bind(command);
            if (m_push_owed)
            {
                throw std::invalid_argument(
                    std::string(command) + ": the bound pipeline's push constants were not set since its bind"
                );
            }
        }

        // A fence an encoder waits on before any of its commands: the passes this one depends on
        // for its first encoder, and the pass's own fence after that.
        template <class Encoder> void begin(Encoder encoder)
        {
            encoder.label = label(m_pass->name);
            if (m_opened)
            {
                [encoder waitForFence:m_fence];
                return;
            }
            if (m_device->m_uploaded)
            {
                [encoder waitForFence:m_device->m_upload_fence];
            }
            for (const uint32_t pass : m_waits)
            {
                [encoder waitForFence:m_device->m_fences[pass]];
            }
            m_opened = true;
        }

        void end_encoder()
        {
            if (m_compute != nil)
            {
                [m_compute updateFence:m_fence];
                [m_compute endEncoding];
                m_compute = nil;
            }
            if (m_blit != nil)
            {
                [m_blit updateFence:m_fence];
                [m_blit endEncoding];
                m_blit = nil;
            }
            if (m_render != nil)
            {
                [m_render updateFence:m_fence afterStages:MTLRenderStageFragment];
                [m_render endEncoding];
                m_render = nil;
            }
        }

        // The render pass of the pass's targets. Metal clears and stores whole attachments
        // whatever the area, which is why texels outside it are undefined after the pass
        // (layer.h). The area sets the viewport and the scissor.
        void open_render()
        {
            MTLRenderPassDescriptor *const descriptor = [MTLRenderPassDescriptor renderPassDescriptor];
            m_target_width = UINT32_MAX;
            m_target_height = UINT32_MAX;
            const auto fit = [this](uint32_t width, uint32_t height)
            {
                m_target_width = std::min(m_target_width, width);
                m_target_height = std::min(m_target_height, height);
            };
            for (size_t i = 0; i < m_pass->color_targets.size(); i++)
            {
                const ColorTarget &target = m_pass->color_targets[i];
                const MetalDevice::Texture &t = m_device->texture(target.texture);
                if (target.level >= t.desc.levels)
                {
                    throw std::invalid_argument(std::string("pass ") + m_pass->name + ": no such target level");
                }
                MTLRenderPassColorAttachmentDescriptor *const color = descriptor.colorAttachments[i];
                color.texture = t.texture;
                color.level = target.level;
                color.loadAction = load_action(target.load);
                color.storeAction = MTLStoreActionStore;
                color.clearColor =
                    integer_format(t.desc.format) ? clear_color(target.clear_uint) : clear_color(target.clear);
                fit(level_size(t.desc.width, target.level), level_size(t.desc.height, target.level));
            }
            if (const std::optional<DepthTarget> &target = m_pass->depth_target)
            {
                const MetalDevice::Texture &t = m_device->texture(target->texture);
                if (target->layer >= t.layers)
                {
                    throw std::invalid_argument(std::string("pass ") + m_pass->name + ": no such depth layer");
                }
                MTLRenderPassDepthAttachmentDescriptor *const depth = descriptor.depthAttachment;
                depth.texture = t.texture;
                depth.slice = target->layer;
                // Read-only depth keeps its contents, whatever the target's load says.
                depth.loadAction = target->read_only ? MTLLoadActionLoad : load_action(target->load);
                depth.storeAction = MTLStoreActionStore;
                depth.clearDepth = static_cast<double>(target->clear);
                fit(t.desc.width, t.desc.height);
            }
            uint32_t width = m_target_width;
            uint32_t height = m_target_height;
            if (m_pass->width != 0 || m_pass->height != 0)
            {
                if (m_pass->width == 0 || m_pass->height == 0 || m_pass->width > width || m_pass->height > height)
                {
                    throw std::invalid_argument(std::string("pass ") + m_pass->name + ": area outside its targets");
                }
                width = m_pass->width;
                height = m_pass->height;
            }
            m_device->sample(descriptor.sampleBufferAttachments, m_index);
            m_render = [m_commands renderCommandEncoderWithDescriptor:descriptor];
            if (m_render == nil)
            {
                throw std::runtime_error("renderCommandEncoderWithDescriptor failed");
            }
            m_render.label = label(m_pass->name);
            // Fragment work and the attachment loads follow the vertex stage.
            if (m_device->m_uploaded)
            {
                [m_render waitForFence:m_device->m_upload_fence beforeStages:MTLRenderStageVertex];
            }
            for (const uint32_t pass : m_waits)
            {
                [m_render waitForFence:m_device->m_fences[pass] beforeStages:MTLRenderStageVertex];
            }
            m_opened = true;
            [m_render setViewport:MTLViewport{ .originX = 0.0,
                                               .originY = 0.0,
                                               .width = static_cast<double>(width),
                                               .height = static_cast<double>(height),
                                               .znear = 0.0,
                                               .zfar = 1.0 }];
            [m_render setScissorRect:MTLScissorRect{ .x = 0, .y = 0, .width = width, .height = height }];
        }

        id<MTLComputeCommandEncoder> compute()
        {
            if (m_compute != nil)
            {
                return m_compute;
            }
            end_encoder();
            MTLComputePassDescriptor *const descriptor = [MTLComputePassDescriptor computePassDescriptor];
            descriptor.dispatchType = MTLDispatchTypeSerial;
            m_device->sample(descriptor.sampleBufferAttachments, m_index);
            m_compute = [m_commands computeCommandEncoderWithDescriptor:descriptor];
            if (m_compute == nil)
            {
                throw std::runtime_error("computeCommandEncoderWithDescriptor failed");
            }
            begin(m_compute);
            m_pipeline_dirty = m_pipeline != 0;
            m_push_dirty = m_push_given;
            m_textures_used = false;
            return m_compute;
        }

        id<MTLBlitCommandEncoder> blit()
        {
            if (m_blit != nil)
            {
                return m_blit;
            }
            end_encoder();
            MTLBlitPassDescriptor *const descriptor = [MTLBlitPassDescriptor blitPassDescriptor];
            m_device->sample(descriptor.sampleBufferAttachments, m_index);
            m_blit = [m_commands blitCommandEncoderWithDescriptor:descriptor];
            if (m_blit == nil)
            {
                throw std::runtime_error("blitCommandEncoderWithDescriptor failed");
            }
            begin(m_blit);
            return m_blit;
        }

        // Textures reached only through the table read as zeros unless resident.
        [[nodiscard]] bool needs_use_resources(const MetalDevice::Pipeline &pipeline) const
        {
            return pipeline.reads_textures && m_device->m_residency_set == nil && !m_textures_used;
        }

        // Binds every argument of the bound pipeline's table from the device's set 0 and set 1
        // state, then the push constants.
        void apply(id<MTLComputeCommandEncoder> encoder)
        {
            const MetalDevice::Pipeline &pipeline = m_device->m_pipelines[m_pipeline];
            if (m_pipeline_dirty)
            {
                [encoder setComputePipelineState:pipeline.state];
                bind_rows(
                    pipeline.bindings,
                    [&](id<MTLBuffer> buffer, uint32_t index) { [encoder setBuffer:buffer offset:0 atIndex:index]; },
                    [&](id<MTLTexture> texture, uint32_t index) { [encoder setTexture:texture atIndex:index]; }
                );
                if (needs_use_resources(pipeline))
                {
                    const auto textures = m_device->slot_textures();
                    if (!textures.empty())
                    {
                        [encoder useResources:textures.data() count:textures.size() usage:MTLResourceUsageRead];
                    }
                    m_textures_used = true;
                }
                m_pipeline_dirty = false;
            }
            if (m_push_dirty && pipeline.push_index)
            {
                [encoder setBytes:m_push.data() length:m_push.size() atIndex:*pipeline.push_index];
                m_push_dirty = false;
            }
        }

        // The same for the render encoder, each function's table on its own stage, with the
        // pipeline's per-encoder state.
        void apply_render()
        {
            const MetalDevice::Pipeline &pipeline = m_device->m_pipelines[m_pipeline];
            const id<MTLRenderCommandEncoder> encoder = m_render;
            if (m_pipeline_dirty)
            {
                [encoder setRenderPipelineState:pipeline.render];
                [encoder setDepthStencilState:pipeline.depth];
                [encoder setCullMode:pipeline.cull];
                [encoder setFrontFacingWinding:pipeline.winding];
                [encoder setDepthBias:pipeline.depth_bias_constant slopeScale:pipeline.depth_bias_slope clamp:0.0f];
                bind_rows(
                    pipeline.bindings, [&](id<MTLBuffer> buffer, uint32_t index)
                    { [encoder setVertexBuffer:buffer offset:0 atIndex:index]; },
                    [&](id<MTLTexture> texture, uint32_t index) { [encoder setVertexTexture:texture atIndex:index]; }
                );
                bind_rows(
                    pipeline.fragment_bindings, [&](id<MTLBuffer> buffer, uint32_t index)
                    { [encoder setFragmentBuffer:buffer offset:0 atIndex:index]; },
                    [&](id<MTLTexture> texture, uint32_t index) { [encoder setFragmentTexture:texture atIndex:index]; }
                );
                if (needs_use_resources(pipeline))
                {
                    const auto textures = m_device->slot_textures();
                    if (!textures.empty())
                    {
                        [encoder useResources:textures.data()
                                        count:textures.size()
                                        usage:MTLResourceUsageRead
                                       stages:MTLRenderStageVertex | MTLRenderStageFragment];
                    }
                    m_textures_used = true;
                }
                m_pipeline_dirty = false;
            }
            if (m_push_dirty)
            {
                if (pipeline.push_index)
                {
                    [encoder setVertexBytes:m_push.data() length:m_push.size() atIndex:*pipeline.push_index];
                }
                if (pipeline.fragment_push_index)
                {
                    [encoder setFragmentBytes:m_push.data() length:m_push.size() atIndex:*pipeline.fragment_push_index];
                }
                m_push_dirty = false;
            }
        }

        // An empty buffer argument gets the placeholder, since validation rejects an unbound buffer
        // the shader uses; an empty texture argument may stay unbound.
        template <class SetBuffer, class SetTexture>
        void bind_rows(std::span<const MetalBinding> rows, const SetBuffer &set_buffer, const SetTexture &set_texture)
        {
            for (const MetalBinding &row : rows)
            {
                switch (row.role)
                {
                case MetalRole::StorageBuffer:
                {
                    const uint32_t bound = m_device->m_storage_buffers.at(row.binding);
                    set_buffer(bound != 0 ? m_device->m_buffers[bound].buffer : m_device->m_placeholder, row.index);
                    break;
                }
                case MetalRole::StorageImage:
                {
                    const MetalDevice::StorageImage &image =
                        m_device->m_storage_images.at(row.binding - FIRST_STORAGE_IMAGE_BINDING);
                    if (image.texture != 0)
                    {
                        set_texture(
                            MetalDevice::single_view(m_device->m_textures[image.texture], image.level, 0), row.index
                        );
                    }
                    break;
                }
                case MetalRole::TextureTable:
                    set_buffer(m_device->m_texture_table, row.index);
                    break;
                case MetalRole::SamplerTable:
                    set_buffer(m_device->m_sampler_table, row.index);
                    break;
                case MetalRole::PushConstants:
                    if (!m_push_given)
                    {
                        set_buffer(m_device->m_placeholder, row.index);
                    }
                    break;
                }
            }
        }

        MetalDevice *m_device;
        id<MTLCommandBuffer> m_commands;
        const Pass *m_pass;
        uint32_t m_index;
        id<MTLFence> m_fence;
        bool m_raster;
        bool m_depth_read_only;
        std::vector<uint32_t> m_waits;
        id<MTLComputeCommandEncoder> m_compute = nil;
        id<MTLBlitCommandEncoder> m_blit = nil;
        id<MTLRenderCommandEncoder> m_render = nil;
        // The smallest target's size, which bounds the scissor.
        uint32_t m_target_width = 0;
        uint32_t m_target_height = 0;
        bool m_opened = false;
        uint32_t m_pipeline = 0; // 0 until a bind
        bool m_pipeline_dirty = false;
        bool m_push_owed = false;
        bool m_push_given = false;
        bool m_push_dirty = false;
        bool m_textures_used = false; // made resident on the open encoder
        std::array<std::byte, MAX_PUSH_CONSTANT_BYTES> m_push{};
        id<MTLBuffer> m_index_buffer = nil; // from bind_index_buffer in this pass
        uint64_t m_index_offset = 0;
    };

    AccessState &MetalDevice::current(AccessState &state) const
    {
        if (state.serial != m_serial)
        {
            state.serial = m_serial;
            state.writer.reset();
            state.readers.clear();
        }
        return state;
    }

    template <class Visit> void MetalDevice::for_each_state(std::span<const Access> accesses, const Visit &visit)
    {
        for (const Access &access : accesses)
        {
            if (access.buffer.index != 0)
            {
                visit(access, buffer(access.buffer).state);
                continue;
            }
            Texture &t = texture(access.texture);
            const uint32_t end = std::min(access.level + std::max(access.level_count, 1U), t.desc.levels);
            for (uint32_t level = access.level; level < end; level++)
            {
                visit(access, t.levels[level]);
            }
        }
    }

    void MetalDevice::collect_waits(std::span<const Access> accesses, uint32_t index, std::vector<uint32_t> &waits)
    {
        waits.clear();
        const auto add = [&](uint32_t other)
        {
            if (other != index && std::ranges::find(waits, other) == waits.end())
            {
                waits.push_back(other);
            }
        };
        const auto visit = [&](const Access &access, AccessState &state)
        {
            const AccessState &now = current(state);
            if (now.writer)
            {
                add(*now.writer);
            }
            if (writes(access.usage))
            {
                std::ranges::for_each(now.readers, add);
            }
        };
        for_each_state(accesses, visit);
    }

    // The pass's fence now stands for what it declared. Only a pass that opened an encoder updated
    // its fence, and a fence nothing updated does not wait, so the others leave the state as it
    // was.
    void MetalDevice::record_done(std::span<const Access> accesses, uint32_t index)
    {
        const auto visit = [&](const Access &access, AccessState &state)
        {
            AccessState &now = current(state);
            if (writes(access.usage))
            {
                now.writer = index;
                now.readers.clear();
            }
            else if (now.readers.empty() || now.readers.back() != index)
            {
                now.readers.push_back(index);
            }
        };
        for_each_state(accesses, visit);
    }

    // One blit encoder copies every texture write into place; every pass of the execute waits for
    // it.
    void MetalDevice::record_uploads(id<MTLCommandBuffer> commands)
    {
        m_uploaded = !m_uploads.empty();
        if (!m_uploaded)
        {
            return;
        }
        for (const Upload &upload : m_uploads)
        {
            (void)texture(upload.texture);
        }
        MTLBlitPassDescriptor *const descriptor = [MTLBlitPassDescriptor blitPassDescriptor];
        sample(descriptor.sampleBufferAttachments, std::nullopt);
        const id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoderWithDescriptor:descriptor];
        if (blit == nil)
        {
            throw std::runtime_error("blitCommandEncoderWithDescriptor failed");
        }
        blit.label = @"uploads";
        for (const Upload &upload : m_uploads)
        {
            const Texture &t = m_textures[upload.texture.index];
            const uint32_t width = level_size(t.desc.width, upload.level);
            const uint32_t height = level_size(t.desc.height, upload.level);
            const uint32_t bytes = format_info(t.desc.format).bytes;
            [blit copyFromBuffer:m_staging
                       sourceOffset:upload.offset
                  sourceBytesPerRow:NSUInteger{ width } * bytes
                sourceBytesPerImage:NSUInteger{ width } * height * bytes
                         sourceSize:MTLSizeMake(width, height, 1)
                          toTexture:t.texture
                   destinationSlice:upload.layer
                   destinationLevel:upload.level
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        [blit updateFence:m_upload_fence];
        [blit endEncoding];
    }

    void MetalDevice::record_pass(id<MTLCommandBuffer> commands, const Pass &pass, uint32_t index)
    {
        // A raster pass's targets are accesses too.
        std::vector<Access> accesses = pass.accesses;
        for (const ColorTarget &target : pass.color_targets)
        {
            accesses.push_back({ .texture = target.texture, .usage = Usage::ColorTarget, .level = target.level });
        }
        if (pass.depth_target)
        {
            accesses.push_back({
                .texture = pass.depth_target->texture,
                .usage = pass.depth_target->read_only ? Usage::DepthReadOnly : Usage::DepthTarget,
            });
        }
        Recorder recorder(*this, commands, pass, index, accesses);
        if (pass.record)
        {
            try
            {
                pass.record(recorder);
            }
            catch (...)
            {
                recorder.abandon();
                throw;
            }
        }
        if (recorder.finish())
        {
            record_done(accesses, index);
        }
    }

    bool MetalDevice::execute(std::span<const Pass> passes)
    {
        @autoreleasepool
        {
            if (m_lost)
            {
                return false;
            }
            m_timings.clear();
            m_sampled.clear();
            m_samples_used = 0;
            m_serial++;
            commit_residency();
            while (m_fences.size() < passes.size())
            {
                const id<MTLFence> fence = [m_device newFence];
                if (fence == nil)
                {
                    throw std::runtime_error("newFence failed");
                }
                m_fences.push_back(fence);
            }
            // The device holds every resource a pass can name until execute returns.
            const id<MTLCommandBuffer> commands = [m_queue commandBufferWithUnretainedReferences];
            if (commands == nil)
            {
                throw std::runtime_error("commandBuffer failed");
            }
            try
            {
                record_uploads(commands);
                for (size_t i = 0; i < passes.size(); i++)
                {
                    record_pass(commands, passes[i], static_cast<uint32_t>(i));
                }
            }
            catch (...)
            {
                // The access states and uploads now describe commands that never run, so the
                // device reports itself lost and the caller makes a new one. The command buffer is
                // dropped uncommitted. Unwinding skips this pool's drain; the thread's outer pool,
                // or its exit, releases what it holds.
                m_uploads.clear();
                m_staging_used = 0;
                m_lost = true;
                throw;
            }
            [commands commit];
            [commands waitUntilCompleted];
            m_uploads.clear();
            m_staging_used = 0;
            // Any error status counts: a timeout, a page fault, memory, a revoked device.
            if (commands.status != MTLCommandBufferStatusCompleted)
            {
                m_lost = true;
                return false;
            }
            read_timings(passes);
            return true;
        }
    }

    void
    MetalDevice::sample(MTLComputePassSampleBufferAttachmentDescriptorArray *attachments, std::optional<size_t> pass)
    {
        if (const auto samples = next_samples(pass))
        {
            MTLComputePassSampleBufferAttachmentDescriptor *const attachment = attachments[0];
            attachment.sampleBuffer = samples->first;
            attachment.startOfEncoderSampleIndex = samples->second;
            attachment.endOfEncoderSampleIndex = samples->second + 1;
        }
    }

    void MetalDevice::sample(MTLBlitPassSampleBufferAttachmentDescriptorArray *attachments, std::optional<size_t> pass)
    {
        if (const auto samples = next_samples(pass))
        {
            MTLBlitPassSampleBufferAttachmentDescriptor *const attachment = attachments[0];
            attachment.sampleBuffer = samples->first;
            attachment.startOfEncoderSampleIndex = samples->second;
            attachment.endOfEncoderSampleIndex = samples->second + 1;
        }
    }

    // A render encoder's samples are the start of its vertex stage and the end of its fragment
    // stage.
    void MetalDevice::sample(MTLRenderPassSampleBufferAttachmentDescriptorArray *attachments, size_t pass)
    {
        if (const auto samples = next_samples(pass))
        {
            MTLRenderPassSampleBufferAttachmentDescriptor *const attachment = attachments[0];
            attachment.sampleBuffer = samples->first;
            attachment.startOfVertexSampleIndex = samples->second;
            attachment.endOfVertexSampleIndex = MTLCounterDontSample;
            attachment.startOfFragmentSampleIndex = MTLCounterDontSample;
            attachment.endOfFragmentSampleIndex = samples->second + 1;
        }
    }

    std::optional<std::pair<id<MTLCounterSampleBuffer>, uint32_t>> MetalDevice::next_samples(std::optional<size_t> pass)
    {
        if (m_timestamp_set == nil)
        {
            return std::nullopt;
        }
        const size_t buffer = m_samples_used / SAMPLES_PER_BUFFER;
        const uint32_t index = m_samples_used % SAMPLES_PER_BUFFER;
        if (buffer == m_sample_buffers.size())
        {
            MTLCounterSampleBufferDescriptor *const descriptor = [[MTLCounterSampleBufferDescriptor alloc] init];
            descriptor.counterSet = m_timestamp_set;
            descriptor.sampleCount = SAMPLES_PER_BUFFER;
            descriptor.storageMode = MTLStorageModeShared;
            NSError *error = nil;
            const id<MTLCounterSampleBuffer> made = [m_device newCounterSampleBufferWithDescriptor:descriptor
                                                                                             error:&error];
            // Without samples the encoder's pass takes 0 ms.
            if (made == nil)
            {
                return std::nullopt;
            }
            m_sample_buffers.push_back(made);
        }
        m_samples_used += 2;
        m_sampled.push_back({ .pass = pass, .buffer = buffer, .index = index });
        return std::pair{ m_sample_buffers[buffer], index };
    }

    // Apple GPUs overlap encoders that share no fence, so differences of raw samples can be
    // negative. A pass ends at the largest end sample so far, its own included, and takes the time
    // from the previous pass's end; the first pass starts where the uploads end, or at the
    // earliest start sample. A pass with no valid samples takes 0 ms.
    void MetalDevice::read_timings(std::span<const Pass> passes)
    {
        if (m_timestamp_set == nil || passes.empty())
        {
            return;
        }
        update_tick_rate();
        std::vector<uint64_t> samples(m_samples_used, 0);
        for (size_t b = 0; b * SAMPLES_PER_BUFFER < m_samples_used; b++)
        {
            const size_t first = b * SAMPLES_PER_BUFFER;
            const size_t count = std::min<size_t>(SAMPLES_PER_BUFFER, m_samples_used - first);
            NSData *const data = [m_sample_buffers[b] resolveCounterRange:NSMakeRange(0, count)];
            if (data != nil && data.length >= count * sizeof(MTLCounterResultTimestamp))
            {
                const auto *results = static_cast<const MTLCounterResultTimestamp *>(data.bytes);
                for (size_t i = 0; i < count; i++)
                {
                    samples[first + i] = results[i].timestamp;
                }
            }
        }

        std::optional<uint64_t> previous_end;
        std::optional<uint64_t> earliest_start;
        std::vector<std::optional<uint64_t>> ends(passes.size());
        for (const Sampled &sampled : m_sampled)
        {
            const size_t at = (sampled.buffer * SAMPLES_PER_BUFFER) + sampled.index;
            const uint64_t start = samples[at];
            const uint64_t end = samples[at + 1];
            if (!sampled.pass)
            {
                if (valid_sample(end))
                {
                    previous_end = end;
                }
                continue;
            }
            if (valid_sample(start))
            {
                earliest_start = std::min(earliest_start.value_or(start), start);
            }
            if (valid_sample(end))
            {
                std::optional<uint64_t> &pass_end = ends[*sampled.pass];
                pass_end = std::max(pass_end.value_or(end), end);
            }
        }
        if (!previous_end)
        {
            previous_end = earliest_start;
        }

        m_timings.resize(passes.size());
        for (size_t i = 0; i < passes.size(); i++)
        {
            m_timings[i].pass = passes[i].name;
            if (!ends[i])
            {
                continue;
            }
            const uint64_t end = std::max(previous_end.value_or(*ends[i]), *ends[i]);
            const uint64_t ticks = end - previous_end.value_or(end);
            m_timings[i].ms = static_cast<double>(ticks) * m_ns_per_tick * 1e-6;
            previous_end = end;
        }
    }

    // Nanoseconds per GPU tick, from the CPU and GPU clocks sampled together at creation and now.
    // The M5 ticks once a nanosecond, but Metal does not promise it.
    void MetalDevice::update_tick_rate()
    {
        MTLTimestamp cpu = 0;
        MTLTimestamp gpu = 0;
        [m_device sampleTimestamps:&cpu gpuTimestamp:&gpu];
        // Too short an interval gives a coarse rate; the first execute often comes soon after
        // creation.
        constexpr MTLTimestamp MIN_TICKS = 1000000;
        if (gpu > m_first_gpu + MIN_TICKS && cpu > m_first_cpu)
        {
            m_ns_per_tick = static_cast<double>(cpu - m_first_cpu) / static_cast<double>(gpu - m_first_gpu);
        }
    }
} // namespace render::gpu::metal
