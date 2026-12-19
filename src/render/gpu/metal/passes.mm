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

        // Every pass reaching a recorder has no targets.
        [[noreturn]] void require_raster(const char *command)
        {
            throw std::invalid_argument(std::string(command) + ": only in a pass with targets");
        }

        bool valid_sample(uint64_t sample)
        {
            // Encoders that run no work sample 0.
            return sample != 0 && sample != MTLCounterErrorValue;
        }
    } // namespace

    // What a pass's record function calls. A pass without targets records into compute and blit
    // encoders opened on demand, switching when a command needs the other kind. The first encoder
    // of the pass waits for the passes it depends on, each later one for the encoder before it, and
    // every one updates the pass's fence when it ends. A command against layer.h's rules throws
    // before it reaches Metal.
    class Recorder final : public Commands
    {
      public:
        Recorder(MetalDevice &device, id<MTLCommandBuffer> commands, const Pass &pass, uint32_t index)
            : m_device(&device), m_commands(commands), m_pass(&pass), m_index(index), m_fence(device.m_fences[index])
        {
            device.collect_waits(pass, index, m_waits);
        }

        ~Recorder() override = default;
        Recorder(const Recorder &) = delete;
        Recorder &operator=(const Recorder &) = delete;
        Recorder(Recorder &&) = delete;
        Recorder &operator=(Recorder &&) = delete;

        // Bound state reaches an encoder before its first dispatch, so an encoder opened after a
        // blit gets it again.
        void bind(PipelineHandle pipeline) override
        {
            if (pipeline.index == 0 || pipeline.index >= m_device->m_pipelines.size())
            {
                throw std::invalid_argument("bind: not a pipeline");
            }
            m_pipeline = pipeline.index;
            m_push_owed = m_device->m_pipelines[pipeline.index].push_constant_bytes != 0;
            m_push_given = false;
            m_pipeline_dirty = true;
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
        }

        void dispatch(uint32_t x, uint32_t y, uint32_t z) override
        {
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

        void bind_index_buffer(BufferHandle buffer, uint64_t /*offset*/) override { (void)m_device->buffer(buffer); }

        void draw_indexed_indirect(BufferHandle /*arguments*/, uint64_t /*offset*/, uint32_t /*count*/) override
        {
            require_raster("draw_indexed_indirect");
        }

        void draw_indirect(BufferHandle /*arguments*/, uint64_t /*offset*/, uint32_t /*count*/) override
        {
            require_raster("draw_indirect");
        }

        void set_scissor(uint32_t /*x*/, uint32_t /*y*/, uint32_t /*width*/, uint32_t /*height*/) override
        {
            require_raster("set_scissor");
        }

        void fill_buffer(BufferHandle buffer, uint64_t offset, uint64_t size, uint8_t value) override
        {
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
        }

      private:
        void require_bind(const char *command) const
        {
            if (m_pipeline == 0)
            {
                throw std::invalid_argument(std::string(command) + ": no bind earlier in the pass");
            }
        }

        // A dispatch: after a bind, with the push constants its pipeline declares.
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

        // Binds every argument of the bound pipeline's table from the device's set 0 and set 1
        // state, then the push constants.
        void apply(id<MTLComputeCommandEncoder> encoder)
        {
            const MetalDevice::Pipeline &pipeline = m_device->m_pipelines[m_pipeline];
            if (m_pipeline_dirty)
            {
                [encoder setComputePipelineState:pipeline.state];
                for (const MetalBinding &row : pipeline.bindings)
                {
                    bind_row(encoder, row);
                }
                // Textures reached only through the table read as zeros unless resident.
                if (pipeline.reads_textures && m_device->m_residency_set == nil && !m_textures_used)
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

        // An empty buffer argument gets the placeholder, since validation rejects an unbound buffer
        // the shader uses; an empty texture argument may stay unbound.
        void bind_row(id<MTLComputeCommandEncoder> encoder, const MetalBinding &row)
        {
            switch (row.role)
            {
            case MetalRole::StorageBuffer:
            {
                const uint32_t bound = m_device->m_storage_buffers.at(row.binding);
                const id<MTLBuffer> buffer = bound != 0 ? m_device->m_buffers[bound].buffer : m_device->m_placeholder;
                [encoder setBuffer:buffer offset:0 atIndex:row.index];
                break;
            }
            case MetalRole::StorageImage:
            {
                const MetalDevice::StorageImage &image =
                    m_device->m_storage_images.at(row.binding - FIRST_STORAGE_IMAGE_BINDING);
                if (image.texture != 0)
                {
                    const id<MTLTexture> view =
                        MetalDevice::single_view(m_device->m_textures[image.texture], image.level, 0);
                    [encoder setTexture:view atIndex:row.index];
                }
                break;
            }
            case MetalRole::TextureTable:
                [encoder setBuffer:m_device->m_texture_table offset:0 atIndex:row.index];
                break;
            case MetalRole::SamplerTable:
                [encoder setBuffer:m_device->m_sampler_table offset:0 atIndex:row.index];
                break;
            case MetalRole::PushConstants:
                if (!m_push_given)
                {
                    [encoder setBuffer:m_device->m_placeholder offset:0 atIndex:row.index];
                }
                break;
            }
        }

        MetalDevice *m_device;
        id<MTLCommandBuffer> m_commands;
        const Pass *m_pass;
        uint32_t m_index;
        id<MTLFence> m_fence;
        std::vector<uint32_t> m_waits;
        id<MTLComputeCommandEncoder> m_compute = nil;
        id<MTLBlitCommandEncoder> m_blit = nil;
        bool m_opened = false;
        uint32_t m_pipeline = 0; // 0 until a bind
        bool m_pipeline_dirty = false;
        bool m_push_owed = false;
        bool m_push_given = false;
        bool m_push_dirty = false;
        bool m_textures_used = false; // made resident on the open encoder
        std::array<std::byte, MAX_PUSH_CONSTANT_BYTES> m_push{};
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

    template <class Visit> void MetalDevice::for_each_state(const Pass &pass, const Visit &visit)
    {
        for (const Access &access : pass.accesses)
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

    void MetalDevice::collect_waits(const Pass &pass, uint32_t index, std::vector<uint32_t> &waits)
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
        for_each_state(pass, visit);
    }

    // The pass's fence now stands for what it declared. Only a pass that opened an encoder updated
    // its fence, and a fence nothing updated does not wait, so the others leave the state as it
    // was.
    void MetalDevice::record_done(const Pass &pass, uint32_t index)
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
        for_each_state(pass, visit);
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
        if (!pass.color_targets.empty() || pass.depth_target)
        {
            throw std::logic_error("raster passes are not implemented on Metal yet");
        }
        Recorder recorder(*this, commands, pass, index);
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
            record_done(pass, index);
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
