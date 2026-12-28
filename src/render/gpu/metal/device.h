#pragma once

// The Metal layer's device, shared by the Objective-C++ sources beside it and included by nothing
// else.
//
// Execute derives the fence waits between encoders from the passes' declarations. Those order
// every access on Apple GPUs, so buffers and textures are untracked there; Apple's paravirtual
// device tracks them as well (m_track_hazards). Every method that calls Metal drains its own
// autorelease pool, since the backend runs on long-lived threads that have none.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "src/platform/expected.h"
#include "src/platform/stack_thread.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/metal_shader.h"
#include "src/render/gpu/selection.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace render::gpu::metal
{
    struct FormatInfo
    {
        MTLPixelFormat format;
        uint32_t bytes; // per texel
    };

    [[nodiscard]] FormatInfo format_info(Format format);

    // Empty for nil.
    [[nodiscard]] std::string text(NSString *string);
    // A Metal label from a resource or pass name, which may be null.
    [[nodiscard]] NSString *label(const char *name);

    [[nodiscard]] inline uint32_t level_size(uint32_t size, uint32_t level)
    {
        return std::max(size >> level, 1U);
    }

    // The passes of the current execute a resource's next access must wait for: the last one that
    // wrote it and those that read it since, by index into the execute's passes. A state stamped
    // with an earlier execute is empty, since that execute finished.
    struct AccessState
    {
        uint64_t serial = 0;
        std::optional<uint32_t> writer;
        std::vector<uint32_t> readers;
    };

    class MetalDevice final : public Device
    {
      public:
        // The device at `index` among MTLCopyAllDevices's, which must still be `listed`.
        [[nodiscard]] static platform::Expected<std::unique_ptr<Device>, DeviceError>
        create(size_t index, const Candidate &listed, const DeviceRequest &request);
        ~MetalDevice() override;

        MetalDevice(const MetalDevice &) = delete;
        MetalDevice &operator=(const MetalDevice &) = delete;
        MetalDevice(MetalDevice &&) = delete;
        MetalDevice &operator=(MetalDevice &&) = delete;

        [[nodiscard]] const DeviceInfo &info() const override { return m_info; }

        [[nodiscard]] BufferHandle create_buffer(const BufferDesc &desc) override;
        [[nodiscard]] TextureHandle create_texture(const TextureDesc &desc) override;
        [[nodiscard]] SamplerHandle create_sampler(const SamplerDesc &desc) override;
        [[nodiscard]] PipelineHandle create_pipeline(const ComputePipelineDesc &desc) override;
        [[nodiscard]] PipelineHandle create_pipeline(const RasterPipelineDesc &desc) override;
        [[nodiscard]] bool pipelines_compiled(std::chrono::steady_clock::time_point deadline) override;
        void finish_pipelines() override;
        [[nodiscard]] size_t pipeline_count() const override { return m_pipelines.size() - 1; }
        void destroy(BufferHandle handle) override;
        void destroy(TextureHandle handle) override;

        void write_buffer(BufferHandle handle, uint64_t offset, std::span<const std::byte> bytes) override;
        void
        write_texture(TextureHandle handle, uint32_t level, uint32_t layer, std::span<const std::byte> texels) override;

        void bind_storage_buffer(uint32_t binding, BufferHandle handle) override;
        void bind_storage_image(uint32_t binding, TextureHandle handle, uint32_t level) override;
        void set_texture_slot(uint32_t slot, TextureHandle handle, View view) override;
        void set_sampler_slot(uint32_t slot, SamplerHandle handle) override;

        [[nodiscard]] bool execute(std::span<const Pass> passes) override;
        [[nodiscard]] std::span<const std::byte> mapped(BufferHandle readback) const override;
        [[nodiscard]] std::span<const PassTiming> timings() const override { return m_timings; }

      private:
        friend class Recorder;

        struct Buffer
        {
            id<MTLBuffer> buffer = nil;
            uint64_t size = 0;
            bool readback = false;
            AccessState state;
        };

        struct Texture
        {
            id<MTLTexture> texture = nil;
            id<MTLTexture> srgb_view = nil;
            id<MTLTexture> linear_view = nil;
            TextureDesc desc;
            uint32_t layers = 1;
            // One 2D view per level and layer, for storage images; made on first use.
            std::vector<id<MTLTexture>> single_views;
            std::vector<AccessState> levels;
            std::vector<uint32_t> slots; // texture slots that name it
        };

        // What a compile makes: one of the two.
        struct Compiled
        {
            id<MTLComputePipelineState> compute = nil;
            id<MTLRenderPipelineState> render = nil;
        };

        // A compute pipeline, or a raster one with the state Metal sets per render encoder.
        struct Pipeline
        {
            std::unique_ptr<platform::StackJob<Compiled>> job; // until `resolve` takes its result
            Compiled compiled;
            bool raster = false;
            // The compute or vertex function's arguments, then the fragment function's.
            std::span<const MetalBinding> bindings;
            std::span<const MetalBinding> fragment_bindings;
            MTLSize threads{};
            uint32_t push_constant_bytes = 0;
            // The [[buffer]] each function reads push constants from.
            std::optional<uint32_t> push_index;
            std::optional<uint32_t> fragment_push_index;
            bool reads_textures = false; // through the texture table, in any function
            id<MTLDepthStencilState> depth = nil;
            MTLCullMode cull = MTLCullModeNone;
            MTLWinding winding = MTLWindingCounterClockwise;
            float depth_bias_constant = 0.0f;
            float depth_bias_slope = 0.0f;
            bool writes_depth = false;
        };

        // A texture write waiting for the next execute: bytes in the staging ring at `offset`.
        struct Upload
        {
            uint64_t offset = 0;
            TextureHandle texture;
            uint32_t level = 0;
            uint32_t layer = 0;
            uint32_t first_row = 0;
            uint32_t rows = 0;
        };

        struct StorageImage
        {
            uint32_t texture = 0; // handle index; 0 when unbound
            uint32_t level = 0;
        };

        // One encoder's start and end timestamps: samples `index` and `index + 1` of `buffer`.
        struct Sampled
        {
            std::optional<size_t> pass; // none for the upload encoder
            size_t buffer = 0;
            uint32_t index = 0;
        };

        MetalDevice() = default;
        void setup(id<MTLDevice> device, const DeviceRequest &request);

        [[nodiscard]] Buffer &buffer(BufferHandle handle);
        [[nodiscard]] const Buffer &buffer(BufferHandle handle) const;
        [[nodiscard]] Texture &texture(TextureHandle handle);
        [[nodiscard]] id<MTLBuffer> new_shared_buffer(uint64_t size, NSString *name);
        static id<MTLTexture> single_view(Texture &tex, uint32_t level, uint32_t layer);
        // Starts `compile` on a thread of its own and adds the pipeline it makes.
        PipelineHandle add_pipeline(Pipeline made, std::function<Compiled()> compile);
        // Waits for the pipeline's compile. Throws the driver's refusal.
        static void resolve(Pipeline &pipeline);
        // library, function and the two below run on the compiling threads.
        [[nodiscard]] Compiled compile(const ComputePipelineDesc &desc);
        [[nodiscard]] Compiled compile(const RasterPipelineDesc &desc);
        [[nodiscard]] id<MTLLibrary> library(const MetalLibrary &source);
        [[nodiscard]] id<MTLFunction> function(const MetalShader &shader, std::span<const SpecConstant> constants);
        void make_resident(id<MTLResource> resource);
        void evict(id<MTLResource> resource);
        void commit_residency();
        [[nodiscard]] std::span<const id<MTLResource> __unsafe_unretained> slot_textures();
        uint64_t stage(std::span<const std::byte> bytes);
        void ensure_staging(uint64_t size);

        // Execute's parts, in passes.mm.
        [[nodiscard]] AccessState &current(AccessState &state) const;
        // Calls `visit` with each access and the state of the buffer or each texture level it
        // names.
        template <class Visit> void for_each_state(std::span<const Access> accesses, const Visit &visit);
        void collect_waits(std::span<const Access> accesses, uint32_t index, std::vector<uint32_t> &waits);
        void record_done(std::span<const Access> accesses, uint32_t index);
        void record_uploads(id<MTLCommandBuffer> commands);
        void record_pass(id<MTLCommandBuffer> commands, const Pass &pass, uint32_t index);
        // Attaches the next pair of timestamp samples to an encoder's descriptor, if the device
        // has them.
        void sample(MTLComputePassSampleBufferAttachmentDescriptorArray *attachments, std::optional<size_t> pass);
        void sample(MTLBlitPassSampleBufferAttachmentDescriptorArray *attachments, std::optional<size_t> pass);
        void sample(MTLRenderPassSampleBufferAttachmentDescriptorArray *attachments, size_t pass);
        [[nodiscard]] std::optional<std::pair<id<MTLCounterSampleBuffer>, uint32_t>>
        next_samples(std::optional<size_t> pass);
        void read_timings(std::span<const Pass> passes);
        void update_tick_rate();

        id<MTLDevice> m_device = nil;
        id<MTLCommandQueue> m_queue = nil;
        // An MTLResidencySet, which needs macOS 15; nil on the fallback path.
        id m_residency_set = nil;
        bool m_residency_dirty = false;
        // Whether Metal tracks hazards on resources, only on Apple's paravirtual device (setup).
        bool m_track_hazards = false;
        DeviceInfo m_info;
        bool m_lost = false;

        // Index 0 of each table is never a live resource (layer.h).
        std::vector<Buffer> m_buffers;
        std::vector<Texture> m_textures;
        std::vector<id<MTLSamplerState>> m_samplers;
        std::vector<Pipeline> m_pipelines;
        std::chrono::milliseconds m_compile_delay{ 0 };
        std::vector<uint32_t> m_free_buffers;
        std::vector<uint32_t> m_free_textures;
        // Libraries by the address of their embedded bytes, compiled once. Compiling threads share
        // them under the mutex.
        std::mutex m_libraries_mutex;
        std::unordered_map<const uint8_t *, id<MTLLibrary>> m_libraries;

        // Set 0, by handle index.
        std::array<uint32_t, STORAGE_BUFFER_BINDINGS> m_storage_buffers{};
        std::array<StorageImage, STORAGE_IMAGE_BINDINGS> m_storage_images{};
        // Set 1: MTLResourceIDs by slot.
        id<MTLBuffer> m_texture_table = nil;
        id<MTLBuffer> m_sampler_table = nil;
        // Bound for every buffer argument nothing names: validation rejects an unbound buffer a
        // shader uses, even in code that never runs.
        id<MTLBuffer> m_placeholder = nil;
        // The texture each slot names, by handle index, and on the fallback path the textures
        // encoders make resident, rebuilt when a slot changes. The textures table keeps them alive.
        std::vector<uint32_t> m_slot_textures;
        std::vector<id<MTLResource> __unsafe_unretained> m_slot_resources;
        bool m_slot_resources_dirty = false;

        id<MTLBuffer> m_staging = nil;
        uint64_t m_staging_used = 0;
        std::vector<Upload> m_uploads;

        // One fence per pass index, reused across executes, and the uploads' fence.
        std::vector<id<MTLFence>> m_fences;
        id<MTLFence> m_upload_fence = nil;
        uint64_t m_serial = 0;
        bool m_uploaded = false; // this execute recorded uploads

        id<MTLCounterSet> m_timestamp_set = nil;
        std::vector<id<MTLCounterSampleBuffer>> m_sample_buffers;
        std::vector<Sampled> m_sampled;
        uint32_t m_samples_used = 0; // this execute, across m_sample_buffers
        MTLTimestamp m_first_cpu = 0;
        MTLTimestamp m_first_gpu = 0;
        double m_ns_per_tick = 1.0;
        std::vector<PassTiming> m_timings;
    };
} // namespace render::gpu::metal
