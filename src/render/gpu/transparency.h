#pragma once

// Transparency on the GPU (PLAN 5.5): the frame's blend-class draws raster against the opaque
// depth without writing it, and each fragment, shaded by the opaque pass's function, appends a
// node to its pixel's list in a pool; a compute resolve sorts every list and composites it front
// to back over the opaque radiance with per-channel transmittance (PLAN 5.9). The pool, the head
// pointers and the transmittance target exist only once a frame has blend draws, and are freed
// with the scene. The backend reads the node count after each frame's fence, grows the pool and
// renders again, or renders the transparent passes in horizontal strips past the pool's cap.

#include "src/frame/frame_desc.h"
#include "src/platform/expected.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/shading.h"
#include "src/render/gpu/visibility.h"
#include "src/math/linalg.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace render::gpu
{
    // Set 0 bindings of transparent.slang.
    inline constexpr uint32_t NODES_BINDING = 20;
    inline constexpr uint32_t HEADS_BINDING = 21;
    inline constexpr uint32_t STATE_BINDING = 22;
    // Red and green transmittance as two halves in an R32Uint image; blue stays in the radiance
    // target's alpha. Read by the post pass when the frame has blend draws.
    inline constexpr uint32_t TRANSMITTANCE_BINDING = FIRST_STORAGE_IMAGE_BINDING + 3;

    // transparent.slang's Node (PLAN 5.5): depth bits, next, color as four halves in two words,
    // draw-instance index, primitive index with the blend mode in its top two bits.
    inline constexpr uint64_t NODE_BYTES = 24;
    // Per render pixel while the scene has blend draws: the head pointer, the transmittance word
    // and the pool's starting node per four pixels.
    inline constexpr uint32_t TRANSPARENCY_BYTES_PER_PIXEL = 4 + 4 + (NODE_BYTES / 4);

    // The pool size after a frame needed `needed` nodes: 1.5 times that, capped at `cap` nodes.
    [[nodiscard]] uint64_t grown_capacity(uint64_t needed, uint64_t cap);
    // The rows of a strip when a frame of `height` rows needs `needed` nodes and the pool holds
    // `capacity`: the share of the height that fits, rounded down to a multiple of 32 rows, at
    // least 32 and at most the height.
    [[nodiscard]] uint32_t strip_rows(uint32_t height, uint64_t capacity, uint64_t needed);

    // The node pool after the last frame, for tests and the bench.
    struct PoolReport
    {
        uint64_t capacity = 0; // nodes
        uint64_t needed = 0;   // nodes the last frame's fragments took
        uint32_t growths = 0;  // since the scene was uploaded
        uint32_t strips = 0;   // the last frame's strips; 0 when it rendered whole
        // A strip of one row overflowed the capped pool, so the last frame dropped fragments.
        // PLAN 5.5 asks for a note then, which render::Backend has no way to carry yet.
        bool truncated = false;
    };

    struct TransparencyOptions
    {
        // Caps the pool, in bytes, below a quarter of the device memory budget; 0 keeps that
        // quarter. Tests set it to force strips on small frames.
        uint64_t pool_limit = 0;
        PoolReport *report = nullptr; // written after each frame when set
    };

    // create_gpu_backend with `transparency` in place of the defaults.
    [[nodiscard]] platform::Expected<std::unique_ptr<Backend>, FallbackReason>
    create_gpu_backend(const GpuOptions &options, const TransparencyOptions &transparency);

    // What the transparent passes read from the rest of the frame.
    struct TransparencyInputs
    {
        const SceneGeometry *geometry = nullptr;
        ShadeVariant variant;          // the shading pass's, whose code the fragments run
        std::span<const Access> reads; // what shading reads for a pixel's material and lights
        BufferHandle instances;
        TextureHandle depth; // the visibility depth, tested read-only
        TextureHandle radiance;
    };

    // VkDrawIndexedIndirectCommand.
    struct IndexedCommand
    {
        uint32_t index_count = 0;
        uint32_t instance_count = 0;
        uint32_t first_index = 0;
        int32_t vertex_offset = 0;
        uint32_t first_instance = 0;
    };

    class Transparency
    {
      public:
        Transparency(Device &device, uint64_t pool_limit);
        ~Transparency();

        Transparency(const Transparency &) = delete;
        Transparency &operator=(const Transparency &) = delete;
        Transparency(Transparency &&) = delete;
        Transparency &operator=(Transparency &&) = delete;

        // Frees the pool, the head pointers and the transmittance target. Call when the scene
        // changes.
        void release();

        // Writes the indirect commands of `frame`'s blend draws and returns whether there are
        // any. With some, it creates or grows the pool, the head pointers and the transmittance
        // target for the render size and binds them. Call after the visibility and shading
        // passes' prepare, which check the draws. Throws std::invalid_argument for a primitive
        // above prep::MAX_PRIMITIVE_ELEMENTS triangles.
        bool prepare(const frame::FrameDesc &frame, const TransparencyInputs &inputs);

        // The passes over render rows [first_row, first_row + rows) of the prepared frame: the
        // clear of their head pointers and of the node counter, the raster that appends nodes,
        // the resolve, and the copy of the node count to the host with its host read.
        [[nodiscard]] Pass clear(uint32_t first_row, uint32_t rows) const;
        [[nodiscard]] Pass append(uint32_t first_row, uint32_t rows) const;
        [[nodiscard]] Pass resolve(uint32_t first_row, uint32_t rows) const;
        [[nodiscard]] std::array<Pass, 2> count() const;

        // The nodes the last executed append asked for, counting those past the pool.
        [[nodiscard]] uint64_t counted() const;
        // Grows the pool for a frame that needed `needed` nodes; false when the cap keeps it
        // below that. The pool never shrinks while the scene is loaded.
        bool grow_pool(uint64_t needed);

        [[nodiscard]] uint64_t capacity() const { return m_capacity; }
        [[nodiscard]] TextureHandle transmittance() const { return m_transmittance; }
        // Device memory of the pool, head pointers, transmittance target and counter.
        [[nodiscard]] uint64_t bytes() const;

      private:
        [[nodiscard]] PipelineHandle pipeline_for(const ShadeVariant &variant, size_t key);
        void create_pool(uint64_t nodes);
        void write_state();
        [[nodiscard]] uint64_t cap() const;

        Device *m_device;
        uint64_t m_pool_limit;
        // The device keeps pipelines until it is destroyed, so a variant is created once.
        std::vector<std::pair<std::pair<ShadeVariant, size_t>, PipelineHandle>> m_pipelines;
        PipelineHandle m_resolve;
        BufferHandle m_state;
        BufferHandle m_count;
        BufferHandle m_commands;
        uint64_t m_command_capacity = 0; // bytes

        BufferHandle m_pool;
        uint64_t m_capacity = 0; // nodes
        BufferHandle m_heads;
        uint64_t m_head_capacity = 0; // pixels
        TextureHandle m_transmittance;
        uint32_t m_capacity_width = 0;
        uint32_t m_capacity_height = 0;

        // The prepared frame.
        uint32_t m_width = 0;
        uint32_t m_height = 0;
        std::array<PipelineHandle, 4> m_group_pipelines{}; // by cull back * 2 + clockwise
        std::array<CommandRange, 4> m_groups{};
        std::array<mat4, 2> m_raster_push{}; // view, then projection
        BufferHandle m_positions;
        BufferHandle m_indices;
        std::vector<Access> m_append_reads;
        TextureHandle m_depth;
        TextureHandle m_radiance;
        std::array<std::vector<IndexedCommand>, 4> m_buckets;
        std::vector<IndexedCommand> m_command_list;
    };
} // namespace render::gpu
