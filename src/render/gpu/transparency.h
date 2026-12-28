#pragma once

// Transparency on the GPU: the frame's blend-class draws raster against the opaque depth without
// writing it, and each fragment, shaded by the opaque pass's function, appends a node to its
// pixel's list in a pool; the post pass sorts every list and composites it front to back over the
// opaque radiance with per-channel transmittance, and empties it. The pool and the head pointers
// exist only once a frame has blend draws, and are freed with the scene. The backend reads the node
// count after each frame's fence, grows the pool and renders again, or renders the transparent
// passes in horizontal strips past the pool's cap.

#include "src/frame/frame_desc.h"
#include "src/platform/expected.h"
#include "src/prep/material.h"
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
    // Per node of a scene with transmission: what a transmission node keeps beyond the node.
    inline constexpr uint32_t NODE_EXTRAS_BINDING = 28;

    // transparent.slang's Node: depth bits, next, color as four halves in two words, draw-instance
    // index, primitive index with the blend mode in its top two bits.
    inline constexpr uint64_t NODE_BYTES = 24;
    // What transparent_lists.slang's node_extras holds per node: in scenes with transmission the part of
    // pack_transmission that does not fit the node, and its screen offset, and with dispersion the offsets of
    // red and blue light too.
    [[nodiscard]] constexpr uint64_t node_extras_bytes(const prep::TransmissionFacts &facts)
    {
        return (facts.present ? 8U : 0U) + (facts.dispersion ? 8U : 0U);
    }
    // Per render pixel while the scene has blend draws: the head pointer and the pool's starting
    // node per four pixels, with its extras.
    [[nodiscard]] constexpr uint32_t transparency_bytes_per_pixel(const prep::TransmissionFacts &facts)
    {
        return 4 + static_cast<uint32_t>((NODE_BYTES + node_extras_bytes(facts)) / 4);
    }
    // The append stops counting nodes near this; the backend reads a count at or above it as at
    // least this many. The pool stays below it, so such a count always overflows the pool.
    inline constexpr uint64_t COUNT_LIMIT = uint64_t{ 1 } << 31U;

    // The pool size after a frame needed `needed` nodes: 1.5 times that, capped at `cap` nodes.
    [[nodiscard]] uint64_t grown_capacity(uint64_t needed, uint64_t cap);
    // The rows of a strip when a frame of `height` rows needs `needed` nodes and the pool holds
    // `capacity`: the share of the height that fits, rounded down to a multiple of 32 rows, at
    // least 32 and at most the height.
    [[nodiscard]] uint32_t strip_rows(uint32_t height, uint64_t capacity, uint64_t needed);

    // The node pool after the last frame, for tests; render::FrameStats carries the frame's part.
    struct PoolReport
    {
        uint64_t capacity = 0; // nodes
        // Nodes the last frame's fragments took; a whole frame's or a strip's count stops at
        // COUNT_LIMIT.
        uint64_t needed = 0;
        uint32_t growths = 0; // since the scene was uploaded
        uint32_t strips = 0;  // the last frame's strips; 0 when it rendered whole
        // A strip of the fewest rows (one block of supersampled rows) overflowed the capped pool,
        // so the last frame dropped fragments.
        bool truncated = false;
    };

    struct TransparencyOptions
    {
        // Caps the pool, in bytes, below a quarter of the device memory budget; 0 keeps that
        // quarter. Tests and RASTERMINAL_GPU_POOL_LIMIT set it to force strips on small frames.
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
        ShadeVariant variant;          // the shading pass's for fragments
        std::span<const Access> reads; // what shading reads for a pixel's material and lights
        BufferHandle instances;
        TextureHandle depth; // the visibility depth, tested read-only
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

        // Frees the pool and the head pointers. Call when the scene changes, then set_scene.
        void release();
        // What the scene's materials transmit, whose nodes keep extras beside the pool. Call after release.
        void set_scene(const prep::TransmissionFacts &facts) { m_facts = facts; }
        [[nodiscard]] uint32_t bytes_per_pixel() const { return transparency_bytes_per_pixel(m_facts); }

        // Starts compiling what `frame`'s blend draws run with `variant`, the shading pass's for
        // fragments. Returns whether there are any.
        bool compile(const frame::FrameDesc &frame, const ShadeVariant &variant);

        // Writes the indirect commands of `frame`'s blend draws and returns whether there are
        // any. With some, it creates or grows the pool and the head pointers for the render size
        // and binds them. Call after the visibility and shading passes' prepare, which check the
        // draws. Throws std::invalid_argument for a primitive above prep::MAX_PRIMITIVE_ELEMENTS
        // triangles.
        bool prepare(const frame::FrameDesc &frame, const TransparencyInputs &inputs);

        // Adds to `passes` the prepared frame's append over render rows [first_row, first_row +
        // rows) and the copy of the node count to the host with its host read, and resets the
        // count for the next execute. The post pass over the same rows must follow in that
        // execute: it empties the lists the append filled, so every head pointer is empty between
        // executes, and only newly created head pointers get a fill first.
        void append_passes(std::vector<Pass> &passes, uint32_t first_row, uint32_t rows);
        // What the post pass reads and writes of the lists.
        [[nodiscard]] std::vector<Access> lists() const;

        // The nodes the last executed append asked for, counting those past the pool, up to
        // COUNT_LIMIT.
        [[nodiscard]] uint64_t counted() const;
        // Grows the pool for a frame that needed `needed` nodes; false when the cap keeps it
        // below that. The pool never shrinks while the scene is loaded.
        bool grow_pool(uint64_t needed);

        [[nodiscard]] uint64_t capacity() const { return m_capacity; }
        // Device memory of the pool, its extras, head pointers and counter.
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
        BufferHandle m_state;
        BufferHandle m_count;
        BufferHandle m_commands;
        uint64_t m_command_capacity = 0; // bytes

        BufferHandle m_pool;
        BufferHandle m_extras;   // node_extras_bytes per pool node, if any
        uint64_t m_capacity = 0; // nodes
        prep::TransmissionFacts m_facts;
        BufferHandle m_heads;
        uint64_t m_head_capacity = 0; // pixels
        bool m_heads_filled = false;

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
        std::array<std::vector<IndexedCommand>, 4> m_buckets;
        std::vector<IndexedCommand> m_command_list;
        std::vector<DrawCommand> m_pulled_list; // m_command_list as a pulled device draws it
    };
} // namespace render::gpu
