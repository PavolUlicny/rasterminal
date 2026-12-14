#pragma once

// The Wireframe style's lines (PLAN 5.8.3) on the GPU: after shading, a raster pass draws every
// triangle draw's marked edges as screen-aligned quads, with no depth test, into a coverage target
// of its own that the post pass composites in the line color (PLAN 5.9). The pass reads the
// scene's triangle lists and edge masks in place: each triangle draws one quad per corner, empty
// where the corner's mask bit is clear. The target, the frame record and the deformed positions
// exist only while frames are Wireframe ones.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/visibility.h"

#include <cstdint>
#include <vector>

namespace render::gpu
{
    // Set 0 bindings of wire_lines.slang; post.slang reads WIRE_BINDING.
    inline constexpr uint32_t WIRE_FRAME_BINDING = 27;
    inline constexpr uint32_t WIRE_DRAWS_BINDING = 28;
    inline constexpr uint32_t DEFORMED_POSITIONS_BINDING = 29;
    inline constexpr uint32_t WIRE_BINDING = FIRST_STORAGE_IMAGE_BINDING + 9;
    // Per render pixel while frames are Wireframe ones: the R16F coverage.
    inline constexpr uint32_t WIRE_BYTES_PER_PIXEL = 2;
    // Vertices each triangle draws: a quad per corner.
    inline constexpr uint32_t WIRE_VERTICES = 3 * QUAD_VERTICES;

    // What the lines read besides the frame: the scene and the visibility pass's tables.
    struct WireInputs
    {
        const SceneGeometry *geometry = nullptr;
        BufferHandle instances;
        BufferHandle draws;
        BufferHandle instance_draws;
    };

    class WireLines
    {
      public:
        explicit WireLines(Device &device) : m_device(&device) {}
        ~WireLines();

        WireLines(const WireLines &) = delete;
        WireLines &operator=(const WireLines &) = delete;
        WireLines(WireLines &&) = delete;
        WireLines &operator=(WireLines &&) = delete;

        // Whether `frame` draws lines: it is a Wireframe frame with a triangle draw. Then writes
        // the commands, the frame record and the draws' deformed positions, creating the target at
        // the render size; otherwise frees them. Call after the visibility pass's prepare, which
        // checks the draws. Throws std::invalid_argument for a deformed entry the frame does not
        // have or whose positions are not one per vertex, and std::runtime_error for a primitive
        // with more triangles than one draw's vertex count holds or deformed positions that number
        // more than 32-bit offsets reach.
        bool prepare(const frame::FrameDesc &frame, const WireInputs &inputs);

        // The prepared frame's raster pass.
        [[nodiscard]] Pass pass() const;

        // The coverage the post pass composites.
        [[nodiscard]] TextureHandle coverage() const { return m_coverage; }
        [[nodiscard]] uint64_t bytes() const;

      private:
        void release();
        bool reserve(BufferHandle &buffer, uint64_t &capacity, uint64_t size, BufferUsage usage, const char *name);

        Device *m_device;
        PipelineHandle m_pipeline; // created on the first Wireframe frame
        TextureHandle m_coverage;
        uint32_t m_width = 0;
        uint32_t m_height = 0;
        BufferHandle m_frame;
        BufferHandle m_commands;
        uint64_t m_command_capacity = 0; // bytes
        BufferHandle m_draws;
        uint64_t m_draw_capacity = 0; // bytes
        BufferHandle m_deformed;
        uint64_t m_deformed_capacity = 0; // bytes

        // The prepared frame.
        std::vector<Access> m_reads;
        std::vector<DrawCommand> m_command_list;
        std::vector<uint32_t> m_draw_list;
        std::vector<uint32_t> m_deformed_first; // per FrameDesc::deformed entry, its first position or NONE
        std::vector<uint32_t> m_uploaded_first; // m_deformed_first of the positions m_deformed holds
    };
} // namespace render::gpu
