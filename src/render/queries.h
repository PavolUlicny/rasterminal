#pragma once

// What Backend::id_at and depth_at need of the last frame besides its targets, for both
// backends: each reads the instance, primitive and depth at a pixel from its own targets.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/render/backend.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace render
{
    class FrameQueries
    {
      public:
        // Keeps `frame`'s draws, instance nodes and projection, for targets of width by height
        // pixels.
        void keep(const frame::FrameDesc &frame, uint32_t width, uint32_t height);

        // A frame with nothing to query: every pixel is outside.
        void clear();

        [[nodiscard]] uint32_t width() const noexcept { return m_width; }
        [[nodiscard]] uint32_t height() const noexcept { return m_height; }

        // The hit for an instance and primitive from the id target; nothing for an instance the
        // frame does not have, as the no-geometry id.
        [[nodiscard]] std::optional<Hit> hit(uint32_t instance, uint32_t primitive) const;

        // The distance from the eye along the view ray through pixel (x, y) to the reverse-Z
        // `depth` stored there; infinity at depth 0 and below, where nothing was drawn.
        [[nodiscard]] float distance(uint32_t x, uint32_t y, float depth) const;

      private:
        struct DrawRecord
        {
            uint32_t first_instance = 0;
            uint32_t instance_count = 0;
            uint32_t material = 0;
        };

        uint32_t m_width = 0;
        uint32_t m_height = 0;
        mat4 m_inverse_projection;
        bool m_orthographic = false;
        std::vector<DrawRecord> m_draws;
        std::vector<uint32_t> m_instance_nodes;
    };
} // namespace render
