#pragma once

// The full-frame planes the CPU backend's passes share.

#include "src/frame/frame_desc.h"
#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/tile.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace render::cpu
{
    // The AO planes (AoFrame) and the final codes of the tiles in flight, which exist only while
    // frames render with AO.
    class AoTargets
    {
      public:
        // Fits the planes to `frame`'s render size in rows of `tiles_x` tiles and the final codes
        // to `slots` tiles, and returns what the kernels read for `slices` (1 to AO_MAX_SLICES)
        // slices of `steps` steps. Throws std::invalid_argument for other slice counts.
        [[nodiscard]] AoFrame
        fit(const frame::FrameDesc &frame, uint32_t tiles_x, size_t slots, uint32_t slices, uint32_t steps);

        // TILE_PIXELS final codes for the tile pool slot `slot` works on.
        [[nodiscard]] uint8_t *codes(size_t slot) { return m_codes.data() + (slot * TILE_PIXELS); }

        // Frees everything it holds.
        void release();

        // What the planes, the codes and the direction table have allocated.
        [[nodiscard]] size_t capacity_bytes() const;

      private:
        std::vector<float> m_depth;
        std::vector<uint32_t> m_normal;
        std::vector<uint8_t> m_raw;
        std::vector<uint8_t> m_codes;
        size_t m_stride = 0;
        uint32_t m_height = 0;
        // ao_directions(m_slices), kept between frames.
        std::vector<std::array<float, 2>> m_directions;
        uint32_t m_slices = 0;
    };
} // namespace render::cpu
