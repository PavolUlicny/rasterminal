#pragma once

#include "src/output/palette/candidates.h"
#include "src/output/palette/palette.h"
#include "src/render/image.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace palette
{
    struct Area
    {
        uint32_t x = 0;
        uint32_t y = 0;
        uint32_t width = 0;
        uint32_t height = 0;
    };

    // How smooth areas mix two colors.
    enum class Mix : uint8_t
    {
        Rows,  // they take turns by row, which leaves long runs
        Noise, // blue noise, which looks better and takes more bytes
    };

    struct MapStyle
    {
        Mix mix = Mix::Rows;
        // What another color than the pixel to the left has costs, in squared dE. Runs are what makes
        // a picture small.
        float run_price = 1.5f;
    };

    // Turns pixels into the numbers of a palette's colors.
    class Mapper
    {
      public:
        // `slots` threads can map at a time.
        explicit Mapper(size_t slots);

        // Not while a thread maps.
        void use(const Palette &palette) { m_candidates.use(palette); }
        [[nodiscard]] const Palette &palette() const noexcept { return m_candidates.palette(); }

        // Writes the area's numbers row after row. They depend on where the area starts, since rows
        // take over from the ones above, and on nothing else.
        // With `second` every row is there twice, for pixels taller than one row: smooth areas take
        // turns between the two.
        void
        map(const render::Image &picture, Area area, const MapStyle &style, uint8_t *to, uint8_t *second, size_t slot);

        // One pixel's pair, kept since it takes long and smooth areas repeat few colors.
        struct KnownPair
        {
            uint32_t pixel = 0;
            uint32_t generation = 0;
            Pair pair;
        };
        struct Scratch
        {
            std::vector<uint8_t> green;   // of the area's rows and two more on each side
            std::vector<uint8_t> smooth;  // 255 or 0, of one row
            std::vector<uint8_t> changes; // the same
            std::vector<KnownPair> pairs;
            Candidates::Cell spare;
        };

      private:
        Candidates m_candidates;
        std::vector<Scratch> m_scratch;
    };

    namespace detail
    {
        struct MapJob
        {
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            const render::Image &picture;
            Area area;
            const uint8_t *noise = nullptr; // NOISE_SIDE squared, for Mix::Noise
            int16_t run_price = 0;          // in Candidates' units
            uint8_t *to = nullptr;
            uint8_t *second = nullptr;
        };
        inline constexpr uint32_t NOISE_SIDE = 64;
        inline constexpr uint32_t KNOWN_PAIRS = 4096;

        using MapKernel = void (*)(const MapJob &job, Candidates &candidates, Mapper::Scratch &scratch);

        // The kernel of the level Highway picks: call it inside simd::at.
        [[nodiscard]] MapKernel dispatched_map();
    } // namespace detail
} // namespace palette
