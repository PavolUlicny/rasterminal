#pragma once

#include "src/output/palette/palette.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace palette
{
    // Colors with weights, what a palette is fitted to.
    struct Cells
    {
        std::vector<float> L;
        std::vector<float> a;
        std::vector<float> b;
        std::vector<float> weight;

        [[nodiscard]] size_t size() const noexcept { return weight.size(); }
        [[nodiscard]] Lab operator[](size_t index) const noexcept { return { L[index], a[index], b[index] }; }
        void resize(size_t count);
        void set(size_t index, Lab color, float how_much) noexcept;
        void add(Lab color, float how_much);
    };

    // Reads at most MOST pixels of a picture, the same ones in every picture of its size, and gathers
    // close colors in cells.
    class Sample
    {
      public:
        static constexpr size_t MOST = 32768;

        Sample();

        // Pixels of the background color do not count.
        void read(const render::Image &picture, std::optional<uint32_t> background, platform::ThreadPool *pool);
        [[nodiscard]] const Cells &cells() const noexcept { return m_cells; }

        // The mean distance of some of the sampled pixels to their nearest color, in dE. Empty when
        // too few of them are not background.
        [[nodiscard]] std::optional<float>
        error(const render::Image &picture, const Palette &palette, platform::ThreadPool *pool);

      private:
        struct Position
        {
            uint32_t x;
            uint32_t y;
        };
        // Pixels with the same key.
        struct Group
        {
            uint32_t key = 0;
            uint32_t count = 0;
            uint32_t red = 0; // sums
            uint32_t green = 0;
            uint32_t blue = 0;
        };
        // Groups in the order of their first pixels.
        using Groups = std::vector<Group>;

        void place(uint32_t width, uint32_t height);
        // Counts the pixel in the group of `key`. False when it has none and there are `most` already.
        bool gather(uint32_t key, uint32_t pixel, Groups &groups, size_t most);
        void convert(platform::ThreadPool *pool);

        uint32_t m_width = 0;
        uint32_t m_height = 0;
        std::vector<Position> m_positions;
        std::vector<uint32_t> m_pixels; // at the positions, with a bit for smooth areas
        // By key, one more than the place of its group, or 0. Both kinds of groups share it, so a place
        // counts only if the group there has the key.
        std::vector<uint16_t> m_slots;
        Groups m_coarse;
        Groups m_fine;
        Cells m_cells;
    };
} // namespace palette
