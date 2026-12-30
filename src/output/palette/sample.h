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
        void clear();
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
        void read(const render::Image &picture, std::optional<uint32_t> background);
        [[nodiscard]] const Cells &cells() const noexcept { return m_cells; }

        // The mean distance of some of the sampled pixels to their nearest color, in dE. Empty when
        // too few of them are not background, or before a picture of this size was read.
        [[nodiscard]] std::optional<float>
        error(const render::Image &picture, const Palette &palette, platform::ThreadPool *pool) const;

      private:
        struct Position
        {
            uint32_t x;
            uint32_t y;
        };
        struct Slot
        {
            uint32_t key = 0; // 0: free
            uint32_t count = 0;
            uint32_t red = 0; // sums
            uint32_t green = 0;
            uint32_t blue = 0;
        };

        void place(uint32_t width, uint32_t height);
        // Whether `key` had or got a slot.
        bool gather(uint32_t key, uint32_t pixel, std::vector<uint32_t> &used, size_t most);
        void collect(std::vector<uint32_t> &used, float weight);

        uint32_t m_width = 0;
        uint32_t m_height = 0;
        std::vector<Position> m_positions;
        std::vector<Slot> m_slots;
        std::vector<uint32_t> m_coarse; // the slots in use
        std::vector<uint32_t> m_fine;
        Cells m_cells;
    };

    // The green codes of a pixel and those two to each side differ by at most this in a smooth area.
    // Sampling and mapping have to agree on it.
    inline constexpr uint32_t SMOOTH_RANGE = 2;
} // namespace palette
