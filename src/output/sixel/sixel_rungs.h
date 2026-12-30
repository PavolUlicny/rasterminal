#pragma once

#include "src/output/presenter.h"
#include "src/output/rung.h"

#include <cstdint>
#include <span>
#include <vector>

namespace sixel
{
    // How a frame is drawn.
    struct Look
    {
        uint32_t colors = 0;  // at most, with the background
        uint32_t pixel = 1;   // pixels of the screen one of the image covers along a side
        float flat_limit = 0; // for flatten, 0 to leave it out
        uint32_t flat_unit = 1;
        bool exact = false; // blue noise in smooth areas and colors of its own, for a picture that stays
    };

    // Two lists, since on a larger picture larger pixels look as good.
    class Rungs
    {
      public:
        // What a terminal with this many registers can show.
        explicit Rungs(uint32_t registers);

        // The list for a full picture of this size.
        [[nodiscard]] std::span<const output::Rung> list(output::PixelSize whole) const noexcept;
        [[nodiscard]] const Look &look(output::PixelSize whole, int rung) const noexcept;
        [[nodiscard]] const Look &exact() const noexcept { return m_exact; }
        // The rung for a link of unknown speed, in both lists.
        [[nodiscard]] int first() const noexcept { return m_first; }

      private:
        struct List
        {
            std::vector<output::Rung> rungs;
            std::vector<Look> looks;
        };
        [[nodiscard]] const List &of(output::PixelSize whole) const noexcept;

        List m_small;
        List m_tall;
        Look m_exact;
        int m_first = 0;
    };
} // namespace sixel
