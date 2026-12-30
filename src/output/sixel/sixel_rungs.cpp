#include "src/output/sixel/sixel_rungs.h"

#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/output/sixel/sixel.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace sixel
{
    namespace
    {
        struct Step
        {
            Look look;
            double cost = 0; // median of the bytes over the test scenes
        };
        constexpr size_t COUNT = 12;

        // How good the motion of each step looks beside a kitty picture of this share of the full size.
        constexpr std::array<double, COUNT> LOOKS = { .03, .04, .06, .10, .14, .26, .30, .36, .45, .60, .80, 1.0 };

        // Below 48 colors larger pixels look better than fewer colors for the same bytes.
        constexpr std::array<Step, COUNT> SMALL = { {
            { .look = { .colors = 16, .pixel = 24 }, .cost = .045 },
            { .look = { .colors = 32, .pixel = 12 }, .cost = .085 },
            { .look = { .colors = 32, .pixel = 6 }, .cost = .13 },
            { .look = { .colors = 64, .pixel = 2, .flat_limit = 32 }, .cost = .23 },
            { .look = { .colors = 64, .pixel = 2, .flat_limit = 20 }, .cost = .30 },
            { .look = { .colors = 64, .pixel = 2, .flat_limit = 12 }, .cost = .38 },
            { .look = { .colors = 64, .pixel = 2 }, .cost = .50 },
            { .look = { .colors = 128, .pixel = 2 }, .cost = .64 },
            { .look = { .colors = 48 }, .cost = .66 },
            { .look = { .colors = 64 }, .cost = .75 },
            { .look = { .colors = 96 }, .cost = .89 },
            { .look = { .colors = 128 }, .cost = 1.0 },
        } };
        constexpr std::array<Step, COUNT> TALL = { {
            { .look = { .colors = 16, .pixel = 48 }, .cost = .03 },
            { .look = { .colors = 32, .pixel = 24 }, .cost = .05 },
            { .look = { .colors = 32, .pixel = 12 }, .cost = .08 },
            { .look = { .colors = 64, .pixel = 4, .flat_limit = 32, .flat_unit = 2 }, .cost = .11 },
            { .look = { .colors = 64, .pixel = 4, .flat_limit = 20, .flat_unit = 2 }, .cost = .14 },
            { .look = { .colors = 64, .pixel = 2, .flat_limit = 24 }, .cost = .22 },
            { .look = { .colors = 64, .pixel = 2, .flat_limit = 12 }, .cost = .29 },
            { .look = { .colors = 64, .pixel = 2 }, .cost = .46 },
            { .look = { .colors = 128, .pixel = 2 }, .cost = .57 },
            { .look = { .colors = 64 }, .cost = .70 },
            { .look = { .colors = 96 }, .cost = .87 },
            { .look = { .colors = 128 }, .cost = 1.0 },
        } };
        // The rows from which on a picture counts as a larger one.
        constexpr uint32_t MOST_SMALL_ROWS = 1600;

        constexpr double FIRST_LOOK = LOOKS[2];
        constexpr uint32_t EXACT_COLORS = 250;

        bool same(const Look &x, const Look &y) noexcept
        {
            return x.colors == y.colors && x.pixel == y.pixel && x.flat_limit == y.flat_limit &&
                   x.flat_unit == y.flat_unit;
        }
    } // namespace

    Rungs::Rungs(uint32_t registers)
    {
        // One register cannot show a picture, so that is no answer.
        const uint32_t most = registers < 2 ? MAX_REGISTERS : std::min(registers, MAX_REGISTERS);
        const auto fill = [most](List &list, const std::array<Step, COUNT> &steps)
        {
            for (size_t i = 0; i < steps.size(); i++)
            {
                Look look = steps[i].look;
                look.colors = std::min(look.colors, most);
                const output::Rung rung{ .cost = steps[i].cost,
                                         .look = LOOKS[i],
                                         .pixels = 1.0 / (static_cast<double>(look.pixel) * look.pixel) };
                // Of equal ones the first remains, which costs what it did before.
                if (!list.looks.empty() && same(list.looks.back(), look))
                {
                    list.rungs.back().look = rung.look;
                    continue;
                }
                list.looks.push_back(look);
                list.rungs.push_back(rung);
            }
            // Costs are against the best one that is left.
            const double best = list.rungs.back().cost;
            for (output::Rung &rung : list.rungs)
            {
                rung.cost /= best;
            }
        };
        fill(m_small, SMALL);
        fill(m_tall, TALL);
        m_exact = { .colors = std::min(EXACT_COLORS, most), .exact = true };
        const auto found =
            std::ranges::find_if(m_small.rungs, [](const output::Rung &rung) { return rung.look >= FIRST_LOOK; });
        m_first = static_cast<int>(found - m_small.rungs.begin());
    }

    const Rungs::List &Rungs::of(output::PixelSize whole) const noexcept
    {
        return whole.height > MOST_SMALL_ROWS ? m_tall : m_small;
    }

    std::span<const output::Rung> Rungs::list(output::PixelSize whole) const noexcept
    {
        return of(whole).rungs;
    }

    const Look &Rungs::look(output::PixelSize whole, int rung) const noexcept
    {
        return of(whole).looks[static_cast<size_t>(rung)];
    }
} // namespace sixel
