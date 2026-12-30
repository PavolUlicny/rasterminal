#pragma once

#include <cstddef>
#include <span>

namespace output
{
    // One of a presenter's quality steps for moving frames, roughest first.
    struct Rung
    {
        double cost = 1.0;   // bytes against the best rung
        double look = 1.0;   // how good its motion looks, 0 to 1
        double pixels = 1.0; // against the best rung
        // The cost with all colors where the rung has few of them, else 0.
        double all_colors = 0.0;
    };

    // The rung of `to` that looks most like `rung` of `from` without looking better, else the roughest.
    [[nodiscard]] constexpr int same_look(std::span<const Rung> from, int rung, std::span<const Rung> to) noexcept
    {
        const double wanted = from[static_cast<size_t>(rung)].look;
        int found = 0;
        for (size_t index = 1; index < to.size() && to[index].look <= wanted; index++)
        {
            found = static_cast<int>(index);
        }
        return found;
    }
} // namespace output
