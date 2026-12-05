#pragma once

#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace importer
{
    // The centre of the bounds of double positions, which a loader takes as a mesh origin. A
    // point with a non-finite coordinate is skipped, so it cannot make the origin non-finite
    // and with it every position; it stays non-finite itself and fails validation. The centre
    // is zero when no finite point was added.
    class BoundsCenter
    {
      public:
        void add(double x, double y, double z) noexcept
        {
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            {
                return;
            }
            const std::array<double, 3> p = { x, y, z };
            for (size_t i = 0; i < 3; i++)
            {
                low_[i] = any_ ? std::min(low_[i], p[i]) : p[i];
                high_[i] = any_ ? std::max(high_[i], p[i]) : p[i];
            }
            any_ = true;
        }

        [[nodiscard]] scene::dvec3 center() const noexcept
        {
            return { middle(low_[0], high_[0]), middle(low_[1], high_[1]), middle(low_[2], high_[2]) };
        }

        // Whether every added point minus the centre fits in a float, which the scene stores.
        [[nodiscard]] bool fits_float() const noexcept
        {
            constexpr auto kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
            const scene::dvec3 c = center();
            const std::array<double, 3> mid = { c.x, c.y, c.z };
            for (size_t i = 0; i < 3; i++)
            {
                if (high_[i] - mid[i] > kFloatMax || mid[i] - low_[i] > kFloatMax)
                {
                    return false;
                }
            }
            return true;
        }

      private:
        // The sum overflows only when both bounds lie on one side of zero, and then their
        // difference fits. The overflow test stays explicit because fast math may rewrite
        // halving before adding back into this sum.
        [[nodiscard]] static double middle(double low, double high) noexcept
        {
            const double sum = low + high;
            return std::isfinite(sum) ? sum * 0.5 : low + ((high - low) * 0.5);
        }

        std::array<double, 3> low_{};
        std::array<double, 3> high_{};
        bool any_ = false;
    };
} // namespace importer
