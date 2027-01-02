#pragma once

#include "src/math/bounds.h"
#include "src/scene/types.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace importer
{
    // The centre of the bounds of double positions, which a loader takes as a mesh origin. A
    // point with a non-finite coordinate is skipped, so it cannot make the origin non-finite
    // and with it every position; it stays non-finite itself and fails validation. The centre
    // is zero when no finite point was added.
    class BoundsCenter
    {
      public:
        // A point that is not `drawn` has to fit in a float too, but does not place the centre
        // while another one is: far away, it would cost the visible geometry its precision.
        void add(const scene::dvec3 &point, bool drawn = true) noexcept
        {
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            {
                return;
            }
            all_.extend(point);
            if (drawn)
            {
                drawn_.extend(point);
            }
        }

        [[nodiscard]] scene::dvec3 center() const noexcept
        {
            const dbox &box = placing();
            return box.empty ? scene::dvec3{}
                             : scene::dvec3{ middle(box.min.x, box.max.x), middle(box.min.y, box.max.y),
                                             middle(box.min.z, box.max.z) };
        }

        // Halved before subtracting, which cannot overflow.
        [[nodiscard]] scene::dvec3 half_extent() const noexcept
        {
            const dbox &box = placing();
            return box.empty ? scene::dvec3{} : (box.max * 0.5) - (box.min * 0.5);
        }

        // Whether every added point minus the origin fits in a float, which the scene stores.
        [[nodiscard]] bool fits_float(const scene::dvec3 &origin) const noexcept
        {
            constexpr auto kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
            const auto fits = [](double low, double high, double at)
            { return high - at <= kFloatMax && at - low <= kFloatMax; };
            return all_.empty || (fits(all_.min.x, all_.max.x, origin.x) && fits(all_.min.y, all_.max.y, origin.y) &&
                                  fits(all_.min.z, all_.max.z, origin.z));
        }

        [[nodiscard]] bool fits_float() const noexcept { return fits_float(center()); }

      private:
        [[nodiscard]] const dbox &placing() const noexcept { return drawn_.empty ? all_ : drawn_; }

        // The sum overflows only when both bounds lie on one side of zero, and then their
        // difference fits. The overflow test stays explicit because fast math may rewrite
        // halving before adding back into this sum.
        [[nodiscard]] static double middle(double low, double high) noexcept
        {
            const double sum = low + high;
            return std::isfinite(sum) ? sum * 0.5 : low + ((high - low) * 0.5);
        }

        dbox all_;
        dbox drawn_;
    };

    // Which vertices a file's elements use, and which of them something visible uses. A line or
    // face whose corners all lie in one point draws nothing in any style; some exporters leave
    // such faces far from the model.
    class VertexUse
    {
      public:
        explicit VertexUse(size_t vertices) : marks_(vertices, 0) {}

        // An element with the vertex `vertex(k)` at corner k, at `position(vertex)`. A vertex out
        // of range is ignored, since the loaders report it with the element's own message.
        template <class Vertex, class Position> void add(size_t corners, const Vertex &vertex, const Position &position)
        {
            // Most faces add nothing new, and positions can be slow to read.
            bool known = true;
            for (size_t k = 0; k < corners && known; k++)
            {
                const size_t v = vertex(k);
                known = v < marks_.size() && (marks_[v] & kDrawn) != 0;
            }
            if (known)
            {
                return;
            }
            const auto apart = [&](size_t a, size_t b)
            { return a != b && (a >= marks_.size() || b >= marks_.size() || !(position(a) == position(b))); };
            bool draws = corners == 1;
            for (size_t k = 1; k < corners && !draws; k++)
            {
                draws = apart(vertex(0), vertex(k));
            }
            for (size_t k = 0; k < corners; k++)
            {
                if (const size_t v = vertex(k); v < marks_.size())
                {
                    marks_[v] |= draws ? uint8_t{ kUsed | kDrawn } : kUsed;
                }
            }
        }

        // Every vertex draws, as in a point cloud.
        void add_all() { marks_.assign(marks_.size(), kUsed | kDrawn); }

        [[nodiscard]] bool used(size_t vertex) const noexcept { return (marks_[vertex] & kUsed) != 0; }

        // The bounds of the used vertices, whose centre places the mesh origin.
        template <class Position> [[nodiscard]] BoundsCenter bounds(const Position &position) const
        {
            BoundsCenter out;
            for (size_t v = 0; v < marks_.size(); v++)
            {
                if (used(v))
                {
                    out.add(position(v), (marks_[v] & kDrawn) != 0);
                }
            }
            return out;
        }

      private:
        static constexpr uint8_t kUsed = 1;
        static constexpr uint8_t kDrawn = 2;

        std::vector<uint8_t> marks_;
    };
} // namespace importer
