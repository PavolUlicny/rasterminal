#include "src/output/palette/nearest.h"

#include <cstddef>
#include <cstdint>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/output/palette/nearest_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/simd/begin.h"

// No fused multiply-adds: the results must not depend on the level.
namespace palette::HWY_NAMESPACE
{
    namespace
    {
        namespace hn = hwy::HWY_NAMESPACE;

        template <class D> struct Best
        {
            hn::Vec<D> distance;
            hn::Vec<D> second;
            hn::Vec<hn::RebindToSigned<D>> point;
        };

        template <class D> HWY_INLINE Best<D> no_best(D d)
        {
            const auto most = hn::Set(d, std::numeric_limits<float>::max());
            return { most, most, hn::Zero(hn::RebindToSigned<D>()) };
        }

        // Point `j`, for a vector of cells.
        template <class D>
        HWY_INLINE void consider(D d, const detail::NearestJob &job, size_t cell, size_t j, Best<D> &best)
        {
            const hn::RebindToSigned<D> di;
            const auto L = hn::Sub(hn::LoadU(d, job.L + cell), hn::Set(d, job.point_L[j]));
            const auto a = hn::Sub(hn::LoadU(d, job.a + cell), hn::Set(d, job.point_a[j]));
            const auto b = hn::Sub(hn::LoadU(d, job.b + cell), hn::Set(d, job.point_b[j]));
            const auto squared = hn::Add(hn::Add(hn::Mul(L, L), hn::Mul(a, a)), hn::Mul(b, b));
            const auto closer = hn::RebindMask(di, hn::Lt(squared, best.distance));
            best.second = hn::Min(best.second, hn::Max(squared, best.distance));
            best.point = hn::IfThenElse(closer, hn::Set(di, static_cast<int32_t>(j)), best.point);
            best.distance = hn::Min(best.distance, squared);
        }

        template <class D> HWY_INLINE void store(D d, const detail::NearestJob &job, size_t cell, const Best<D> &best)
        {
            hn::StoreU(best.point, hn::RebindToSigned<D>(), job.point + cell);
            hn::StoreU(best.distance, d, job.distance + cell);
            hn::StoreU(best.second, d, job.second + cell);
        }

        void find_all(const detail::NearestJob &job)
        {
            const hn::ScalableTag<float> d;
            const size_t lanes = hn::Lanes(d);
            size_t cell = 0;
            // Two vectors at once, since each point waits for the one before it.
            for (; cell + (2 * lanes) <= job.cells; cell += 2 * lanes)
            {
                auto first = no_best(d);
                auto other = first;
                for (size_t j = 0; j < job.points; j++)
                {
                    consider(d, job, cell, j, first);
                    consider(d, job, cell + lanes, j, other);
                }
                store(d, job, cell, first);
                store(d, job, cell + lanes, other);
            }
            const hn::CappedTag<float, 1> one;
            for (; cell < job.cells; cell++)
            {
                auto best = no_best(one);
                for (size_t j = 0; j < job.points; j++)
                {
                    consider(one, job, cell, j, best);
                }
                store(one, job, cell, best);
            }
        }
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    detail::NearestKernel level_nearest()
    {
        return &find_all;
    }
} // namespace palette::HWY_NAMESPACE

#include "src/simd/end.h"

#if HWY_ONCE
namespace palette
{
    HWY_EXPORT(level_nearest);

    detail::NearestKernel detail::dispatched_nearest()
    {
        return HWY_DYNAMIC_DISPATCH(level_nearest)();
    }
} // namespace palette
#endif
