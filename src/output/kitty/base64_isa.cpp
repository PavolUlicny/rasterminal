#include "src/output/kitty/base64.h"

#include <cstddef>
#include <cstdint>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/output/kitty/base64_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/simd/begin.h"

// SSE2 cannot shuffle bytes, so there the vector loop takes three times as long as the plain one.
#undef SIMD_SHUFFLES
#define SIMD_SHUFFLES (HWY_MAX_BYTES >= 16 && HWY_TARGET != HWY_SSE2)

namespace kitty::HWY_NAMESPACE
{
    namespace
    {
        constexpr char DIGITS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

#if SIMD_SHUFFLES
        namespace hn = hwy::HWY_NAMESPACE;
        using D = hn::FixedTag<uint8_t, 16>;
        using V = hn::Vec<D>;

        // Each range of values lies at its own distance from its characters.
        HWY_INLINE V digits_of(V value)
        {
            const D d;
            const auto upper = hn::Set(d, 'A');
            const auto lower = hn::Set(d, 'a' - 26);
            const auto number = hn::Set(d, static_cast<uint8_t>('0' - 52));
            const auto plus = hn::Set(d, static_cast<uint8_t>('+' - 62));
            const auto slash = hn::Set(d, static_cast<uint8_t>('/' - 63));
            V offset = hn::IfThenElse(hn::Gt(value, hn::Set(d, 25)), lower, upper);
            offset = hn::IfThenElse(hn::Gt(value, hn::Set(d, 51)), number, offset);
            offset = hn::IfThenElse(hn::Eq(value, hn::Set(d, 62)), plus, offset);
            offset = hn::IfThenElse(hn::Eq(value, hn::Set(d, 63)), slash, offset);
            return hn::Add(value, offset);
        }
#endif

        void encode(const uint8_t *from, size_t size, char *to) noexcept
        {
#if SIMD_SHUFFLES
            const D d;
            const V low6 = hn::Set(d, 63);
            for (; size >= 3 * hn::MaxLanes(d); size -= 3 * hn::MaxLanes(d))
            {
                V a;
                V b;
                V c;
                hn::LoadInterleaved3(d, from, a, b, c);
                const V second = hn::Or(hn::ShiftLeft<4>(a), hn::ShiftRight<4>(b));
                const V third = hn::Or(hn::ShiftLeft<2>(b), hn::ShiftRight<6>(c));
                hn::StoreInterleaved4(
                    digits_of(hn::ShiftRight<2>(a)), digits_of(hn::And(second, low6)), digits_of(hn::And(third, low6)),
                    digits_of(hn::And(c, low6)), d,
                    reinterpret_cast<uint8_t *>(to) // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
                );
                from += 3 * hn::MaxLanes(d);
                to += 4 * hn::MaxLanes(d);
            }
#endif
            for (; size >= 3; size -= 3)
            {
                const uint32_t bits = (uint32_t{ from[0] } << 16u) | (uint32_t{ from[1] } << 8u) | from[2];
                to[0] = DIGITS[bits >> 18u];
                to[1] = DIGITS[(bits >> 12u) & 63u];
                to[2] = DIGITS[(bits >> 6u) & 63u];
                to[3] = DIGITS[bits & 63u];
                from += 3;
                to += 4;
            }
            if (size != 0)
            {
                const uint32_t bits = (uint32_t{ from[0] } << 16u) | (size == 2 ? uint32_t{ from[1] } << 8u : 0u);
                to[0] = DIGITS[bits >> 18u];
                to[1] = DIGITS[(bits >> 12u) & 63u];
                to[2] = size == 2 ? DIGITS[(bits >> 6u) & 63u] : '=';
                to[3] = '=';
            }
        }
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    Base64Encoder level_encoder()
    {
        return &encode;
    }
} // namespace kitty::HWY_NAMESPACE

#include "src/simd/end.h"

#if HWY_ONCE
namespace kitty
{
    HWY_EXPORT(level_encoder);

    Base64Encoder dispatched_base64()
    {
        return HWY_DYNAMIC_DISPATCH(level_encoder)();
    }
} // namespace kitty
#endif
