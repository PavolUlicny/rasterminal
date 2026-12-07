// One level's kernel table, compiled once per CPU level (rasterminal_cpu_isa in CMakeLists.txt).

#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"

#include "src/render/cpu/isa_begin.h"

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/shared_math.h"

    namespace
    {
#ifdef RASTERMINAL_ISA_AVX2
        constexpr Level this_level = Level::Avx2;
#elif defined(RASTERMINAL_ISA_NEON)
        constexpr Level this_level = Level::Neon;
#elif defined(RASTERMINAL_ISA_NATIVE)
        constexpr Level this_level = Level::Native;
#else
        constexpr Level this_level = Level::Baseline;
#endif

        alignas(32) constexpr int32_t lane_index[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };

        template <class F> void scalar1(const SharedArrays &a, F f) noexcept
        {
            for (size_t i = 0; i < a.count; ++i)
            {
                a.out[0][i] = f(a.in[0][i]);
            }
        }

        template <class F> void scalar2(const SharedArrays &a, F f) noexcept
        {
            for (size_t i = 0; i < a.count; ++i)
            {
                a.out[0][i] = f(a.in[0][i], a.in[1][i]);
            }
        }

        template <class F> void scalar3(const SharedArrays &a, F f) noexcept
        {
            for (size_t i = 0; i < a.count; ++i)
            {
                const scalar::real3 r = f(scalar::real3(a.in[0][i], a.in[1][i], a.in[2][i]));
                a.out[0][i] = r.x;
                a.out[1][i] = r.y;
                a.out[2][i] = r.z;
            }
        }

        // Full groups of eight, then the rest from zero-padded copies through a masked store, so
        // nothing past `count` is read or written.
        template <class F> void wide1(const SharedArrays &a, F f) noexcept
        {
            const size_t full = a.count / 8 * 8;
            for (size_t i = 0; i < full; i += 8)
            {
                simd::storeu(a.out[0] + i, f(simd::loadu(a.in[0] + i)));
            }
            if (full == a.count)
            {
                return;
            }
            const size_t rest = a.count - full;
            float x[8]{};
            std::memcpy(x, a.in[0] + full, rest * sizeof(float));
            const simd::m32x8 live = simd::load(lane_index) < simd::i32x8(rest);
            simd::store_masked(a.out[0] + full, live, f(simd::loadu(x)));
        }

        template <class F> void wide2(const SharedArrays &a, F f) noexcept
        {
            const size_t full = a.count / 8 * 8;
            for (size_t i = 0; i < full; i += 8)
            {
                simd::storeu(a.out[0] + i, f(simd::loadu(a.in[0] + i), simd::loadu(a.in[1] + i)));
            }
            if (full == a.count)
            {
                return;
            }
            const size_t rest = a.count - full;
            float x[2][8]{};
            for (size_t c = 0; c < 2; ++c)
            {
                std::memcpy(x[c], a.in[c] + full, rest * sizeof(float));
            }
            const simd::m32x8 live = simd::load(lane_index) < simd::i32x8(rest);
            simd::store_masked(a.out[0] + full, live, f(simd::loadu(x[0]), simd::loadu(x[1])));
        }

        template <class F> void wide3(const SharedArrays &a, F f) noexcept
        {
            const size_t full = a.count / 8 * 8;
            for (size_t i = 0; i < full; i += 8)
            {
                const wide::real3 r =
                    f(wide::real3(simd::loadu(a.in[0] + i), simd::loadu(a.in[1] + i), simd::loadu(a.in[2] + i)));
                simd::storeu(a.out[0] + i, r.x);
                simd::storeu(a.out[1] + i, r.y);
                simd::storeu(a.out[2] + i, r.z);
            }
            if (full == a.count)
            {
                return;
            }
            const size_t rest = a.count - full;
            float x[3][8]{};
            for (size_t c = 0; c < 3; ++c)
            {
                std::memcpy(x[c], a.in[c] + full, rest * sizeof(float));
            }
            const wide::real3 r = f(wide::real3(simd::loadu(x[0]), simd::loadu(x[1]), simd::loadu(x[2])));
            const simd::m32x8 live = simd::load(lane_index) < simd::i32x8(rest);
            simd::store_masked(a.out[0] + full, live, r.x);
            simd::store_masked(a.out[1] + full, live, r.y);
            simd::store_masked(a.out[2] + full, live, r.z);
        }

        void RASTERMINAL_KERNEL_CALL shared_scalar(SharedFn fn, const SharedArrays &a) noexcept
        {
            switch (fn)
            {
            case SharedFn::SrgbEncode:
                scalar1(a, [](float x) { return scalar::srgb_encode(x); });
                break;
            case SharedFn::SrgbDecode:
                scalar1(a, [](float x) { return scalar::srgb_decode(x); });
                break;
            case SharedFn::TonemapKhronosNeutral:
                scalar3(a, [](const scalar::real3 &c) { return scalar::tonemap_khronos_neutral(c); });
                break;
            case SharedFn::TonemapAgx:
                scalar3(a, [](const scalar::real3 &c) { return scalar::tonemap_agx(c); });
                break;
            case SharedFn::TonemapAces:
                scalar3(a, [](const scalar::real3 &c) { return scalar::tonemap_aces(c); });
                break;
            case SharedFn::TonemapNone:
                scalar3(a, [](const scalar::real3 &c) { return scalar::tonemap_none(c); });
                break;
            case SharedFn::Exp2:
                scalar1(a, [](float x) { return scalar::exp2(x); });
                break;
            case SharedFn::Log2:
                scalar1(a, [](float x) { return scalar::log2(x); });
                break;
            case SharedFn::Pow:
                scalar2(a, [](float x, float y) { return scalar::pow(x, y); });
                break;
            }
        }

        void RASTERMINAL_KERNEL_CALL shared_wide(SharedFn fn, const SharedArrays &a) noexcept
        {
            switch (fn)
            {
            case SharedFn::SrgbEncode:
                wide1(a, [](const wide::real &x) { return wide::srgb_encode(x); });
                break;
            case SharedFn::SrgbDecode:
                wide1(a, [](const wide::real &x) { return wide::srgb_decode(x); });
                break;
            case SharedFn::TonemapKhronosNeutral:
                wide3(a, [](const wide::real3 &c) { return wide::tonemap_khronos_neutral(c); });
                break;
            case SharedFn::TonemapAgx:
                wide3(a, [](const wide::real3 &c) { return wide::tonemap_agx(c); });
                break;
            case SharedFn::TonemapAces:
                wide3(a, [](const wide::real3 &c) { return wide::tonemap_aces(c); });
                break;
            case SharedFn::TonemapNone:
                wide3(a, [](const wide::real3 &c) { return wide::tonemap_none(c); });
                break;
            case SharedFn::Exp2:
                wide1(a, [](const wide::real &x) { return wide::exp2(x); });
                break;
            case SharedFn::Log2:
                wide1(a, [](const wide::real &x) { return wide::log2(x); });
                break;
            case SharedFn::Pow:
                wide2(a, [](const wide::real &x, const wide::real &y) { return wide::pow(x, y); });
                break;
            }
        }
    } // namespace

    constinit const Kernels kernels{ this_level, &shared_scalar, &shared_wide };
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
