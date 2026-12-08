// One level's kernel table, compiled once per CPU level (rasterminal_cpu_isa in CMakeLists.txt).

#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/prep/cube_map.h"
#include "src/render/background.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"

#include <algorithm>
#include <array>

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

        // Every pixel of a row the same color.
        void fill_row(uint8_t *row, uint32_t width, const std::array<uint8_t, 4> &texel) noexcept
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                std::memcpy(row + (size_t{ x } * 4), texel.data(), texel.size());
            }
        }

        std::array<uint8_t, 4> opaque_texel(const scalar::real3 &display) noexcept
        {
            return { static_cast<uint8_t>(scalar::encode_unorm8(display.x)),
                     static_cast<uint8_t>(scalar::encode_unorm8(display.y)),
                     static_cast<uint8_t>(scalar::encode_unorm8(display.z)), 255 };
        }

        scalar::real3 srgb_of(const vec3 &c) noexcept
        {
            return { c.x, c.y, c.z };
        }

        // The environment background of one row, eight pixels at a time: radiance per pixel from
        // `radiance` (a unit-free ray to linear radiance), then the tone mapper `map` and the
        // display encoding over all eight. Lanes past the row's end are computed on zero radiance
        // and not stored.
        template <class Radiance, class Map>
        void environment_row(const BackgroundJob &job, uint32_t y, Radiance radiance, Map map) noexcept
        {
            const Background &bg = job.background;
            uint8_t *row = job.pixels + (size_t{ y } * job.stride);
            const vec3 row_origin = bg.ray_origin + (bg.ray_y * (static_cast<float>(y) + 0.5f));
            alignas(32) std::array<std::array<float, 8>, 3> channels{};
            alignas(32) std::array<std::array<float, 8>, 3> codes{};
            for (uint32_t x0 = 0; x0 < job.width; x0 += 8)
            {
                const uint32_t count = std::min<uint32_t>(8, job.width - x0);
                for (uint32_t i = 0; i < 8; ++i)
                {
                    vec3 l = { 0.0f, 0.0f, 0.0f };
                    if (i < count)
                    {
                        const float px = static_cast<float>(x0 + i) + 0.5f;
                        l = radiance(row_origin + (bg.ray_x * px)) * bg.scale;
                    }
                    channels[0][i] = l.x;
                    channels[1][i] = l.y;
                    channels[2][i] = l.z;
                }
                const wide::real3 mapped = map(wide::real3(
                    simd::load(channels[0].data()), simd::load(channels[1].data()), simd::load(channels[2].data())
                ));
                const wide::real3 none(simd::f32x8(0.0f));
                const wide::real3 display = wide::display_color(mapped, none, none);
                simd::store(codes[0].data(), wide::encode_unorm8(display.x));
                simd::store(codes[1].data(), wide::encode_unorm8(display.y));
                simd::store(codes[2].data(), wide::encode_unorm8(display.z));
                for (uint32_t i = 0; i < count; ++i)
                {
                    uint8_t *p = row + (size_t{ x0 + i } * 4);
                    p[0] = static_cast<uint8_t>(codes[0][i]);
                    p[1] = static_cast<uint8_t>(codes[1][i]);
                    p[2] = static_cast<uint8_t>(codes[2][i]);
                    p[3] = 255;
                }
            }
        }

        template <class Radiance>
        void environment_rows(const BackgroundJob &job, uint32_t first, uint32_t end, Radiance radiance) noexcept
        {
            for (uint32_t y = first; y < end; ++y)
            {
                switch (job.background.tone_mapper)
                {
                case frame::ToneMapper::KhronosNeutral:
                    environment_row(
                        job, y, radiance, [](const wide::real3 &c) { return wide::tonemap_khronos_neutral(c); }
                    );
                    break;
                case frame::ToneMapper::Agx:
                    environment_row(job, y, radiance, [](const wide::real3 &c) { return wide::tonemap_agx(c); });
                    break;
                case frame::ToneMapper::Aces:
                    environment_row(job, y, radiance, [](const wide::real3 &c) { return wide::tonemap_aces(c); });
                    break;
                case frame::ToneMapper::None:
                    environment_row(job, y, radiance, [](const wide::real3 &c) { return wide::tonemap_none(c); });
                    break;
                }
            }
        }

        void RASTERMINAL_KERNEL_CALL background_rows(const BackgroundJob &job, uint32_t first, uint32_t end) noexcept
        {
            const Background &bg = job.background;
            switch (bg.mode)
            {
            case BackgroundMode::Transparent:
                for (uint32_t y = first; y < end; ++y)
                {
                    std::memset(job.pixels + (size_t{ y } * job.stride), 0, size_t{ job.width } * 4);
                }
                break;
            case BackgroundMode::Color:
            {
                const scalar::real3 none(0.0f);
                const scalar::real3 display =
                    scalar::display_color(none, scalar::real3(1.0f), scalar::background_color(srgb_of(bg.top)));
                const std::array<uint8_t, 4> texel = opaque_texel(display);
                for (uint32_t y = first; y < end; ++y)
                {
                    fill_row(job.pixels + (size_t{ y } * job.stride), job.width, texel);
                }
                break;
            }
            case BackgroundMode::Gradient:
                for (uint32_t y = first; y < end; ++y)
                {
                    const scalar::real3 none(0.0f);
                    const scalar::real3 color = scalar::background_gradient(
                        srgb_of(bg.top), srgb_of(bg.bottom), static_cast<float>(y), static_cast<float>(job.height)
                    );
                    const scalar::real3 display = scalar::display_color(none, scalar::real3(1.0f), color);
                    fill_row(job.pixels + (size_t{ y } * job.stride), job.width, opaque_texel(display));
                }
                break;
            case BackgroundMode::Environment:
                switch (bg.source)
                {
                case EnvironmentSource::Equirect:
                    environment_rows(
                        job, first, end, [&job](const vec3 &d)
                        { return prep::sample_equirect(*job.equirect, prep::equirect_uv(normalize(d))); }
                    );
                    break;
                case EnvironmentSource::Cube:
                    environment_rows(
                        job, first, end, [&job](const vec3 &d) { return prep::sample_cube(*job.cube, 0, d); }
                    );
                    break;
                case EnvironmentSource::None:
                    environment_rows(job, first, end, [](const vec3 & /*d*/) { return vec3{ 0.0f, 0.0f, 0.0f }; });
                    break;
                }
                break;
            }
        }
    } // namespace

    constinit const Kernels kernels{ this_level, &shared_scalar, &shared_wide, &background_rows };
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
