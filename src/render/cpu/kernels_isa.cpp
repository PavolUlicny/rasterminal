// One level's kernel table, compiled once per CPU level (rasterminal_cpu_isa in CMakeLists.txt).

#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/render/background.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"

#include <algorithm>
#include <array>

#include "src/render/cpu/isa_begin.h"

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/shared_math.h"

#include "src/render/cpu/raster_isa.h"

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

        void put(const SharedArrays &a, size_t i, float r) noexcept
        {
            a.out[0][i] = r;
        }
        void put(const SharedArrays &a, size_t i, const scalar::real3 &r) noexcept
        {
            a.out[0][i] = r.x;
            a.out[1][i] = r.y;
            a.out[2][i] = r.z;
        }
        void put(const SharedArrays &a, size_t i, const simd::f32x8 &r) noexcept
        {
            simd::storeu(a.out[0] + i, r);
        }
        void put(const SharedArrays &a, size_t i, const wide::real3 &r) noexcept
        {
            simd::storeu(a.out[0] + i, r.x);
            simd::storeu(a.out[1] + i, r.y);
            simd::storeu(a.out[2] + i, r.z);
        }
        void put_masked(const SharedArrays &a, size_t i, const simd::m32x8 &live, const simd::f32x8 &r) noexcept
        {
            simd::store_masked(a.out[0] + i, live, r);
        }
        void put_masked(const SharedArrays &a, size_t i, const simd::m32x8 &live, const wide::real3 &r) noexcept
        {
            simd::store_masked(a.out[0] + i, live, r.x);
            simd::store_masked(a.out[1] + i, live, r.y);
            simd::store_masked(a.out[2] + i, live, r.z);
        }

        // `f` takes the first N channels of one element (scalar) or of eight (wide).
        template <size_t N, class F> void scalar_n(const SharedArrays &a, F f) noexcept
        {
            for (size_t i = 0; i < a.count; ++i)
            {
                float x[N]{};
                for (size_t c = 0; c < N; ++c)
                {
                    x[c] = a.in[c][i];
                }
                put(a, i, f(x));
            }
        }

        // Full groups of eight, then the rest from zero-padded copies through a masked store, so
        // nothing past `count` is read or written.
        template <size_t N, class F> void wide_n(const SharedArrays &a, F f) noexcept
        {
            simd::f32x8 x[N];
            const size_t full = a.count / 8 * 8;
            for (size_t i = 0; i < full; i += 8)
            {
                for (size_t c = 0; c < N; ++c)
                {
                    x[c] = simd::loadu(a.in[c] + i);
                }
                put(a, i, f(x));
            }
            if (full == a.count)
            {
                return;
            }
            const size_t rest = a.count - full;
            for (size_t c = 0; c < N; ++c)
            {
                float padded[8]{};
                std::memcpy(padded, a.in[c] + full, rest * sizeof(float));
                x[c] = simd::loadu(padded);
            }
            const simd::m32x8 live = simd::load(lane_index) < simd::i32x8(rest);
            put_masked(a, full, live, f(x));
        }

        template <class V, class R> V vec3_at(const R *x, size_t c) noexcept
        {
            return V(x[c], x[c + 1], x[c + 2]);
        }

        template <class Sh, class V, class R> Sh sh9_at(const R *x) noexcept
        {
            return { vec3_at<V>(x, 0),  vec3_at<V>(x, 3),  vec3_at<V>(x, 6),  vec3_at<V>(x, 9), vec3_at<V>(x, 12),
                     vec3_at<V>(x, 15), vec3_at<V>(x, 18), vec3_at<V>(x, 21), vec3_at<V>(x, 24) };
        }

        void RASTERMINAL_KERNEL_CALL shared_scalar(SharedFn fn, const SharedArrays &a) noexcept
        {
            using scalar::real3;
            using X = const float *;
            switch (fn)
            {
            case SharedFn::SrgbEncode:
                scalar_n<1>(a, [](X x) { return scalar::srgb_encode(x[0]); });
                break;
            case SharedFn::SrgbDecode:
                scalar_n<1>(a, [](X x) { return scalar::srgb_decode(x[0]); });
                break;
            case SharedFn::TonemapKhronosNeutral:
                scalar_n<3>(a, [](X x) { return scalar::tonemap_khronos_neutral(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapAgx:
                scalar_n<3>(a, [](X x) { return scalar::tonemap_agx(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapAces:
                scalar_n<3>(a, [](X x) { return scalar::tonemap_aces(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapNone:
                scalar_n<3>(a, [](X x) { return scalar::tonemap_none(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::Exp2:
                scalar_n<1>(a, [](X x) { return scalar::exp2(x[0]); });
                break;
            case SharedFn::Log2:
                scalar_n<1>(a, [](X x) { return scalar::log2(x[0]); });
                break;
            case SharedFn::Pow:
                scalar_n<2>(a, [](X x) { return scalar::pow(x[0], x[1]); });
                break;
            case SharedFn::F0FromIor:
                scalar_n<1>(a, [](X x) { return scalar::f0_from_ior(x[0]); });
                break;
            case SharedFn::GgxDistribution:
                scalar_n<2>(a, [](X x) { return scalar::ggx_distribution(x[0], x[1]); });
                break;
            case SharedFn::SmithVisibility:
                scalar_n<3>(a, [](X x) { return scalar::smith_visibility(x[0], x[1], x[2]); });
                break;
            case SharedFn::FresnelSchlick:
                scalar_n<4>(a, [](X x) { return scalar::fresnel_schlick(vec3_at<real3>(x, 0), x[3]); });
                break;
            case SharedFn::AlphaOf:
                scalar_n<1>(a, [](X x) { return scalar::alpha_of(x[0]); });
                break;
            case SharedFn::BrdfDirect:
                scalar_n<10>(
                    a, [](X x)
                    { return scalar::brdf_direct(vec3_at<real3>(x, 0), x[3], x[4], x[5], x[6], x[7], x[8], x[9]); }
                );
                break;
            case SharedFn::IblRadiance:
                scalar_n<15>(
                    a,
                    [](X x)
                    {
                        return scalar::ibl_radiance(
                            vec3_at<real3>(x, 0), x[3], x[4], x[5], x[6], x[7], x[8], vec3_at<real3>(x, 9),
                            vec3_at<real3>(x, 12)
                        );
                    }
                );
                break;
            case SharedFn::ShIrradiance:
                scalar_n<30>(
                    a, [](X x) { return scalar::sh_irradiance(sh9_at<scalar::Sh9, real3>(x), vec3_at<real3>(x, 27)); }
                );
                break;
            case SharedFn::RangeWindow:
                scalar_n<2>(a, [](X x) { return scalar::range_window(x[0], x[1]); });
                break;
            case SharedFn::DecayFalloff:
                scalar_n<2>(a, [](X x) { return scalar::decay_falloff(x[0], static_cast<scalar::uvec>(x[1])); });
                break;
            case SharedFn::AttenuationFalloff:
                scalar_n<4>(a, [](X x) { return scalar::attenuation_falloff(x[0], vec3_at<real3>(x, 1)); });
                break;
            case SharedFn::SpotCone:
                scalar_n<3>(a, [](X x) { return scalar::spot_cone(x[0], x[1], x[2]); });
                break;
            }
        }

        void RASTERMINAL_KERNEL_CALL shared_wide(SharedFn fn, const SharedArrays &a) noexcept
        {
            using wide::real3;
            using X = const simd::f32x8 *;
            switch (fn)
            {
            case SharedFn::SrgbEncode:
                wide_n<1>(a, [](X x) { return wide::srgb_encode(x[0]); });
                break;
            case SharedFn::SrgbDecode:
                wide_n<1>(a, [](X x) { return wide::srgb_decode(x[0]); });
                break;
            case SharedFn::TonemapKhronosNeutral:
                wide_n<3>(a, [](X x) { return wide::tonemap_khronos_neutral(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapAgx:
                wide_n<3>(a, [](X x) { return wide::tonemap_agx(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapAces:
                wide_n<3>(a, [](X x) { return wide::tonemap_aces(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapNone:
                wide_n<3>(a, [](X x) { return wide::tonemap_none(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::Exp2:
                wide_n<1>(a, [](X x) { return wide::exp2(x[0]); });
                break;
            case SharedFn::Log2:
                wide_n<1>(a, [](X x) { return wide::log2(x[0]); });
                break;
            case SharedFn::Pow:
                wide_n<2>(a, [](X x) { return wide::pow(x[0], x[1]); });
                break;
            case SharedFn::F0FromIor:
                wide_n<1>(a, [](X x) { return wide::f0_from_ior(x[0]); });
                break;
            case SharedFn::GgxDistribution:
                wide_n<2>(a, [](X x) { return wide::ggx_distribution(x[0], x[1]); });
                break;
            case SharedFn::SmithVisibility:
                wide_n<3>(a, [](X x) { return wide::smith_visibility(x[0], x[1], x[2]); });
                break;
            case SharedFn::FresnelSchlick:
                wide_n<4>(a, [](X x) { return wide::fresnel_schlick(vec3_at<real3>(x, 0), x[3]); });
                break;
            case SharedFn::AlphaOf:
                wide_n<1>(a, [](X x) { return wide::alpha_of(x[0]); });
                break;
            case SharedFn::BrdfDirect:
                wide_n<10>(
                    a, [](X x)
                    { return wide::brdf_direct(vec3_at<real3>(x, 0), x[3], x[4], x[5], x[6], x[7], x[8], x[9]); }
                );
                break;
            case SharedFn::IblRadiance:
                wide_n<15>(
                    a,
                    [](X x)
                    {
                        return wide::ibl_radiance(
                            vec3_at<real3>(x, 0), x[3], x[4], x[5], x[6], x[7], x[8], vec3_at<real3>(x, 9),
                            vec3_at<real3>(x, 12)
                        );
                    }
                );
                break;
            case SharedFn::ShIrradiance:
                wide_n<30>(
                    a, [](X x) { return wide::sh_irradiance(sh9_at<wide::Sh9, real3>(x), vec3_at<real3>(x, 27)); }
                );
                break;
            case SharedFn::RangeWindow:
                wide_n<2>(a, [](X x) { return wide::range_window(x[0], x[1]); });
                break;
            case SharedFn::DecayFalloff:
                wide_n<2>(a, [](X x) { return wide::decay_falloff(x[0], simd::as_u32(simd::trunc_to_i32(x[1]))); });
                break;
            case SharedFn::AttenuationFalloff:
                wide_n<4>(a, [](X x) { return wide::attenuation_falloff(x[0], vec3_at<real3>(x, 1)); });
                break;
            case SharedFn::SpotCone:
                wide_n<3>(a, [](X x) { return wide::spot_cone(x[0], x[1], x[2]); });
                break;
            }
        }

        // The display color of covered pixels, linear.
        // TODO(3.2b-2): covered pixels show their shaded radiance instead.
        constexpr float STAND_IN = 0.5f;

        // Pixels [first, end) of a row the same color.
        void fill_span(uint8_t *row, uint32_t first, uint32_t end, const std::array<uint8_t, 4> &texel) noexcept
        {
            for (uint32_t x = first; x < end; ++x)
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

        // The environment background of pixels [first, end) of row y, eight pixels at a time: the
        // exposed radiance through the tone mapper `map` and the display encoding. `radiance`
        // starts at pixel `first`. Lanes past `end` are computed on zero radiance and not stored.
        template <class Map>
        void environment_span(
            const BackgroundJob &job, uint32_t y, uint32_t first, uint32_t end, const vec3 *radiance, Map map
        ) noexcept
        {
            uint8_t *row = job.pixels + (size_t{ y } * job.stride);
            alignas(32) std::array<std::array<float, 8>, 3> channels{};
            alignas(32) std::array<std::array<float, 8>, 3> codes{};
            for (uint32_t x0 = first; x0 < end; x0 += 8)
            {
                const uint32_t count = std::min<uint32_t>(8, end - x0);
                for (uint32_t i = 0; i < 8; ++i)
                {
                    const vec3 l = i < count ? radiance[x0 - first + i] : vec3{ 0.0f, 0.0f, 0.0f };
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

        // The texel of a solid color background.
        std::array<uint8_t, 4> color_texel(const Background &bg) noexcept
        {
            const scalar::real3 none(0.0f);
            return opaque_texel(
                scalar::display_color(none, scalar::real3(1.0f), scalar::background_color(srgb_of(bg.top)))
            );
        }

        // The background of pixels [first, end) of row y. `radiance` starts at pixel `first`;
        // `solid` is color_texel() of a solid color background.
        void background_span(
            const BackgroundJob &job,
            uint32_t y,
            uint32_t first,
            uint32_t end,
            const vec3 *radiance,
            const std::array<uint8_t, 4> &solid
        ) noexcept
        {
            const Background &bg = job.background;
            uint8_t *row = job.pixels + (size_t{ y } * job.stride);
            switch (bg.mode)
            {
            case BackgroundMode::Transparent:
                std::memset(row + (size_t{ first } * 4), 0, size_t{ end - first } * 4);
                break;
            case BackgroundMode::Color:
                fill_span(row, first, end, solid);
                break;
            case BackgroundMode::Gradient:
            {
                const scalar::real3 none(0.0f);
                const scalar::real3 color = scalar::background_gradient(
                    srgb_of(bg.top), srgb_of(bg.bottom), static_cast<float>(y), static_cast<float>(job.height)
                );
                const scalar::real3 display = scalar::display_color(none, scalar::real3(1.0f), color);
                fill_span(row, first, end, opaque_texel(display));
                break;
            }
            case BackgroundMode::Environment:
                switch (bg.tone_mapper)
                {
                case frame::ToneMapper::KhronosNeutral:
                    environment_span(
                        job, y, first, end, radiance,
                        [](const wide::real3 &c) { return wide::tonemap_khronos_neutral(c); }
                    );
                    break;
                case frame::ToneMapper::Agx:
                    environment_span(
                        job, y, first, end, radiance, [](const wide::real3 &c) { return wide::tonemap_agx(c); }
                    );
                    break;
                case frame::ToneMapper::Aces:
                    environment_span(
                        job, y, first, end, radiance, [](const wide::real3 &c) { return wide::tonemap_aces(c); }
                    );
                    break;
                case frame::ToneMapper::None:
                    environment_span(
                        job, y, first, end, radiance, [](const wide::real3 &c) { return wide::tonemap_none(c); }
                    );
                    break;
                }
                break;
            }
        }

        void RASTERMINAL_KERNEL_CALL composite_tile(
            const BackgroundJob &job, uint32_t x, uint32_t y, const uint32_t *instance, const vec3 *radiance
        ) noexcept
        {
            const scalar::real3 none(0.0f);
            const std::array<uint8_t, 4> stand_in =
                opaque_texel(scalar::display_color(scalar::real3(STAND_IN), none, none));
            const std::array<uint8_t, 4> solid =
                job.background.mode == BackgroundMode::Color ? color_texel(job.background) : stand_in;
            const uint32_t end_x = std::min(x + TILE_SIZE, job.width);
            const uint32_t end_y = std::min(y + TILE_SIZE, job.height);
            const uint32_t count = end_x - x;
            for (uint32_t row = y; row < end_y; ++row)
            {
                const size_t offset = size_t{ row - y } * TILE_SIZE;
                const uint32_t *ids = instance + offset;
                bool background = false;
                for (uint32_t i = 0; i < count; ++i)
                {
                    background = background || ids[i] == NO_GEOMETRY;
                }
                if (background)
                {
                    background_span(job, row, x, end_x, radiance != nullptr ? radiance + offset : nullptr, solid);
                }
                uint8_t *pixels = job.pixels + (size_t{ row } * job.stride) + (size_t{ x } * 4);
                for (uint32_t i = 0; i < count; ++i)
                {
                    if (ids[i] != NO_GEOMETRY)
                    {
                        std::memcpy(pixels + (size_t{ i } * 4), stand_in.data(), stand_in.size());
                    }
                }
            }
        }
    } // namespace

    constinit const Kernels kernels{ this_level, &shared_scalar, &shared_wide, &raster_tile, &composite_tile };
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
