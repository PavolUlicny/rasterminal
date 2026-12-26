// The probes of one CPU level (probes.h), compiled once per level like src/render/cpu/kernels_isa.cpp.

#include "tests/render/cpu/probes.h"

#include "src/platform/compiler.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/kernels.h"

#include <algorithm>
#include <array>
#include <limits> // IWYU pragma: keep

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "tests/render/cpu/probes_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/math/shared_math.h"

#include "src/render/cpu/geometry/reconstruct.h"
#include "src/render/cpu/shade/shadow_lookup.h"
#include "src/render/cpu/shade/stream.h"
#include "src/render/cpu/texture/environment.h"
#include "src/render/cpu/texture/sample.h"

    namespace
    {
        using checks::EnvironmentProbe;
        using checks::SharedArrays;
        using checks::SharedFn;
        using simd::f32v;
        using simd::LANE_ALIGN;
        using simd::LANES;
        using wide::real3;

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
        void put(const SharedArrays &a, size_t i, const simd::f32v &r) noexcept
        {
            simd::storeu(a.out[0] + i, r);
        }
        void put(const SharedArrays &a, size_t i, const wide::real3 &r) noexcept
        {
            simd::storeu(a.out[0] + i, r.x);
            simd::storeu(a.out[1] + i, r.y);
            simd::storeu(a.out[2] + i, r.z);
        }
        void put_masked(const SharedArrays &a, size_t i, const simd::m32v &live, const simd::f32v &r) noexcept
        {
            simd::store_masked(a.out[0] + i, live, r);
        }
        void put_masked(const SharedArrays &a, size_t i, const simd::m32v &live, const wide::real3 &r) noexcept
        {
            simd::store_masked(a.out[0] + i, live, r.x);
            simd::store_masked(a.out[1] + i, live, r.y);
            simd::store_masked(a.out[2] + i, live, r.z);
        }

        // `f` takes the first N channels of one element (scalar) or of LANES (wide).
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

        // Full groups of LANES, then the rest from zero-padded copies through a masked store, so
        // nothing past `count` is read or written.
        template <size_t N, class F> void wide_n(const SharedArrays &a, F f) noexcept
        {
            simd::f32v x[N];
            const size_t full = a.count / LANES * LANES;
            for (size_t i = 0; i < full; i += LANES)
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
                float padded[LANES]{};
                std::memcpy(padded, a.in[c] + full, rest * sizeof(float));
                x[c] = simd::loadu(padded);
            }
            const simd::m32v live = simd::lane_indices() < simd::i32v(rest);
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

        // A packed word from channels k and k + 1 (SharedArrays), and a packed result as channels.
        uint32_t word_at(const float *x, size_t k) noexcept
        {
            return static_cast<uint32_t>(x[k]) | (static_cast<uint32_t>(x[k + 1]) << 16U);
        }
        simd::u32v word_at(const simd::f32v *x, size_t k) noexcept
        {
            return simd::as_u32(simd::trunc_to_i32(x[k])) | (simd::as_u32(simd::trunc_to_i32(x[k + 1])) << 16);
        }
        scalar::real3 word_result(uint32_t word) noexcept
        {
            return { static_cast<float>(word & 0xffffu), static_cast<float>(word >> 16U), 0.0f };
        }
        wide::real3 word_result(const simd::u32v &word) noexcept
        {
            return { simd::to_f32(simd::as_i32(word & 0xffffu)), simd::to_f32(simd::as_i32(word >> 16)), 0.0f };
        }

        // The stretched lobe of a surface facing +Z with its tangent along +X, and the weighted mean of the
        // directions its arc's reflections come from.
        scalar::Stretch stretch_at(float roughness, float strength, float rule, const scalar::real3 &v) noexcept
        {
            return scalar::stretch_of(
                roughness, strength, rule, scalar::real3(0.0f, 0.0f, 1.0f), v, scalar::clamp(v.z, 1e-4f, 1.0f),
                scalar::real3(1.0f, 0.0f, 0.0f)
            );
        }
        scalar::real3 stretch_alphas(float roughness, float strength, float rule) noexcept
        {
            const scalar::Stretch s = stretch_at(roughness, strength, rule, scalar::real3(0.0f, 0.0f, 1.0f));
            return { s.along, s.across, scalar::stretched_roughness(s) };
        }
        scalar::real3 stretch_tangent(const scalar::real3 &normal, const scalar::real3 &axis) noexcept
        {
            const scalar::real3 n = scalar::normalize(normal);
            return scalar::stretch_of(0.5f, 0.5f, 0.0f, n, n, 1.0f, axis).tangent;
        }
        float stretched_lobe(const scalar::Stretch &s, const scalar::real3 &v, const scalar::real3 &l) noexcept
        {
            const scalar::real3 h = scalar::normalize(l + v);
            return scalar::stretched_lobe(s, l, h, scalar::saturate(l.z), scalar::saturate(h.z));
        }
        scalar::real3 arc_mean(const scalar::Stretch &s, const scalar::real3 &v) noexcept
        {
            const scalar::real3 n(0.0f, 0.0f, 1.0f);
            scalar::Arc arc = scalar::arc_of(s, n, v);
            scalar::real3 sum(0.0f, 0.0f, 0.0f);
            float total = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                const scalar::real3 h = scalar::arc_half(arc, s, n);
                const scalar::real3 l = scalar::arc_light(arc, h);
                const float weight =
                    scalar::select(arc.count > static_cast<float>(i), scalar::arc_weight(arc, s, n, h, l), 0.0f);
                sum = sum + (l * weight);
                total = total + weight;
                arc.at = scalar::arc_next(arc);
            }
            return sum / total;
        }

        wide::Stretch stretch_at(f32v roughness, f32v strength, f32v rule, const wide::real3 &v) noexcept
        {
            return wide::stretch_of(
                roughness, strength, rule, wide::real3(0.0f, 0.0f, 1.0f), v, wide::clamp(v.z, 1e-4f, 1.0f),
                wide::real3(1.0f, 0.0f, 0.0f)
            );
        }
        wide::real3 stretch_alphas(f32v roughness, f32v strength, f32v rule) noexcept
        {
            const wide::Stretch s = stretch_at(roughness, strength, rule, wide::real3(0.0f, 0.0f, 1.0f));
            return { s.along, s.across, wide::stretched_roughness(s) };
        }
        wide::real3 stretch_tangent(const wide::real3 &normal, const wide::real3 &axis) noexcept
        {
            const wide::real3 n = wide::normalize(normal);
            return wide::stretch_of(0.5f, 0.5f, 0.0f, n, n, 1.0f, axis).tangent;
        }
        f32v stretched_lobe(const wide::Stretch &s, const wide::real3 &v, const wide::real3 &l) noexcept
        {
            const wide::real3 h = wide::normalize(l + v);
            return wide::stretched_lobe(s, l, h, wide::saturate(l.z), wide::saturate(h.z));
        }
        wide::real3 arc_mean(const wide::Stretch &s, const wide::real3 &v) noexcept
        {
            const wide::real3 n(0.0f, 0.0f, 1.0f);
            wide::Arc arc = wide::arc_of(s, n, v);
            wide::real3 sum(0.0f, 0.0f, 0.0f);
            f32v total = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                const wide::real3 h = wide::arc_half(arc, s, n);
                const wide::real3 l = wide::arc_light(arc, h);
                const f32v weight =
                    wide::select(arc.count > static_cast<float>(i), wide::arc_weight(arc, s, n, h, l), 0.0f);
                sum = sum + (l * weight);
                total = total + weight;
                arc.at = wide::arc_next(arc);
            }
            return sum / total;
        }

        void shared_scalar(SharedFn fn, const SharedArrays &a) noexcept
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
                scalar_n<15>(
                    a,
                    [](X x)
                    {
                        return scalar::brdf_direct(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], vec3_at<real3>(x, 7), x[10], x[11], x[12],
                            x[13], x[14]
                        );
                    }
                );
                break;
            case SharedFn::IblRadiance:
                scalar_n<22>(
                    a,
                    [](X x)
                    {
                        return scalar::ibl_radiance(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], x[7], vec3_at<real3>(x, 8), x[11], x[12],
                            x[13], x[14], vec3_at<real3>(x, 15), vec3_at<real3>(x, 18), x[21]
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
            case SharedFn::BrdfDirectSpecular:
                scalar_n<11>(
                    a,
                    [](X x) {
                        return scalar::brdf_direct_specular(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], x[7], x[8], x[9], x[10]
                        );
                    }
                );
                break;
            case SharedFn::IblRadianceSpecular:
                scalar_n<16>(
                    a,
                    [](X x)
                    {
                        return scalar::ibl_radiance_specular(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], x[7], x[8], x[9], vec3_at<real3>(x, 10),
                            vec3_at<real3>(x, 13)
                        );
                    }
                );
                break;
            case SharedFn::NormalMapped:
                scalar_n<11>(
                    a,
                    [](X x) {
                        return scalar::normal_mapped(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], vec3_at<real3>(x, 7), x[10]
                        );
                    }
                );
                break;
            case SharedFn::OcclusionWeight:
                scalar_n<2>(a, [](X x) { return scalar::occlusion_weight(x[0], x[1]); });
                break;
            case SharedFn::ResolvedOpacity:
                scalar_n<3>(a, [](X x) { return scalar::resolved_opacity(x[0], x[1], x[2]); });
                break;
            case SharedFn::LightmapResult:
                scalar_n<6>(a, [](X x) { return scalar::lightmap_result(vec3_at<real3>(x, 0), vec3_at<real3>(x, 3)); });
                break;
            case SharedFn::SplitIrradiance:
                scalar_n<7>(
                    a, [](X x) { return scalar::split_irradiance(vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6]); }
                );
                break;
            case SharedFn::ShadowRow:
                scalar_n<5>(a, [](X x) { return scalar::shadow_row(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::ShadowFilter:
                scalar_n<5>(a, [](X x) { return scalar::shadow_filter(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::ShadowDepthBias:
                scalar_n<2>(a, [](X x) { return scalar::shadow_depth_bias(x[0], x[1]); });
                break;
            case SharedFn::ShadowNormalOffset:
                scalar_n<1>(a, [](X x) { return scalar::shadow_normal_offset(x[0]); });
                break;
            case SharedFn::GroundWeight:
                scalar_n<3>(a, [](X x) { return scalar::ground_weight(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::GroundShadow:
                scalar_n<4>(a, [](X x) { return scalar::ground_shadow(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::AoAcos:
                scalar_n<1>(a, [](X x) { return scalar::ao_acos(x[0]); });
                break;
            case SharedFn::AoFalloff:
                scalar_n<2>(a, [](X x) { return scalar::ao_falloff(x[0], x[1]); });
                break;
            case SharedFn::AoHorizon:
                scalar_n<4>(a, [](X x) { return scalar::ao_horizon(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::AoStepShare:
                scalar_n<5>(a, [](X x) { return scalar::ao_step_share(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::AoSlice:
                scalar_n<5>(a, [](X x) { return scalar::ao_slice(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::AoVisibility:
                scalar_n<3>(a, [](X x) { return scalar::ao_visibility(x[0], x[1], x[2]); });
                break;
            case SharedFn::AoEdgeWeight:
                scalar_n<2>(a, [](X x) { return scalar::ao_edge_weight(x[0], x[1]); });
                break;
            case SharedFn::AoOctEncode:
                scalar_n<3>(
                    a,
                    [](X x)
                    {
                        const scalar::real2 p = scalar::ao_oct_encode(vec3_at<real3>(x, 0));
                        return real3(p.x, p.y, 0.0f);
                    }
                );
                break;
            case SharedFn::AoOctDecode:
                scalar_n<2>(a, [](X x) { return scalar::ao_oct_decode(scalar::real2(x[0], x[1])); });
                break;
            case SharedFn::NormalUsable:
                scalar_n<1>(a, [](X x) { return scalar::normal_usable(x[0]) ? 1.0f : 0.0f; });
                break;
            case SharedFn::FxaaLuma:
                scalar_n<3>(a, [](X x) { return scalar::fxaa_luma(x[0], x[1], x[2]); });
                break;
            case SharedFn::FxaaRange:
                scalar_n<5>(a, [](X x) { return scalar::fxaa_range(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::FxaaOrientation:
                scalar_n<9>(
                    a,
                    [](X x) { return scalar::fxaa_orientation(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8]); }
                );
                break;
            case SharedFn::FxaaSubpixel:
                scalar_n<10>(
                    a, [](X x)
                    { return scalar::fxaa_subpixel(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9]); }
                );
                break;
            case SharedFn::FxaaOffset:
                scalar_n<6>(a, [](X x) { return scalar::fxaa_offset(x[0], x[1], x[2], x[3], x[4], x[5]); });
                break;
            case SharedFn::EncodeUnorm8Dithered:
                scalar_n<2>(a, [](X x) { return scalar::encode_unorm8_dithered(x[0], x[1]); });
                break;
            case SharedFn::Unorm8Code:
                scalar_n<1>(a, [](X x) { return scalar::unorm8_code(x[0]); });
                break;
            case SharedFn::DitherCode:
                scalar_n<2>(a, [](X x) { return scalar::dither_code(x[0], x[1]); });
                break;
            case SharedFn::StudioTerms:
                scalar_n<19>(
                    a,
                    [](X x)
                    {
                        const scalar::real2 t = scalar::studio_terms(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), vec3_at<real3>(x, 6), vec3_at<real3>(x, 9),
                            vec3_at<real3>(x, 12), vec3_at<real3>(x, 15), x[18]
                        );
                        return real3(t.x, t.y, 0.0f);
                    }
                );
                break;
            case SharedFn::MatcapNormal:
                scalar_n<2>(a, [](X x) { return scalar::matcap_normal(x[0], x[1]); });
                break;
            case SharedFn::MatcapUv:
                scalar_n<3>(
                    a,
                    [](X x)
                    {
                        const scalar::real2 uv = scalar::matcap_uv(vec3_at<real3>(x, 0));
                        return real3(uv.x, uv.y, 0.0f);
                    }
                );
                break;
            case SharedFn::UvCheckerColor:
                scalar_n<4>(a, [](X x) { return scalar::uv_checker_color(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::NormalViewColor:
                scalar_n<3>(a, [](X x) { return scalar::normal_view_color(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::EdgeDistance:
                scalar_n<3>(a, [](X x) { return scalar::edge_distance(x[0], x[1], x[2]); });
                break;
            case SharedFn::LineCoverage:
                scalar_n<2>(a, [](X x) { return scalar::line_coverage(x[0], x[1]); });
                break;
            case SharedFn::ApplyIorToRoughness:
                scalar_n<2>(a, [](X x) { return scalar::apply_ior_to_roughness(x[0], x[1]); });
                break;
            case SharedFn::TransmissionBtdf:
                scalar_n<20>(
                    a,
                    [](X x)
                    {
                        return scalar::transmission_btdf(
                            vec3_at<real3>(x, 0), x[3], x[4], x[5], x[6], vec3_at<real3>(x, 7), x[10],
                            vec3_at<real3>(x, 11), vec3_at<real3>(x, 14), vec3_at<real3>(x, 17)
                        );
                    }
                );
                break;
            case SharedFn::VolumeAttenuation:
                scalar_n<5>(a, [](X x) { return scalar::volume_attenuation(vec3_at<real3>(x, 0), x[3], x[4]); });
                break;
            case SharedFn::RefractionDirection:
                scalar_n<7>(
                    a,
                    [](X x) { return scalar::refraction_direction(vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6]); }
                );
                break;
            case SharedFn::WorldThickness:
                scalar_n<14>(
                    a,
                    [](X x)
                    {
                        return scalar::world_thickness(
                            x[0], vec3_at<real3>(x, 1), vec3_at<real3>(x, 4), vec3_at<real3>(x, 7), x[10],
                            vec3_at<real3>(x, 11)
                        );
                    }
                );
                break;
            case SharedFn::Rgb9e5Pack:
                scalar_n<3>(a, [](X x) { return word_result(scalar::rgb9e5_pack(vec3_at<real3>(x, 0))); });
                break;
            case SharedFn::Rgb9e5Unpack:
                scalar_n<2>(a, [](X x) { return scalar::rgb9e5_unpack(word_at(x, 0)); });
                break;
            case SharedFn::Unorm10x3Pack:
                scalar_n<3>(a, [](X x) { return word_result(scalar::unorm10x3_pack(vec3_at<real3>(x, 0))); });
                break;
            case SharedFn::Unorm10x3Unpack:
                scalar_n<2>(a, [](X x) { return scalar::unorm10x3_unpack(word_at(x, 0)); });
                break;
            case SharedFn::BackdropLod:
                scalar_n<3>(a, [](X x) { return scalar::backdrop_lod(x[0], x[1], x[2]); });
                break;
            case SharedFn::BackdropPosition:
                scalar_n<3>(
                    a,
                    [](X x) {
                        return scalar::backdrop_position(
                            x[0], scalar::backdrop_level_scale(static_cast<scalar::uvec>(x[1])), x[2]
                        );
                    }
                );
                break;
            case SharedFn::BackdropBilinear:
                scalar_n<14>(
                    a,
                    [](X x)
                    {
                        return scalar::backdrop_bilinear(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), vec3_at<real3>(x, 6), vec3_at<real3>(x, 9),
                            x[12], x[13]
                        );
                    }
                );
                break;
            case SharedFn::TentCombine:
                scalar_n<12>(
                    a,
                    [](X x) {
                        return scalar::tent_combine(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), vec3_at<real3>(x, 6), vec3_at<real3>(x, 9)
                        );
                    }
                );
                break;
            case SharedFn::DepthGuard:
                scalar_n<8>(
                    a, [](X x)
                    { return scalar::depth_guard(x[0], x[1], scalar::real4(x[2], x[3], x[4], x[5]), x[6], x[7]); }
                );
                break;
            case SharedFn::DielectricRemainder:
                scalar_n<8>(
                    a,
                    [](X x) { return scalar::dielectric_remainder(x[0], vec3_at<real3>(x, 1), x[4], x[5], x[6], x[7]); }
                );
                break;
            case SharedFn::CoatWeight:
                scalar_n<3>(a, [](X x) { return scalar::coat_weight(x[0], x[1], x[2]); });
                break;
            case SharedFn::CoatDirect:
                scalar_n<4>(a, [](X x) { return scalar::coat_direct(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::CoatTransmittance:
                scalar_n<5>(a, [](X x) { return scalar::coat_transmittance(vec3_at<real3>(x, 0), x[3], x[4]); });
                break;
            case SharedFn::ArcTangent2:
                scalar_n<2>(a, [](X x) { return scalar::arc_tangent2(x[0], x[1]); });
                break;
            case SharedFn::EquirectUv:
                scalar_n<3>(
                    a,
                    [](X x)
                    {
                        const scalar::real2 uv = scalar::equirect_uv(vec3_at<real3>(x, 0));
                        return real3(uv.x, uv.y, 0.0f);
                    }
                );
                break;
            case SharedFn::EquirectLevel:
                scalar_n<4>(a, [](X x) { return scalar::equirect_level(vec3_at<real3>(x, 0), x[3]); });
                break;
            case SharedFn::SpecularLobe:
                scalar_n<4>(a, [](X x) { return scalar::specular_lobe(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::SheenDirect:
                scalar_n<4>(a, [](X x) { return scalar::sheen_direct(scalar::sheen_lobe_of(x[0], x[1]), x[2], x[3]); });
                break;
            case SharedFn::SheenAlbedo:
                scalar_n<2>(a, [](X x) { return scalar::sheen_albedo(x[0], x[1]); });
                break;
            case SharedFn::SheenTransmittance:
                scalar_n<4>(a, [](X x) { return scalar::sheen_transmittance(vec3_at<real3>(x, 0), x[3]); });
                break;
            case SharedFn::SineOfHalfTurns:
                scalar_n<1>(a, [](X x) { return scalar::sine_of_half_turns(x[0]); });
                break;
            case SharedFn::CosineOfTurns:
                scalar_n<1>(a, [](X x) { return scalar::cosine_of_turns(x[0]); });
                break;
            case SharedFn::FilmF0:
                scalar_n<8>(
                    a, [](X x)
                    { return scalar::film_f0(scalar::film_of(x[0], x[1], x[2], x[3]), x[4], vec3_at<real3>(x, 5)); }
                );
                break;
            case SharedFn::FilmDielectricF0:
                scalar_n<9>(
                    a,
                    [](X x) {
                        return scalar::film_dielectric_f0(
                            scalar::film_of(x[0], x[1], x[2], x[3]), x[4], vec3_at<real3>(x, 5), x[8]
                        );
                    }
                );
                break;
            case SharedFn::StretchOf:
                scalar_n<3>(a, [](X x) { return stretch_alphas(x[0], x[1], x[2]); });
                break;
            case SharedFn::StretchTangent:
                scalar_n<12>(
                    a,
                    [](X x)
                    {
                        return stretch_tangent(
                            vec3_at<real3>(x, 0),
                            scalar::stretch_axis(vec3_at<real3>(x, 3), vec3_at<real3>(x, 6), x[9], x[10], x[11])
                        );
                    }
                );
                break;
            case SharedFn::StretchedLobe:
                scalar_n<9>(
                    a,
                    [](X x)
                    {
                        const real3 v = scalar::normalize(vec3_at<real3>(x, 3));
                        return stretched_lobe(
                            stretch_at(x[0], x[1], x[2], v), v, scalar::normalize(vec3_at<real3>(x, 6))
                        );
                    }
                );
                break;
            case SharedFn::ArcMean:
                scalar_n<6>(
                    a,
                    [](X x)
                    {
                        const real3 v = scalar::normalize(vec3_at<real3>(x, 3));
                        return arc_mean(stretch_at(x[0], x[1], x[2], v), v);
                    }
                );
                break;
            case SharedFn::RoughDiffuseColor:
                scalar_n<10>(
                    a,
                    [](X x)
                    {
                        const real3 v = scalar::normalize(vec3_at<real3>(x, 4));
                        const real3 l = scalar::normalize(vec3_at<real3>(x, 7));
                        const float n_dot_v = scalar::clamp(v.z, 1e-4f, 1.0f);
                        return scalar::rough_diffuse_color(
                            scalar::rough_diffuse_of(vec3_at<real3>(x, 0), x[3], n_dot_v), scalar::saturate(l.z),
                            n_dot_v, scalar::dot(l, v)
                        );
                    }
                );
                break;
            case SharedFn::RoughDiffuseEven:
                scalar_n<5>(a, [](X x) { return scalar::rough_diffuse_of(vec3_at<real3>(x, 0), x[3], x[4]).even; });
                break;
            case SharedFn::RoughShIrradiance:
                scalar_n<33>(
                    a,
                    [](X x)
                    {
                        return scalar::rough_sh_irradiance(
                            sh9_at<scalar::Sh9, real3>(x), scalar::normalize(vec3_at<real3>(x, 27)),
                            scalar::normalize(vec3_at<real3>(x, 30))
                        );
                    }
                );
                break;
            case SharedFn::RoughDiffuseRadiance:
                scalar_n<11>(
                    a,
                    [](X x)
                    {
                        return scalar::rough_diffuse_radiance(
                            scalar::rough_diffuse_of(vec3_at<real3>(x, 0), x[3], x[4]), vec3_at<real3>(x, 5),
                            vec3_at<real3>(x, 8)
                        );
                    }
                );
                break;
            case SharedFn::DispersionSpread:
                scalar_n<2>(a, [](X x) { return scalar::dispersion_spread(x[0], x[1]); });
                break;
            case SharedFn::SpectrumSampling:
                scalar_n<1>(
                    a,
                    [](X x)
                    {
                        const auto count = scalar::spectrum_count(x[0]);
                        return real3(count, scalar::spectrum_lod(x[0], count), scalar::spectrum_share(x[0]));
                    }
                );
                break;
            case SharedFn::SpectrumColor:
                scalar_n<2>(a, [](X x) { return scalar::spectrum_color(scalar::spectrum_position(x[0], x[1])); });
                break;
            case SharedFn::SpectrumOffset:
                scalar_n<3>(a, [](X x) { return scalar::spectrum_offset(x[0], x[1], x[2]); });
                break;
            }
        }

        void shared_wide(SharedFn fn, const SharedArrays &a) noexcept
        {
            using wide::real3;
            using X = const simd::f32v *;
            switch (fn)
            {
            case SharedFn::SrgbEncode:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::srgb_encode(x[0]); });
                break;
            case SharedFn::SrgbDecode:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::srgb_decode(x[0]); });
                break;
            case SharedFn::TonemapKhronosNeutral:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::tonemap_khronos_neutral(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapAgx:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::tonemap_agx(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapAces:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::tonemap_aces(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::TonemapNone:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::tonemap_none(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::Exp2:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::exp2(x[0]); });
                break;
            case SharedFn::Log2:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::log2(x[0]); });
                break;
            case SharedFn::Pow:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::pow(x[0], x[1]); });
                break;
            case SharedFn::F0FromIor:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::f0_from_ior(x[0]); });
                break;
            case SharedFn::GgxDistribution:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::ggx_distribution(x[0], x[1]); });
                break;
            case SharedFn::SmithVisibility:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::smith_visibility(x[0], x[1], x[2]); });
                break;
            case SharedFn::FresnelSchlick:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::fresnel_schlick(vec3_at<real3>(x, 0), x[3]); });
                break;
            case SharedFn::AlphaOf:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::alpha_of(x[0]); });
                break;
            case SharedFn::BrdfDirect:
                wide_n<15>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return wide::brdf_direct(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], vec3_at<real3>(x, 7), x[10], x[11], x[12],
                            x[13], x[14]
                        );
                    }
                );
                break;
            case SharedFn::IblRadiance:
                wide_n<22>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return wide::ibl_radiance(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], x[7], vec3_at<real3>(x, 8), x[11], x[12],
                            x[13], x[14], vec3_at<real3>(x, 15), vec3_at<real3>(x, 18), x[21]
                        );
                    }
                );
                break;
            case SharedFn::ShIrradiance:
                wide_n<30>(
                    a, [](X x) SIMD_LAMBDA
                    { return wide::sh_irradiance(sh9_at<wide::Sh9, real3>(x), vec3_at<real3>(x, 27)); }
                );
                break;
            case SharedFn::RangeWindow:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::range_window(x[0], x[1]); });
                break;
            case SharedFn::DecayFalloff:
                wide_n<2>(
                    a, [](X x) SIMD_LAMBDA { return wide::decay_falloff(x[0], simd::as_u32(simd::trunc_to_i32(x[1]))); }
                );
                break;
            case SharedFn::AttenuationFalloff:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::attenuation_falloff(x[0], vec3_at<real3>(x, 1)); });
                break;
            case SharedFn::SpotCone:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::spot_cone(x[0], x[1], x[2]); });
                break;
            case SharedFn::BrdfDirectSpecular:
                wide_n<11>(
                    a,
                    [](X x) SIMD_LAMBDA {
                        return wide::brdf_direct_specular(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], x[7], x[8], x[9], x[10]
                        );
                    }
                );
                break;
            case SharedFn::IblRadianceSpecular:
                wide_n<16>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return wide::ibl_radiance_specular(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], x[7], x[8], x[9], vec3_at<real3>(x, 10),
                            vec3_at<real3>(x, 13)
                        );
                    }
                );
                break;
            case SharedFn::NormalMapped:
                wide_n<11>(
                    a,
                    [](X x) SIMD_LAMBDA {
                        return wide::normal_mapped(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6], vec3_at<real3>(x, 7), x[10]
                        );
                    }
                );
                break;
            case SharedFn::OcclusionWeight:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::occlusion_weight(x[0], x[1]); });
                break;
            case SharedFn::ResolvedOpacity:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::resolved_opacity(x[0], x[1], x[2]); });
                break;
            case SharedFn::LightmapResult:
                wide_n<6>(
                    a, [](X x) SIMD_LAMBDA { return wide::lightmap_result(vec3_at<real3>(x, 0), vec3_at<real3>(x, 3)); }
                );
                break;
            case SharedFn::SplitIrradiance:
                wide_n<7>(
                    a, [](X x) SIMD_LAMBDA
                    { return wide::split_irradiance(vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6]); }
                );
                break;
            case SharedFn::ShadowRow:
                wide_n<5>(a, [](X x) SIMD_LAMBDA { return wide::shadow_row(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::ShadowFilter:
                wide_n<5>(a, [](X x) SIMD_LAMBDA { return wide::shadow_filter(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::ShadowDepthBias:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::shadow_depth_bias(x[0], x[1]); });
                break;
            case SharedFn::ShadowNormalOffset:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::shadow_normal_offset(x[0]); });
                break;
            case SharedFn::GroundWeight:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::ground_weight(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::GroundShadow:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::ground_shadow(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::AoAcos:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::ao_acos(x[0]); });
                break;
            case SharedFn::AoFalloff:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::ao_falloff(x[0], x[1]); });
                break;
            case SharedFn::AoHorizon:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::ao_horizon(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::AoStepShare:
                wide_n<5>(a, [](X x) SIMD_LAMBDA { return wide::ao_step_share(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::AoSlice:
                wide_n<5>(a, [](X x) SIMD_LAMBDA { return wide::ao_slice(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::AoVisibility:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::ao_visibility(x[0], x[1], x[2]); });
                break;
            case SharedFn::AoEdgeWeight:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::ao_edge_weight(x[0], x[1]); });
                break;
            case SharedFn::AoOctEncode:
                wide_n<3>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        const wide::real2 p = wide::ao_oct_encode(vec3_at<real3>(x, 0));
                        return real3(p.x, p.y, 0.0f);
                    }
                );
                break;
            case SharedFn::AoOctDecode:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::ao_oct_decode(wide::real2(x[0], x[1])); });
                break;
            case SharedFn::NormalUsable:
                wide_n<1>(
                    a, [](X x) SIMD_LAMBDA { return wide::select(wide::normal_usable(x[0]), f32v(1.0f), f32v(0.0f)); }
                );
                break;
            case SharedFn::FxaaLuma:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::fxaa_luma(x[0], x[1], x[2]); });
                break;
            case SharedFn::FxaaRange:
                wide_n<5>(a, [](X x) SIMD_LAMBDA { return wide::fxaa_range(x[0], x[1], x[2], x[3], x[4]); });
                break;
            case SharedFn::FxaaOrientation:
                wide_n<9>(
                    a, [](X x) SIMD_LAMBDA
                    { return wide::fxaa_orientation(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8]); }
                );
                break;
            case SharedFn::FxaaSubpixel:
                wide_n<10>(
                    a, [](X x) SIMD_LAMBDA
                    { return wide::fxaa_subpixel(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9]); }
                );
                break;
            case SharedFn::FxaaOffset:
                wide_n<6>(a, [](X x) SIMD_LAMBDA { return wide::fxaa_offset(x[0], x[1], x[2], x[3], x[4], x[5]); });
                break;
            case SharedFn::EncodeUnorm8Dithered:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::encode_unorm8_dithered(x[0], x[1]); });
                break;
            case SharedFn::Unorm8Code:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::unorm8_code(x[0]); });
                break;
            case SharedFn::DitherCode:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::dither_code(x[0], x[1]); });
                break;
            case SharedFn::StudioTerms:
                wide_n<19>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        const wide::real2 t = wide::studio_terms(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), vec3_at<real3>(x, 6), vec3_at<real3>(x, 9),
                            vec3_at<real3>(x, 12), vec3_at<real3>(x, 15), x[18]
                        );
                        return real3(t.x, t.y, 0.0f);
                    }
                );
                break;
            case SharedFn::MatcapNormal:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::matcap_normal(x[0], x[1]); });
                break;
            case SharedFn::MatcapUv:
                wide_n<3>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        const wide::real2 uv = wide::matcap_uv(vec3_at<real3>(x, 0));
                        return real3(uv.x, uv.y, 0.0f);
                    }
                );
                break;
            case SharedFn::UvCheckerColor:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::uv_checker_color(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::NormalViewColor:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::normal_view_color(vec3_at<real3>(x, 0)); });
                break;
            case SharedFn::EdgeDistance:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::edge_distance(x[0], x[1], x[2]); });
                break;
            case SharedFn::LineCoverage:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::line_coverage(x[0], x[1]); });
                break;
            case SharedFn::ApplyIorToRoughness:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::apply_ior_to_roughness(x[0], x[1]); });
                break;
            case SharedFn::TransmissionBtdf:
                wide_n<20>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return wide::transmission_btdf(
                            vec3_at<real3>(x, 0), x[3], x[4], x[5], x[6], vec3_at<real3>(x, 7), x[10],
                            vec3_at<real3>(x, 11), vec3_at<real3>(x, 14), vec3_at<real3>(x, 17)
                        );
                    }
                );
                break;
            case SharedFn::VolumeAttenuation:
                wide_n<5>(
                    a, [](X x) SIMD_LAMBDA { return wide::volume_attenuation(vec3_at<real3>(x, 0), x[3], x[4]); }
                );
                break;
            case SharedFn::RefractionDirection:
                wide_n<7>(
                    a, [](X x) SIMD_LAMBDA
                    { return wide::refraction_direction(vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), x[6]); }
                );
                break;
            case SharedFn::WorldThickness:
                wide_n<14>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return wide::world_thickness(
                            x[0], vec3_at<real3>(x, 1), vec3_at<real3>(x, 4), vec3_at<real3>(x, 7), x[10],
                            vec3_at<real3>(x, 11)
                        );
                    }
                );
                break;
            case SharedFn::Rgb9e5Pack:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return word_result(wide::rgb9e5_pack(vec3_at<real3>(x, 0))); });
                break;
            case SharedFn::Rgb9e5Unpack:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::rgb9e5_unpack(word_at(x, 0)); });
                break;
            case SharedFn::Unorm10x3Pack:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return word_result(wide::unorm10x3_pack(vec3_at<real3>(x, 0))); });
                break;
            case SharedFn::Unorm10x3Unpack:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::unorm10x3_unpack(word_at(x, 0)); });
                break;
            case SharedFn::BackdropLod:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::backdrop_lod(x[0], x[1], x[2]); });
                break;
            case SharedFn::BackdropPosition:
                wide_n<3>(
                    a,
                    [](X x) SIMD_LAMBDA {
                        return wide::backdrop_position(
                            x[0], wide::backdrop_level_scale(simd::as_u32(simd::trunc_to_i32(x[1]))), x[2]
                        );
                    }
                );
                break;
            case SharedFn::BackdropBilinear:
                wide_n<14>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return wide::backdrop_bilinear(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), vec3_at<real3>(x, 6), vec3_at<real3>(x, 9),
                            x[12], x[13]
                        );
                    }
                );
                break;
            case SharedFn::TentCombine:
                wide_n<12>(
                    a,
                    [](X x) SIMD_LAMBDA {
                        return wide::tent_combine(
                            vec3_at<real3>(x, 0), vec3_at<real3>(x, 3), vec3_at<real3>(x, 6), vec3_at<real3>(x, 9)
                        );
                    }
                );
                break;
            case SharedFn::DepthGuard:
                wide_n<8>(
                    a, [](X x) SIMD_LAMBDA
                    { return wide::depth_guard(x[0], x[1], wide::real4(x[2], x[3], x[4], x[5]), x[6], x[7]); }
                );
                break;
            case SharedFn::DielectricRemainder:
                wide_n<8>(
                    a, [](X x) SIMD_LAMBDA
                    { return wide::dielectric_remainder(x[0], vec3_at<real3>(x, 1), x[4], x[5], x[6], x[7]); }
                );
                break;
            case SharedFn::CoatWeight:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::coat_weight(x[0], x[1], x[2]); });
                break;
            case SharedFn::CoatDirect:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::coat_direct(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::CoatTransmittance:
                wide_n<5>(
                    a, [](X x) SIMD_LAMBDA { return wide::coat_transmittance(vec3_at<real3>(x, 0), x[3], x[4]); }
                );
                break;
            case SharedFn::ArcTangent2:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::arc_tangent2(x[0], x[1]); });
                break;
            case SharedFn::EquirectUv:
                wide_n<3>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        const wide::real2 uv = wide::equirect_uv(vec3_at<real3>(x, 0));
                        return real3(uv.x, uv.y, 0.0f);
                    }
                );
                break;
            case SharedFn::EquirectLevel:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::equirect_level(vec3_at<real3>(x, 0), x[3]); });
                break;
            case SharedFn::SpecularLobe:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::specular_lobe(x[0], x[1], x[2], x[3]); });
                break;
            case SharedFn::SheenDirect:
                wide_n<4>(
                    a, [](X x) SIMD_LAMBDA { return wide::sheen_direct(wide::sheen_lobe_of(x[0], x[1]), x[2], x[3]); }
                );
                break;
            case SharedFn::SheenAlbedo:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::sheen_albedo(x[0], x[1]); });
                break;
            case SharedFn::SheenTransmittance:
                wide_n<4>(a, [](X x) SIMD_LAMBDA { return wide::sheen_transmittance(vec3_at<real3>(x, 0), x[3]); });
                break;
            case SharedFn::SineOfHalfTurns:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::sine_of_half_turns(x[0]); });
                break;
            case SharedFn::CosineOfTurns:
                wide_n<1>(a, [](X x) SIMD_LAMBDA { return wide::cosine_of_turns(x[0]); });
                break;
            case SharedFn::FilmF0:
                wide_n<8>(
                    a, [](X x) SIMD_LAMBDA
                    { return wide::film_f0(wide::film_of(x[0], x[1], x[2], x[3]), x[4], vec3_at<real3>(x, 5)); }
                );
                break;
            case SharedFn::FilmDielectricF0:
                wide_n<9>(
                    a,
                    [](X x) SIMD_LAMBDA {
                        return wide::film_dielectric_f0(
                            wide::film_of(x[0], x[1], x[2], x[3]), x[4], vec3_at<real3>(x, 5), x[8]
                        );
                    }
                );
                break;
            case SharedFn::StretchOf:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return stretch_alphas(x[0], x[1], x[2]); });
                break;
            case SharedFn::StretchTangent:
                wide_n<12>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return stretch_tangent(
                            vec3_at<real3>(x, 0),
                            wide::stretch_axis(vec3_at<real3>(x, 3), vec3_at<real3>(x, 6), x[9], x[10], x[11])
                        );
                    }
                );
                break;
            case SharedFn::StretchedLobe:
                wide_n<9>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        const real3 v = wide::normalize(vec3_at<real3>(x, 3));
                        return stretched_lobe(
                            stretch_at(x[0], x[1], x[2], v), v, wide::normalize(vec3_at<real3>(x, 6))
                        );
                    }
                );
                break;
            case SharedFn::ArcMean:
                wide_n<6>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        const real3 v = wide::normalize(vec3_at<real3>(x, 3));
                        return arc_mean(stretch_at(x[0], x[1], x[2], v), v);
                    }
                );
                break;
            case SharedFn::RoughDiffuseColor:
                wide_n<10>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        const real3 v = wide::normalize(vec3_at<real3>(x, 4));
                        const real3 l = wide::normalize(vec3_at<real3>(x, 7));
                        const f32v n_dot_v = wide::clamp(v.z, 1e-4f, 1.0f);
                        return wide::rough_diffuse_color(
                            wide::rough_diffuse_of(vec3_at<real3>(x, 0), x[3], n_dot_v), wide::saturate(l.z), n_dot_v,
                            wide::dot(l, v)
                        );
                    }
                );
                break;
            case SharedFn::RoughDiffuseEven:
                wide_n<5>(
                    a, [](X x) SIMD_LAMBDA { return wide::rough_diffuse_of(vec3_at<real3>(x, 0), x[3], x[4]).even; }
                );
                break;
            case SharedFn::RoughShIrradiance:
                wide_n<33>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return wide::rough_sh_irradiance(
                            sh9_at<wide::Sh9, real3>(x), wide::normalize(vec3_at<real3>(x, 27)),
                            wide::normalize(vec3_at<real3>(x, 30))
                        );
                    }
                );
                break;
            case SharedFn::RoughDiffuseRadiance:
                wide_n<11>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        return wide::rough_diffuse_radiance(
                            wide::rough_diffuse_of(vec3_at<real3>(x, 0), x[3], x[4]), vec3_at<real3>(x, 5),
                            vec3_at<real3>(x, 8)
                        );
                    }
                );
                break;
            case SharedFn::DispersionSpread:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::dispersion_spread(x[0], x[1]); });
                break;
            case SharedFn::SpectrumSampling:
                wide_n<1>(
                    a,
                    [](X x) SIMD_LAMBDA
                    {
                        const auto count = wide::spectrum_count(x[0]);
                        return real3(count, wide::spectrum_lod(x[0], count), wide::spectrum_share(x[0]));
                    }
                );
                break;
            case SharedFn::SpectrumColor:
                wide_n<2>(a, [](X x) SIMD_LAMBDA { return wide::spectrum_color(wide::spectrum_position(x[0], x[1])); });
                break;
            case SharedFn::SpectrumOffset:
                wide_n<3>(a, [](X x) SIMD_LAMBDA { return wide::spectrum_offset(x[0], x[1], x[2]); });
                break;
            }
        }

        void environment_probe(const ShadeEnvironment &env, EnvironmentProbe probe, const SharedArrays &arrays) noexcept
        {
            for (size_t first = 0; first < arrays.count; first += LANES)
            {
                const size_t count = arrays.count - first < LANES ? arrays.count - first : LANES;
                alignas(LANE_ALIGN) float in[4][LANES] = {};
                for (size_t c = 0; c < 4; ++c)
                {
                    if (arrays.in[c] != nullptr)
                    {
                        std::memcpy(in[c], arrays.in[c] + first, count * sizeof(float));
                    }
                }
                const real3 d(simd::load(in[0]), simd::load(in[1]), simd::load(in[2]));
                const real3 r = probe == EnvironmentProbe::Cube ? environment::sample_cube(env, d, simd::load(in[3]))
                                                                : environment::sample_panorama(env, d, in[3][0]);
                alignas(LANE_ALIGN) float out[3][LANES] = {};
                simd::store(out[0], r.x);
                simd::store(out[1], r.y);
                simd::store(out[2], r.z);
                for (size_t c = 0; c < 3; ++c)
                {
                    if (arrays.out[c] != nullptr)
                    {
                        std::memcpy(arrays.out[c] + first, out[c], count * sizeof(float));
                    }
                }
            }
        }

        // Calls sample(coords, first, count) for the coordinates in channels 0 to 5 of `arrays`, LANES at a
        // time.
        template <class Sample> void each_coords(const SharedArrays &arrays, const Sample &sample) noexcept
        {
            for (size_t first = 0; first < arrays.count; first += LANES)
            {
                const size_t count = arrays.count - first < LANES ? arrays.count - first : LANES;
                alignas(LANE_ALIGN) float in[6][LANES] = {};
                for (size_t c = 0; c < 6; ++c)
                {
                    if (arrays.in[c] != nullptr)
                    {
                        std::memcpy(in[c], arrays.in[c] + first, count * sizeof(float));
                    }
                }
                sample(
                    texture::Coords{ simd::load(in[0]), simd::load(in[1]), simd::load(in[2]), simd::load(in[3]),
                                     simd::load(in[4]), simd::load(in[5]) },
                    first, count
                );
            }
        }

        void put_channel(const SharedArrays &arrays, size_t channel, size_t first, size_t count, const f32v &v) noexcept
        {
            if (arrays.out[channel] != nullptr)
            {
                alignas(LANE_ALIGN) float lanes[LANES];
                simd::store(lanes, v);
                std::memcpy(arrays.out[channel] + first, lanes, count * sizeof(float));
            }
        }

        void texture_probe(const ShadeTexture &texture, bool srgb, const SharedArrays &arrays) noexcept
        {
            each_coords(
                arrays,
                [&](const texture::Coords &coords, size_t first, size_t count) SIMD_LAMBDA
                {
                    const wide::real4 v = texture::sample_image(texture, texture.words, coords, srgb);
                    put_channel(arrays, 0, first, count, v.x);
                    put_channel(arrays, 1, first, count, v.y);
                    put_channel(arrays, 2, first, count, v.z);
                }
            );
        }

        void
        texture_channel_probe(const ShadeTexture &texture, prep::Channel channel, const SharedArrays &arrays) noexcept
        {
            each_coords(
                arrays,
                [&](const texture::Coords &coords, size_t first, size_t count) SIMD_LAMBDA
                {
                    const f32v v = texture::sample_channel(
                        texture.sampler, texture::OneImage(texture), coords, channel,
                        [words = texture.words](int /*lane*/) { return words; }
                    );
                    put_channel(arrays, 0, first, count, v);
                }
            );
        }

        void shadow_probe(const FrameInputs &frame, uint32_t map, const SharedArrays &arrays) noexcept
        {
            for (size_t first = 0; first < arrays.count; first += LANES)
            {
                const size_t count = arrays.count - first < LANES ? arrays.count - first : LANES;
                alignas(LANE_ALIGN) float in[9][LANES] = {};
                for (size_t c = 0; c < 9; ++c)
                {
                    if (arrays.in[c] != nullptr)
                    {
                        std::memcpy(in[c], arrays.in[c] + first, count * sizeof(float));
                    }
                }
                const real3 p(simd::load(in[0]), simd::load(in[1]), simd::load(in[2]));
                const real3 n(simd::load(in[3]), simd::load(in[4]), simd::load(in[5]));
                const real3 l(simd::load(in[6]), simd::load(in[7]), simd::load(in[8]));
                alignas(LANE_ALIGN) float out[LANES] = {};
                simd::store(
                    out, shadow_lookup::shadow_visibility(
                             frame, frame.lights.shadow_maps[map], p, n, wide::dot(n, l), nullptr
                         )
                );
                if (arrays.out[0] != nullptr)
                {
                    std::memcpy(arrays.out[0] + first, out, count * sizeof(float));
                }
            }
        }

        void stream_probe(
            const FrameInputs &frame,
            const TileJob &tile,
            Purpose purpose,
            const ShadeScratch &scratch,
            checks::StreamLanes &lanes
        ) noexcept
        {
            lanes.count = 0;
            for (float &lane : lanes.lane_of)
            {
                lane = -1.0f;
            }
            shading::for_sorted_pixels(
                frame, tile, purpose, scratch,
                [&](const shading::Batch &batch, const shading::Targets &targets) SIMD_LAMBDA
                {
                    const size_t first = lanes.count;
                    simd::storeu(lanes.px + first, batch.px);
                    simd::storeu(lanes.py + first, batch.py);
                    for (size_t l = 0; l < LANES; ++l)
                    {
                        lanes.batch[first + l] = static_cast<uint32_t>(first / LANES);
                        lanes.program[first + l] = static_cast<uint32_t>(batch.program - frame.scene.programs);
                        lanes.instance[first + l] = batch.instance[l];
                        lanes.primitive[first + l] = batch.primitive[l];
                        lanes.ao[first + l] = batch.ao != nullptr ? batch.ao[l] : 0;
                        lanes.covered[first + l] = ((batch.covered >> l) & 1U) != 0;
                    }
                    targets.store(lanes.lane_of, simd::to_f32(simd::lane_indices() + static_cast<int32_t>(first)));
                    lanes.count += LANES;
                }
            );
        }
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    const checks::Probes *probes()
    {
        static constexpr checks::Probes table{ &shared_scalar, &shared_wide,           &environment_probe,
                                               &texture_probe, &texture_channel_probe, &shadow_probe,
                                               &stream_probe };
        return &table;
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"

#if HWY_ONCE
namespace render::cpu
{
    HWY_EXPORT(probes);

    const checks::Probes &checks::probes_at(const Kernels &kernels)
    {
        hwy::SetSupportedTargetsForTest(kernels.target);
        const Probes *found = HWY_DYNAMIC_DISPATCH(probes)();
        hwy::SetSupportedTargetsForTest(0);
        return *found;
    }
} // namespace render::cpu
#endif
