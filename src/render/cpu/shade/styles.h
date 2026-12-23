#if defined(RT_SHADE_STYLES_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_STYLES_H
#undef RT_SHADE_STYLES_H
#else
#define RT_SHADE_STYLES_H
#endif

// The Solid style: the draw's albedo under the studio rig or a matcap, whatever its material.
// Needs: data/frame.h, data/scene.h, src/render/styles.h, <array>

#include "src/render/cpu/shade/attributes.h"    // IWYU pragma: export
#include "src/render/cpu/shade/batch.h"         // IWYU pragma: export
#include "src/render/cpu/shade/materials.h"     // IWYU pragma: export
#include "src/render/cpu/texture/environment.h" // IWYU pragma: export

namespace shading
{
    // The matcap texels (StylePart::matcap) at `uv` with Vulkan's bilinear filter and clamped
    // edges: texel (i, j) has its center at ((i + 0.5) / MATCAP_SIZE, (j + 0.5) / MATCAP_SIZE).
    inline wide::real2 matcap_at(const float *matcap, const wide::real2 &uv) noexcept
    {
        constexpr auto size = static_cast<float>(MATCAP_SIZE);
        constexpr auto last = static_cast<int32_t>(MATCAP_SIZE - 1);
        // Clamped to one texel beyond the image so the integer conversion cannot overflow; unit
        // normals read inside it.
        const f32v x = simd::min(simd::max((uv.x * size) - 0.5f, f32v(-1.0f)), f32v(size));
        const f32v y = simd::min(simd::max((uv.y * size) - 0.5f, f32v(-1.0f)), f32v(size));
        const f32v floor_x = simd::floor(x);
        const f32v floor_y = simd::floor(y);
        const f32v fx = x - floor_x;
        const f32v fy = y - floor_y;
        const i32v i = simd::trunc_to_i32(floor_x);
        const i32v j = simd::trunc_to_i32(floor_y);
        const auto held = [](const i32v &v) SIMD_LAMBDA { return simd::min(simd::max(v, i32v(0)), i32v(last)); };
        const i32v x0 = held(i) * 2;
        const i32v x1 = held(i + 1) * 2;
        const i32v row0 = held(j) * static_cast<int32_t>(MATCAP_SIZE * 2);
        const i32v row1 = held(j + 1) * static_cast<int32_t>(MATCAP_SIZE * 2);
        const auto channel = [&](int32_t c) SIMD_LAMBDA
        {
            const f32v top =
                (simd::gather(matcap, row0 + x0 + c) * (1.0f - fx)) + (simd::gather(matcap, row0 + x1 + c) * fx);
            const f32v bottom =
                (simd::gather(matcap, row1 + x0 + c) * (1.0f - fx)) + (simd::gather(matcap, row1 + x1 + c) * fx);
            return (top * (1.0f - fy)) + (bottom * fy);
        };
        return { channel(0), channel(1) };
    }

    // The Solid albedo of the lanes' draw-instances (StylePart::solid_colors).
    inline real3 solid_albedo(const FrameInputs &frame, const Batch &batch) noexcept
    {
        real3 albedo;
        const i32v first = simd::as_i32(simd::loadu(batch.instance)) * 3;
        albedo.x = simd::gather(frame.style.solid_colors, first);
        albedo.y = simd::gather(frame.style.solid_colors, first + 1);
        albedo.z = simd::gather(frame.style.solid_colors, first + 2);
        return albedo;
    }

    // The Solid radiance of a batch loaded with NEEDS_NORMALS.
    template <ShadeStyle Style>
    real3 solid_radiance(
        const FrameInputs &frame, const Batch &batch, const TriangleLanes &triangles, const Barycentrics &bary
    ) noexcept
    {
        static_assert(Style == ShadeStyle::SolidStudio || Style == ShadeStyle::SolidMatcap);
        const real3 n = normals_at(frame, bary, triangles).unit;
        const real3 albedo = solid_albedo(frame, batch);
        wide::real2 t;
        if constexpr (Style == ShadeStyle::SolidStudio)
        {
            const float(&rig)[4][3] = frame.style.rig;
            t = wide::studio_terms(
                n, hit_at(frame, bary, triangles).toward_eye, broadcast(rig[0]), broadcast(rig[1]), broadcast(rig[2]),
                broadcast(rig[3]), visibility_of(batch)
            );
        }
        else
        {
            t = matcap_at(frame.style.matcap, wide::matcap_uv(environment::rotate(frame.view.rows, n)));
        }
        return (albedo * t.x) + real3(t.y, t.y, t.y);
    }
} // namespace shading

#endif
