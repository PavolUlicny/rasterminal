#if defined(RT_SHADE_MATERIALS_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_MATERIALS_H
#undef RT_SHADE_MATERIALS_H
#else
#define RT_SHADE_MATERIALS_H
#endif

// A batch's materials evaluated at its pixels: the texels and values its program reads, and the
// surface the core slots describe.
// Needs: data/frame.h, data/materials.h, data/scene.h, src/prep/prepared_scene.h, <array>

#include "src/render/cpu/geometry/reconstruct.h" // IWYU pragma: export
#include "src/render/cpu/shade/attributes.h"     // IWYU pragma: export
#include "src/render/cpu/texture/sample.h"       // IWYU pragma: export

namespace shading
{
    using wide::real4;

    inline real3 rgb(const real4 &v) noexcept
    {
        return { v.x, v.y, v.z };
    }

    // Room for a batch's texels, left unset: zeroing every slot costs more than reading the few texels
    // most programs have. A union does not run its members' initializers.
    class Texels
    {
      public:
        Texels() noexcept {}
        // NOLINTBEGIN(cppcoreguidelines-pro-type-union-access): the union has one member
        [[nodiscard]] real4 &operator[](size_t texel) noexcept { return m_at[texel]; }
        [[nodiscard]] const real4 &operator[](size_t texel) const noexcept { return m_at[texel]; }
        // NOLINTEND(cppcoreguidelines-pro-type-union-access)

      private:
        union
        {
            real4 m_at[SHADE_SLOTS];
        };
    };

    // Reads each texture of a batch's program once, and hands texels out by the slots they serve.
    class Evaluated
    {
      public:
        // Samples the groups with a texel for one of `slots`, a bit per slot.
        Evaluated(
            const FrameInputs &frame,
            const Batch &batch,
            const TriangleLanes &triangles,
            const Barycentrics &bary,
            uint32_t slots = ~0U
        ) noexcept
            : m_program(*batch.program), m_triangles(triangles)
        {
            for (size_t g = 0; g < m_program.groups; ++g)
            {
                if ((m_program.group[g].slots & slots) != 0)
                {
                    sample(frame.scene, batch.purpose, g, bary);
                }
            }
        }

        [[nodiscard]] const ShadeProgram &program() const noexcept { return m_program; }

        [[nodiscard]] real4 row(ValueRow row) const noexcept
        {
            const auto r = static_cast<size_t>(row);
            if (m_triangles.one_material)
            {
                const float *v = m_triangles.in[0]->material->values.rows[r];
                return { f32v(v[0]), f32v(v[1]), f32v(v[2]), f32v(v[3]) };
            }
            f32v v[4];
            simd::load_rows4(
                [&](int l) SIMD_LAMBDA -> const float * { return m_triangles.in[l]->material->values.rows[r]; }, v
            );
            return { v[0], v[1], v[2], v[3] };
        }

        // Whether `slot`, a CoreSlot, a LayerSlot or OPACITY_SLOT, has a texture. The other two read
        // it, and may be called only where it has one.
        template <class Slot> [[nodiscard]] bool has(Slot slot) const noexcept
        {
            return m_program.texel_of[index_of(slot)] != NO_TEXEL;
        }
        template <class Slot> [[nodiscard]] real3 color(Slot slot) const noexcept
        {
            return rgb(m_texel[m_program.texel_of[index_of(slot)]]);
        }
        template <class Slot> [[nodiscard]] f32v scalar(Slot slot) const noexcept
        {
            return reconstruct::channel_of(
                m_texel[m_program.texel_of[index_of(slot)]], m_program.channel[index_of(slot)]
            );
        }

        // `factor` times the slot's scalar where it has a texture.
        template <class Slot> [[nodiscard]] f32v scaled(const f32v &factor, Slot slot) const noexcept
        {
            return has(slot) ? factor * scalar(slot) : factor;
        }
        template <class Slot> [[nodiscard]] real3 tinted(const real3 &factor, Slot slot) const noexcept
        {
            return has(slot) ? factor * color(slot) : factor;
        }

      private:
        static constexpr size_t index_of(CoreSlot slot) { return slot_index(slot); }
        static constexpr size_t index_of(LayerSlot slot) { return slot_index(slot); }
        static constexpr size_t index_of(size_t slot) { return slot; }

        // Reads the texels of group `g`.
        SIMD_INLINE void sample(const ScenePart &scene, Purpose purpose, size_t g, const Barycentrics &bary) noexcept
        {
            const TexelGroup &group = m_program.group[g];
            const texture::Coords at =
                reconstruct::texture_coords(group.transform, bary, m_triangles.uv[g][0], m_triangles.uv[g][1]);
            const auto binding = [&](size_t l) -> const MaterialBinding &
            { return m_triangles.in[l]->material->binding[static_cast<size_t>(purpose)]; };
            if (m_triangles.one_material)
            {
                const ShadeTexture &image = *scene.group_sizes[binding(0).sizes + g].levels;
                const int32_t *const *words = scene.texels + binding(0).texels + group.first;
                if (group.format != prep::TexelFormat::RGBA8)
                {
                    for (size_t t = 0; t < group.count; ++t)
                    {
                        m_texel[group.first + t] = texture::sample_image(image, words[t], at, false);
                    }
                    return;
                }
                filter(
                    group, texture::OneImage(image), at,
                    [words](size_t t) { return [of = words[t]](int /*lane*/) { return of; }; }
                );
                return;
            }
            // Only RGBA8 materials share a vector (ShadeProgram::only).
            std::array<std::array<const int32_t *, LANES>, SHADE_SLOTS> words;
            for (size_t l = 0; l < LANES; ++l)
            {
                for (size_t t = 0; t < group.count; ++t)
                {
                    words[t][l] = scene.texels[binding(l).texels + group.first + t];
                }
            }
            filter(
                group,
                texture::LaneImages(
                    [&](size_t l) -> const GroupSize & { return scene.group_sizes[binding(l).sizes + g]; }
                ),
                at, [&words](size_t t) { return [of = words[t].data()](int lane) { return of[lane]; }; }
            );
        }

        template <class Images, class Words>
        SIMD_INLINE void
        filter(const TexelGroup &group, const Images &images, const texture::Coords &at, const Words &words) noexcept
        {
            if (group.one_channel)
            {
                m_texel[group.first] =
                    real4(texture::sample_channel(group.sampler, images, at, group.channel, words(0)));
                return;
            }
            texture::sample_rgba8(
                group.sampler, images, at, group.count, m_program.decode >> group.first, words, &m_texel[group.first]
            );
        }

        // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members): lives for one batch
        const ShadeProgram &m_program;
        const TriangleLanes &m_triangles;
        // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)
        Texels m_texel;
    };

    // The base color, which unlit materials show: the factor times the texture times the vertex color.
    inline real3 base_color_of(const Evaluated &e, const Barycentrics &bary, const TriangleLanes &t) noexcept
    {
        return times_vertex_color(e.tinted(rgb(e.row(ValueRow::BaseColorMetallic)), CoreSlot::BaseColor), bary, t);
    }

    inline f32v opacity_of(const Evaluated &e, const Barycentrics &bary, const TriangleLanes &t) noexcept
    {
        const f32v source = e.has(OPACITY_SLOT) ? e.scalar(OPACITY_SLOT) : f32v(1.0f);
        return wide::resolved_opacity(e.row(ValueRow::IorScales).w, source, vertex_alpha(bary, t));
    }

    // `normals` under the normal map in `slot`, whose texels' x and y take `scale`, where the program has
    // it.
    template <class Slot>
    real3 mapped_normal(
        const Evaluated &e,
        const Barycentrics &bary,
        const TriangleLanes &t,
        const Normals &normals,
        Slot slot,
        const f32v &scale
    ) noexcept
    {
        if (!e.has(slot))
        {
            return normals.unit;
        }
        return wide::normal_mapped(
            normals.mesh, interpolate(bary, t.tangent), bary.at(t.handedness), e.color(slot), scale
        );
    }

    // What the core slots say about the lanes' surfaces, which the lights and the layers read.
    struct Surface
    {
        real3 base_color; // the diffuse color of specular-glossiness
        f32v metallic;
        f32v roughness;
        f32v ior;
        real3 emissive;
        real3 f0;       // specular-glossiness only
        real3 normal;   // unit, toward the viewer's side
        f32v occlusion; // the weight of indirect light
    };

    inline Surface
    surface_of(const Evaluated &e, const Barycentrics &bary, const TriangleLanes &t, const Normals &normals) noexcept
    {
        const real4 base = e.row(ValueRow::BaseColorMetallic);
        const real4 emissive = e.row(ValueRow::EmissiveRoughness);
        const real4 scales = e.row(ValueRow::IorScales);
        Surface s;
        s.base_color = times_vertex_color(e.tinted(rgb(base), CoreSlot::BaseColor), bary, t);
        s.metallic = e.scaled(base.w, CoreSlot::Metallic);
        s.roughness = e.scaled(emissive.w, CoreSlot::Roughness);
        s.ior = scales.x;
        s.emissive = e.tinted(rgb(emissive), CoreSlot::Emissive);
        s.f0 = real3(0.0f);
        s.normal = mapped_normal(e, bary, t, normals, CoreSlot::Normal, scales.y);
        s.occlusion = f32v(1.0f);
        if (e.program().specular_glossiness)
        {
            s.f0 = e.tinted(rgb(e.row(ValueRow::Specular)), CoreSlot::Specular);
            // Roughness holds 1 - the glossiness factor; without a texture it stays as it is.
            if (e.has(CoreSlot::Glossiness))
            {
                s.roughness = 1.0f - ((1.0f - s.roughness) * e.scalar(CoreSlot::Glossiness));
            }
        }
        if (e.has(CoreSlot::Occlusion))
        {
            s.occlusion = wide::occlusion_weight(e.scalar(CoreSlot::Occlusion), scales.z);
        }
        return s;
    }

    // The visibility in a batch's ambient occlusion codes, 1 without them.
    inline f32v visibility_of(const Batch &batch) noexcept
    {
        if (batch.ao == nullptr)
        {
            return { 1.0f };
        }
        alignas(LANE_ALIGN) std::array<int32_t, LANES> codes;
        for (size_t l = 0; l < LANES; ++l)
        {
            codes[l] = batch.ao[l];
        }
        return simd::to_f32(simd::load(codes.data())) / 255.0f;
    }
} // namespace shading

#endif
