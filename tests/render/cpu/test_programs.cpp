#include "tests/test.h"

#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/scene/programs.h"
#include "src/render/cpu/scene/shade_inputs.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// The programs the CPU backend builds from a scene's materials, read as upload leaves them: nothing
// draws here.
namespace
{
    using render::cpu::CoreSlot;
    using render::cpu::GroupSize;
    using render::cpu::LayerSlot;
    using render::cpu::MaterialBinding;
    using render::cpu::NO_TEXEL;
    using render::cpu::OPACITY_SLOT;
    using render::cpu::Purpose;
    using render::cpu::ShadeProgram;
    using render::cpu::slot_index;

    // Scene textures by what they are made of; tests name them by these.
    constexpr uint32_t COLOR = 0;     // 8 x 8
    constexpr uint32_t LIKE_IT = 1;   // another image of that size
    constexpr uint32_t SMALLER = 2;   // 4 x 4
    constexpr uint32_t CLAMPED = 3;   // COLOR's image through a clamping sampler
    constexpr uint32_t NEAREST = 4;   // COLOR's image through nearest filters
    constexpr uint32_t ISOTROPIC = 5; // COLOR's image without anisotropy
    constexpr uint32_t SIXTEEN = 6;   // 8 x 8 in 16 bits
    constexpr uint32_t ONE_LEVEL = 7; // 8 x 8 without mips

    prep::PreparedImage image(uint32_t size, prep::TexelFormat format, bool mips)
    {
        prep::PreparedImage out;
        out.format = format;
        const uint32_t bytes = format == prep::TexelFormat::RGBA8 ? 4 : 8;
        for (uint32_t s = size; s != 0; s /= 2)
        {
            out.levels.push_back({ s, s, out.texels.size() });
            out.texels.resize(out.texels.size() + (size_t{ s } * s * bytes));
            if (!mips)
            {
                break;
            }
        }
        out.texels.resize(out.texels.size() + prep::RGBA8_TAIL_BYTES);
        return out;
    }

    prep::PreparedScene scene_of(std::vector<prep::Material> materials)
    {
        prep::PreparedScene scene;
        scene.images = { image(8, prep::TexelFormat::RGBA8, true), image(8, prep::TexelFormat::RGBA8, true),
                         image(4, prep::TexelFormat::RGBA8, true), image(8, prep::TexelFormat::RGBA16, true),
                         image(8, prep::TexelFormat::RGBA8, false) };
        const prep::Sampler plain;
        prep::Sampler clamped = plain;
        clamped.wrap_u = prep::Wrap::ClampToEdge;
        prep::Sampler nearest = plain;
        nearest.mag = prep::Filter::Nearest;
        prep::Sampler isotropic = plain;
        isotropic.anisotropy = 1.0f;
        scene.samplers = { plain, clamped, nearest, isotropic };
        scene.textures = { { 0, 0 }, { 1, 0 }, { 2, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 }, { 3, 0 }, { 4, 0 } };
        scene.materials = std::move(materials);
        return scene;
    }

    // A scene and its upload; the materials keep pointers into both.
    struct Uploaded
    {
        prep::PreparedScene scene;
        render::cpu::ShadeScene shade;

        explicit Uploaded(prep::PreparedScene made) : scene(std::move(made))
        {
            platform::ThreadPool pool(1);
            platform::Progress progress;
            shade.upload(scene, std::numeric_limits<uint64_t>::max(), pool, progress);
        }

        [[nodiscard]] const MaterialBinding &binding(size_t material, Purpose purpose) const
        {
            return shade.materials().at(material).binding[static_cast<size_t>(purpose)];
        }
        [[nodiscard]] const ShadeProgram &program(size_t material, Purpose purpose) const
        {
            return shade.programs().programs().at(binding(material, purpose).program);
        }
        // The size and image of the group and texel that `slot` of a material reads.
        [[nodiscard]] const GroupSize &size(size_t material, Purpose purpose, size_t slot) const
        {
            const ShadeProgram &p = program(material, purpose);
            for (size_t g = 0; g < p.groups; ++g)
            {
                if ((p.group[g].slots >> slot & 1U) != 0)
                {
                    return shade.programs().sizes().at(binding(material, purpose).sizes + g);
                }
            }
            ASSERT_FAIL("slot " + std::to_string(slot) + " is in no group");
        }
        [[nodiscard]] const void *words(size_t material, Purpose purpose, size_t slot) const
        {
            return shade.programs().texels().at(
                binding(material, purpose).texels + program(material, purpose).texel_of[slot]
            );
        }
        [[nodiscard]] const void *image_words(uint32_t texture) const
        {
            return scene.images.at(scene.textures.at(texture).image).texels.data();
        }
    };

    prep::TextureSlot slot(uint32_t texture, prep::Channel channel = prep::Channel::R)
    {
        prep::TextureSlot out;
        out.texture = texture;
        out.channel = static_cast<uint32_t>(channel);
        return out;
    }

    // The slots a program reads, a bit each.
    uint32_t slots_of(const ShadeProgram &p)
    {
        uint32_t slots = 0;
        for (size_t k = 0; k < render::cpu::SHADE_SLOTS; ++k)
        {
            slots |= p.texel_of[k] != NO_TEXEL ? 1U << k : 0U;
        }
        return slots;
    }

    constexpr uint32_t bit(CoreSlot slot)
    {
        return 1U << slot_index(slot);
    }
    constexpr uint32_t OPACITY = 1U << OPACITY_SLOT;
    constexpr uint32_t SPECULAR =
        1U << slot_index(LayerSlot::SpecularColor) | 1U << slot_index(LayerSlot::SpecularWeight);
    constexpr uint32_t IRIDESCENCE =
        1U << slot_index(LayerSlot::Iridescence) | 1U << slot_index(LayerSlot::IridescenceThickness);
    constexpr uint32_t ANISOTROPY =
        1U << slot_index(LayerSlot::AnisotropyDirection) | 1U << slot_index(LayerSlot::AnisotropyStrength);
    constexpr uint32_t TRANSMISSION = 1U << slot_index(LayerSlot::Transmission);
    constexpr uint32_t THICKNESS = 1U << slot_index(LayerSlot::Thickness);
    constexpr uint32_t DIFFUSE_ROUGHNESS = 1U << slot_index(LayerSlot::DiffuseRoughness);
    constexpr uint32_t DIFFUSE_TRANSMISSION =
        1U << slot_index(LayerSlot::DiffuseTransmissionColor) | 1U << slot_index(LayerSlot::DiffuseTransmission);
    constexpr uint32_t SHEEN = 1U << slot_index(LayerSlot::SheenColor) | 1U << slot_index(LayerSlot::SheenRoughness);
    constexpr uint32_t CLEARCOAT = 1U << slot_index(LayerSlot::Clearcoat) |
                                   1U << slot_index(LayerSlot::ClearcoatRoughness) |
                                   1U << slot_index(LayerSlot::ClearcoatNormal);
    constexpr uint32_t LIGHTMAP = 1U << slot_index(LayerSlot::Lightmap);

    template <class Params>
    void add_layer(prep::PreparedScene &scene, size_t material, prep::Layer layer, Params params)
    {
        prep::Material &m = scene.materials.at(material);
        if (m.layer_mask == 0)
        {
            m.layer_offset = static_cast<uint32_t>(scene.layer_table.size());
        }
        m.layer_mask |= 1U << static_cast<uint32_t>(layer);
        const auto words = std::bit_cast<std::array<uint32_t, prep::block_words<Params>()>>(params);
        scene.layer_table.insert(scene.layer_table.end(), words.begin(), words.end());
    }

    prep::Material factors(float base, float metallic)
    {
        prep::Material m;
        m.base_color = { base, base, base, 1.0f };
        m.metallic = metallic;
        return m;
    }

    constexpr std::array PURPOSES = { Purpose::Lit, Purpose::Unlit, Purpose::Solid };
} // namespace

// Values never separate programs, and each field that changes how a material evaluates does.
TEST(cpu_programs, shared_unless_evaluation_differs)
{
    using Change = std::function<void(prep::Material &)>;
    prep::Material glass = factors(0.5f, 0.0f);
    glass.alpha_class = prep::AlphaClass::Blend;
    glass.blend_mode = prep::BlendMode::Transmission;
    prep::Material textured = factors(0.5f, 0.0f);
    textured.roughness_texture = slot(COLOR, prep::Channel::G);
    struct Case
    {
        const char *name;
        prep::Material base;
        Change change;
        bool same;
    };
    const std::vector<Case> cases = {
        { "values", factors(0.5f, 0.0f),
          [](prep::Material &m)
          {
              m = factors(0.25f, 1.0f);
              m.roughness = 0.1f;
              m.emissive = { 1.0f, 2.0f, 3.0f };
              m.ior = 1.3f;
              m.double_sided = false;
          },
          true },
        { "mask", factors(0.5f, 0.0f), [](prep::Material &m) { m.alpha_class = prep::AlphaClass::Mask; }, true },
        { "coverage without transmission", factors(0.5f, 0.0f),
          [](prep::Material &m) { m.coverage = prep::AlphaClass::Mask; }, true },
        { "unlit", factors(0.5f, 0.0f), [](prep::Material &m) { m.unlit = true; }, false },
        { "specular-glossiness", factors(0.5f, 0.0f), [](prep::Material &m) { m.specular_glossiness = true; }, false },
        { "multiply", factors(0.5f, 0.0f), [](prep::Material &m) { m.blend_mode = prep::BlendMode::Multiply; }, false },
        { "additive", factors(0.5f, 0.0f), [](prep::Material &m) { m.blend_mode = prep::BlendMode::Additive; }, true },
        { "transmission", factors(0.5f, 0.0f), [](prep::Material &m) { m.blend_mode = prep::BlendMode::Transmission; },
          false },
        { "coverage", glass, [](prep::Material &m) { m.coverage = prep::AlphaClass::Mask; }, false },
        { "image", textured, [](prep::Material &m) { m.roughness_texture.texture = LIKE_IT; }, true },
        { "image size", textured, [](prep::Material &m) { m.roughness_texture.texture = SMALLER; }, true },
        { "texel format", textured, [](prep::Material &m) { m.roughness_texture.texture = SIXTEEN; }, false },
        { "wrap", textured, [](prep::Material &m) { m.roughness_texture.texture = CLAMPED; }, false },
        { "filter", textured, [](prep::Material &m) { m.roughness_texture.texture = NEAREST; }, false },
        { "anisotropy", textured, [](prep::Material &m) { m.roughness_texture.texture = ISOTROPIC; }, false },
        { "channel", textured,
          [](prep::Material &m) { m.roughness_texture.channel = static_cast<uint32_t>(prep::Channel::B); }, false },
        { "UV set", textured, [](prep::Material &m) { m.roughness_texture.uv_set = 1; }, false },
        { "transform", textured, [](prep::Material &m) { m.roughness_texture.transform[2] = 0.5f; }, false },
    };
    for (const Case &c : cases)
    {
        prep::Material changed = c.base;
        c.change(changed);
        const Uploaded u(scene_of({ c.base, changed }));
        const bool same = u.binding(0, Purpose::Lit).program == u.binding(1, Purpose::Lit).program;
        if (same != c.same)
        {
            ASSERT_FAIL(std::string(c.name) + (same ? " shares" : " does not share") + " the program");
        }
    }
}

// A layer separates programs and stays with the material's values.
TEST(cpu_programs, layers)
{
    prep::Material glass = factors(0.5f, 0.0f);
    glass.alpha_class = prep::AlphaClass::Blend;
    glass.blend_mode = prep::BlendMode::Transmission;
    prep::PreparedScene scene = scene_of({ glass, glass, glass, prep::Material{}, prep::Material{}, prep::Material{},
                                           prep::Material{}, prep::Material{}, prep::Material{} });
    add_layer(scene, 0, prep::Layer::Transmission, prep::TransmissionParams{ .texture = {}, .factor = 0.25f });
    add_layer(scene, 1, prep::Layer::Transmission, prep::TransmissionParams{ .texture = {}, .factor = 0.5f });
    add_layer(scene, 2, prep::Layer::Transmission, prep::TransmissionParams{ .texture = {}, .factor = 0.5f });
    add_layer(
        scene, 2, prep::Layer::Volume,
        prep::VolumeParams{ .thickness_texture = {},
                            .thickness = 2.0f,
                            .attenuation_distance = 3.0f,
                            .attenuation_color = { 0.1f, 0.2f, 0.3f } }
    );
    add_layer(scene, 2, prep::Layer::Dispersion, prep::DispersionParams{ 4.0f });
    add_layer(
        scene, 3, prep::Layer::Specular,
        prep::SpecularParams{ .color_texture = {}, .weight_texture = {}, .f0 = { 0.1f, 0.2f, 0.3f }, .weight = 0.75f }
    );
    add_layer(
        scene, 4, prep::Layer::Clearcoat,
        prep::ClearcoatParams{ .normal_texture = { .scale = 2.0f },
                               .factor = 0.5f,
                               .roughness = 0.25f,
                               .f0 = 0.125f,
                               .color = { 0.1f, 0.2f, 0.3f } }
    );
    add_layer(scene, 5, prep::Layer::Sheen, prep::SheenParams{ .color = { 0.1f, 0.2f, 0.3f }, .roughness = 0.4f });
    add_layer(
        scene, 6, prep::Layer::Iridescence,
        prep::IridescenceParams{ .factor = 0.5f, .ior = 1.7f, .thickness_min = 10.0f, .thickness_max = 20.0f }
    );
    add_layer(
        scene, 7, prep::Layer::Anisotropy,
        prep::AnisotropyParams{ .strength = 0.5f, .cosine = 0.6f, .sine = 0.8f, .rule = 2 }
    );
    add_layer(
        scene, 8, prep::Layer::DiffuseRoughness, prep::DiffuseRoughnessParams{ .texture = {}, .roughness = 0.7f }
    );
    add_layer(
        scene, 8, prep::Layer::DiffuseTransmission,
        prep::DiffuseTransmissionParams{ .color = { 0.1f, 0.2f, 0.3f }, .factor = 0.6f }
    );
    const Uploaded u(std::move(scene));
    ASSERT_EQ(u.binding(0, Purpose::Lit).program, u.binding(1, Purpose::Lit).program);
    ASSERT_TRUE(u.binding(1, Purpose::Lit).program != u.binding(2, Purpose::Lit).program);
    const auto row = [&u](size_t material, render::cpu::ValueRow r)
    { return std::to_array(u.shade.materials().at(material).values.rows[static_cast<size_t>(r)]); };
    ASSERT_EQ(row(0, render::cpu::ValueRow::LayerScalars).at(1), 0.25f);
    ASSERT_EQ(row(1, render::cpu::ValueRow::LayerScalars).at(1), 0.5f);
    ASSERT_TRUE(row(2, render::cpu::ValueRow::Attenuation) == (std::array{ 0.1f, 0.2f, 0.3f, 3.0f }));
    ASSERT_EQ(row(2, render::cpu::ValueRow::LayerScalars).at(0), 2.0f);
    ASSERT_EQ(row(2, render::cpu::ValueRow::LayerScalars).at(2), 4.0f);
    ASSERT_TRUE(row(3, render::cpu::ValueRow::Specular) == (std::array{ 0.1f, 0.2f, 0.3f, 0.75f }));
    ASSERT_TRUE(row(4, render::cpu::ValueRow::Clearcoat) == (std::array{ 0.5f, 0.25f, 0.125f, 2.0f }));
    ASSERT_TRUE(row(4, render::cpu::ValueRow::ClearcoatColor) == (std::array{ 0.1f, 0.2f, 0.3f, 0.0f }));
    ASSERT_TRUE(row(5, render::cpu::ValueRow::Sheen) == (std::array{ 0.1f, 0.2f, 0.3f, 0.4f }));
    ASSERT_TRUE(row(6, render::cpu::ValueRow::Iridescence) == (std::array{ 0.5f, 1.7f, 10.0f, 20.0f }));
    ASSERT_TRUE(row(7, render::cpu::ValueRow::Anisotropy) == (std::array{ 0.5f, 0.6f, 0.8f, 2.0f }));
    ASSERT_EQ(row(8, render::cpu::ValueRow::LayerScalars).at(3), 0.7f);
    ASSERT_TRUE(row(8, render::cpu::ValueRow::DiffuseTransmission) == (std::array{ 0.1f, 0.2f, 0.3f, 0.6f }));
}

TEST(cpu_programs, values_by_row)
{
    prep::Material m;
    m.base_color = { 0.1f, 0.2f, 0.3f, 0.4f };
    m.metallic = 0.5f;
    m.roughness = 0.6f;
    m.emissive = { 7.0f, 8.0f, 9.0f };
    m.ior = 1.25f;
    m.specular_glossiness = true;
    m.specular = { 0.7f, 0.8f, 0.9f };
    m.alpha_cutoff = 0.375f;
    m.normal_texture = slot(COLOR);
    m.normal_texture.scale = 2.5f;
    m.occlusion_texture = slot(COLOR);
    m.occlusion_texture.scale = 0.75f;
    const Uploaded u(scene_of({ m }));
    const render::cpu::ShadeMaterial &out = u.shade.materials().at(0);
    const float expected[4][4] = {
        { 0.1f, 0.2f, 0.3f, 0.5f }, { 7.0f, 8.0f, 9.0f, 0.6f }, { 1.25f, 2.5f, 0.75f, 0.4f }, { 0.7f, 0.8f, 0.9f, 1.0f }
    };
    for (size_t r = 0; r < 4; ++r)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            ASSERT_EQ(out.values.rows[r][c], expected[r][c]);
        }
    }
    ASSERT_EQ(out.opacity.factor, 0.4f);
    ASSERT_EQ(out.opacity.cutoff, 0.375f);
    ASSERT_TRUE(out.opacity.texture == nullptr);
}

TEST(cpu_programs, purposes_list_only_their_slots)
{
    prep::Material full;
    full.base_color_texture = slot(COLOR);
    full.metallic_texture = slot(LIKE_IT, prep::Channel::B);
    full.roughness_texture = slot(LIKE_IT, prep::Channel::G);
    full.emissive_texture = slot(LIKE_IT);
    full.normal_texture = slot(SMALLER);
    full.occlusion_texture = slot(SMALLER);
    full.opacity_texture = slot(LIKE_IT);
    full.opacity_source = prep::OpacitySource::OpacityTexture;
    prep::Material masked = full;
    masked.alpha_class = prep::AlphaClass::Mask;
    prep::Material blended = full;
    blended.alpha_class = prep::AlphaClass::Blend;
    prep::Material multiply = blended;
    multiply.blend_mode = prep::BlendMode::Multiply;
    prep::Material glass = blended;
    glass.blend_mode = prep::BlendMode::Transmission;
    prep::Material flat;
    flat.unlit = true;
    flat.base_color_texture = slot(COLOR);
    prep::Material glossy;
    glossy.specular_glossiness = true;
    glossy.specular_texture = slot(COLOR);
    glossy.glossiness_texture = slot(COLOR, prep::Channel::A);
    prep::PreparedScene scene = scene_of({ full, masked, blended, multiply, glass, flat, glossy });
    add_layer(
        scene, 0, prep::Layer::Iridescence,
        prep::IridescenceParams{ .factor_texture = slot(COLOR), .thickness_texture = slot(COLOR, prep::Channel::G) }
    );
    add_layer(
        scene, 0, prep::Layer::Anisotropy,
        prep::AnisotropyParams{ .texture = slot(LIKE_IT, prep::Channel::B), .strength = 1.0f, .directed = 1 }
    );
    add_layer(scene, 0, prep::Layer::DiffuseRoughness, prep::DiffuseRoughnessParams{ .texture = slot(LIKE_IT) });
    add_layer(
        scene, 0, prep::Layer::DiffuseTransmission,
        prep::DiffuseTransmissionParams{ .color_texture = slot(COLOR), .factor_texture = slot(COLOR, prep::Channel::A) }
    );
    add_layer(
        scene, 0, prep::Layer::Sheen,
        prep::SheenParams{ .color_texture = slot(COLOR), .roughness_texture = slot(LIKE_IT, prep::Channel::A) }
    );
    add_layer(
        scene, 0, prep::Layer::Clearcoat,
        prep::ClearcoatParams{ .factor_texture = slot(LIKE_IT),
                               .roughness_texture = slot(LIKE_IT, prep::Channel::G),
                               .normal_texture = slot(SMALLER) }
    );
    add_layer(scene, 0, prep::Layer::Lightmap, prep::LightmapParams{ slot(COLOR) });
    add_layer(
        scene, 4, prep::Layer::Specular,
        prep::SpecularParams{ .color_texture = slot(COLOR), .weight_texture = slot(LIKE_IT, prep::Channel::A) }
    );
    add_layer(scene, 4, prep::Layer::Transmission, prep::TransmissionParams{ slot(SMALLER), 1.0f });
    add_layer(
        scene, 4, prep::Layer::Volume,
        prep::VolumeParams{ .thickness_texture = slot(SMALLER, prep::Channel::G), .thickness = 1.0f }
    );
    const Uploaded u(std::move(scene));

    constexpr uint32_t base = bit(CoreSlot::BaseColor);
    constexpr uint32_t surface = base | bit(CoreSlot::Metallic) | bit(CoreSlot::Roughness) | bit(CoreSlot::Emissive) |
                                 bit(CoreSlot::Normal) | bit(CoreSlot::Occlusion);
    constexpr uint32_t glossy_slots = bit(CoreSlot::Specular) | bit(CoreSlot::Glossiness);
    const std::array<std::array<uint32_t, 3>, 7> expected = { {
        { surface | IRIDESCENCE | ANISOTROPY | DIFFUSE_ROUGHNESS | DIFFUSE_TRANSMISSION | SHEEN | CLEARCOAT | LIGHTMAP,
          base, 0 },
        { surface, base, 0 },
        { surface | OPACITY, base | OPACITY, OPACITY },
        { surface | OPACITY, base | OPACITY, base | OPACITY },
        { surface | OPACITY | SPECULAR | TRANSMISSION | THICKNESS, base | OPACITY | TRANSMISSION,
          OPACITY | TRANSMISSION },
        { base, base, 0 },
        { glossy_slots, 0, 0 },
    } };
    for (size_t m = 0; m < expected.size(); ++m)
    {
        for (size_t p = 0; p < PURPOSES.size(); ++p)
        {
            const uint32_t read = slots_of(u.program(m, PURPOSES.at(p)));
            if (read != expected.at(m).at(p))
            {
                ASSERT_FAIL(
                    "material " + std::to_string(m) + ", purpose " + std::to_string(p) + " reads slots " +
                    std::to_string(read) + ", not " + std::to_string(expected.at(m).at(p))
                );
            }
        }
    }
}

TEST(cpu_programs, needs)
{
    prep::Material plain;
    prep::Material mapped;
    mapped.normal_texture = slot(COLOR);
    prep::Material flat;
    flat.unlit = true;
    prep::Material multiply;
    multiply.alpha_class = prep::AlphaClass::Blend;
    multiply.blend_mode = prep::BlendMode::Multiply;
    prep::Material blend;
    blend.alpha_class = prep::AlphaClass::Blend;
    prep::PreparedScene scene = scene_of({ plain, mapped, flat, multiply, blend, plain, plain });
    add_layer(scene, 5, prep::Layer::Clearcoat, prep::ClearcoatParams{ .normal_texture = slot(COLOR) });
    add_layer(scene, 6, prep::Layer::Anisotropy, prep::AnisotropyParams{ .strength = 1.0f });
    const Uploaded u(std::move(scene));
    constexpr uint32_t normals = render::cpu::NEEDS_NORMALS;
    constexpr uint32_t tangents = render::cpu::NEEDS_TANGENTS;
    constexpr uint32_t colors = render::cpu::NEEDS_COLORS;
    // Fragments read the colors' alpha for their opacity.
    const std::array<std::array<uint32_t, 3>, 7> expected = { { { normals | colors, colors, normals },
                                                                { normals | colors | tangents, colors, normals },
                                                                { colors, colors, normals },
                                                                { normals | colors, colors, normals | colors },
                                                                { normals | colors, colors, normals | colors },
                                                                { normals | colors | tangents, colors, normals },
                                                                { normals | colors | tangents, colors, normals } } };
    for (size_t m = 0; m < expected.size(); ++m)
    {
        for (size_t p = 0; p < PURPOSES.size(); ++p)
        {
            ASSERT_EQ(u.program(m, PURPOSES.at(p)).needs, expected.at(m).at(p));
        }
    }
}

// The anisotropy's direction and strength come from one texel, unless the texture holds the strength alone.
// Without textures its direction still needs the tangents.
TEST(cpu_programs, anisotropy_textures)
{
    prep::PreparedScene scene = scene_of({ prep::Material{}, prep::Material{}, prep::Material{} });
    const prep::TextureSlot blue = slot(COLOR, prep::Channel::B);
    add_layer(
        scene, 0, prep::Layer::Anisotropy, prep::AnisotropyParams{ .texture = blue, .strength = 1.0f, .directed = 1 }
    );
    add_layer(scene, 1, prep::Layer::Anisotropy, prep::AnisotropyParams{ .texture = blue, .strength = 1.0f });
    add_layer(scene, 2, prep::Layer::Anisotropy, prep::AnisotropyParams{ .strength = 1.0f });
    Uploaded u(std::move(scene));
    const ShadeProgram &directed = u.program(0, Purpose::Lit);
    ASSERT_EQ(slots_of(directed), ANISOTROPY);
    ASSERT_EQ(uint32_t{ directed.texels }, 1U);
    const size_t strength = slot_index(LayerSlot::AnisotropyStrength);
    ASSERT_TRUE(directed.channel[strength] == prep::Channel::B);
    ASSERT_EQ(slots_of(u.program(1, Purpose::Lit)), 1U << strength);
    u.shade.build_untextured();
    const auto lit = static_cast<size_t>(Purpose::Lit);
    for (const size_t m : { 0U, 1U })
    {
        ASSERT_EQ(
            u.shade.untextured_materials().at(m).binding[lit].program, u.shade.materials().at(2).binding[lit].program
        );
    }
}

// Slots share a texel for one image under one footprint and decoding, and a slot that reads alpha
// takes the color's texel. Images of one size group under one footprint.
TEST(cpu_programs, texels_and_groups)
{
    prep::Material packed;
    packed.base_color_texture = slot(COLOR);
    packed.metallic_texture = slot(LIKE_IT, prep::Channel::B);
    packed.roughness_texture = slot(LIKE_IT, prep::Channel::G);
    packed.occlusion_texture = slot(LIKE_IT, prep::Channel::R);
    packed.emissive_texture = slot(LIKE_IT);
    packed.opacity_source = prep::OpacitySource::ColorAlpha;
    packed.alpha_class = prep::AlphaClass::Blend;
    const Uploaded u(scene_of({ packed }));
    const ShadeProgram &p = u.program(0, Purpose::Lit);
    const auto texel = [&p](size_t slot) { return static_cast<uint32_t>(p.texel_of[slot]); };
    ASSERT_EQ(uint32_t{ p.groups }, 1U);
    // The color, the packed map as it is, and that map again decoded for the emission.
    ASSERT_EQ(uint32_t{ p.texels }, 3U);
    ASSERT_EQ(uint32_t{ p.group[0].count }, 3U);
    ASSERT_EQ(texel(slot_index(CoreSlot::Metallic)), texel(slot_index(CoreSlot::Roughness)));
    ASSERT_EQ(texel(slot_index(CoreSlot::Metallic)), texel(slot_index(CoreSlot::Occlusion)));
    ASSERT_TRUE(texel(slot_index(CoreSlot::Metallic)) != texel(slot_index(CoreSlot::Emissive)));
    ASSERT_EQ(texel(OPACITY_SLOT), texel(slot_index(CoreSlot::BaseColor)));
    const uint32_t decoded =
        (1U << texel(slot_index(CoreSlot::BaseColor))) | (1U << texel(slot_index(CoreSlot::Emissive)));
    ASSERT_EQ(p.decode, decoded);
    ASSERT_TRUE(p.channel[slot_index(CoreSlot::Metallic)] == prep::Channel::B);
    ASSERT_TRUE(p.channel[OPACITY_SLOT] == prep::Channel::A);
    ASSERT_TRUE(u.words(0, Purpose::Lit, slot_index(CoreSlot::BaseColor)) == u.image_words(COLOR));
    ASSERT_TRUE(u.words(0, Purpose::Lit, slot_index(CoreSlot::Emissive)) == u.image_words(LIKE_IT));
}

// The specular color and weight usually share an image, whose alpha the color's texel holds.
TEST(cpu_programs, specular_textures_share_a_texel)
{
    prep::PreparedScene scene = scene_of({ prep::Material{} });
    add_layer(
        scene, 0, prep::Layer::Specular,
        prep::SpecularParams{ .color_texture = slot(COLOR), .weight_texture = slot(COLOR, prep::Channel::A) }
    );
    const Uploaded u(std::move(scene));
    const ShadeProgram &p = u.program(0, Purpose::Lit);
    ASSERT_EQ(uint32_t{ p.texels }, 1U);
    ASSERT_EQ(p.decode, 1U);
    ASSERT_TRUE(p.channel[slot_index(LayerSlot::SpecularWeight)] == prep::Channel::A);
}

TEST(cpu_programs, footprints_that_differ_do_not_group)
{
    struct Case
    {
        const char *name;
        prep::TextureSlot metallic;
        bool grouped;
    };
    prep::TextureSlot other_set = slot(LIKE_IT);
    other_set.uv_set = 1;
    std::vector<Case> cases = {
        { "another image of the size", slot(LIKE_IT), true },
        { "another size", slot(SMALLER), false },
        { "another wrap", slot(CLAMPED), false },
        { "another filter", slot(NEAREST), false },
        { "another anisotropy", slot(ISOTROPIC), false },
        { "another format", slot(SIXTEEN), false },
        { "another level count", slot(ONE_LEVEL), false },
        { "another UV set", other_set, false },
    };
    for (size_t k = 0; k < 6; ++k)
    {
        prep::TextureSlot moved = slot(LIKE_IT);
        moved.transform.at(k) += 0.5f;
        cases.push_back({ "another transform", moved, false });
    }
    for (const Case &c : cases)
    {
        prep::Material m;
        m.base_color_texture = slot(COLOR);
        m.metallic_texture = c.metallic;
        const Uploaded u(scene_of({ m }));
        const ShadeProgram &p = u.program(0, Purpose::Lit);
        if ((p.groups == 1) != c.grouped || p.texels != 2)
        {
            ASSERT_FAIL(std::string(c.name) + ": " + std::to_string(p.groups) + " groups");
        }
    }
}

// Two images of different size under one UV set need a group each, whose size is its own image's.
TEST(cpu_texture, image_sizes)
{
    prep::Material m;
    m.base_color_texture = slot(COLOR);
    m.metallic_texture = slot(SMALLER);
    prep::Material swapped;
    swapped.base_color_texture = slot(SMALLER);
    swapped.metallic_texture = slot(COLOR);
    const Uploaded u(scene_of({ m, swapped }));
    const auto width = [&u](size_t material, CoreSlot k)
    { return u.size(material, Purpose::Lit, slot_index(k)).width; };
    ASSERT_EQ(width(0, CoreSlot::BaseColor), 8.0f);
    ASSERT_EQ(width(0, CoreSlot::Metallic), 4.0f);
    ASSERT_EQ(width(1, CoreSlot::BaseColor), 4.0f);
    ASSERT_EQ(width(1, CoreSlot::Metallic), 8.0f);
    const GroupSize &size = u.size(1, Purpose::Lit, slot_index(CoreSlot::BaseColor));
    ASSERT_EQ(size.last_level, 2);
    ASSERT_EQ(size.levels->first_texel[1], 16);
}

TEST(cpu_programs, without_textures)
{
    prep::Material m;
    m.base_color_texture = slot(COLOR);
    m.normal_texture = slot(COLOR);
    m.opacity_source = prep::OpacitySource::ColorAlpha;
    m.alpha_class = prep::AlphaClass::Mask;
    prep::PreparedScene scene = scene_of({ m, prep::Material{} });
    add_layer(scene, 0, prep::Layer::Lightmap, prep::LightmapParams{ slot(COLOR) });
    Uploaded u(std::move(scene));
    ASSERT_TRUE(u.shade.materials().at(0).opacity.texture != nullptr);
    u.shade.build_untextured();
    for (size_t p = 0; p < PURPOSES.size(); ++p)
    {
        const std::vector<render::cpu::ShadeMaterial> &bare = u.shade.untextured_materials();
        // Without its textures and lightmap the material evaluates as the one that never had any.
        ASSERT_EQ(bare.at(0).binding[p].program, u.shade.materials().at(1).binding[p].program);
        ASSERT_TRUE(bare.at(0).opacity.texture == nullptr);
    }
}

// Materials whose textures are RGBA8 share a program whatever their images are, and another format keeps
// a material to itself.
TEST(cpu_programs, rgba8_images_share_programs)
{
    // From the color's and the roughness's images.
    const auto mapped = [](const std::array<uint32_t, 2> &images)
    {
        prep::Material m;
        m.base_color_texture = slot(images[0]);
        m.roughness_texture = slot(images[1], prep::Channel::G);
        return m;
    };
    const Uploaded u(scene_of({ mapped({ COLOR, SMALLER }), mapped({ SMALLER, COLOR }), mapped({ COLOR, SIXTEEN }),
                                mapped({ LIKE_IT, SIXTEEN }) }));
    const auto number = [&u](size_t m, Purpose purpose) { return u.binding(m, purpose).program; };
    ASSERT_EQ(number(0, Purpose::Lit), number(1, Purpose::Lit));
    ASSERT_TRUE(number(2, Purpose::Lit) != number(0, Purpose::Lit));
    ASSERT_TRUE(number(2, Purpose::Lit) != number(3, Purpose::Lit));
    // Unlit shading reads only the colors, which are all RGBA8.
    ASSERT_EQ(number(2, Purpose::Unlit), number(0, Purpose::Unlit));
    ASSERT_EQ(number(3, Purpose::Unlit), number(0, Purpose::Unlit));
}

// A group filters one channel alone when its one texel is RGBA8 and every slot reads that channel.
TEST(cpu_programs, one_channel_groups)
{
    struct Case
    {
        const char *name;
        prep::TextureSlot metallic;
        prep::TextureSlot roughness;
        bool one;
    };
    const prep::TextureSlot none;
    const std::vector<Case> cases = {
        { "one slot", slot(SMALLER, prep::Channel::B), none, true },
        { "two slots of a channel", slot(SMALLER, prep::Channel::B), slot(SMALLER, prep::Channel::B), true },
        { "two channels", slot(SMALLER, prep::Channel::B), slot(SMALLER, prep::Channel::G), false },
        { "two texels", slot(COLOR, prep::Channel::B), slot(LIKE_IT, prep::Channel::B), false },
        { "no single channel", slot(SMALLER, prep::Channel::Luminance), none, false },
        { "another format", slot(SIXTEEN, prep::Channel::B), none, false },
    };
    for (const Case &c : cases)
    {
        prep::Material m;
        m.metallic_texture = c.metallic;
        m.roughness_texture = c.roughness;
        const Uploaded u(scene_of({ m }));
        const ShadeProgram &p = u.program(0, Purpose::Lit);
        ASSERT_EQ(uint32_t{ p.groups }, 1U);
        if (p.group[0].one_channel != c.one || (c.one && p.group[0].channel != prep::Channel::B))
        {
            ASSERT_FAIL(std::string(c.name) + (c.one ? " is not" : " is") + " one channel");
        }
    }
    prep::Material colored;
    colored.base_color_texture = slot(COLOR);
    ASSERT_TRUE(!Uploaded(scene_of({ colored })).program(0, Purpose::Lit).group[0].one_channel);
    prep::Material mapped;
    mapped.normal_texture = slot(COLOR);
    ASSERT_TRUE(!Uploaded(scene_of({ mapped })).program(0, Purpose::Lit).group[0].one_channel);
}
