#include "tests/material_fixtures.h"
#include "tests/test.h"

#include "src/math/linalg.h"
#include "src/prep/animated_materials.h"
#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/animation_target.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using fixtures::pointer_channel;

    scene::Image image_of(uint8_t alpha)
    {
        scene::Image image;
        image.source_channels = scene::SourceChannels::RGBA;
        scene::ImageLevel level;
        level.width = 1;
        level.height = 1;
        level.pixels = { 128, 128, 128, alpha };
        image.levels.push_back(std::move(level));
        return image;
    }

    // A glTF scene with one material, which reads as many textures as it names.
    scene::Scene scene_of(scene::Material material, uint32_t textures = fixtures::FULL_MATERIAL_SLOTS)
    {
        scene::Scene s;
        s.source.format = "glTF";
        for (uint32_t i = 0; i < textures; ++i)
        {
            s.images.push_back(image_of(128));
            s.textures.push_back({ .image = i });
        }
        s.materials.push_back(std::move(material));
        return s;
    }

    template <class T> T &present(std::optional<T> &layer)
    {
        ASSERT_TRUE(layer.has_value());
        return *layer;
    }

    // Every extension's layer present, each slot with a texture and a UV set of its own as far as they go.
    scene::Material layered()
    {
        scene::Material m = fixtures::full_material([](uint32_t slot) { return slot; });
        m.normal_texture.uv_set = 1;
        present(m.clearcoat).normal_texture.uv_set = 2;
        present(m.transmission).texture.uv_set = 3;
        present(m.sheen).color_texture.uv_set = 4;
        m.ior = 1.4f;
        m.dispersion = 0.3f;
        m.emissive = { 0.2f, 0.3f, 0.4f };
        present(m.clearcoat).factor = 0.5f;
        present(m.sheen).color = { 0.1f, 0.2f, 0.3f };
        present(m.transmission).factor = 0.5f;
        present(m.volume).thickness = 0.4f;
        present(m.volume).attenuation_distance = 2.0f;
        present(m.specular).factor = 0.5f;
        present(m.iridescence).factor = 0.5f;
        present(m.anisotropy).strength = 0.5f;
        present(m.diffuse_transmission).factor = 0.5f;
        return m;
    }

    // Moves material 0's `path` through `values`, a second apart.
    void animate(
        scene::Scene &s,
        const std::string &path,
        uint32_t components,
        std::vector<float> values,
        scene::Interpolation interpolation = scene::Interpolation::Linear
    )
    {
        if (s.animations.empty())
        {
            s.animations.emplace_back();
        }
        scene::Animation &a = s.animations.back();
        scene::AnimationSampler sampler;
        sampler.components = components;
        sampler.interpolation = interpolation;
        const size_t floats = size_t{ components } * (interpolation == scene::Interpolation::CubicSpline ? 3 : 1);
        for (size_t k = 0; k < values.size() / floats; ++k)
        {
            sampler.times.push_back(static_cast<double>(k));
        }
        sampler.values = std::move(values);
        a.channels.push_back(pointer_channel("/materials/0/" + path, static_cast<uint32_t>(a.samplers.size())));
        a.samplers.push_back(std::move(sampler));
    }

    // The block of a layer starts with its texture slots.
    size_t slot_count(prep::Layer layer)
    {
        switch (layer)
        {
        case prep::Layer::Clearcoat:
            return 3;
        case prep::Layer::Specular:
        case prep::Layer::Iridescence:
        case prep::Layer::DiffuseTransmission:
        case prep::Layer::Sheen:
            return 2;
        case prep::Layer::Anisotropy:
        case prep::Layer::DiffuseRoughness:
        case prep::Layer::Transmission:
        case prep::Layer::Volume:
        case prep::Layer::Lightmap:
            return 1;
        case prep::Layer::Dispersion:
            break;
        }
        return 0;
    }

    // A material with its blocks, whose slots name the scene image and UV set they read. Two of them compare
    // although one was prepared with more textures and sets than the other.
    struct Resolved
    {
        prep::Material material;
        std::vector<uint32_t> blocks;

        bool operator==(const Resolved &) const = default;
    };

    Resolved
    resolve(prep::Material material, std::span<const uint32_t> layers, const prep::MaterialResult &result, size_t index)
    {
        const auto image = [&](uint32_t texture)
        { return texture == prep::NO_TEXTURE ? texture : result.textures.at(texture).image; };
        const auto uv_set = [&](uint32_t texture, uint32_t entry)
        {
            if (texture == prep::NO_TEXTURE)
            {
                return entry;
            }
            const std::vector<prep::UvRead> &reads = result.uv_reads.at(index);
            const auto found = std::ranges::find(reads, entry, &prep::UvRead::entry);
            ASSERT_TRUE(found != reads.end());
            return found->set.index;
        };
        Resolved out;
        for (const prep::LayerInfo &info : prep::LAYERS)
        {
            const std::span<const uint32_t> block = prep::layer_block(material, layers, info.layer);
            std::vector<uint32_t> words(block.begin(), block.end());
            constexpr size_t slot_words = sizeof(prep::TextureSlot) / 4;
            for (size_t s = 0; !words.empty() && s < slot_count(info.layer); ++s)
            {
                uint32_t *slot = &words.at(s * slot_words);
                slot[1] = uv_set(slot[0], slot[1]);
                slot[0] = image(slot[0]);
            }
            out.blocks.insert(out.blocks.end(), words.begin(), words.end());
        }
        for (prep::TextureSlot *slot :
             { &material.base_color_texture, &material.metallic_texture, &material.roughness_texture,
               &material.normal_texture, &material.occlusion_texture, &material.emissive_texture,
               &material.opacity_texture, &material.specular_texture, &material.glossiness_texture })
        {
            slot->uv_set = uv_set(slot->texture, slot->uv_set);
            slot->texture = image(slot->texture);
        }
        material.layer_offset = 0;
        out.material = material;
        return out;
    }

    // What a frame gets for `values`, a form of the scene's material 0.
    Resolved converted(const scene::Scene &s, const prep::MaterialResult &prepared, const scene::Material &values)
    {
        ASSERT_EQ(prepared.animated.size(), size_t{ 1 });
        ASSERT_EQ(prepared.animated[0].material, 1U);
        std::vector<uint32_t> layers;
        const prep::Material material =
            prep::convert_animated(s, prepared.animated[0], prepared.materials[1].layer_mask, values, layers);
        return resolve(material, layers, prepared, 1);
    }

    // What preparation makes of a file that states `values`.
    Resolved static_form(scene::Scene s, const scene::Material &values)
    {
        s.animations.clear();
        s.materials[0] = values;
        const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
        ASSERT_TRUE(prepared.animated.empty());
        return resolve(prepared.materials[1], prepared.layer_table, prepared, 1);
    }
} // namespace

// The rule the whole feature stands on, for each property on its own: a frame shows what a file with
// the values of that moment shows. 0 is among the values since layers are absent there, and 3 since curves
// overshoot.
TEST(prep_animated_materials, every_property_converts_like_a_static_file)
{
    const scene::Scene base = scene_of(layered());
    for (uint32_t field = 0; field < scene::material_field_count(); ++field)
    {
        const uint32_t components = scene::target_components({ scene::AnimationTarget::Kind::Material, 0, field });
        const std::string path(scene::material_field(field).path);
        for (const double value : { 0.0, 0.35, 1.0, 3.0 })
        {
            const std::array<double, 4> all = { value, value, value, value };
            scene::Material moment = base.materials[0];
            scene::set_animated_value(moment, field, std::span(all).first(components));

            // Texture transforms have no path of their own in the table; nothing is prepared by them, so any
            // animated material does.
            scene::Scene s = base;
            const std::vector<float> keys(size_t{ components } * 2, static_cast<float>(value));
            animate(
                s, path.empty() ? "pbrMetallicRoughness/metallicFactor" : path, path.empty() ? 1 : components,
                path.empty() ? std::vector<float>{ 0.0f } : keys
            );
            const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
            if (!(converted(s, prepared, moment) == static_form(s, moment)))
            {
                ASSERT_FAIL("field " + std::to_string(field) + " " + path + " at " + std::to_string(value));
            }
        }
    }
}

// All layers go at once, so every block that stays moves.
TEST(prep_animated_materials, a_material_without_any_layer_left_converts_like_a_static_file)
{
    scene::Scene s = scene_of(layered());
    scene::Material moment = s.materials[0];
    for (uint32_t field = 0; field < scene::material_field_count(); ++field)
    {
        const scene::MaterialField row = scene::material_field(field);
        if (row.widest == scene::WidestEnd::Largest && row.path != "extensions/KHR_materials_ior/ior")
        {
            const std::array<double, 4> zero{};
            animate(s, std::string(row.path), row.components, std::vector<float>(row.components, 0.0f));
            scene::set_animated_value(moment, field, std::span(zero).first(row.components));
        }
    }
    const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
    const Resolved frame = converted(s, prepared, moment);
    ASSERT_EQ(frame.material.layer_mask, 1U << static_cast<uint32_t>(prep::Layer::Specular));
    ASSERT_TRUE(frame == static_form(s, moment));
}

// Each curve brings its layer only somewhere between its keys, or only past a limit.
TEST(prep_animated_materials, the_widest_form_has_every_layer_a_curve_reaches)
{
    struct Case
    {
        const char *path;
        std::vector<float> values;
        scene::Interpolation interpolation;
        prep::Layer layer;
        bool present;
    };
    constexpr auto cubic = scene::Interpolation::CubicSpline;
    constexpr auto linear = scene::Interpolation::Linear;
    const std::string ext = "extensions/KHR_materials_";
    const std::vector<Case> cases = {
        { "clearcoat/clearcoatFactor", { 0, 0.8f }, linear, prep::Layer::Clearcoat, true },
        { "clearcoat/clearcoatFactor", { 0, 0 }, linear, prep::Layer::Clearcoat, false },
        { "clearcoat/clearcoatFactor", { -1, -0.5f }, linear, prep::Layer::Clearcoat, false },
        // 0 at both keys, above between them.
        { "clearcoat/clearcoatFactor", { 0, 0, 1, 0, 0, 0 }, cubic, prep::Layer::Clearcoat, true },
        // The incoming tangent alone.
        { "clearcoat/clearcoatFactor", { 0, 0, 0, -1, 0, 0 }, cubic, prep::Layer::Clearcoat, true },
        // Below 1 at the last key, above 1 at a control point, which counts as 1.
        { "specular/specularFactor", { 0, 1, 3, 0, 0.2f, 0 }, cubic, prep::Layer::Specular, true },
        // Further from 1 above it than below, where a factor counts as 1.
        { "specular/specularFactor", { 0.9f, 1.3f }, linear, prep::Layer::Specular, true },
        { "specular/specularFactor", { 1.0f, 1.3f }, linear, prep::Layer::Specular, false },
        { "specular/specularColorFactor", { 1, 1, 1, 1, 0.5f, 1 }, linear, prep::Layer::Specular, true },
        { "specular/specularColorFactor", { 1, 1, 1, 1, 1, 1.5f }, linear, prep::Layer::Specular, true },
        { "specular/specularColorFactor", { -4, 1, 1, 3, 1, 1 }, linear, prep::Layer::Specular, true },
        { "sheen/sheenColorFactor", { 0, 0, 0, 0, 0, 0.1f }, linear, prep::Layer::Sheen, true },
        { "transmission/transmissionFactor", { 0, 1 }, linear, prep::Layer::Transmission, true },
        { "dispersion/dispersion", { 0, 1 }, linear, prep::Layer::Dispersion, true },
        { "ior/ior", { 1, 1.5f }, linear, prep::Layer::Dispersion, true },
        { "iridescence/iridescenceFactor", { 0, 1 }, linear, prep::Layer::Iridescence, true },
        { "iridescence/iridescenceThicknessMinimum", { 0, 100 }, linear, prep::Layer::Iridescence, true },
        { "iridescence/iridescenceThicknessMaximum", { 0, 100 }, linear, prep::Layer::Iridescence, true },
    };
    for (const Case &c : cases)
    {
        scene::Material m;
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.clearcoat.emplace();
        m.specular.emplace();
        m.sheen.emplace();
        m.transmission.emplace();
        m.iridescence.emplace();
        if (c.layer == prep::Layer::Dispersion)
        {
            const bool from_ior = std::string(c.path) == "ior/ior";
            m.ior = from_ior ? 1.0f : 1.5f;
            m.dispersion = from_ior ? 1.0f : 0.0f;
            m.transmission->factor = 1.0f;
            m.volume.emplace().thickness = 1.0f;
        }
        if (std::string(c.path).find("Thickness") != std::string::npos)
        {
            m.iridescence->factor = 1.0f;
            m.iridescence->thickness_min = 0.0f;
            m.iridescence->thickness_max = 0.0f;
            // Without one the maximum alone counts.
            m.iridescence->thickness_texture.texture = 0;
        }
        scene::Scene s = scene_of(m, 1);
        const uint32_t components = std::string(c.path).find("Color") != std::string::npos ? 3 : 1;
        std::string path = ext;
        animate(s, path.append(c.path), components, c.values, c.interpolation);
        const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
        if (prep::has_layer(prepared.materials[1], c.layer) != c.present)
        {
            ASSERT_FAIL(path + (c.present ? ": the layer is missing" : ": the layer is there"));
        }
    }
}

// A curve that touches 0 from below evaluates to a little above it here and there.
TEST(prep_animated_materials, a_curve_that_ends_at_nothing_has_room_for_its_rounding)
{
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Opaque;
    m.clearcoat.emplace();
    scene::Scene s = scene_of(m, 0);
    animate(
        s, "extensions/KHR_materials_clearcoat/clearcoatFactor", 1, { 0, -1, 0, 0, 0, 0 },
        scene::Interpolation::CubicSpline
    );
    const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
    scene::Material moment = m;
    moment.clearcoat->factor = 1e-17f;
    ASSERT_TRUE(prep::has_layer(converted(s, prepared, moment).material, prep::Layer::Clearcoat));
}

TEST(prep_animated_materials, the_blur_of_glass_is_the_largest_of_the_animation)
{
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Opaque;
    m.roughness = 0.1f;
    m.ior = 1.1f;
    m.transmission.emplace();
    scene::Scene s = scene_of(m, 0);
    animate(s, "extensions/KHR_materials_transmission/transmissionFactor", 1, { 0.0f, 1.0f });
    animate(s, "pbrMetallicRoughness/roughnessFactor", 1, { 0.2f, 0.6f, 0.3f });
    animate(s, "extensions/KHR_materials_ior/ior", 1, { 1.1f, 1.8f });
    const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
    ASSERT_TRUE(prepared.transmission.present);
    ASSERT_NEAR(prepared.transmission.max_blur, 0.6f, 1e-6f);

    // The curve is 0.2 at both keys and 0.45 between them. Its control points are at 0.533.
    s.animations[0].samplers[1].interpolation = scene::Interpolation::CubicSpline;
    s.animations[0].samplers[1].values = { 0.0f, 0.2f, 1.0f, -1.0f, 0.2f, 0.0f };
    s.animations[0].samplers[1].times = { 0.0, 1.0 };
    ASSERT_NEAR(prep::prepare_materials(s, nullptr).transmission.max_blur, 0.2f + (1.0f / 3.0f), 1e-6f);
}

// Only a format that leaves the alpha mode open lets the texels decide it.
TEST(prep_animated_materials, texels_decide_an_open_alpha_mode)
{
    scene::Material m;
    m.base_color_texture.texture = 0;
    m.roughness = 0.0f;
    scene::Scene s = scene_of(m, 1);
    animate(s, "pbrMetallicRoughness/roughnessFactor", 1, { 0.0f, 1.0f });
    const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
    std::vector<uint32_t> layers;
    const prep::Material frame = prep::convert_animated(s, prepared.animated.at(0), 0, s.materials[0], layers);
    ASSERT_TRUE(prepared.materials[1].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(frame.alpha_class == prep::AlphaClass::Blend);
}

// The mips of a cutout keep the coverage of the cutoffs they were made for, and those of a blended material
// that shares its image keep the average alpha: it gets a texture of its own, in every frame.
TEST(prep_animated_materials, opacity_reads_the_texture_made_for_its_class)
{
    scene::Material cutout;
    cutout.alpha_mode = scene::AlphaMode::Mask;
    cutout.alpha_cutoff = 0.5f;
    cutout.base_color_texture.texture = 0;
    scene::Material blended = cutout;
    blended.alpha_mode = scene::AlphaMode::Blend;
    blended.clearcoat.emplace();
    scene::Scene s = scene_of(blended, 1);
    s.materials.push_back(cutout);
    animate(s, "extensions/KHR_materials_clearcoat/clearcoatFactor", 1, { 0.0f, 1.0f });
    const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
    std::vector<uint32_t> layers;
    const prep::Material frame =
        prep::convert_animated(s, prepared.animated.at(0), prepared.materials[1].layer_mask, s.materials[0], layers);
    ASSERT_EQ(frame.base_color_texture.texture, prepared.materials[1].base_color_texture.texture);
    ASSERT_TRUE(frame.base_color_texture.texture != prepared.materials[2].base_color_texture.texture);
    ASSERT_TRUE(prepared.textures.at(frame.base_color_texture.texture).coverage_cutoffs.empty());
}

TEST(prep_animated_materials, coverage_and_notes_are_about_the_values_of_the_file)
{
    scene::Material m;
    m.name = "leaf";
    m.alpha_mode = scene::AlphaMode::Mask;
    m.alpha_cutoff = 0.25f;
    m.base_color_texture.texture = 0;
    m.transmission.emplace();
    m.volume.emplace().thickness = 1.0f;
    m.ior = 0.5f;
    m.roughness = 2.0f;
    scene::Scene s = scene_of(m, 1);
    // Its control points leave [0, 1], and it brings the transmission that the file's volume lacks.
    animate(s, "alphaCutoff", 1, { 0.6f, 0.9f });
    animate(
        s, "extensions/KHR_materials_transmission/transmissionFactor", 1, { 0, 0, 9, -9, 0, 0 },
        scene::Interpolation::CubicSpline
    );
    animate(s, "pbrMetallicRoughness/roughnessFactor", 1, { 0.0f, 1.0f });
    const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
    ASSERT_TRUE(prepared.textures.at(0).coverage_cutoffs == std::vector<float>{ 0.25f });
    ASSERT_EQ(prepared.notes.size(), size_t{ 2 });
    ASSERT_TRUE(prepared.notes[0] == "material 'leaf': roughness outside [0, 1], clamped");
    ASSERT_TRUE(prepared.notes[1] == "material 'leaf': ior below 1, clamped");
}

TEST(prep_animated_materials, the_traits_are_those_the_animation_reaches)
{
    scene::Material m;
    m.alpha_mode = scene::AlphaMode::Mask;
    m.sidedness = scene::Sidedness::Double;
    m.transmission.emplace().factor = 0.5f;
    m.volume.emplace();
    m.diffuse_transmission.emplace();
    const auto traits_of = [&](const std::vector<std::pair<std::string, std::vector<float>>> &moves)
    {
        scene::Scene s = scene_of(m, 0);
        for (const auto &[path, values] : moves)
        {
            animate(s, path, 1, values);
        }
        return prep::prepare_materials(s, nullptr).animated.at(0).traits;
    };
    const std::string transmission = "extensions/KHR_materials_transmission/transmissionFactor";
    const std::string thickness = "extensions/KHR_materials_volume/thicknessFactor";
    const prep::DrawTraits glass{ .alpha_class = prep::AlphaClass::Blend,
                                  .coverage = prep::AlphaClass::Mask,
                                  .blend_mode = prep::BlendMode::Transmission };
    prep::DrawTraits thick = glass;
    thick.volume = true;
    thick.double_sided = false;
    const prep::DrawTraits opaque{ .alpha_class = prep::AlphaClass::Mask };

    ASSERT_TRUE(traits_of({ { "alphaCutoff", { 0.1f, 0.9f } } }) == std::vector{ glass });
    // The file's own 0.5 counts: it shows while no animation does.
    ASSERT_TRUE(traits_of({ { transmission, { 0.2f, 1.0f } } }) == std::vector{ glass });
    ASSERT_TRUE((traits_of({ { transmission, { 0.0f, 1.0f } } }) == std::vector{ glass, opaque }));
    ASSERT_TRUE(
        (traits_of({ { transmission, { 0.0f, 1.0f } }, { thickness, { 0.0f, 1.0f } } }) ==
         std::vector{ thick, opaque, glass })
    );
}

// The upload has no room for a block that the widest form lacks. A debug build stops there instead, as it means
// that the table of scene::material_field is wrong.
#ifdef NDEBUG
TEST(prep_animated_materials, a_layer_the_widest_form_lacks_is_dropped)
{
    scene::Scene s = scene_of(layered());
    animate(s, "extensions/KHR_materials_transmission/transmissionFactor", 1, { 0.0f, 1.0f });
    const prep::MaterialResult prepared = prep::prepare_materials(s, nullptr);
    for (const prep::LayerInfo &dropped : prep::LAYERS)
    {
        const uint32_t mask = prepared.materials[1].layer_mask & ~(1U << static_cast<uint32_t>(dropped.layer));
        std::vector<uint32_t> layers;
        const prep::Material material =
            prep::convert_animated(s, prepared.animated.at(0), mask, s.materials[0], layers);
        ASSERT_EQ(material.layer_mask, mask);
        size_t words = 0;
        for (const prep::LayerInfo &kept : prep::LAYERS)
        {
            if (!prep::has_layer(material, kept.layer))
            {
                continue;
            }
            words += kept.words;
            const std::span<const uint32_t> now = prep::layer_block(material, layers, kept.layer);
            const std::span<const uint32_t> whole =
                prep::layer_block(prepared.materials[1], prepared.layer_table, kept.layer);
            // The transmission is animated, so its values differ.
            ASSERT_TRUE(kept.layer == prep::Layer::Transmission || std::ranges::equal(now, whole));
        }
        ASSERT_EQ(layers.size(), words);
        const bool glass = dropped.layer != prep::Layer::Transmission;
        ASSERT_TRUE((material.alpha_class == prep::AlphaClass::Blend) == glass);
        ASSERT_TRUE((material.blend_mode == prep::BlendMode::Transmission) == glass);
    }
}
#endif
