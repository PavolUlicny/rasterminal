#include "tests/material_fixtures.h"
#include "tests/test.h"
#include "src/scene/animation_target.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

namespace
{
    using Kind = scene::AnimationTarget::Kind;

    scene::Scene scene_with(scene::Material material)
    {
        scene::Scene s;
        s.materials.push_back(std::move(material));
        return s;
    }

    scene::TargetLookup look_up(const scene::Scene &s, const std::string &pointer)
    {
        return scene::animation_target(s, fixtures::pointer_channel(pointer));
    }

    scene::Material everything()
    {
        return fixtures::full_material([](uint32_t slot) { return slot; });
    }

    struct Row
    {
        const char *path;
        uint32_t components;
        float *(*member)(scene::Material &);
    };

    // The glTF object model's names, written out here so that a typo in the table fails.
    const std::array ROWS = {
        Row{ "pbrMetallicRoughness/baseColorFactor", 4, [](scene::Material &m) { return &m.base_color.x; } },
        Row{ "pbrMetallicRoughness/metallicFactor", 1, [](scene::Material &m) { return &m.metallic; } },
        Row{ "pbrMetallicRoughness/roughnessFactor", 1, [](scene::Material &m) { return &m.roughness; } },
        Row{ "emissiveFactor", 3, [](scene::Material &m) { return &m.emissive.x; } },
        Row{ "alphaCutoff", 1, [](scene::Material &m) { return &m.alpha_cutoff; } },
        Row{ "normalTexture/scale", 1, [](scene::Material &m) { return &m.normal_texture.scale; } },
        Row{ "occlusionTexture/strength", 1, [](scene::Material &m) { return &m.occlusion_texture.scale; } },
        Row{ "extensions/KHR_materials_emissive_strength/emissiveStrength", 1,
             [](scene::Material &m) { return &m.emissive_strength; } },
        Row{ "extensions/KHR_materials_ior/ior", 1, [](scene::Material &m) { return &m.ior; } },
        Row{ "extensions/KHR_materials_dispersion/dispersion", 1, [](scene::Material &m) { return &m.dispersion; } },
        Row{ "extensions/KHR_materials_clearcoat/clearcoatFactor", 1,
             [](scene::Material &m) { return &m.clearcoat->factor; } },
        Row{ "extensions/KHR_materials_clearcoat/clearcoatRoughnessFactor", 1,
             [](scene::Material &m) { return &m.clearcoat->roughness; } },
        Row{ "extensions/KHR_materials_clearcoat/clearcoatNormalTexture/scale", 1,
             [](scene::Material &m) { return &m.clearcoat->normal_texture.scale; } },
        Row{ "extensions/KHR_materials_sheen/sheenColorFactor", 3,
             [](scene::Material &m) { return &m.sheen->color.x; } },
        Row{ "extensions/KHR_materials_sheen/sheenRoughnessFactor", 1,
             [](scene::Material &m) { return &m.sheen->roughness; } },
        Row{ "extensions/KHR_materials_transmission/transmissionFactor", 1,
             [](scene::Material &m) { return &m.transmission->factor; } },
        Row{ "extensions/KHR_materials_volume/thicknessFactor", 1,
             [](scene::Material &m) { return &m.volume->thickness; } },
        Row{ "extensions/KHR_materials_volume/attenuationDistance", 1,
             [](scene::Material &m) { return &m.volume->attenuation_distance; } },
        Row{ "extensions/KHR_materials_volume/attenuationColor", 3,
             [](scene::Material &m) { return &m.volume->attenuation_color.x; } },
        Row{ "extensions/KHR_materials_specular/specularFactor", 1,
             [](scene::Material &m) { return &m.specular->factor; } },
        Row{ "extensions/KHR_materials_specular/specularColorFactor", 3,
             [](scene::Material &m) { return &m.specular->color.x; } },
        Row{ "extensions/KHR_materials_iridescence/iridescenceFactor", 1,
             [](scene::Material &m) { return &m.iridescence->factor; } },
        Row{ "extensions/KHR_materials_iridescence/iridescenceIor", 1,
             [](scene::Material &m) { return &m.iridescence->ior; } },
        Row{ "extensions/KHR_materials_iridescence/iridescenceThicknessMinimum", 1,
             [](scene::Material &m) { return &m.iridescence->thickness_min; } },
        Row{ "extensions/KHR_materials_iridescence/iridescenceThicknessMaximum", 1,
             [](scene::Material &m) { return &m.iridescence->thickness_max; } },
        Row{ "extensions/KHR_materials_anisotropy/anisotropyStrength", 1,
             [](scene::Material &m) { return &m.anisotropy->strength; } },
        Row{ "extensions/KHR_materials_anisotropy/anisotropyRotation", 1,
             [](scene::Material &m) { return &m.anisotropy->rotation; } },
        Row{ "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionFactor", 1,
             [](scene::Material &m) { return &m.diffuse_transmission->factor; } },
        Row{ "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionColorFactor", 3,
             [](scene::Material &m) { return &m.diffuse_transmission->color.x; } },
    };

    // In the order of fixtures::full_material, whose slot s reads texture s.
    const std::array SLOTS = {
        "pbrMetallicRoughness/baseColorTexture",
        "pbrMetallicRoughness/metallicRoughnessTexture",
        "normalTexture",
        "occlusionTexture",
        "emissiveTexture",
        "extensions/KHR_materials_clearcoat/clearcoatTexture",
        "extensions/KHR_materials_clearcoat/clearcoatRoughnessTexture",
        "extensions/KHR_materials_clearcoat/clearcoatNormalTexture",
        "extensions/KHR_materials_sheen/sheenColorTexture",
        "extensions/KHR_materials_sheen/sheenRoughnessTexture",
        "extensions/KHR_materials_transmission/transmissionTexture",
        "extensions/KHR_materials_volume/thicknessTexture",
        "extensions/KHR_materials_specular/specularTexture",
        "extensions/KHR_materials_specular/specularColorTexture",
        "extensions/KHR_materials_iridescence/iridescenceTexture",
        "extensions/KHR_materials_iridescence/iridescenceThicknessTexture",
        "extensions/KHR_materials_anisotropy/anisotropyTexture",
        "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionTexture",
        "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionColorTexture",
    };

    std::vector<const scene::TextureRef *> refs(const scene::Material &m)
    {
        if (!m.clearcoat || !m.sheen || !m.transmission || !m.volume || !m.specular || !m.iridescence ||
            !m.anisotropy || !m.diffuse_transmission)
        {
            return {};
        }
        return { &m.base_color_texture,
                 &m.metallic_roughness_texture,
                 &m.normal_texture,
                 &m.occlusion_texture,
                 &m.emissive_texture,
                 &m.clearcoat->texture,
                 &m.clearcoat->roughness_texture,
                 &m.clearcoat->normal_texture,
                 &m.sheen->color_texture,
                 &m.sheen->roughness_texture,
                 &m.transmission->texture,
                 &m.volume->thickness_texture,
                 &m.specular->texture,
                 &m.specular->color_texture,
                 &m.iridescence->texture,
                 &m.iridescence->thickness_texture,
                 &m.anisotropy->texture,
                 &m.diffuse_transmission->texture,
                 &m.diffuse_transmission->color_texture };
    }
} // namespace

TEST(animation_target, every_material_factor)
{
    const scene::Scene full = scene_with(everything());
    const scene::Scene bare = scene_with({});
    uint32_t factors = 0;
    for (const Row &row : ROWS)
    {
        const std::string pointer = std::string("/materials/0/") + row.path;
        const scene::TargetLookup found = look_up(full, pointer);
        ASSERT_TRUE(found.target.has_value());
        const scene::AnimationTarget target = found.target.value_or(scene::AnimationTarget{});
        ASSERT_TRUE(target.kind == Kind::Material);
        ASSERT_EQ(target.index, uint32_t{ 0 });
        ASSERT_EQ(scene::target_components(target), row.components);
        ASSERT_TRUE(scene::material_field(target.field).path == row.path);

        scene::Material m = full.materials[0];
        const std::array<double, 4> value{ 1.25, 1.5, 1.75, 2.25 };
        scene::set_animated_value(m, target.field, std::span(value).first(row.components));
        const std::array<double, 4> read = scene::animated_value(m, target.field);
        for (uint32_t c = 0; c < row.components; ++c)
        {
            ASSERT_EQ(row.member(m)[c], static_cast<float>(value.at(c)));
            ASSERT_EQ(read.at(c), value.at(c));
        }
        scene::Material copy = full.materials[0];
        scene::copy_animated_value(copy, m, target.field);
        ASSERT_EQ(row.member(copy)[row.components - 1], row.member(m)[row.components - 1]);

        ASSERT_FALSE(look_up(full, pointer + "/0").target.has_value());
        ASSERT_FALSE(look_up(full, pointer + "x").target.has_value());
        const std::string path = row.path;
        const bool in_core = path.find("extensions/") == std::string::npos ||
                             path.find("_emissive_strength/") != std::string::npos ||
                             path.find("_ior/") != std::string::npos || path.find("_dispersion/") != std::string::npos;
        const bool of_texture = path.find("Texture/") != std::string::npos;
        ASSERT_EQ(look_up(bare, pointer).target.has_value(), in_core && !of_texture);
        ++factors;
    }
    ASSERT_EQ(factors + (3 * static_cast<uint32_t>(SLOTS.size())), scene::material_field_count());
}

TEST(animation_target, every_texture_transform)
{
    const scene::Scene full = scene_with(everything());
    const scene::Scene bare = scene_with({});
    for (size_t s = 0; s < SLOTS.size(); ++s)
    {
        const std::string pointer = std::string("/materials/0/") + SLOTS.at(s) + "/extensions/KHR_texture_transform/";
        const auto field = [&](const char *part)
        {
            const scene::TargetLookup found = look_up(full, pointer + part);
            ASSERT_TRUE(found.target.has_value());
            ASSERT_FALSE(look_up(bare, pointer + part).target.has_value());
            return found.target.value_or(scene::AnimationTarget{});
        };
        const scene::AnimationTarget offset = field("offset");
        const scene::AnimationTarget rotation = field("rotation");
        const scene::AnimationTarget scale = field("scale");
        ASSERT_EQ(scene::target_components(offset), uint32_t{ 2 });
        ASSERT_EQ(scene::target_components(rotation), uint32_t{ 1 });
        ASSERT_EQ(scene::target_components(scale), uint32_t{ 2 });
        // A slot without a transform reads as the identity.
        ASSERT_EQ(scene::animated_value(full.materials[0], scale.field)[1], 1.0);

        scene::Material m = full.materials[0];
        scene::set_animated_value(m, offset.field, std::array{ 0.25, 0.5 });
        scene::set_animated_value(m, rotation.field, std::array{ 0.75 });
        scene::set_animated_value(m, scale.field, std::array{ 2.0, 3.0 });
        const std::vector<const scene::TextureRef *> all = refs(m);
        for (size_t other = 0; other < all.size(); ++other)
        {
            ASSERT_EQ(all[other]->transform.has_value(), other == s);
        }
        const scene::UvTransform t = all[s]->transform.value_or(scene::UvTransform{});
        ASSERT_EQ(t.offset.x, 0.25f);
        ASSERT_EQ(t.offset.y, 0.5f);
        ASSERT_EQ(t.rotation, 0.75f);
        ASSERT_EQ(t.scale.x, 2.0f);
        ASSERT_EQ(t.scale.y, 3.0f);
        ASSERT_EQ(scene::animated_value(m, offset.field)[1], 0.5);
        ASSERT_EQ(scene::animated_value(m, rotation.field)[0], 0.75);
        ASSERT_EQ(scene::animated_value(m, scale.field)[1], 3.0);

        ASSERT_FALSE(look_up(full, pointer + "texCoord").target.has_value());
        ASSERT_FALSE(look_up(full, pointer).target.has_value());
    }
}

TEST(animation_target, pointers_are_exact)
{
    scene::Scene s = scene_with(everything());
    s.nodes.resize(2);
    s.nodes[1].local.matrix = scene::dmat4{};
    s.lights.resize(2);
    s.lights[1].type = scene::LightType::Spot;
    s.cameras.resize(2);
    s.cameras[1].projection = scene::Projection::Orthographic;

    for (const char *bad : { "",
                             "/",
                             "/materials",
                             "/materials/",
                             "/materials/0",
                             "/materials/0/",
                             "/materials/01/emissiveFactor",
                             "/materials/+0/emissiveFactor",
                             "/materials/1/emissiveFactor",
                             "/materials/4294967295/emissiveFactor",
                             "/materials/99999999999999999999/emissiveFactor",
                             "/materials/0/emissiveFactor/0",
                             "materials/0/emissiveFactor",
                             "/materials/0/doubleSided",
                             "/nodes/2/translation",
                             "/nodes/0/matrix",
                             "/nodes/0/weights/",
                             "/nodes/0/weights/01",
                             "/nodes/0/weights/0/0",
                             "/nodes/1/rotation",
                             "/nodes/1/scale",
                             "/extensions/KHR_lights_punctual/lights/2/color",
                             "/extensions/KHR_lights_punctual/lights/0/type",
                             "/extensions/KHR_lights_punctual/lights/0/spot/innerConeAngle",
                             "/cameras/2/perspective/yfov",
                             "/cameras/0/orthographic/ymag",
                             "/cameras/1/perspective/yfov",
                             "/cameras/0/perspective" })
    {
        const scene::TargetLookup found = look_up(s, bad);
        ASSERT_FALSE(found.target.has_value());
        ASSERT_FALSE(found.problem.empty());
    }

    const auto finds = [&](const char *pointer, Kind kind, uint32_t index, uint32_t components)
    {
        const scene::TargetLookup found = look_up(s, pointer);
        const scene::AnimationTarget target = found.target.value_or(scene::AnimationTarget{ Kind::Weights, 99, 99 });
        return target.kind == kind && target.index == index && scene::target_components(target) == components;
    };
    ASSERT_TRUE(finds("/nodes/0/translation", Kind::Translation, 0, 3));
    ASSERT_TRUE(finds("/nodes/1/translation", Kind::Translation, 1, 3));
    ASSERT_TRUE(finds("/nodes/0/rotation", Kind::Rotation, 0, 4));
    ASSERT_TRUE(finds("/nodes/0/scale", Kind::Scale, 0, 3));
    ASSERT_TRUE(finds("/nodes/0/weights", Kind::Weights, 0, 0));
    ASSERT_TRUE(finds("/nodes/1/extensions/KHR_node_visibility/visible", Kind::Visible, 1, 1));
    ASSERT_TRUE(finds("/nodes/0/weights/12", Kind::Weight, 0, 1));
    ASSERT_EQ(look_up(s, "/nodes/0/weights/12").target.value_or(scene::AnimationTarget{}).field, uint32_t{ 12 });

    // glTF lets the pointer alone move the translation of a matrix.
    scene::AnimationChannel path;
    path.node = 1;
    path.path = scene::AnimationPath::Translation;
    ASSERT_FALSE(scene::animation_target(s, path).target.has_value());
    path.node = 0;
    ASSERT_TRUE(scene::animation_target(s, path).target == look_up(s, "/nodes/0/translation").target);
    path.path = scene::AnimationPath::Weights;
    ASSERT_TRUE(scene::animation_target(s, path).target == look_up(s, "/nodes/0/weights").target);
    path.node = scene::NONE;
    ASSERT_FALSE(scene::animation_target(s, path).target.has_value());
}

TEST(animation_target, light_values)
{
    scene::Scene s;
    s.lights.resize(1);
    scene::Light &light = s.lights[0];
    light.type = scene::LightType::Spot;
    const auto set = [&](const char *name, std::vector<double> value)
    {
        const scene::TargetLookup found = look_up(s, std::string("/extensions/KHR_lights_punctual/lights/0/") + name);
        ASSERT_TRUE(found.target.has_value());
        const scene::AnimationTarget target = found.target.value_or(scene::AnimationTarget{});
        ASSERT_EQ(scene::target_components(target), static_cast<uint32_t>(value.size()));
        scene::set_animated_value(light, target.field, value);
    };
    set("color", { 0.25, 0.5, 2.0 });
    ASSERT_EQ(light.color.x, 0.25f);
    ASSERT_EQ(light.color.y, 0.5f);
    ASSERT_EQ(light.color.z, 2.0f);
    set("intensity", { -3.0 });
    ASSERT_EQ(light.intensity, -3.0f);
    set("range", { 4.0 });
    ASSERT_EQ(light.range, 4.0f);
    for (const double none : { 0.0, -1.0 })
    {
        set("range", { none });
        ASSERT_EQ(light.range, std::numeric_limits<float>::infinity());
    }
    // The angles do not limit each other, so the order of the channels does not matter.
    set("spot/innerConeAngle", { 1.25 });
    set("spot/outerConeAngle", { 0.5 });
    ASSERT_EQ(light.inner_cone, 1.25f);
    ASSERT_EQ(light.outer_cone, 0.5f);
}

TEST(animation_target, camera_values)
{
    scene::Scene s;
    s.cameras.resize(2);
    s.cameras[1].projection = scene::Projection::Orthographic;
    const auto set = [&](uint32_t camera, const char *name, double value)
    {
        const scene::TargetLookup found = look_up(s, "/cameras/" + std::to_string(camera) + "/" + name);
        ASSERT_TRUE(found.target.has_value());
        const scene::AnimationTarget target = found.target.value_or(scene::AnimationTarget{});
        ASSERT_EQ(scene::target_components(target), uint32_t{ 1 });
        scene::set_animated_value(s.cameras[camera], target.field, std::array{ value });
    };
    set(0, "perspective/yfov", 0.5);
    ASSERT_EQ(s.cameras[0].yfov, 0.5);
    set(0, "perspective/yfov", -1.0);
    ASSERT_EQ(s.cameras[0].yfov, 1e-6);
    set(0, "perspective/yfov", 9.0);
    ASSERT_EQ(s.cameras[0].yfov, std::numbers::pi - 1e-6);
    set(0, "perspective/aspectRatio", 1.5);
    ASSERT_EQ(s.cameras[0].aspect_ratio, 1.5);
    // The planes do not limit each other either.
    set(0, "perspective/znear", 5.0);
    set(0, "perspective/zfar", 2.0);
    ASSERT_EQ(s.cameras[0].znear, 5.0);
    ASSERT_EQ(s.cameras[0].zfar, 2.0);

    set(1, "orthographic/xmag", -2.0);
    set(1, "orthographic/ymag", -3.0);
    set(1, "orthographic/znear", 0.0);
    set(1, "orthographic/zfar", 7.0);
    ASSERT_EQ(s.cameras[1].xmag, 2.0);
    ASSERT_EQ(s.cameras[1].ymag, 3.0);
    ASSERT_EQ(s.cameras[1].znear, 0.0);
    ASSERT_EQ(s.cameras[1].zfar, 7.0);
    set(1, "orthographic/ymag", 0.0);
    ASSERT_EQ(s.cameras[1].ymag, 3.0);
}

TEST(animation_target, ior_stays_at_least_one_and_a_special_zero_stays)
{
    scene::Scene s = scene_with({});
    const uint32_t ior =
        look_up(s, "/materials/0/extensions/KHR_materials_ior/ior").target.value_or(scene::AnimationTarget{}).field;
    scene::Material &m = s.materials[0];
    scene::set_animated_value(m, ior, std::array{ 0.0 });
    ASSERT_EQ(m.ior, 1.0f);
    m.ior = 0.0f;
    scene::set_animated_value(m, ior, std::array{ 1.8 });
    ASSERT_EQ(m.ior, 0.0f);
}
