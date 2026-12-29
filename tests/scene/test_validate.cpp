#include "tests/test.h"
#include "src/scene/validate.h"

#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

namespace
{
    scene::Scene valid_scene()
    {
        scene::Scene s;

        s.scenes.resize(1);
        s.scenes[0].nodes = { 0 };
        s.scenes[0].image_based_light = 0;
        s.default_scene = 0;

        s.nodes.resize(3);
        s.nodes[0].children = { 1 };
        s.nodes[0].mesh = 0;
        s.nodes[0].skin = 0;
        s.nodes[0].camera = 0;
        s.nodes[0].light = 0;
        scene::LodGroup lod;
        lod.levels = { 0, 2 };
        lod.thresholds = { 10.0 };
        s.nodes[0].lod = lod;
        s.nodes[0].instances.resize(1);
        s.nodes[1].parent = 0;

        s.meshes.resize(1);
        scene::Primitive &primitive = s.meshes[0].primitives.emplace_back();
        primitive.topology = scene::Topology::Triangles;
        primitive.vertices.positions = { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } };
        primitive.vertices.normals = { { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f } };
        primitive.vertices.tangents = { { 1.0f, 0.0f, 0.0f, 1.0f },
                                        { 1.0f, 0.0f, 0.0f, 1.0f },
                                        { 1.0f, 0.0f, 0.0f, 1.0f } };
        primitive.vertices.uvs.resize(1);
        primitive.vertices.uvs[0].values = { { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 0.0f, 1.0f } };
        primitive.vertices.colors.resize(1);
        primitive.vertices.colors[0].values = { { 1.0f, 1.0f, 1.0f, 1.0f },
                                                { 1.0f, 1.0f, 1.0f, 1.0f },
                                                { 1.0f, 1.0f, 1.0f, 1.0f } };
        primitive.vertices.joints.resize(1);
        primitive.vertices.joints[0].joints = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        primitive.vertices.joints[0].weights = { { 1.0f, 0.0f, 0.0f, 0.0f },
                                                 { 1.0f, 0.0f, 0.0f, 0.0f },
                                                 { 1.0f, 0.0f, 0.0f, 0.0f } };
        primitive.vertices.source_position = { 0, 1, 2 };
        primitive.vertices.custom.resize(1);
        primitive.vertices.custom[0].name = "quality";
        primitive.vertices.custom[0].components = 1;
        primitive.vertices.custom[0].values = { 1.0f, 1.0f, 1.0f };
        primitive.faces.smoothing_groups = { 1 };
        scene::MorphShape &shape = primitive.targets.emplace_back().shapes.emplace_back();
        shape.positions = { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } };
        primitive.indices = { 0, 1, 2 };
        primitive.material = 0;
        primitive.variants.resize(1);
        primitive.variants[0].material = 0;
        primitive.variants[0].variants = { 0 };
        s.variants = { "default" };
        s.meshes[0].morph_weights = { 0.5f };
        s.cameras.resize(1);
        s.lights.resize(1);

        s.materials.resize(1);
        s.materials[0].base_color_texture.texture = 0;
        scene::Clearcoat clearcoat;
        clearcoat.texture.texture = 0;
        s.materials[0].clearcoat = clearcoat;

        s.textures.resize(1);
        s.textures[0].image = 0;
        s.textures[0].fallback = 1;
        s.textures[0].sampler = 0;
        s.samplers.resize(1);

        s.images.resize(2);
        s.images[0].format = scene::PixelFormat::RGBA8;
        s.images[0].levels.resize(1);
        s.images[0].levels[0].width = 2;
        s.images[0].levels[0].height = 2;
        s.images[0].levels[0].pixels.resize(16);
        s.images[0].source_channels = scene::SourceChannels::RGBA;

        s.skins.resize(1);
        s.skins[0].joints = { 1 };
        s.skins[0].inverse_bind_matrices.resize(1);
        s.skins[0].skeleton = 1;

        s.animations.resize(1);
        scene::Animation &animation = s.animations[0];
        animation.samplers.resize(3);
        animation.samplers[0].times = { 0.0, 1.0 };
        animation.samplers[0].values.resize(6);
        animation.samplers[0].components = 3;
        animation.samplers[0].interpolation = scene::Interpolation::Linear;
        animation.samplers[1].times = { 0.0, 1.0 };
        animation.samplers[1].values.resize(8);
        animation.samplers[1].components = 4;
        animation.samplers[2].times = { 0.0, 1.0 };
        animation.samplers[2].values.resize(2);
        animation.samplers[2].components = 1;
        animation.channels.resize(4);
        animation.channels[0].sampler = 0;
        animation.channels[0].node = 1;
        animation.channels[0].path = scene::AnimationPath::Translation;
        animation.channels[1].sampler = 1;
        animation.channels[1].node = 1;
        animation.channels[1].path = scene::AnimationPath::Rotation;
        animation.channels[2].sampler = 0;
        animation.channels[2].node = scene::NONE;
        animation.channels[2].path = scene::AnimationPath::Pointer;
        animation.channels[2].pointer = "/materials/0/emissiveFactor";
        animation.channels[3].sampler = 2;
        animation.channels[3].node = 0;
        animation.channels[3].path = scene::AnimationPath::Weights;

        s.image_based_lights.resize(1);
        s.image_based_lights[0].specular_images = { { 0, 0, 0, 0, 0, 0 } };

        return s;
    }

    void expect_error(const scene::Scene &s, const std::string &path)
    {
        const std::string result = scene::validate(s);
        if (!result.starts_with(path + ": "))
        {
            ASSERT_FAIL("expected \"" + path + "\", got \"" + result + "\"");
        }
    }

    struct TextureSlot
    {
        const char *suffix;
        void (*apply)(scene::Material &);
    };
} // namespace

TEST(validate, valid_and_empty_scenes_pass)
{
    ASSERT_TRUE(scene::validate(valid_scene()).empty());
    ASSERT_TRUE(scene::validate(scene::Scene{}).empty());
}

TEST(validate, default_scene_must_match_scenes)
{
    scene::Scene s = valid_scene();
    s.default_scene = 1;
    expect_error(s, "default_scene");

    s = valid_scene();
    s.default_scene = scene::NONE;
    expect_error(s, "default_scene");

    s = valid_scene();
    s.scenes.clear();
    expect_error(s, "default_scene");

    s.default_scene = scene::NONE;
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, scene_roots_are_checked)
{
    scene::Scene s = valid_scene();
    s.scenes[0].nodes[0] = 9;
    expect_error(s, "scenes[0].nodes[0]");

    s = valid_scene();
    s.scenes[0].nodes.push_back(1);
    expect_error(s, "scenes[0].nodes[1]");

    s = valid_scene();
    s.scenes[0].nodes = { 0, 0 };
    expect_error(s, "scenes[0].nodes[1]");

    s = valid_scene();
    s.scenes.push_back(scene::SceneRoot{});
    s.scenes[1].nodes = { 0 };
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.scenes[0].image_based_light = 3;
    expect_error(s, "scenes[0].image_based_light");
}

TEST(validate, node_references_are_checked)
{
    scene::Scene s = valid_scene();
    s.nodes[2].parent = 7;
    expect_error(s, "nodes[2].parent");

    s = valid_scene();
    s.nodes[2].mesh = 7;
    expect_error(s, "nodes[2].mesh");

    s = valid_scene();
    s.nodes[2].camera = 7;
    expect_error(s, "nodes[2].camera");

    s = valid_scene();
    s.nodes[2].light = 7;
    expect_error(s, "nodes[2].light");

    s = valid_scene();
    s.nodes[2].skin = 7;
    expect_error(s, "nodes[2].skin");

    s = valid_scene();
    s.nodes[2].children = { 7 };
    expect_error(s, "nodes[2].children[0]");
}

TEST(validate, node_transforms_must_be_finite)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();

    scene::Scene s = valid_scene();
    s.nodes[1].local.trs.translation.x = nan;
    expect_error(s, "nodes[1].local.trs.translation");

    s = valid_scene();
    s.nodes[1].local.trs.rotation.w = std::numeric_limits<double>::infinity();
    expect_error(s, "nodes[1].local.trs.rotation");

    s = valid_scene();
    s.nodes[1].local.trs.scale.z = nan;
    expect_error(s, "nodes[1].local.trs.scale");

    s = valid_scene();
    scene::dmat4 matrix;
    matrix.m[5] = nan;
    s.nodes[2].local.matrix = matrix;
    expect_error(s, "nodes[2].local.matrix");

    s = valid_scene();
    s.nodes[0].instances[0].translation.y = nan;
    expect_error(s, "nodes[0].instances[0]");
}

// Two groups that name the same level draw it once each. Chained, every layer doubles the nodes a
// frame draws, so a small file could ask for 2^40.
TEST(validate, shared_lod_levels_are_limited_by_the_nodes_they_draw)
{
    const auto chain = [](uint32_t layers)
    {
        scene::Scene s;
        const auto add = [&s](uint32_t parent)
        {
            const auto index = static_cast<uint32_t>(s.nodes.size());
            s.nodes.emplace_back();
            s.nodes.back().parent = parent;
            if (parent != scene::NONE)
            {
                s.nodes[parent].children.push_back(index);
            }
            return index;
        };
        uint32_t top = add(scene::NONE);
        s.scenes.push_back({ .nodes = { top } });
        s.default_scene = 0;
        for (uint32_t layer = 0; layer < layers; ++layer)
        {
            const uint32_t left = add(top);
            const uint32_t right = add(top);
            const uint32_t shared = add(scene::NONE);
            for (const uint32_t owner : { left, right })
            {
                s.nodes[owner].lod = scene::LodGroup{ .levels = { owner, shared }, .thresholds = { 1.0 } };
            }
            top = shared;
        }
        return s;
    };
    ASSERT_TRUE(scene::validate(chain(4)).empty());
    ASSERT_TRUE(scene::validate(chain(12)).empty());
    expect_error(chain(20), "nodes");
    expect_error(chain(2000), "nodes");
}

TEST(validate, lod_groups_are_checked)
{
    scene::LodGroup lod;
    lod.levels = { 0, 2 };
    lod.thresholds = { 10.0 };

    scene::Scene s = valid_scene();
    lod.levels = { 0, 9 };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.levels[1]");

    s = valid_scene();
    lod.levels = { 0, scene::NONE };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.levels[1]");

    s = valid_scene();
    lod.levels = { 0, 2 };
    lod.thresholds = { 1.0, 2.0 };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.thresholds");

    s = valid_scene();
    lod.thresholds = { std::numeric_limits<double>::quiet_NaN() };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.thresholds[0]");

    s = valid_scene();
    lod.thresholds = { -1.0 };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.thresholds[0]");

    s = valid_scene();
    lod.levels = { 0, 2, 0 };
    lod.thresholds = { 1.0, 2.0 };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.levels[2]");

    // The first level that repeats an earlier one is named, not the last.
    s = valid_scene();
    s.nodes.resize(4);
    lod.levels = { 0, 2, 3, 2, 0 };
    lod.thresholds = { 1.0, 2.0, 3.0, 4.0 };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.levels[3]");

    // Distances rise and coverage falls; equal neighbours are in order either way.
    s = valid_scene();
    s.nodes.resize(4);
    lod.levels = { 0, 2, 3 };
    lod.metric = scene::LodMetric::Distance;
    lod.thresholds = { 2.0, 1.0 };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.thresholds[1]");
    lod.metric = scene::LodMetric::ScreenCoverage;
    s.nodes[0].lod = lod;
    ASSERT_TRUE(scene::validate(s).empty());
    lod.thresholds = { 1.0, 2.0 };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.thresholds[1]");
    lod.metric = scene::LodMetric::Unspecified;
    lod.thresholds = { 1.0, 1.0 };
    s.nodes[0].lod = lod;
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.nodes.resize(5);
    lod.levels = { 0, 2, 3, 4 };
    lod.thresholds = { 1.0, 2.0, 1.5 };
    s.nodes[0].lod = lod;
    expect_error(s, "nodes[0].lod.thresholds[2]");

    s = valid_scene();
    lod.levels = { 0, 2 };
    lod.thresholds.clear();
    s.nodes[0].lod = lod;
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, parent_and_children_must_agree)
{
    scene::Scene s = valid_scene();
    s.nodes[1].parent = scene::NONE;
    expect_error(s, "nodes[0].children[0]");

    s = valid_scene();
    s.nodes[2].parent = 0;
    expect_error(s, "nodes[2].parent");

    s = valid_scene();
    s.nodes[0].children = { 1, 1 };
    expect_error(s, "nodes[0].children[1]");

    // Either listing is the duplicate; this walk reaches node 0's list first.
    s = valid_scene();
    s.nodes[2].children = { 1 };
    expect_error(s, "nodes[2].children[0]");
}

TEST(validate, cycles_are_rejected)
{
    scene::Scene s = valid_scene();
    s.nodes.resize(5);
    s.nodes[3].parent = 4;
    s.nodes[4].parent = 3;
    s.nodes[3].children = { 4 };
    s.nodes[4].children = { 3 };
    expect_error(s, "nodes[3].parent");

    s = valid_scene();
    s.nodes.resize(6);
    s.nodes[5].parent = 5;
    s.nodes[5].children = { 5 };
    expect_error(s, "nodes[5].parent");
}

TEST(validate, deep_hierarchy_validates_without_recursion)
{
    // A recursive walk overflows the stack here; a quadratic one takes too long.
    scene::Scene s;
    s.nodes.resize(200000);
    for (size_t i = 0; i + 1 < s.nodes.size(); ++i)
    {
        s.nodes[i].children = { static_cast<uint32_t>(i + 1) };
        s.nodes[i + 1].parent = static_cast<uint32_t>(i);
    }
    s.scenes.resize(1);
    s.scenes[0].nodes = { 0 };
    s.default_scene = 0;

    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, primitive_references_are_checked)
{
    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].material = 5;
    expect_error(s, "meshes[0].primitives[0].material");

    s = valid_scene();
    s.meshes[0].primitives[0].variants[0].material = 5;
    expect_error(s, "meshes[0].primitives[0].variants[0].material");

    s = valid_scene();
    s.meshes[0].primitives[0].variants[0].material = scene::NONE;
    expect_error(s, "meshes[0].primitives[0].variants[0].material");

    s = valid_scene();
    s.meshes[0].primitives[0].variants[0].variants[0] = 1;
    expect_error(s, "meshes[0].primitives[0].variants[0].variants[0]");
}

TEST(validate, every_material_texture_slot_is_checked)
{
    const TextureSlot slots[] = {
        { "base_color_texture", [](scene::Material &m) { m.base_color_texture.texture = 3; } },
        { "metallic_roughness_texture", [](scene::Material &m) { m.metallic_roughness_texture.texture = 3; } },
        { "roughness_texture", [](scene::Material &m) { m.roughness_texture.texture = 3; } },
        { "metallic_texture", [](scene::Material &m) { m.metallic_texture.texture = 3; } },
        { "normal_texture", [](scene::Material &m) { m.normal_texture.texture = 3; } },
        { "opacity_texture", [](scene::Material &m) { m.opacity_texture.texture = 3; } },
        { "bump_texture", [](scene::Material &m) { m.bump_texture.texture = 3; } },
        { "displacement_texture", [](scene::Material &m) { m.displacement_texture.texture = 3; } },
        { "occlusion_texture", [](scene::Material &m) { m.occlusion_texture.texture = 3; } },
        { "emissive_texture", [](scene::Material &m) { m.emissive_texture.texture = 3; } },
        { "lightmap_texture", [](scene::Material &m) { m.lightmap_texture.texture = 3; } },
        { "diffuse_roughness_texture", [](scene::Material &m) { m.diffuse_roughness_texture.texture = 3; } },
        { "clearcoat.texture",
          [](scene::Material &m)
          {
              m.clearcoat.emplace();
              m.clearcoat->texture.texture = 3;
          } },
        { "clearcoat.roughness_texture",
          [](scene::Material &m)
          {
              m.clearcoat.emplace();
              m.clearcoat->roughness_texture.texture = 3;
          } },
        { "clearcoat.normal_texture",
          [](scene::Material &m)
          {
              m.clearcoat.emplace();
              m.clearcoat->normal_texture.texture = 3;
          } },
        { "sheen.color_texture",
          [](scene::Material &m)
          {
              m.sheen.emplace();
              m.sheen->color_texture.texture = 3;
          } },
        { "sheen.roughness_texture",
          [](scene::Material &m)
          {
              m.sheen.emplace();
              m.sheen->roughness_texture.texture = 3;
          } },
        { "transmission.texture",
          [](scene::Material &m)
          {
              m.transmission.emplace();
              m.transmission->texture.texture = 3;
          } },
        { "volume.thickness_texture",
          [](scene::Material &m)
          {
              m.volume.emplace();
              m.volume->thickness_texture.texture = 3;
          } },
        { "specular.texture",
          [](scene::Material &m)
          {
              m.specular.emplace();
              m.specular->texture.texture = 3;
          } },
        { "specular.color_texture",
          [](scene::Material &m)
          {
              m.specular.emplace();
              m.specular->color_texture.texture = 3;
          } },
        { "iridescence.texture",
          [](scene::Material &m)
          {
              m.iridescence.emplace();
              m.iridescence->texture.texture = 3;
          } },
        { "iridescence.thickness_texture",
          [](scene::Material &m)
          {
              m.iridescence.emplace();
              m.iridescence->thickness_texture.texture = 3;
          } },
        { "anisotropy.texture",
          [](scene::Material &m)
          {
              m.anisotropy.emplace();
              m.anisotropy->texture.texture = 3;
          } },
        { "diffuse_transmission.texture",
          [](scene::Material &m)
          {
              m.diffuse_transmission.emplace();
              m.diffuse_transmission->texture.texture = 3;
          } },
        { "diffuse_transmission.color_texture",
          [](scene::Material &m)
          {
              m.diffuse_transmission.emplace();
              m.diffuse_transmission->color_texture.texture = 3;
          } },
        { "subsurface.texture",
          [](scene::Material &m)
          {
              m.subsurface.emplace();
              m.subsurface->texture.texture = 3;
          } },
        { "subsurface.color_texture",
          [](scene::Material &m)
          {
              m.subsurface.emplace();
              m.subsurface->color_texture.texture = 3;
          } },
        { "specular_glossiness.diffuse_texture",
          [](scene::Material &m)
          {
              m.specular_glossiness.emplace();
              m.specular_glossiness->diffuse_texture.texture = 3;
          } },
        { "specular_glossiness.specular_glossiness_texture",
          [](scene::Material &m)
          {
              m.specular_glossiness.emplace();
              m.specular_glossiness->specular_glossiness_texture.texture = 3;
          } },
        { "phong.ambient_texture",
          [](scene::Material &m)
          {
              m.phong.emplace();
              m.phong->ambient_texture.texture = 3;
          } },
        { "phong.diffuse_texture",
          [](scene::Material &m)
          {
              m.phong.emplace();
              m.phong->diffuse_texture.texture = 3;
          } },
        { "phong.specular_texture",
          [](scene::Material &m)
          {
              m.phong.emplace();
              m.phong->specular_texture.texture = 3;
          } },
        { "phong.shininess_texture",
          [](scene::Material &m)
          {
              m.phong.emplace();
              m.phong->shininess_texture.texture = 3;
          } },
        { "phong.reflection_texture",
          [](scene::Material &m)
          {
              m.phong.emplace();
              m.phong->reflection_texture.texture = 3;
          } },
    };

    for (const TextureSlot &slot : slots)
    {
        scene::Scene s = valid_scene();
        slot.apply(s.materials[0]);
        expect_error(s, std::string("materials[0].") + slot.suffix + ".texture");
    }

    scene::Scene s = valid_scene();
    scene::Material &m = s.materials[0];
    m.base_color_texture = scene::TextureRef{};
    m.clearcoat.emplace();
    m.sheen.emplace();
    m.transmission.emplace();
    m.volume.emplace();
    m.specular.emplace();
    m.iridescence.emplace();
    m.anisotropy.emplace();
    m.diffuse_transmission.emplace();
    m.subsurface.emplace();
    m.specular_glossiness.emplace();
    m.phong.emplace();
    ASSERT_TRUE(scene::validate(s).empty());
}

// A shading model reads its block, so the block must be there.
TEST(validate, shading_model_needs_its_block)
{
    scene::Scene s = valid_scene();
    s.materials[0].model = scene::ShadingModel::Phong;
    expect_error(s, "materials[0].model");
    s.materials[0].phong.emplace();
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.materials[0].model = scene::ShadingModel::SpecularGlossiness;
    expect_error(s, "materials[0].model");
    s.materials[0].specular_glossiness.emplace();
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, texture_references_are_checked)
{
    scene::Scene s = valid_scene();
    s.textures[0].image = 5;
    expect_error(s, "textures[0].image");

    s = valid_scene();
    s.textures[0].fallback = 5;
    expect_error(s, "textures[0].fallback");

    s = valid_scene();
    s.textures[0].sampler = 5;
    expect_error(s, "textures[0].sampler");

    s = valid_scene();
    s.textures[0].image = scene::NONE;
    s.textures[0].fallback = scene::NONE;
    s.textures[0].sampler = scene::NONE;
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, decoded_images_name_their_source_channels)
{
    scene::Scene s = valid_scene();
    s.images[0].source_channels = scene::SourceChannels::Unknown;
    expect_error(s, "images[0].source_channels");

    // Unknown marks an image no decoder read, which is valid.
    s.images[0].levels.clear();
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, decoded_images_must_match_their_size)
{
    scene::Scene s = valid_scene();
    s.images[0].levels[0].width = 0;
    expect_error(s, "images[0].levels[0]");

    s = valid_scene();
    s.images[0].levels[0].pixels.resize(15);
    expect_error(s, "images[0].levels[0]");

    s = valid_scene();
    s.images[0].format = scene::PixelFormat::RGBA16;
    expect_error(s, "images[0].levels[0]");

    s.images[0].levels[0].pixels.resize(32);
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.images[0].format = scene::PixelFormat::RGBA32F;
    s.images[0].levels[0].pixels.resize(64);
    ASSERT_TRUE(scene::validate(s).empty());

    // width * height * 4 is 2^64, which wraps to 0, the size of the empty pixels.
    s = valid_scene();
    s.images[0].levels[0].width = 0x80000000u;
    s.images[0].levels[0].height = 0x80000000u;
    s.images[0].levels[0].pixels.clear();
    expect_error(s, "images[0].levels[0]");

    s = valid_scene();
    s.images[0].levels[0].width = 4;
    s.images[0].levels[0].height = 1;
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, skins_are_checked)
{
    scene::Scene s = valid_scene();
    s.skins[0].joints[0] = 9;
    expect_error(s, "skins[0].joints[0]");

    s = valid_scene();
    s.skins[0].joints[0] = scene::NONE;
    expect_error(s, "skins[0].joints[0]");

    s = valid_scene();
    s.skins[0].inverse_bind_matrices.push_back(scene::dmat4{});
    expect_error(s, "skins[0].inverse_bind_matrices");

    s = valid_scene();
    s.skins[0].inverse_bind_matrices.clear();
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.skins[0].inverse_bind_matrices[0].m[0] = std::numeric_limits<double>::quiet_NaN();
    expect_error(s, "skins[0].inverse_bind_matrices[0]");

    s = valid_scene();
    s.skins[0].skeleton = 9;
    expect_error(s, "skins[0].skeleton");
}

TEST(validate, animation_samplers_are_checked)
{
    scene::Scene s = valid_scene();
    s.animations[0].samplers[0].components = 0;
    expect_error(s, "animations[0].samplers[0].components");

    s = valid_scene();
    s.animations[0].samplers[0].times = { 0.0, 0.0 };
    expect_error(s, "animations[0].samplers[0].times[1]");

    s = valid_scene();
    s.animations[0].samplers[0].times = { 1.0, 0.0 };
    expect_error(s, "animations[0].samplers[0].times[1]");

    s = valid_scene();
    s.animations[0].samplers[0].times[0] = std::numeric_limits<double>::quiet_NaN();
    expect_error(s, "animations[0].samplers[0].times[0]");

    s = valid_scene();
    s.animations[0].samplers[0].values[4] = std::numeric_limits<float>::quiet_NaN();
    expect_error(s, "animations[0].samplers[0].values[4]");

    s = valid_scene();
    s.animations[0].samplers[0].values[1] = -std::numeric_limits<float>::infinity();
    expect_error(s, "animations[0].samplers[0].values[1]");

    s = valid_scene();
    s.animations[0].samplers[0].values.resize(5);
    expect_error(s, "animations[0].samplers[0].values");

    s = valid_scene();
    s.animations[0].samplers[0].interpolation = scene::Interpolation::CubicSpline;
    expect_error(s, "animations[0].samplers[0].values");

    s.animations[0].samplers[0].values.resize(18);
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.animations[0].samplers[0].times.clear();
    s.animations[0].samplers[0].values.clear();
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, cameras_are_checked)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    scene::Scene s = valid_scene();
    for (const double yfov : { 0.0, std::numbers::pi, inf })
    {
        s.cameras[0].yfov = yfov;
        expect_error(s, "cameras[0].yfov");
    }

    s = valid_scene();
    s.cameras[0].aspect_ratio = -1.0;
    expect_error(s, "cameras[0].aspect_ratio");

    s = valid_scene();
    s.cameras[0].znear = 2.0;
    s.cameras[0].zfar = 1.0;
    expect_error(s, "cameras[0]");

    s = valid_scene();
    s.cameras[0].projection = scene::Projection::Orthographic;
    s.cameras[0].znear = 0.0;
    s.cameras[0].xmag = -2.0;
    expect_error(s, "cameras[0]");
    s.cameras[0].xmag = 2.0;
    ASSERT_TRUE(scene::validate(s).empty());
    s.cameras[0].ymag = 0.0;
    expect_error(s, "cameras[0]");
    s.cameras[0].ymag = inf;
    expect_error(s, "cameras[0]");
}

TEST(validate, image_based_light_intensity_is_checked)
{
    scene::Scene s = valid_scene();
    s.image_based_lights.resize(1);
    ASSERT_TRUE(scene::validate(s).empty());
    for (const float intensity : { -1.0f, std::numeric_limits<float>::infinity() })
    {
        s.image_based_lights[0].intensity = intensity;
        expect_error(s, "image_based_lights[0].intensity");
    }
}

TEST(validate, animation_playback_ranges_are_paired)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    scene::Scene s = valid_scene();
    s.animations[0].start = 0.0;
    s.animations[0].end = 2.0;
    ASSERT_TRUE(scene::validate(s).empty());

    s.animations[0].end = 0.0;
    ASSERT_TRUE(scene::validate(s).empty());

    s.animations[0].start = 1.0;
    expect_error(s, "animations[0].end");

    s.animations[0].end = nan;
    expect_error(s, "animations[0]");

    s.animations[0].start = nan;
    s.animations[0].end = 1.0;
    expect_error(s, "animations[0]");

    s.animations[0].start = -std::numeric_limits<double>::infinity();
    expect_error(s, "animations[0]");

    // An infinite end is in order after any start, so only the finiteness rule catches it.
    s.animations[0].start = 0.0;
    s.animations[0].end = std::numeric_limits<double>::infinity();
    expect_error(s, "animations[0]");
}

TEST(validate, animation_channels_are_checked)
{
    scene::Scene s = valid_scene();
    s.animations[0].channels[0].sampler = 5;
    expect_error(s, "animations[0].channels[0].sampler");

    s = valid_scene();
    s.animations[0].channels[0].sampler = scene::NONE;
    expect_error(s, "animations[0].channels[0].sampler");

    s = valid_scene();
    s.animations[0].channels[0].node = scene::NONE;
    expect_error(s, "animations[0].channels[0].node");

    s = valid_scene();
    s.animations[0].channels[0].node = 9;
    expect_error(s, "animations[0].channels[0].node");

    s = valid_scene();
    s.animations[0].channels[2].pointer.clear();
    expect_error(s, "animations[0].channels[2].pointer");

    s = valid_scene();
    s.animations[0].channels[2].node = 9;
    expect_error(s, "animations[0].channels[2].node");
}

TEST(validate, channel_component_counts_match_paths)
{
    scene::Scene s = valid_scene();
    s.animations[0].channels[0].path = scene::AnimationPath::Rotation;
    expect_error(s, "animations[0].channels[0].sampler");

    s = valid_scene();
    s.animations[0].channels[1].path = scene::AnimationPath::Scale;
    expect_error(s, "animations[0].channels[1].sampler");
}

TEST(validate, image_based_light_faces_are_checked)
{
    scene::Scene s = valid_scene();
    s.image_based_lights[0].specular_images[0][4] = 7;
    expect_error(s, "image_based_lights[0].specular_images[0][4]");

    s = valid_scene();
    s.image_based_lights[0].specular_images[0][0] = scene::NONE;
    expect_error(s, "image_based_lights[0].specular_images[0][0]");
}

TEST(validate, vertex_arrays_must_match_positions)
{
    const std::string P = "meshes[0].primitives[0]";

    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].vertices.normals.resize(2);
    expect_error(s, P + ".vertices.normals");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.tangents.resize(2);
    expect_error(s, P + ".vertices.tangents");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.tangent_uv_set = 1;
    expect_error(s, P + ".vertices.tangent_uv_set");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.uvs[0].values.resize(2);
    expect_error(s, P + ".vertices.uvs[0].values");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.colors[0].values.resize(2);
    expect_error(s, P + ".vertices.colors[0].values");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.joints[0].joints.resize(2);
    expect_error(s, P + ".vertices.joints[0].joints");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.joints[0].weights.resize(2);
    expect_error(s, P + ".vertices.joints[0].weights");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.source_position.resize(2);
    expect_error(s, P + ".vertices.source_position");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.normals.clear();
    s.meshes[0].primitives[0].vertices.tangents.clear();
    s.meshes[0].primitives[0].vertices.source_position.clear();
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, custom_attributes_are_sized_by_components)
{
    const std::string P = "meshes[0].primitives[0]";

    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].vertices.custom[0].components = 0;
    expect_error(s, P + ".vertices.custom[0].components");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.custom[0].values.resize(4);
    expect_error(s, P + ".vertices.custom[0].values");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.custom[0].components = 2;
    s.meshes[0].primitives[0].vertices.custom[0].values.resize(6);
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, vertex_data_must_be_finite)
{
    const std::string P = "meshes[0].primitives[0]";
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].vertices.positions[1].x = nan;
    expect_error(s, P + ".vertices.positions[1]");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.normals[0].y = inf;
    expect_error(s, P + ".vertices.normals[0]");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.tangents[0].w = nan;
    expect_error(s, P + ".vertices.tangents[0]");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.uvs[0].values[0].x = nan;
    expect_error(s, P + ".vertices.uvs[0].values[0]");

    s = valid_scene();
    s.meshes[0].origin.x = std::numeric_limits<double>::quiet_NaN();
    expect_error(s, "meshes[0].origin");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.colors[0].values[0].x = nan;
    // A NaN color does not break indexing.
    ASSERT_TRUE(scene::validate(s).empty());

    // A NaN weight poisons the vertex's weight sum, even beside a single joint.
    s = valid_scene();
    s.meshes[0].primitives[0].vertices.joints[0].weights[2].x = nan;
    expect_error(s, P + ".vertices.joints[0].weights[2]");

    s = valid_scene();
    s.meshes[0].morph_weights[0] = inf;
    expect_error(s, "meshes[0].morph_weights[0]");

    s = valid_scene();
    s.nodes[0].morph_weights = { nan };
    expect_error(s, "nodes[0].morph_weights[0]");

    // w is the bitangent's sign, so 0 or a scale of it would flatten or stretch normal maps.
    s = valid_scene();
    s.meshes[0].primitives[0].vertices.tangents[1].w = 0.0f;
    expect_error(s, P + ".vertices.tangents[1].w");
    s.meshes[0].primitives[0].vertices.tangents[1].w = 0.5f;
    expect_error(s, P + ".vertices.tangents[1].w");
    s.meshes[0].primitives[0].vertices.tangents[1].w = -1.0f;
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, indices_match_topology_and_vertex_count)
{
    const std::string P = "meshes[0].primitives[0]";

    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].indices = { 0, 1 };
    expect_error(s, P + ".indices");

    s = valid_scene();
    s.meshes[0].primitives[0].indices = { 0, 1, 3 };
    expect_error(s, P + ".indices[2]");

    s = valid_scene();
    s.meshes[0].primitives[0].indices.clear();
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.meshes[0].primitives[0].indices.clear();
    s.meshes[0].primitives[0].topology = scene::Topology::Points;
    s.meshes[0].primitives[0].faces.smoothing_groups.clear();
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.meshes[0].primitives[0].indices.clear();
    s.meshes[0].primitives[0].topology = scene::Topology::Lines;
    expect_error(s, P + ".indices");

    s = valid_scene();
    s.meshes[0].primitives[0].topology = scene::Topology::Lines;
    s.meshes[0].primitives[0].indices = { 0, 1, 1, 2 };
    s.meshes[0].primitives[0].faces.smoothing_groups.clear();
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, polygon_sizes_cover_the_triangles)
{
    const std::string P = "meshes[0].primitives[0]";
    const auto make_quad = []
    {
        scene::Scene s = valid_scene();
        scene::Primitive &primitive = s.meshes[0].primitives[0];
        primitive.vertices.positions.emplace_back(1.0f, 1.0f, 0.0f);
        primitive.vertices.normals.emplace_back(0.0f, 0.0f, 1.0f);
        primitive.vertices.tangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
        primitive.vertices.uvs[0].values.emplace_back(1.0f, 1.0f);
        primitive.vertices.colors[0].values.emplace_back(1.0f, 1.0f, 1.0f, 1.0f);
        primitive.vertices.joints[0].joints.push_back({ 0, 0, 0, 0 });
        primitive.vertices.joints[0].weights.emplace_back(1.0f, 0.0f, 0.0f, 0.0f);
        primitive.vertices.source_position.push_back(3);
        primitive.vertices.custom[0].values.push_back(1.0f);
        primitive.targets[0].shapes[0].positions.emplace_back(0.0f, 0.0f, 0.0f);
        primitive.indices = { 0, 1, 2, 0, 2, 3 };
        primitive.polygon_sizes = { 4 };
        return s;
    };

    scene::Scene s = make_quad();
    ASSERT_TRUE(scene::validate(s).empty());

    s = make_quad();
    s.meshes[0].primitives[0].faces.smoothing_groups = { 1, 2 };
    expect_error(s, P + ".faces.smoothing_groups");

    s = make_quad();
    s.meshes[0].primitives[0].polygon_sizes = { 3 };
    expect_error(s, P + ".polygon_sizes");

    s = make_quad();
    s.meshes[0].primitives[0].polygon_sizes = { 2 };
    expect_error(s, P + ".polygon_sizes[0]");

    s = make_quad();
    s.meshes[0].primitives[0].topology = scene::Topology::Lines;
    expect_error(s, P + ".polygon_sizes");
}

TEST(validate, face_arrays_count_elements)
{
    const std::string P = "meshes[0].primitives[0]";

    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].faces.smoothing_groups = { 1, 2 };
    expect_error(s, P + ".faces.smoothing_groups");

    s = valid_scene();
    s.meshes[0].primitives[0].faces.colors.resize(2);
    expect_error(s, P + ".faces.colors");

    s = valid_scene();
    s.meshes[0].primitives[0].faces.normals.resize(2);
    expect_error(s, P + ".faces.normals");
}

TEST(validate, splat_attributes_are_checked)
{
    const std::string C = "meshes[0].primitives[0].vertices.custom[0]";
    const auto with_splat = [](const char *name, uint32_t components, std::vector<float> values)
    {
        scene::Scene s = valid_scene();
        scene::CustomAttribute &attribute = s.meshes[0].primitives[0].vertices.custom[0];
        attribute.name = name;
        attribute.components = components;
        attribute.values = std::move(values);
        return s;
    };

    expect_error(with_splat("splat:opacity", 1, { 1.0f, 1.5f, 0.0f }), C + ".values[1]");
    expect_error(with_splat("splat:opacity", 1, { 1.0f, -0.5f, 0.0f }), C + ".values[1]");
    expect_error(
        with_splat("splat:opacity", 1, { 1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f }), C + ".values[1]"
    );
    expect_error(with_splat("splat:opacity", 3, std::vector<float>(9, 0.5f)), C + ".components");

    expect_error(
        with_splat("splat:scale", 3, { 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 0.0f }), C + ".values[4]"
    );

    std::vector<float> rotations = { 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f, 0.6f, 0.0f, 0.8f };
    ASSERT_TRUE(scene::validate(with_splat("splat:rotation", 4, rotations)).empty());
    rotations[8] = 0.1f;
    expect_error(with_splat("splat:rotation", 4, rotations), C + ".values[8]");
    // The length may stray 1e-4 from 1.
    rotations[8] = 0.0f;
    rotations[11] = 0.8001f;
    ASSERT_TRUE(scene::validate(with_splat("splat:rotation", 4, rotations)).empty());
    rotations[11] = 0.80015f;
    expect_error(with_splat("splat:rotation", 4, rotations), C + ".values[8]");

    expect_error(with_splat("splat:sh", 6, std::vector<float>(18, 0.0f)), C + ".components");
    std::vector<float> sh(27, 0.0f);
    ASSERT_TRUE(scene::validate(with_splat("splat:sh", 9, sh)).empty());
    sh[20] = std::numeric_limits<float>::infinity();
    expect_error(with_splat("splat:sh", 9, sh), C + ".values[20]");
}

TEST(validate, morph_shapes_are_checked)
{
    const std::string P = "meshes[0].primitives[0]";
    const std::string S = P + ".targets[0].shapes[0]";

    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].positions.resize(2);
    expect_error(s, S + ".positions");

    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].vertices = { 5 };
    expect_error(s, S + ".vertices[0]");

    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].vertices = { 1 };
    s.meshes[0].primitives[0].targets[0].shapes[0].positions = { { 0.0f, 0.0f, 0.0f } };
    ASSERT_TRUE(scene::validate(s).empty());

    s.meshes[0].primitives[0].targets[0].shapes[0].positions.emplace_back(0.0f, 0.0f, 0.0f);
    expect_error(s, S + ".positions");

    s.meshes[0].primitives[0].targets[0].shapes[0].vertices = { 1, 1 };
    expect_error(s, S + ".vertices[1]");

    s.meshes[0].primitives[0].targets[0].shapes[0].vertices = { 2, 1 };
    expect_error(s, S + ".vertices[1]");

    s.meshes[0].primitives[0].targets[0].shapes[0].vertices = { 1, 2 };
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].positions[0].x = std::numeric_limits<float>::quiet_NaN();
    expect_error(s, S + ".positions[0]");

    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].uvs.resize(2);
    expect_error(s, S + ".uvs");

    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].uvs.resize(1);
    s.meshes[0].primitives[0].targets[0].shapes[0].uvs[0] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };
    expect_error(s, S + ".uvs[0]");

    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].colors.resize(2);
    expect_error(s, S + ".colors");
}

TEST(validate, morph_targets_are_checked)
{
    const std::string P = "meshes[0].primitives[0]";

    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes.clear();
    expect_error(s, P + ".targets[0].shapes");

    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes.resize(2);
    s.meshes[0].primitives[0].targets[0].shapes[1].weight = 0.5f;
    expect_error(s, P + ".targets[0].shapes[1].weight");

    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].weight = std::numeric_limits<float>::quiet_NaN();
    expect_error(s, P + ".targets[0].shapes[0].weight");

    // Weight 0 is the base shape itself; a shape there would make the target undefined.
    s = valid_scene();
    s.meshes[0].primitives[0].targets[0].shapes[0].weight = 0.0f;
    expect_error(s, P + ".targets[0].shapes[0].weight");

    s = valid_scene();
    s.meshes[0].primitives.push_back(s.meshes[0].primitives[0]);
    s.meshes[0].primitives[1].targets.clear();
    expect_error(s, "meshes[0].primitives[1].targets");

    s = valid_scene();
    s.meshes[0].morph_weights = { 0.5f, 0.5f };
    expect_error(s, "meshes[0].morph_weights");

    s = valid_scene();
    s.meshes[0].morph_weights.clear();
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, node_morph_weights_match_the_mesh)
{
    scene::Scene s = valid_scene();
    s.nodes[0].morph_weights = { 1.0f, 1.0f };
    expect_error(s, "nodes[0].morph_weights");

    s = valid_scene();
    s.nodes[0].morph_weights = { 1.0f };
    ASSERT_TRUE(scene::validate(s).empty());

    s = valid_scene();
    s.nodes[2].morph_weights = { 1.0f };
    expect_error(s, "nodes[2].morph_weights");
}

TEST(validate, joint_indices_fit_every_binding_skin)
{
    const std::string P = "meshes[0].primitives[0]";

    scene::Scene s = valid_scene();
    s.meshes[0].primitives[0].vertices.joints[0].joints[2][0] = 1;
    expect_error(s, P + ".vertices.joints[0].joints[2]");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.joints[0].joints[2][0] = 1;
    s.skins[0].joints = { 1, 2 };
    s.skins[0].inverse_bind_matrices.resize(2);
    ASSERT_TRUE(scene::validate(s).empty());

    // A joint without weight moves nothing, and exporters leave any number there.
    s = valid_scene();
    s.meshes[0].primitives[0].vertices.joints[0].joints[2][3] = 9;
    ASSERT_TRUE(scene::validate(s).empty());
    s.meshes[0].primitives[0].vertices.joints[0].weights[2].w = 0.5f;
    expect_error(s, P + ".vertices.joints[0].joints[2]");

    s = valid_scene();
    s.meshes[0].primitives[0].vertices.joints[0].joints[2][0] = 1;
    s.nodes[0].skin = scene::NONE;
    ASSERT_TRUE(scene::validate(s).empty());

    // A mesh shared by two nodes is checked against each node's skin, so the one-joint skin fails
    // even though the other has two.
    s = valid_scene();
    s.meshes[0].primitives[0].vertices.joints[0].joints[2][0] = 1;
    s.skins[0].joints = { 1, 2 };
    s.skins[0].inverse_bind_matrices.resize(2);
    s.skins.push_back(scene::Skin{});
    s.skins[1].joints = { 1 };
    s.skins[1].inverse_bind_matrices.resize(1);
    s.nodes[2].mesh = 0;
    s.nodes[2].skin = 1;
    expect_error(s, P + ".vertices.joints[0].joints[2]");
}

// Blended skinning reads each vertex's dual-quaternion share, so the attribute must be there.
TEST(validate, blended_skins_need_the_dual_quaternion_share)
{
    scene::Scene s = valid_scene();
    s.skins[0].method = scene::SkinningMethod::Blended;
    expect_error(s, "meshes[0].primitives[0].vertices.custom");

    // The share is one number per vertex; two components are no share.
    scene::CustomAttribute share;
    share.name = "skin:dq_weight";
    share.components = 2;
    share.values = { 0.0f, 0.0f, 0.5f, 0.5f, 1.0f, 1.0f };
    s.meshes[0].primitives[0].vertices.custom.push_back(share);
    expect_error(s, "meshes[0].primitives[0].vertices.custom");

    share.components = 1;
    share.values = { 0.0f, 0.5f, 1.0f };
    s.meshes[0].primitives[0].vertices.custom.back() = share;
    ASSERT_TRUE(scene::validate(s).empty());

    // Every skinned primitive of the mesh needs its own share.
    scene::Primitive unshared = s.meshes[0].primitives[0];
    unshared.vertices.custom.pop_back();
    s.meshes[0].primitives.push_back(unshared);
    expect_error(s, "meshes[0].primitives[1].vertices.custom");
}

TEST(validate, weights_channel_matches_the_target_count)
{
    scene::Scene s = valid_scene();
    s.animations[0].samplers[2].components = 2;
    s.animations[0].samplers[2].values.resize(4);
    expect_error(s, "animations[0].channels[3].sampler");

    s = valid_scene();
    s.animations[0].channels[3].node = 2;
    expect_error(s, "animations[0].channels[3].path");
}

TEST(validate, lod_level_may_not_be_an_ancestor)
{
    scene::Scene s = valid_scene();
    scene::LodGroup lod;
    lod.levels = { 1, 0 };
    s.nodes[1].lod = lod;
    expect_error(s, "nodes[1].lod.levels[1]");

    // Two groups naming each other: drawing either reaches the other's group again.
    s = valid_scene();
    s.nodes[0].lod.reset();
    lod.levels = { 2 };
    s.nodes[0].lod = lod;
    lod.levels = { 0 };
    s.nodes[2].lod = lod;
    expect_error(s, "nodes[2].lod.levels[0]");

    s = valid_scene();
    scene::LodGroup culled = s.nodes[0].lod.value_or(scene::LodGroup{});
    culled.cull = std::numeric_limits<double>::infinity();
    s.nodes[0].lod = culled;
    expect_error(s, "nodes[0].lod.cull");

    culled.cull = 0.01;
    s.nodes[0].lod = culled;
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, matrix_nodes_take_no_transform_channels)
{
    scene::Scene s = valid_scene();
    s.nodes[1].local.matrix = scene::dmat4{};
    expect_error(s, "animations[0].channels[0].path");

    // A weights channel does not touch the node's transform.
    s = valid_scene();
    s.nodes[0].local.matrix = scene::dmat4{};
    ASSERT_TRUE(scene::validate(s).empty());
}

TEST(validate, pointers_need_a_target_and_its_components)
{
    const auto pointer_scene = [](const std::string &pointer, uint32_t components)
    {
        scene::Scene s = valid_scene();
        scene::Animation &animation = s.animations[0];
        scene::AnimationSampler &sampler = animation.samplers.emplace_back();
        sampler.times = { 0.0, 1.0 };
        sampler.components = components;
        sampler.values.assign(2 * size_t{ components }, 0.0f);
        scene::AnimationChannel &channel = animation.channels[0];
        channel.sampler = static_cast<uint32_t>(animation.samplers.size() - 1);
        channel.path = scene::AnimationPath::Pointer;
        channel.node = scene::NONE;
        channel.pointer = pointer;
        return s;
    };

    scene::Scene s = pointer_scene("/nodes/1/rotation", 4);
    ASSERT_TRUE(scene::validate(s).empty());
    s.nodes[1].local.matrix = scene::dmat4{};
    expect_error(s, "animations[0].channels[0].pointer");

    s = pointer_scene("/nodes/1/rotation", 3);
    expect_error(s, "animations[0].channels[0].sampler");

    ASSERT_TRUE(scene::validate(pointer_scene("/materials/0/emissiveFactor", 3)).empty());
    expect_error(pointer_scene("/materials/0/emissiveFactor", 4), "animations[0].channels[0].sampler");
    expect_error(pointer_scene("/materials/0/doubleSided", 1), "animations[0].channels[0].pointer");

    s = pointer_scene("/nodes/9/scale", 3);
    expect_error(s, "animations[0].channels[0].pointer");

    s = pointer_scene("/nodes/99999999999/scale", 3);
    expect_error(s, "animations[0].channels[0].pointer");

    s = pointer_scene("/nodes/01/rotation", 4);
    expect_error(s, "animations[0].channels[0].pointer");

    // A pointer alone may move the translation of a matrix.
    s = pointer_scene("/nodes/1/translation", 3);
    s.nodes[1].local.matrix = scene::dmat4{};
    s.animations[0].channels.resize(1);
    ASSERT_TRUE(scene::validate(s).empty());

    // The mesh of node 0 has one morph target, node 1 no mesh.
    ASSERT_TRUE(scene::validate(pointer_scene("/nodes/0/weights/0", 1)).empty());
    expect_error(pointer_scene("/nodes/0/weights/0", 2), "animations[0].channels[0].sampler");
    expect_error(pointer_scene("/nodes/0/weights/1", 1), "animations[0].channels[0].pointer");
    expect_error(pointer_scene("/nodes/1/weights", 1), "animations[0].channels[0].pointer");
}

TEST(validate, texture_transforms_must_be_finite)
{
    scene::Scene s = valid_scene();
    scene::UvTransform transform;
    transform.rotation = std::numeric_limits<float>::quiet_NaN();
    scene::Clearcoat clearcoat = s.materials[0].clearcoat.value_or(scene::Clearcoat{});
    clearcoat.texture.transform = transform;
    s.materials[0].clearcoat = clearcoat;
    expect_error(s, "materials[0].clearcoat.texture.transform");
}
