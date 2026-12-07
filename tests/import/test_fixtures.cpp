// The committed scene fixtures (tests/fixtures, listed in tests/scenes/manifest.txt) still load
// and still hold what the parity and performance scenes use them for.

#include "tests/test.h"
#include "src/import/import.h"
#include "src/math/linalg.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace
{
    scene::Scene load(const std::string &name)
    {
        const std::string path = "tests/fixtures/" + name;
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import_scene(\"" + path + "\") failed: " + result.error);
        }
        return std::move(result.scene);
    }

    size_t triangles(const scene::Primitive &primitive)
    {
        const size_t corners =
            primitive.indices.empty() ? primitive.vertices.positions.size() : primitive.indices.size();
        return corners / 3;
    }
} // namespace

TEST(fixtures, blend_stack_has_64_blended_quads)
{
    const scene::Scene s = load("blend_stack.gltf");
    ASSERT_EQ(s.materials.size(), size_t{ 8 });
    for (const scene::Material &m : s.materials)
    {
        ASSERT_TRUE(m.alpha_mode == scene::AlphaMode::Blend);
    }
    size_t quads = 0;
    for (const scene::Mesh &mesh : s.meshes)
    {
        for (const scene::Primitive &p : mesh.primitives)
        {
            quads += triangles(p) / 2;
        }
    }
    ASSERT_EQ(quads, size_t{ 64 });
}

TEST(fixtures, points_ply_is_a_colored_point_cloud)
{
    const scene::Scene s = load("points.ply");
    ASSERT_EQ(s.meshes.size(), size_t{ 1 });
    ASSERT_EQ(s.meshes[0].primitives.size(), size_t{ 1 });
    const scene::Primitive &p = s.meshes[0].primitives[0];
    ASSERT_TRUE(p.topology == scene::Topology::Points);
    ASSERT_EQ(p.vertices.positions.size(), size_t{ 2000 });
    ASSERT_EQ(p.vertices.colors.size(), size_t{ 1 });
}

// The roof ridge and chimney top are the only geometry above z = 1.5, so the file is Z-up only
// while they stay there.
TEST(fixtures, z_up_stl_points_its_roof_along_z)
{
    const scene::Scene s = load("z_up.stl");
    size_t count = 0;
    float top = -1.0f;
    for (const scene::Mesh &mesh : s.meshes)
    {
        for (const scene::Primitive &p : mesh.primitives)
        {
            count += triangles(p);
            for (const vec3 &v : p.vertices.positions)
            {
                top = std::max(top, v.z);
            }
        }
    }
    ASSERT_EQ(count, size_t{ 30 });
    ASSERT_NEAR(top, 1.9f, 1e-6f);
}

TEST(fixtures, bump_dome_keeps_its_bump_map)
{
    const scene::Scene s = load("bump_dome.obj");
    ASSERT_EQ(s.materials.size(), size_t{ 1 });
    ASSERT_TRUE(s.materials[0].bump_texture.valid());
}

TEST(fixtures, ibl_gltf_stores_an_environment)
{
    const scene::Scene s = load("ibl.gltf");
    ASSERT_EQ(s.image_based_lights.size(), size_t{ 1 });
    ASSERT_EQ(s.scenes[s.default_scene].image_based_light, uint32_t{ 0 });
    const scene::ImageBasedLight &light = s.image_based_lights[0];
    ASSERT_EQ(light.specular_images.size(), size_t{ 4 });
    ASSERT_TRUE(light.irradiance_coefficients[0].x > 0.0f);
}

// 75 degrees is past what one shadow map frustum covers.
TEST(fixtures, spot_wide_is_a_wide_shadowing_spot)
{
    const scene::Scene s = load("spot_wide.gltf");
    ASSERT_EQ(s.lights.size(), size_t{ 1 });
    ASSERT_TRUE(s.lights[0].type == scene::LightType::Spot);
    ASSERT_NEAR(s.lights[0].outer_cone, 1.308997f, 1e-5f);
    ASSERT_TRUE(s.lights[0].casts_shadows);
}
