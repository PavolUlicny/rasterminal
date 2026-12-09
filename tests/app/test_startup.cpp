#include "tests/test.h"
#include "src/app/terminal/startup.h"
#include "src/prep/environment.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace
{
    // A triangle with every stream preparation fills, deformed by a morph target, a joint set,
    // both or neither.
    prep::PreparedPrimitive full_primitive(bool morphed, bool skinned)
    {
        prep::PreparedPrimitive p;
        p.positions = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } };
        p.vertex_count = 3;
        p.normals.assign(3, { 0, 0, 1 });
        p.tangents.assign(3, { 1, 0, 0, 1 });
        p.uvs = { { { 0, 0 }, { 1, 0 }, { 0, 1 } } };
        p.colors.assign(3, {});
        p.indices = { 0, 1, 2 };
        p.edge_masks = { 7 };
        p.edges = { 0, 1, 1, 2, 2, 0 };
        p.bounds.radius = 1.0f;
        p.material = 1;
        p.variant_materials = { 0 };
        p.source_primitive = 2;
        if (morphed)
        {
            p.targets.emplace_back();
            p.targets[0].shapes.emplace_back();
            p.targets[0].shapes[0].positions.assign(3, { 0, 0, 1 });
        }
        if (skinned)
        {
            p.joints.emplace_back();
            p.joints[0].joints.assign(3, { 0, 0, 0, 0 });
            p.joints[0].weights.assign(3, { 1, 0, 0, 0 });
        }
        return p;
    }

    prep::PreparedScene uploaded_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.emplace_back();
        scene.meshes[0].primitives = { full_primitive(false, false), full_primitive(true, false),
                                       full_primitive(false, true), full_primitive(true, true) };
        scene.meshes[0].morph_weights = { 0.5f };
        scene.materials.resize(2);
        scene.layer_table = { 1, 2, 3 };
        scene.images.resize(1);
        scene.images[0].texels.assign(64, 1);
        scene.samplers.resize(1);
        scene.textures.resize(1);
        scene.environments.resize(1);
        scene.environments[0].specular.levels.push_back({ 1, 1, 0 });
        scene.environments[0].specular.texels.assign(48, 1);
        scene.environments[0].background.levels.push_back({ 2, 1, 0 });
        scene.environments[0].background.texels.assign(16, 1);
        scene.environments[0].intensity = 2.0f;
        scene.brdf_table = prep::brdf_table(nullptr);
        scene.metadata.nodes.resize(1);
        scene.notes = { "note" };
        return scene;
    }
} // namespace

// PLAN 4.2 startup step 4: after a GPU upload the scene keeps what frame reads every frame and
// nothing else the GPU backend copied.
TEST(startup, drop_after_gpu_upload_keeps_what_frame_reads)
{
    prep::PreparedScene scene = uploaded_scene();
    const std::vector<prep::PreparedPrimitive> &primitives = scene.meshes[0].primitives;

    app::drop_uploaded(scene, render::BackendKind::Gpu);

    for (size_t i = 0; i < primitives.size(); ++i)
    {
        const prep::PreparedPrimitive &p = primitives[i];
        // Frame deforms the positions, normals and tangents of primitives with targets or joints.
        const size_t deformed = i == 0 ? 0 : 3;
        ASSERT_EQ(p.vertex_count, size_t{ 3 });
        // Capacity, not size: a cleared vector that keeps its buffer frees nothing.
        ASSERT_EQ(p.positions.capacity(), deformed);
        ASSERT_EQ(p.normals.capacity(), deformed);
        ASSERT_EQ(p.tangents.capacity(), deformed);
        ASSERT_EQ(p.uvs.capacity(), size_t{ 0 });
        ASSERT_EQ(p.colors.capacity(), size_t{ 0 });
        ASSERT_EQ(p.indices.capacity(), size_t{ 0 });
        ASSERT_EQ(p.edge_masks.capacity(), size_t{ 0 });
        ASSERT_EQ(p.edges.capacity(), size_t{ 0 });
        ASSERT_EQ(p.targets.size(), i % 2 == 1 ? size_t{ 1 } : size_t{ 0 });
        ASSERT_EQ(p.joints.size(), i >= 2 ? size_t{ 1 } : size_t{ 0 });
        ASSERT_NEAR(p.bounds.radius, 1.0, 0.0);
        ASSERT_EQ(p.material, 1u);
        ASSERT_EQ(p.variant_materials.size(), size_t{ 1 });
        ASSERT_EQ(p.source_primitive, 2u);
    }
    ASSERT_EQ(scene.meshes[0].morph_weights.size(), size_t{ 1 });
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    ASSERT_EQ(scene.layer_table.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.images.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.samplers.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.textures.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.environments.size(), size_t{ 1 });
    ASSERT_EQ(scene.environments[0].specular.texels.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.environments[0].background.texels.capacity(), size_t{ 0 });
    // Which environment has a background, and its intensity, stay for frame and the background.
    ASSERT_EQ(scene.environments[0].background.levels.size(), size_t{ 1 });
    ASSERT_NEAR(scene.environments[0].intensity, 2.0, 0.0);
    ASSERT_TRUE(scene.brdf_table == nullptr);
    ASSERT_EQ(scene.metadata.nodes.size(), size_t{ 1 });
    ASSERT_EQ(scene.notes.size(), size_t{ 1 });
    ASSERT_TRUE(scene.upload_data_dropped);
}

// The CPU backend renders from the scene in place, so only the specular cubes it converted at
// upload go.
TEST(startup, drop_after_cpu_upload_keeps_what_the_cpu_backend_renders_from)
{
    prep::PreparedScene scene = uploaded_scene();
    const prep::PreparedScene before = uploaded_scene();

    app::drop_uploaded(scene, render::BackendKind::Cpu);

    const std::vector<prep::PreparedPrimitive> &primitives = scene.meshes[0].primitives;
    for (size_t i = 0; i < primitives.size(); ++i)
    {
        const prep::PreparedPrimitive &p = primitives[i];
        const prep::PreparedPrimitive &q = before.meshes[0].primitives[i];
        ASSERT_EQ(p.positions.size(), q.positions.size());
        ASSERT_EQ(p.normals.size(), q.normals.size());
        ASSERT_EQ(p.tangents.size(), q.tangents.size());
        ASSERT_EQ(p.uvs.size(), q.uvs.size());
        ASSERT_EQ(p.colors.size(), q.colors.size());
        ASSERT_EQ(p.indices.size(), q.indices.size());
        ASSERT_EQ(p.edges.size(), q.edges.size());
    }
    ASSERT_EQ(scene.layer_table.size(), before.layer_table.size());
    ASSERT_EQ(scene.images[0].texels.size(), before.images[0].texels.size());
    ASSERT_EQ(scene.samplers.size(), size_t{ 1 });
    ASSERT_EQ(scene.textures.size(), size_t{ 1 });
    ASSERT_EQ(scene.environments[0].specular.texels.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.environments[0].specular.levels.size(), size_t{ 1 });
    ASSERT_EQ(scene.environments[0].background.texels.size(), size_t{ 16 });
    ASSERT_TRUE(scene.brdf_table != nullptr);
    ASSERT_TRUE(scene.upload_data_dropped);
}
