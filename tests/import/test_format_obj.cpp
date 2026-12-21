#include "tests/inline_bmp.h"
#include "tests/loader_util.h"
#include "tests/test.h"

#include "src/import/import.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/platform/path.h"
#include "src/platform/thread_pool.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace
{
    scene::Scene import_scene_or_fail(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import_scene(\"" + path + "\") failed: " + result.error);
        }
        return std::move(result.scene);
    }

    std::string image_uri(const scene::Scene &scene, const scene::TextureRef &ref)
    {
        ASSERT_TRUE(ref.texture < scene.textures.size());
        const scene::Texture &texture = scene.textures[ref.texture];
        ASSERT_TRUE(texture.image < scene.images.size());
        return scene.images[texture.image].uri;
    }

    const scene::Material &only_material(const scene::Scene &scene)
    {
        ASSERT_EQ(scene.materials.size(), size_t{ 1 });
        return scene.materials[0];
    }

    double primitive_area(const scene::Primitive &primitive)
    {
        double total = 0.0;
        for (size_t i = 0; i + 2 < primitive.indices.size(); i += 3)
        {
            const vec3 &a = primitive.vertices.positions[primitive.indices[i]];
            const vec3 &b = primitive.vertices.positions[primitive.indices[i + 1]];
            const vec3 &c = primitive.vertices.positions[primitive.indices[i + 2]];
            total += 0.5 * static_cast<double>(cross(b - a, c - a).length());
        }
        return total;
    }
} // namespace

TEST(obj_scene, objects_become_named_primitives_of_one_mesh)
{
    // OBJ smoothing groups span objects, and the bake generates normals per mesh, so the
    // whole file is one mesh and each object keeps its name on its primitives.
    TmpFile obj(
        tmp_path("obj_scene_nodes.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                         "o a\nf 1 2 3\n"
                                         "o b\nf 1 2 3\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.default_scene, uint32_t{ 0 });
    ASSERT_EQ(scene.scenes.size(), size_t{ 1 });
    ASSERT_EQ(scene.scenes[0].nodes.size(), size_t{ 1 });
    ASSERT_EQ(scene.nodes.size(), size_t{ 1 });
    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    ASSERT_EQ(scene.nodes[0].mesh, uint32_t{ 0 });
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 2 });
    ASSERT_TRUE(scene.meshes[0].primitives[0].name == "a");
    ASSERT_TRUE(scene.meshes[0].primitives[1].name == "b");
    ASSERT_TRUE(scene.source.format == "Wavefront OBJ");
}

TEST(obj_scene, polygons_triangulate_and_keep_sizes)
{
    TmpFile obj(
        tmp_path("obj_scene_polygons.obj"), "v 0 0 0\nv 1 0 0\nv 2 1 0\nv 1 2 0\nv 0 1 0\n"
                                            "v 3 0 0\nv 4 0 0\nv 3 1 0\n"
                                            "f 1 2 3 4 5\n"
                                            "f 6 7 8\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 1 });
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
    ASSERT_EQ(primitive.polygon_sizes.size(), size_t{ 2 });
    ASSERT_EQ(primitive.polygon_sizes[0], uint32_t{ 5 });
    ASSERT_EQ(primitive.polygon_sizes[1], uint32_t{ 3 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 12 });
    ASSERT_EQ(primitive.indices[9], uint32_t{ 5 });
    ASSERT_EQ(primitive.indices[10], uint32_t{ 6 });
    ASSERT_EQ(primitive.indices[11], uint32_t{ 7 });
    ASSERT_NEAR(primitive_area(primitive), 3.0, 1e-5);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 8 });
}

TEST(obj_scene, concave_polygon_area)
{
    TmpFile obj(
        tmp_path("obj_scene_concave.obj"), "v 0 0 0\nv 2 0 0\nv 2 1 0\nv 1 1 0\nv 1 2 0\nv 0 2 0\n"
                                           "f 1 2 3 4 5 6\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.polygon_sizes.size(), size_t{ 1 });
    ASSERT_EQ(primitive.polygon_sizes[0], uint32_t{ 6 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 12 });
    ASSERT_NEAR(primitive_area(primitive), 3.0, 1e-5);
}

TEST(obj_scene, primitives_split_by_material)
{
    TmpFile mtl(
        tmp_path("obj_scene_split.mtl"), "newmtl A\nKd 1 0 0\n"
                                         "newmtl B\nKd 0 0 1\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_split.obj"), "mtllib obj_scene_split.mtl\n"
                                         "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nv 1 1 0\n"
                                         "usemtl A\nf 1 2 3\n"
                                         "usemtl B\nf 1 2 4\n"
                                         "usemtl off\nf 1 2 5\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 3 });
    ASSERT_EQ(scene.meshes[0].primitives[0].material, uint32_t{ 0 });
    ASSERT_EQ(scene.meshes[0].primitives[1].material, uint32_t{ 1 });
    ASSERT_EQ(scene.meshes[0].primitives[2].material, scene::NONE);
    for (const scene::Primitive &primitive : scene.meshes[0].primitives)
    {
        ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
        ASSERT_EQ(primitive.indices.size(), size_t{ 3 });
    }
}

TEST(obj_scene, lines_and_points)
{
    TmpFile obj(
        tmp_path("obj_scene_lines.obj"), "v 0 0 0\nv 1 0 0\nv 2 0 0\n"
                                         "l 1 2 3\n"
                                         "p 1 2\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 2 });
    const scene::Primitive &lines = scene.meshes[0].primitives[0];
    ASSERT_EQ(lines.topology, scene::Topology::Lines);
    ASSERT_EQ(lines.indices.size(), size_t{ 4 });
    ASSERT_EQ(lines.indices[0], uint32_t{ 0 });
    ASSERT_EQ(lines.indices[1], uint32_t{ 1 });
    ASSERT_EQ(lines.indices[2], uint32_t{ 1 });
    ASSERT_EQ(lines.indices[3], uint32_t{ 2 });

    const scene::Primitive &points = scene.meshes[0].primitives[1];
    ASSERT_EQ(points.topology, scene::Topology::Points);
    ASSERT_EQ(points.indices.size(), size_t{ 2 });
    ASSERT_EQ(points.indices[0], uint32_t{ 0 });
    ASSERT_EQ(points.indices[1], uint32_t{ 1 });
}

TEST(obj_scene, vertices_dedupe_by_index_tuple_and_keep_source_points)
{
    TmpFile obj(
        tmp_path("obj_scene_dedupe.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                          "vt 0 0\nvt 1 0\nvt 0 1\nvt 0.5 0.5\n"
                                          "f 1/1 2/2 3/3\n"
                                          "f 1/4 3/3 2/2\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 4 });
    ASSERT_EQ(primitive.vertices.source_position.size(), size_t{ 4 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 6 });
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });

    const scene::dvec3 &origin = scene.meshes[0].origin;
    size_t origin_vertices = 0;
    for (size_t i = 0; i < primitive.vertices.positions.size(); i++)
    {
        const vec3 &position = primitive.vertices.positions[i];
        if (static_cast<double>(position.x) + origin.x == 0.0 && static_cast<double>(position.y) + origin.y == 0.0 &&
            static_cast<double>(position.z) + origin.z == 0.0)
        {
            origin_vertices++;
            ASSERT_EQ(primitive.vertices.source_position[i], uint32_t{ 0 });
            const vec2 &uv = primitive.vertices.uvs[0].values[i];
            const bool first_seam = uv.x == 0.0f && uv.y == 0.0f;
            const bool second_seam = uv.x == 0.5f && uv.y == 0.5f;
            ASSERT_TRUE(first_seam || second_seam);
        }
    }
    ASSERT_EQ(origin_vertices, size_t{ 2 });
}

TEST(obj_scene, smoothing_groups_and_colors)
{
    TmpFile grouped(
        tmp_path("obj_scene_smoothing.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
                                             "s 1\nf 1 2 3\n"
                                             "s off\nf 2 4 3\n"
    );
    const scene::Scene groups_scene = import_scene_or_fail(grouped.path);
    const scene::Primitive &groups = groups_scene.meshes[0].primitives[0];
    ASSERT_EQ(groups.faces.smoothing_groups.size(), size_t{ 2 });
    ASSERT_EQ(groups.faces.smoothing_groups[0], uint32_t{ 1 });
    ASSERT_EQ(groups.faces.smoothing_groups[1], uint32_t{ 0 });
    ASSERT_EQ(groups.faces.smoothing_kind, scene::SmoothingKind::Ids);

    TmpFile plain(
        tmp_path("obj_scene_no_smoothing.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
                                                "f 1 2 3\nf 2 4 3\n"
    );
    const scene::Scene plain_scene = import_scene_or_fail(plain.path);
    ASSERT_TRUE(plain_scene.meshes[0].primitives[0].faces.smoothing_groups.empty());

    TmpFile colored(
        tmp_path("obj_scene_colors.obj"), "v 0 0 0 1 0 0\n"
                                          "v 1 0 0 0 1 0\n"
                                          "v 0 1 0 0 0 1\n"
                                          "f 1 2 3\n"
    );
    const scene::Scene color_scene = import_scene_or_fail(colored.path);
    const scene::VertexData &vertices = color_scene.meshes[0].primitives[0].vertices;
    ASSERT_EQ(vertices.colors.size(), size_t{ 1 });
    ASSERT_EQ(vertices.colors[0].space, scene::ColorSpace::Unknown);
    ASSERT_FALSE(vertices.colors[0].has_alpha);
    ASSERT_EQ(vertices.colors[0].values.size(), size_t{ 3 });
    ASSERT_NEAR(vertices.colors[0].values[0].x, 1.0f, 1e-6f);
    ASSERT_NEAR(vertices.colors[0].values[1].y, 1.0f, 1e-6f);
    ASSERT_NEAR(vertices.colors[0].values[2].z, 1.0f, 1e-6f);

    // Authored white is kept, and a vertex without a color beside colored ones takes white.
    TmpFile white(
        tmp_path("obj_scene_white_colors.obj"), "v 0 0 0 1 1 1\n"
                                                "v 1 0 0 1 1 1\n"
                                                "v 0 1 0\n"
                                                "f 1 2 3\n"
    );
    const scene::Scene white_scene = import_scene_or_fail(white.path);
    const scene::VertexData &white_vertices = white_scene.meshes[0].primitives[0].vertices;
    ASSERT_EQ(white_vertices.colors.size(), size_t{ 1 });
    ASSERT_EQ(white_vertices.colors[0].values.size(), size_t{ 3 });
    for (const vec4 &color : white_vertices.colors[0].values)
    {
        ASSERT_TRUE(color.x == 1.0f && color.y == 1.0f && color.z == 1.0f && color.w == 1.0f);
    }
}

TEST(obj_scene, phong_material)
{
    TmpFile mtl(
        tmp_path("obj_scene_phong.mtl"), "newmtl every\n"
                                         "Ka 0.1 0.2 0.3\n"
                                         "Kd 0.4 0.5 0.6\n"
                                         "Ks 0.7 0.8 0.9\n"
                                         "Ns 42\n"
                                         "d 0.75\n"
                                         "Ni 1.33\n"
                                         "Tf 0.9 0.8 0.7\n"
                                         "Ke 0.2 0.3 0.4\n"
                                         "illum 2\n"
                                         "map_Ka ka.png\n"
                                         "map_Kd kd.png\n"
                                         "map_Ks ks.png\n"
                                         "map_Ns ns.png\n"
                                         "map_d d.png\n"
                                         "map_Bump b.png\n"
                                         "norm n.png\n"
                                         "disp disp.png\n"
                                         "refl refl.png\n"
                                         "map_Ke ke.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_phong.obj"), "mtllib obj_scene_phong.mtl\n"
                                         "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                         "usemtl every\nf 1 2 3\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.name == "every");
    ASSERT_EQ(material.model, scene::ShadingModel::Phong);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Blend);
    ASSERT_TRUE(material.phong.has_value());
    const scene::Phong &phong = *material.phong;

    ASSERT_NEAR(phong.ambient.x, 0.1f, 1e-6f);
    ASSERT_NEAR(phong.ambient.y, 0.2f, 1e-6f);
    ASSERT_NEAR(phong.ambient.z, 0.3f, 1e-6f);
    ASSERT_NEAR(phong.diffuse.x, 0.4f, 1e-6f);
    ASSERT_NEAR(phong.diffuse.y, 0.5f, 1e-6f);
    ASSERT_NEAR(phong.diffuse.z, 0.6f, 1e-6f);
    ASSERT_NEAR(phong.specular.x, 0.7f, 1e-6f);
    ASSERT_NEAR(phong.specular.y, 0.8f, 1e-6f);
    ASSERT_NEAR(phong.specular.z, 0.9f, 1e-6f);
    ASSERT_NEAR(phong.shininess, 42.0f, 1e-6f);
    ASSERT_NEAR(phong.opacity, 0.75f, 1e-6f);
    ASSERT_TRUE(phong.optical_density.has_value());
    ASSERT_NEAR(phong.optical_density.value_or(0.0f), 1.33f, 1e-6f);
    ASSERT_NEAR(phong.transmission_filter.x, 0.9f, 1e-6f);
    ASSERT_NEAR(phong.transmission_filter.y, 0.8f, 1e-6f);
    ASSERT_NEAR(phong.transmission_filter.z, 0.7f, 1e-6f);
    ASSERT_EQ(phong.illum, 2);

    ASSERT_TRUE(image_uri(scene, phong.ambient_texture) == "ka.png");
    ASSERT_TRUE(image_uri(scene, phong.diffuse_texture) == "kd.png");
    ASSERT_TRUE(image_uri(scene, phong.specular_texture) == "ks.png");
    ASSERT_TRUE(image_uri(scene, phong.shininess_texture) == "ns.png");
    ASSERT_TRUE(image_uri(scene, material.opacity_texture) == "d.png");
    ASSERT_TRUE(image_uri(scene, material.bump_texture) == "b.png");
    ASSERT_TRUE(image_uri(scene, material.normal_texture) == "n.png");
    ASSERT_TRUE(image_uri(scene, material.displacement_texture) == "disp.png");
    ASSERT_TRUE(image_uri(scene, phong.reflection_texture) == "refl.png");

    ASSERT_NEAR(material.base_color.x, 0.4f, 1e-6f);
    ASSERT_NEAR(material.base_color.y, 0.5f, 1e-6f);
    ASSERT_NEAR(material.base_color.z, 0.6f, 1e-6f);
    ASSERT_NEAR(material.base_color.w, 0.75f, 1e-6f);
    // Without Pr or Pm the core fields hold a rough dielectric.
    ASSERT_NEAR(material.roughness, 1.0f, 1e-6f);
    ASSERT_NEAR(material.metallic, 0.0f, 1e-6f);
    ASSERT_TRUE(image_uri(scene, material.base_color_texture) == "kd.png");
    ASSERT_TRUE(image_uri(scene, material.normal_texture) == "n.png");
    ASSERT_NEAR(material.emissive.x, 0.2f, 1e-6f);
    ASSERT_NEAR(material.emissive.y, 0.3f, 1e-6f);
    ASSERT_NEAR(material.emissive.z, 0.4f, 1e-6f);
    ASSERT_TRUE(image_uri(scene, material.emissive_texture) == "ke.png");
    ASSERT_NEAR(material.ior, 1.33f, 1e-6f);

    ASSERT_EQ(scene.textures.size(), size_t{ 10 });
    ASSERT_EQ(scene.meshes[0].primitives[0].material, uint32_t{ 0 });
}

TEST(obj_scene, pbr_keys_switch_the_model)
{
    TmpFile mtl(
        tmp_path("obj_scene_pbr.mtl"), "newmtl pbr\nKd 0.5 0.5 0.5\nPr 0.3\nmap_Pm m.png\n"
                                       "newmtl classic\nKd 0.9 0.8 0.7\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_pbr.obj"), "mtllib obj_scene_pbr.mtl\n"
                                       "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
                                       "usemtl pbr\nf 1 2 3\n"
                                       "usemtl classic\nf 1 2 4\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    const scene::Material &pbr = scene.materials[0];
    ASSERT_EQ(pbr.model, scene::ShadingModel::MetallicRoughness);
    ASSERT_NEAR(pbr.roughness, 0.3f, 1e-6f);
    ASSERT_TRUE(pbr.phong.has_value());
    ASSERT_TRUE(image_uri(scene, pbr.metallic_texture) == "m.png");
    ASSERT_FALSE(pbr.roughness_texture.valid());

    const scene::Material &classic = scene.materials[1];
    ASSERT_EQ(classic.model, scene::ShadingModel::Phong);
}

TEST(obj_scene, extension_blocks)
{
    TmpFile mtl(
        tmp_path("obj_scene_extensions.mtl"), "newmtl ext\nPs 0.4\nmap_Ps s.png\n"
                                              "Pc 0.6\nPcr 0.25\n"
                                              "aniso 0.5\nanisor 0.125\n"
                                              "newmtl sheen_only\nPs 0\nmap_Ps s2.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_extensions.obj"), "mtllib obj_scene_extensions.mtl\n"
                                              "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
                                              "usemtl ext\nf 1 2 3\n"
                                              "usemtl sheen_only\nf 1 2 4\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });

    const scene::Material &ext = scene.materials[0];
    ASSERT_TRUE(ext.sheen.has_value());
    ASSERT_NEAR(ext.sheen->color.x, 0.4f, 1e-6f);
    ASSERT_NEAR(ext.sheen->color.y, 0.4f, 1e-6f);
    ASSERT_NEAR(ext.sheen->color.z, 0.4f, 1e-6f);
    ASSERT_TRUE(image_uri(scene, ext.sheen->color_texture) == "s.png");
    ASSERT_TRUE(ext.clearcoat.has_value());
    ASSERT_NEAR(ext.clearcoat->factor, 0.6f, 1e-6f);
    ASSERT_NEAR(ext.clearcoat->roughness, 0.25f, 1e-6f);
    ASSERT_TRUE(ext.anisotropy.has_value());
    ASSERT_NEAR(ext.anisotropy->strength, 0.5f, 1e-6f);
    bool found_anisor = false;
    for (const scene::Property &property : ext.extras.properties)
    {
        if (property.name == "anisor")
        {
            found_anisor = true;
            ASSERT_TRUE(property.value == "0.125");
        }
    }
    ASSERT_TRUE(found_anisor);

    const scene::Material &sheen_only = scene.materials[1];
    ASSERT_TRUE(sheen_only.sheen.has_value());
    ASSERT_NEAR(sheen_only.sheen->color.x, 0.0f, 1e-6f);
    ASSERT_TRUE(image_uri(scene, sheen_only.sheen->color_texture) == "s2.png");
    ASSERT_FALSE(sheen_only.clearcoat.has_value());
    ASSERT_FALSE(sheen_only.anisotropy.has_value());
}

// A -s value past float range cannot be carried; the map stays without its transform.
TEST(obj_scene, out_of_range_texture_options_are_ignored)
{
    TmpFile mtl(tmp_path("obj_scene_texopt_range.mtl"), "newmtl M\nmap_Kd -s 1e39 1 1 d.png\n");
    TmpFile obj(
        tmp_path("obj_scene_texopt_range.obj"), "mtllib obj_scene_texopt_range.mtl\n"
                                                "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                                "usemtl M\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_TRUE(material.phong->diffuse_texture.valid());
    ASSERT_FALSE(material.phong->diffuse_texture.transform.has_value());
}

TEST(obj_scene, texture_options)
{
    // -o and -s take their v and w only while numbers follow.
    TmpFile mtl(
        tmp_path("obj_scene_texopt.mtl"), "newmtl M\n"
                                          "map_Kd -clamp on -o 0.25 0.5 -s 2 3 d.png\n"
                                          "map_Bump -bm 0.5 -imfchan b h.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_texopt.obj"), "mtllib obj_scene_texopt.mtl\n"
                                          "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                          "usemtl M\nf 1 2 3\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    const scene::Phong &phong = *material.phong;

    ASSERT_TRUE(phong.diffuse_texture.valid());
    ASSERT_TRUE(phong.diffuse_texture.transform.has_value());
    const scene::UvTransform &transform = *phong.diffuse_texture.transform;
    ASSERT_NEAR(transform.offset.x, 0.25f, 1e-6f);
    ASSERT_NEAR(transform.offset.y, 1.0f - 0.5f - 3.0f, 1e-6f);
    ASSERT_NEAR(transform.rotation, 0.0f, 1e-6f);
    ASSERT_NEAR(transform.scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(transform.scale.y, 3.0f, 1e-6f);

    const scene::Texture &diffuse = scene.textures[phong.diffuse_texture.texture];
    ASSERT_TRUE(diffuse.sampler != scene::NONE);
    ASSERT_EQ(scene.samplers[diffuse.sampler].wrap_s, scene::Wrap::ClampToEdge);
    ASSERT_EQ(scene.samplers[diffuse.sampler].wrap_t, scene::Wrap::ClampToEdge);

    const scene::TextureRef &bump = scene.materials[0].bump_texture;
    ASSERT_TRUE(bump.valid());
    ASSERT_NEAR(bump.scale, 0.5f, 1e-6f);
    ASSERT_EQ(bump.channel, scene::Channel::B);
    ASSERT_FALSE(bump.transform.has_value());
    ASSERT_EQ(scene.textures[bump.texture].sampler, scene::NONE);
}

// An explicit -imfchan m or l replaces the slot's default: m reads alpha and l luminance.
// z (depth) has no channel, so the map keeps the slot's default and the statement goes to the
// material's extras.
TEST(obj_scene, imfchan_is_explicit)
{
    TmpFile mtl(
        tmp_path("obj_scene_imfchan.mtl"), "newmtl M\n"
                                           "map_Kd -imfchan m d.png\n"
                                           "map_Bump -imfchan l h.png\n"
                                           "map_d -imfchan z o.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_imfchan.obj"), "mtllib obj_scene_imfchan.mtl\n"
                                           "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                           "usemtl M\nf 1 2 3\n"
    );
    const importer::ImportResult result = importer::import_scene(obj.path, importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    const scene::Material &material = only_material(result.scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_EQ(material.phong->diffuse_texture.channel, scene::Channel::A);
    ASSERT_EQ(material.bump_texture.channel, scene::Channel::Luminance);
    ASSERT_EQ(material.opacity_texture.channel, scene::Channel::Default);
    ASSERT_EQ(material.extras.properties.size(), size_t{ 1 });
    ASSERT_TRUE(material.extras.properties[0].name == "map_d");
    ASSERT_TRUE(material.extras.properties[0].value == "-imfchan z o.png");
    bool noted = false;
    for (const std::string &message : result.diagnostics.messages())
    {
        noted = noted || message.find("-imfchan z") != std::string::npos;
    }
    ASSERT_TRUE(noted);
}

// The MTL spec reads bump and scalar maps as luminance by default, which the scene's Default
// (R) for these slots is not. The PBR extension's scalar maps follow the same rule.
TEST(obj_scene, scalar_maps_default_to_luminance)
{
    TmpFile mtl(
        tmp_path("obj_scene_scalar_maps.mtl"), "newmtl M\n"
                                               "map_Ns s.png\nbump h.png\ndisp -imfchan z d.png\n"
                                               "map_Pr r.png\nmap_Pm -imfchan r m.png\nmap_Pc c.png\nmap_Pcr cr.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_scalar_maps.obj"), "mtllib obj_scene_scalar_maps.mtl\n"
                                               "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                               "usemtl M\nf 1 2 3\n"
    );
    const importer::ImportResult result = importer::import_scene(obj.path, importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    const scene::Material &material = only_material(result.scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_TRUE(material.clearcoat.has_value());
    ASSERT_EQ(material.phong->shininess_texture.channel, scene::Channel::Luminance);
    ASSERT_EQ(material.bump_texture.channel, scene::Channel::Luminance);
    ASSERT_EQ(material.displacement_texture.channel, scene::Channel::Luminance);
    ASSERT_EQ(material.roughness_texture.channel, scene::Channel::Luminance);
    ASSERT_EQ(material.metallic_texture.channel, scene::Channel::R);
    ASSERT_EQ(material.clearcoat->texture.channel, scene::Channel::Luminance);
    ASSERT_EQ(material.clearcoat->roughness_texture.channel, scene::Channel::Luminance);
}

TEST(obj_scene, texture_paths_use_fallbacks)
{
    TmpFile bmp(tmp_path("wood.png"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    TmpFile mtl(tmp_path("obj_scene_fallback.mtl"), "newmtl M\nKd 1 1 1\nmap_Kd C:\\textures\\wood.png\n");
    TmpFile obj(
        tmp_path("obj_scene_fallback.obj"), "mtllib obj_scene_fallback.mtl\n"
                                            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                            "usemtl M\nf 1 2 3\n"
    );

    const importer::ImportResult result = importer::import_scene(obj.path, importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.textures.size(), size_t{ 1 });
    const scene::Texture &texture = result.scene.textures[0];
    ASSERT_TRUE(texture.image < result.scene.images.size());
    const std::string &resolved = result.scene.images[texture.image].path;
    ASSERT_FALSE(resolved.empty());
    ASSERT_TRUE(resolved.size() >= 8 && resolved.compare(resolved.size() - 8, 8, "wood.png") == 0);

    bool fallback_noted = false;
    for (const std::string &message : result.diagnostics.messages())
    {
        if (message.find("not found as written") != std::string::npos)
        {
            fallback_noted = true;
        }
    }
    ASSERT_TRUE(fallback_noted);
}

// OBJ and MTL continue a line on the next when a backslash is its last non-whitespace
// character: a face's corners, a key's values and a map's options and name all survive the
// join, and the map registers one image, not the truncated half-line.
TEST(obj_scene, line_continuations_join_faces_and_maps)
{
    TmpFile mtl(
        tmp_path("obj_scene_continued.mtl"), "newmtl M\n"
                                             "Kd 0.9 0.8 \\\n"
                                             "0.7\n"
                                             "map_Kd -clamp on \\\n"
                                             "wood.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_continued.obj"), "mtllib obj_scene_continued.mtl\n"
                                             "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                             "usemtl M\n"
                                             "f 1 2 \\\n"
                                             "3\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Mesh &mesh = scene.meshes[0];
    ASSERT_EQ(mesh.primitives.size(), size_t{ 1 });
    const scene::Primitive &primitive = mesh.primitives[0];
    ASSERT_EQ(primitive.indices.size(), size_t{ 3 });
    ASSERT_EQ(primitive.material, uint32_t{ 0 });

    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_NEAR(material.phong->diffuse.x, 0.9f, 1e-6f);
    ASSERT_NEAR(material.phong->diffuse.y, 0.8f, 1e-6f);
    ASSERT_NEAR(material.phong->diffuse.z, 0.7f, 1e-6f);
    ASSERT_TRUE(image_uri(scene, material.phong->diffuse_texture) == "wood.png");
    const scene::Texture &texture = scene.textures[material.phong->diffuse_texture.texture];
    ASSERT_TRUE(texture.sampler != scene::NONE);
    ASSERT_EQ(scene.samplers[texture.sampler].wrap_s, scene::Wrap::ClampToEdge);
    ASSERT_EQ(scene.images.size(), size_t{ 1 });
}

// Keys a material's block does not state keep the scene's Phong defaults: diffuse 0.8,
// shininess 0, transmission filter 1 and illum -1. A map does not state the factor it scales,
// so `bare` keeps the defaults beside its texture.
TEST(obj_scene, absent_mtl_keys_keep_scene_defaults)
{
    TmpFile mtl(
        tmp_path("obj_scene_defaults.mtl"), "newmtl bare\n"
                                            "map_Kd tex.png\n"
                                            "newmtl full\n"
                                            "Kd 0.4 0.5 0.6\n"
                                            "Ns 42\n"
                                            "Tf 0.9 0.8 0.7\n"
                                            "illum 2\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_defaults.obj"), "mtllib obj_scene_defaults.mtl\n"
                                            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
                                            "usemtl bare\nf 1 2 3\n"
                                            "usemtl full\nf 1 2 4\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });

    const scene::Material &bare = scene.materials[0];
    ASSERT_TRUE(bare.phong.has_value());
    ASSERT_NEAR(bare.phong->diffuse.x, 0.8f, 1e-6f);
    ASSERT_NEAR(bare.phong->diffuse.y, 0.8f, 1e-6f);
    ASSERT_NEAR(bare.phong->diffuse.z, 0.8f, 1e-6f);
    ASSERT_NEAR(bare.phong->shininess, 0.0f, 1e-6f);
    ASSERT_NEAR(bare.phong->transmission_filter.x, 1.0f, 1e-6f);
    ASSERT_NEAR(bare.phong->transmission_filter.y, 1.0f, 1e-6f);
    ASSERT_NEAR(bare.phong->transmission_filter.z, 1.0f, 1e-6f);
    ASSERT_EQ(bare.phong->illum, -1);
    ASSERT_TRUE(image_uri(scene, bare.phong->diffuse_texture) == "tex.png");
    // The base color follows the Phong diffuse.
    ASSERT_NEAR(bare.base_color.x, 0.8f, 1e-6f);
    ASSERT_NEAR(bare.base_color.y, 0.8f, 1e-6f);
    ASSERT_NEAR(bare.base_color.z, 0.8f, 1e-6f);

    const scene::Material &full = scene.materials[1];
    ASSERT_TRUE(full.phong.has_value());
    ASSERT_NEAR(full.phong->diffuse.x, 0.4f, 1e-6f);
    ASSERT_NEAR(full.phong->diffuse.y, 0.5f, 1e-6f);
    ASSERT_NEAR(full.phong->diffuse.z, 0.6f, 1e-6f);
    ASSERT_NEAR(full.phong->shininess, 42.0f, 1e-6f);
    ASSERT_NEAR(full.phong->transmission_filter.x, 0.9f, 1e-6f);
    ASSERT_NEAR(full.phong->transmission_filter.y, 0.8f, 1e-6f);
    ASSERT_NEAR(full.phong->transmission_filter.z, 0.7f, 1e-6f);
    ASSERT_EQ(full.phong->illum, 2);
    ASSERT_NEAR(full.base_color.x, 0.4f, 1e-6f);
    ASSERT_NEAR(full.base_color.y, 0.5f, 1e-6f);
    ASSERT_NEAR(full.base_color.z, 0.6f, 1e-6f);
}

// Keys before the first `newmtl` reach no material: the block resets there, so the material
// keeps the scene defaults for them.
TEST(obj_scene, keys_before_the_first_newmtl_reach_no_material)
{
    TmpFile mtl(
        tmp_path("obj_scene_prenewmtl.mtl"), "Kd 0.1 0.2 0.3\n"
                                             "newmtl A\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_prenewmtl.obj"), "mtllib obj_scene_prenewmtl.mtl\n"
                                             "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                             "usemtl A\nf 1 2 3\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    const scene::Material &material = scene.materials[0];
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_NEAR(material.phong->diffuse.x, 0.8f, 1e-6f);
    ASSERT_NEAR(material.phong->diffuse.y, 0.8f, 1e-6f);
    ASSERT_NEAR(material.phong->diffuse.z, 0.8f, 1e-6f);
}

// Statements the scene has no field for become the material's properties, in file order.
TEST(obj_scene, unknown_mtl_keys_pass_through_in_file_order)
{
    TmpFile mtl(
        tmp_path("obj_scene_unknown.mtl"), "newmtl U\n"
                                           "zebra 1 2\n"
                                           "Kd 0.5 0.5 0.5\n"
                                           "alpha 0.5\n"
                                           "Pr 0.2\n"
                                           "beta x\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_unknown.obj"), "mtllib obj_scene_unknown.mtl\n"
                                           "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                           "usemtl U\nf 1 2 3\n"
    );

    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_EQ(material.model, scene::ShadingModel::MetallicRoughness);
    ASSERT_NEAR(material.roughness, 0.2f, 1e-6f);

    ASSERT_EQ(material.extras.properties.size(), size_t{ 3 });
    ASSERT_TRUE(material.extras.properties[0].name == "zebra");
    ASSERT_TRUE(material.extras.properties[0].value == "1 2");
    ASSERT_TRUE(material.extras.properties[1].name == "alpha");
    ASSERT_TRUE(material.extras.properties[1].value == "0.5");
    ASSERT_TRUE(material.extras.properties[2].name == "beta");
    ASSERT_TRUE(material.extras.properties[2].value == "x");
}

// A tab ends a keyword as a space does.
TEST(obj_scene, unknown_mtl_key_ends_at_any_blank)
{
    TmpFile mtl(tmp_path("obj_scene_tabkey.mtl"), "newmtl U\nzebra\t1 2\n");
    TmpFile obj(
        tmp_path("obj_scene_tabkey.obj"), "mtllib obj_scene_tabkey.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl U\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_EQ(material.extras.properties.size(), size_t{ 1 });
    ASSERT_TRUE(material.extras.properties[0].name == "zebra");
    ASSERT_TRUE(material.extras.properties[0].value == "1 2");
}

// A bare carriage return ends a line, so a continuation can end there too.
TEST(obj_scene, continuations_in_carriage_return_files)
{
    TmpFile obj(tmp_path("obj_scene_cr.obj"), "v 0 0 0\rv 1 0 0\rv 0 1 0\rf 1 2 \\\r3\r");
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.meshes[0].primitives[0].indices.size(), size_t{ 3 });
}

// The mtllib name resolves through the import's resources, so a wrong-case reference still
// finds its file, with the same note the texture fallbacks produce.
TEST(obj_scene, mtllib_resolves_through_fallbacks)
{
    TmpFile mtl(tmp_path("obj_scene_ResOlVe.mtl"), "newmtl M\nKd 1 0 0\n");
    TmpFile obj(
        tmp_path("obj_scene_resolve.obj"), "mtllib obj_scene_resolve.mtl\n"
                                           "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                           "usemtl M\nf 1 2 3\n"
    );

    const importer::ImportResult result = importer::import_scene(obj.path, importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.materials.size(), size_t{ 1 });
    const scene::Material &material = result.scene.materials[0];
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_NEAR(material.phong->diffuse.x, 1.0f, 1e-6f);

    // A case-insensitive file system (Windows, default macOS) finds the name as written, so
    // only a case-sensitive one takes the fallback that adds the note.
    if (std::filesystem::exists(platform::utf8_path(tmp_path("obj_scene_resolve.mtl"))))
    {
        return;
    }
    bool noted = false;
    for (const std::string &message : result.diagnostics.messages())
    {
        if (message.find("'obj_scene_resolve.mtl' not found as written") != std::string::npos)
        {
            noted = true;
        }
    }
    ASSERT_TRUE(noted);
}

namespace
{
    const scene::Primitive &primitive_of(const scene::Scene &scene, scene::Topology topology)
    {
        const std::vector<scene::Primitive> &primitives = scene.meshes[0].primitives;
        size_t found = 0;
        while (found < primitives.size() && primitives[found].topology != topology)
        {
            found++;
        }
        ASSERT_TRUE(found < primitives.size());
        return primitives[found];
    }

    std::string property(const scene::Extras &extras, const std::string &name)
    {
        for (const scene::Property &entry : extras.properties)
        {
            if (entry.name == name)
            {
                return entry.value;
            }
        }
        return "<absent>";
    }

    bool noted(const importer::ImportResult &result, const std::string &text)
    {
        const std::vector<std::string> &messages = result.diagnostics.messages();
        return std::ranges::any_of(
            messages, [&](const std::string &message) { return message.find(text) != std::string::npos; }
        );
    }

    // A directory under the temporary directory, removed with everything in it.
    struct TmpDirectory
    {
        std::filesystem::path path;
        explicit TmpDirectory(const char *name) : path(std::filesystem::temp_directory_path() / name)
        {
            std::filesystem::create_directories(path);
        }
        ~TmpDirectory()
        {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
        TmpDirectory(const TmpDirectory &) = delete;
        TmpDirectory &operator=(const TmpDirectory &) = delete;
        TmpDirectory(TmpDirectory &&) = delete;
        TmpDirectory &operator=(TmpDirectory &&) = delete;
    };
} // namespace

// Each element appears once, under the material it was read with, whatever its kind.
TEST(obj_scene, lines_and_points_keep_their_material)
{
    TmpFile mtl(tmp_path("obj_scene_elemmat.mtl"), "newmtl A\nKd 1 0 0\nnewmtl B\nKd 0 0 1\n");
    TmpFile obj(
        tmp_path("obj_scene_elemmat.obj"), "mtllib obj_scene_elemmat.mtl\n"
                                           "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                           "usemtl A\nl 1 2 3\n"
                                           "usemtl B\np 1 2\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 3 });
    const scene::Primitive &lines = primitive_of(scene, scene::Topology::Lines);
    ASSERT_EQ(lines.material, uint32_t{ 0 });
    ASSERT_EQ(lines.indices.size(), size_t{ 4 });
    const scene::Primitive &points = primitive_of(scene, scene::Topology::Points);
    ASSERT_EQ(points.material, uint32_t{ 1 });
    ASSERT_EQ(points.indices.size(), size_t{ 2 });
    ASSERT_EQ(primitive_of(scene, scene::Topology::Triangles).material, uint32_t{ 1 });
}

// A group holding only lines survives the next g, and an object and its groups stay apart: the
// primitive takes the object's name and keeps both as written.
TEST(obj_scene, groups_and_objects_stay_apart)
{
    TmpFile obj(
        tmp_path("obj_scene_groups.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                          "o thing\ng edges\nl 1 2\n"
                                          "g left side\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 2 });
    const scene::Primitive &lines = primitive_of(scene, scene::Topology::Lines);
    ASSERT_TRUE(lines.name == "thing");
    ASSERT_TRUE(property(lines.extras, "o") == "thing");
    ASSERT_TRUE(property(lines.extras, "g") == "edges");
    const scene::Primitive &faces = primitive_of(scene, scene::Topology::Triangles);
    ASSERT_TRUE(faces.name == "thing");
    ASSERT_TRUE(property(faces.extras, "g") == "left side");

    TmpFile grouped(tmp_path("obj_scene_groups_only.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\ng a b\nf 1 2 3\n");
    const scene::Scene group_scene = import_scene_or_fail(grouped.path);
    ASSERT_TRUE(group_scene.meshes[0].primitives[0].name == "a b");
    ASSERT_TRUE(property(group_scene.meshes[0].primitives[0].extras, "o") == "<absent>");
}

// mtllib names several libraries, separated by any blank, and every one loads; a name that is
// one file with a blank in it loads too.
TEST(obj_scene, every_material_library_loads)
{
    TmpFile a(tmp_path("obj_scene_lib_a.mtl"), "newmtl A\nKd 1 0 0\n");
    TmpFile b(tmp_path("obj_scene_lib_b.mtl"), "newmtl B\nKd 0 1 0\n");
    TmpFile spaced(tmp_path("obj_scene lib c.mtl"), "newmtl C\nKd 0 0 1\n");
    TmpFile obj(
        tmp_path("obj_scene_libs.obj"), "mtllib\tobj_scene_lib_a.mtl obj_scene_lib_b.mtl\n"
                                        "mtllib obj_scene lib c.mtl\n"
                                        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                        "usemtl A\nf 1 2 3\nusemtl B\nf 1 3 2\nusemtl C\nl 1 2\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 3 });
    ASSERT_TRUE(scene.materials[0].name == "A");
    ASSERT_TRUE(scene.materials[1].name == "B");
    ASSERT_TRUE(scene.materials[2].name == "C");
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 3 });
    for (uint32_t i = 0; i < 3; i++)
    {
        ASSERT_EQ(scene.meshes[0].primitives[i].material, i);
    }
}

// A map option takes only the arguments it has, so the file name after it stays the file.
TEST(obj_scene, map_options_take_their_own_arguments)
{
    TmpFile mtl(
        tmp_path("obj_scene_mapargs.mtl"), "newmtl M\n"
                                           "map_Kd -o 0.25 kd.png\n"
                                           "map_Ks -cc on ks.png\n"
                                           "map_Ka -s 2 -blendu off my ka.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_mapargs.obj"), "mtllib obj_scene_mapargs.mtl\n"
                                           "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl M\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    const scene::Phong &phong = *material.phong;
    ASSERT_TRUE(image_uri(scene, phong.diffuse_texture) == "kd.png");
    ASSERT_TRUE(phong.diffuse_texture.transform.has_value());
    ASSERT_NEAR(phong.diffuse_texture.transform->offset.x, 0.25f, 1e-6f);
    ASSERT_TRUE(image_uri(scene, phong.specular_texture) == "ks.png");
    ASSERT_TRUE(image_uri(scene, phong.ambient_texture) == "my ka.png");
    ASSERT_TRUE(phong.ambient_texture.transform.has_value());
    ASSERT_NEAR(phong.ambient_texture.transform->scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(phong.ambient_texture.transform->scale.y, 1.0f, 1e-6f);
}

// Maps of a library in another directory resolve from that directory.
TEST(obj_scene, nested_library_maps_resolve_from_its_directory)
{
    TmpDirectory directory("obj_scene_nested");
    std::filesystem::create_directories(directory.path / "sub");
    const std::string sub = (directory.path / "sub").string();
    TmpFile texture(sub + "/wood.bmp", k1x1_red_bmp, sizeof(k1x1_red_bmp));
    TmpFile mtl(sub + "/m.mtl", "newmtl M\nmap_Kd wood.bmp\n");
    TmpFile obj(
        (directory.path / "model.obj").string(), "mtllib sub/m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl M\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    const scene::TextureRef &ref = material.phong->diffuse_texture;
    ASSERT_TRUE(ref.valid());
    const scene::Image &image = scene.images[scene.textures[ref.texture].image];
    ASSERT_TRUE(image.uri == "wood.bmp");
    ASSERT_FALSE(image.levels.empty());
}

// refl with a cube face has no slot, options the scene cannot carry keep their statement in
// the extras, and map_Kn is a normal map.
TEST(obj_scene, unmapped_map_statements_are_kept)
{
    TmpFile mtl(
        tmp_path("obj_scene_unmapped.mtl"), "newmtl M\n"
                                            "refl -type cube_top top.png\n"
                                            "map_Kd -mm 0.1 0.9 kd.png\n"
                                            "map_Kn n.png\n"
                                            "decal decal.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_unmapped.obj"), "mtllib obj_scene_unmapped.mtl\n"
                                            "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl M\nf 1 2 3\n"
    );
    const importer::ImportResult result = importer::import_scene(obj.path, importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    const scene::Material &material = only_material(result.scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_FALSE(material.phong->reflection_texture.valid());
    ASSERT_TRUE(material.phong->diffuse_texture.valid());
    ASSERT_TRUE(image_uri(result.scene, material.normal_texture) == "n.png");
    ASSERT_TRUE(property(material.extras, "refl") == "-type cube_top top.png");
    ASSERT_TRUE(property(material.extras, "map_Kd") == "-mm 0.1 0.9 kd.png");
    ASSERT_TRUE(property(material.extras, "decal") == "decal.png");
    ASSERT_TRUE(noted(result, "map_Kd options not applied: -mm"));
    ASSERT_TRUE(noted(result, "decal is not used"));
}

// PBR statements count when stated, whatever their value, and a map without its factor reads
// at full strength.
TEST(obj_scene, pbr_presence_not_value)
{
    TmpFile mtl(
        tmp_path("obj_scene_presence.mtl"), "newmtl zero\nPr 0\nPm 0\n"
                                            "newmtl maps\nmap_Pr r.png\nmap_Pm m.png\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_presence.obj"), "mtllib obj_scene_presence.mtl\n"
                                            "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl zero\nf 1 2 3\nusemtl maps\nf 1 3 2\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    const scene::Material &zero = scene.materials[0];
    ASSERT_EQ(zero.model, scene::ShadingModel::MetallicRoughness);
    ASSERT_NEAR(zero.roughness, 0.0f, 1e-6f);
    ASSERT_NEAR(zero.metallic, 0.0f, 1e-6f);
    const scene::Material &maps = scene.materials[1];
    ASSERT_EQ(maps.model, scene::ShadingModel::MetallicRoughness);
    ASSERT_NEAR(maps.roughness, 1.0f, 1e-6f);
    ASSERT_NEAR(maps.metallic, 1.0f, 1e-6f);
    ASSERT_TRUE(maps.roughness_texture.valid());
    ASSERT_TRUE(maps.metallic_texture.valid());
}

// d -halo keeps its factor, a spectral color leaves the default in place and an xyz color is
// converted to linear sRGB (D65 white is white).
TEST(obj_scene, halo_spectral_and_xyz_colors)
{
    TmpFile mtl(
        tmp_path("obj_scene_colorforms.mtl"), "newmtl M\n"
                                              "d -halo 0.5\n"
                                              "Kd spectral curve.rfl 2\n"
                                              "Ka xyz 0.95047 1 1.08883\n"
                                              "Ks xyz 0.5\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_colorforms.obj"), "mtllib obj_scene_colorforms.mtl\n"
                                              "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl M\nf 1 2 3\n"
    );
    const importer::ImportResult result = importer::import_scene(obj.path, importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    const scene::Material &material = only_material(result.scene);
    ASSERT_TRUE(material.phong.has_value());
    const scene::Phong &phong = *material.phong;
    ASSERT_NEAR(phong.opacity, 0.5f, 1e-6f);
    ASSERT_NEAR(phong.diffuse.x, 0.8f, 1e-6f);
    ASSERT_NEAR(phong.ambient.x, 1.0f, 1e-3f);
    ASSERT_NEAR(phong.ambient.y, 1.0f, 1e-3f);
    ASSERT_NEAR(phong.ambient.z, 1.0f, 1e-3f);
    // X = Y = Z = 0.5 is not gray in sRGB primaries.
    ASSERT_NEAR(phong.specular.x, 0.5f * (3.2404542f - 1.5371385f - 0.4985314f), 1e-5f);
    ASSERT_NEAR(phong.specular.z, 0.5f * (0.0556434f - 0.2040259f + 1.0572252f), 1e-5f);
    ASSERT_TRUE(noted(result, "d -halo"));
    ASSERT_TRUE(noted(result, "Kd is a spectral curve"));
    ASSERT_TRUE(property(material.extras, "Kd") == "spectral curve.rfl 2");
}

// Any physically based statement selects the metallic-roughness model, which reads opacity
// only under a stated blend, and sharpness, which the scene has no field for, stays in extras.
TEST(obj_scene, pbr_extensions_alone_and_dissolve)
{
    TmpFile mtl(
        tmp_path("obj_scene_coat.mtl"), "newmtl coat\nPc 1\nd 0.25\nsharpness 700\n"
                                        "newmtl solid\nPr 0.3\n"
    );
    TmpFile obj(
        tmp_path("obj_scene_coat.obj"), "mtllib obj_scene_coat.mtl\n"
                                        "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl coat\nf 1 2 3\nusemtl solid\nf 1 3 2\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    const scene::Material &coat = scene.materials[0];
    ASSERT_EQ(coat.model, scene::ShadingModel::MetallicRoughness);
    ASSERT_TRUE(coat.clearcoat.has_value());
    ASSERT_EQ(coat.alpha_mode, scene::AlphaMode::Blend);
    ASSERT_NEAR(coat.base_color.w, 0.25f, 1e-6f);
    ASSERT_TRUE(property(coat.extras, "sharpness") == "700");
    ASSERT_EQ(scene.materials[1].alpha_mode, scene::AlphaMode::Unspecified);
}

// A texture path that exists as written beside the model wins over the material library
// directory's match by file name alone.
TEST(obj_scene, exact_texture_path_beats_a_fallback)
{
    TmpDirectory directory("obj_scene_exact_texture");
    std::filesystem::create_directories(directory.path / "sub");
    std::filesystem::create_directories(directory.path / "textures");
    TmpFile fallback((directory.path / "sub" / "paint.bmp").string(), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    TmpFile exact((directory.path / "textures" / "paint.bmp").string(), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    TmpFile mtl((directory.path / "sub" / "m.mtl").string(), "newmtl M\nmap_Kd textures/paint.bmp\n");
    TmpFile obj(
        (directory.path / "model.obj").string(), "mtllib sub/m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl M\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    const scene::TextureRef &ref = material.phong->diffuse_texture;
    ASSERT_TRUE(ref.valid());
    const std::filesystem::path chosen = scene.images[scene.textures[ref.texture].image].path;
    ASSERT_TRUE(chosen.parent_path().filename() == "textures");
}

// A fourth number on v is a weight for rational curves and surfaces, not a color.
TEST(obj_scene, vertex_weight_is_not_a_color)
{
    TmpFile obj(tmp_path("obj_scene_weight.obj"), "v 0 0 0 0.5\nv 1 0 0 0.5\nv 0 1 0 0.5\nf 1 2 3\n");
    const importer::ImportResult result = importer::import_scene(obj.path, importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.scene.meshes[0].primitives[0].vertices.colors.empty());
    ASSERT_TRUE(noted(result, "vertex weights"));
}

// Blanks are space, tab, vertical tab and form feed, and a comment never continues onto the
// next line, even when it ends in a backslash.
TEST(obj_scene, blanks_and_comments)
{
    TmpFile obj(
        tmp_path("obj_scene_blanks.obj"), "v 0 0 0\nv\t1 0 0\nv 0\v1\f0\n"
                                          "# a comment \\\n"
                                          "f 1 2 3\n"
                                          "s\voff\n"
                                          "l 1 2 \n"
                                          "p\t3\t\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 3 });
    ASSERT_EQ(primitive_of(scene, scene::Topology::Triangles).indices.size(), size_t{ 3 });
    ASSERT_EQ(primitive_of(scene, scene::Topology::Lines).indices.size(), size_t{ 2 });
    ASSERT_EQ(primitive_of(scene, scene::Topology::Points).indices.size(), size_t{ 1 });
}

// What one material states never depends on its neighbours: a block with an unusual name
// before it leaves B's unstated Kd at the default.
TEST(obj_scene, presence_is_per_material)
{
    const char raw[] = "newmtl \0junk\nKd 1 0 0\nnewmtl B\nNs 10\n";
    const std::string text(raw, sizeof(raw) - 1);
    TmpFile mtl(tmp_path("obj_scene_nulname.mtl"), text);
    TmpFile obj(
        tmp_path("obj_scene_nulname.obj"),
        "mtllib obj_scene_nulname.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl B\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    const scene::Material &b = scene.materials[1];
    ASSERT_TRUE(b.name == "B");
    ASSERT_TRUE(b.phong.has_value());
    ASSERT_NEAR(b.phong->diffuse.x, 0.8f, 1e-6f);
    ASSERT_NEAR(b.phong->shininess, 10.0f, 1e-6f);
    ASSERT_EQ(scene.meshes[0].primitives[0].material, uint32_t{ 1 });
}

// Faces with and without normals or texture vertices form separate primitives, so neither
// loses what it has.
TEST(obj_scene, partial_attributes_split_primitives)
{
    TmpFile obj(
        tmp_path("obj_scene_partial.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\n"
                                           "f 1/1/1 2/1/1 3/1/1\nf 1 3 2\nf 1//1 3//1 2//1\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const std::vector<scene::Primitive> &primitives = scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 3 });
    ASSERT_EQ(primitives[0].vertices.normals.size(), size_t{ 3 });
    ASSERT_EQ(primitives[0].vertices.uvs.size(), size_t{ 1 });
    ASSERT_TRUE(primitives[1].vertices.normals.empty());
    ASSERT_TRUE(primitives[1].vertices.uvs.empty());
    ASSERT_EQ(primitives[2].vertices.normals.size(), size_t{ 3 });
    ASSERT_TRUE(primitives[2].vertices.uvs.empty());
    // One source point list across the primitives.
    ASSERT_EQ(primitives[1].vertices.source_position[0], primitives[0].vertices.source_position[0]);
}

// Positions are offsets from a mesh origin near the bounding-box centre, so coordinates far
// from zero keep float precision.
TEST(obj_scene, large_coordinates_keep_precision)
{
    TmpFile obj(
        tmp_path("obj_scene_far.obj"), "v 5000000.125 40000000.25 10\n"
                                       "v 5000000.375 40000000.5 10\n"
                                       "v 5000000.125 40000000.75 10.0625\n"
                                       "f 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Mesh &mesh = scene.meshes[0];
    const scene::VertexData &vertices = mesh.primitives[0].vertices;
    ASSERT_EQ(static_cast<double>(vertices.positions[1].x) + mesh.origin.x, 5000000.375);
    ASSERT_EQ(static_cast<double>(vertices.positions[2].y) + mesh.origin.y, 40000000.75);
    ASSERT_EQ(static_cast<double>(vertices.positions[2].z) + mesh.origin.z, 10.0625);
}

// From 0 to 6e38 the centre 3e38 rounds to 2^128, which leaves the low end more than float
// range away; the exact centre keeps both ends within 3e38. 4e38 either side cannot fit.
TEST(obj_scene, coordinates_near_float_range_fit)
{
    TmpFile obj(tmp_path("obj_scene_float_edge.obj"), "v 0 0 0\nv 6e38 0 0\np 1 2\n");
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Mesh &mesh = scene.meshes[0];
    ASSERT_EQ(mesh.origin.x, 3e38);
    ASSERT_EQ(mesh.primitives[0].vertices.positions[0].x, -3e38f);

    TmpFile wide(tmp_path("obj_scene_float_wide.obj"), "v -4e38 0 0\nv 4e38 0 0\nv 0 1 0\nf 1 2 3\n");
    ASSERT_FALSE(importer::import_scene(wide.path, importer::ImportOptions{}).ok);
}

// A vertex no element uses does not bound the mesh, so a stray one far away cannot move the
// origin off the geometry and merge its vertices in float.
TEST(obj_scene, unused_vertices_leave_the_origin)
{
    TmpFile obj(tmp_path("obj_scene_stray.obj"), "v 1000000000 0 0\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 2 3 4\n");
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Mesh &mesh = scene.meshes[0];
    ASSERT_TRUE(mesh.origin.x < 2.0);
    const scene::VertexData &vertices = mesh.primitives[0].vertices;
    ASSERT_TRUE(vertices.positions[0].x != vertices.positions[1].x);
}

// One position with a texture vertex per face makes a long chain, which moves to a hash table
// and must still find every vertex already made: the second copy of the fan adds none.
TEST(obj_scene, long_vertex_chains_still_dedupe)
{
    constexpr int kFaces = 100;
    std::string text = "v 0 0 0\n";
    for (int i = 0; i <= kFaces; i++)
    {
        text += "v " + std::to_string(i) + " 1 0\n";
    }
    for (int i = 0; i <= kFaces; i++)
    {
        text += "vt 0 " + std::to_string(i) + "\n";
    }
    for (int copy = 0; copy < 2; copy++)
    {
        for (int i = 1; i <= kFaces; i++)
        {
            text += "f 1/" + std::to_string(i) + " " + std::to_string(i + 1) + "/" + std::to_string(kFaces + 1) + " " +
                    std::to_string(i + 2) + "/" + std::to_string(kFaces + 1) + "\n";
        }
    }
    TmpFile obj(tmp_path("obj_scene_fan.obj"), text);
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ (2 * kFaces) + 1 });
    const std::vector<uint32_t> &indices = primitive.indices;
    const auto half = static_cast<std::ptrdiff_t>(indices.size() / 2);
    ASSERT_TRUE(std::equal(indices.begin(), indices.begin() + half, indices.begin() + half));
}

namespace
{
    // `name`.mtl holds `mtl_text`; `name`.obj draws one triangle with `body` after the vertices,
    // or with material M when `body` is empty. Both files live as long as the returned holder.
    struct MtlModel
    {
        TmpFile mtl;
        TmpFile obj;
        MtlModel(const std::string &name, const std::string &mtl_text, const std::string &body = "usemtl M\nf 1 2 3\n")
            : mtl(tmp_path((name + ".mtl").c_str()), mtl_text),
              obj(tmp_path((name + ".obj").c_str()), "mtllib " + name + ".mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n" + body)
        {
        }
    };

    std::vector<uint8_t> bmp_1x1(uint8_t r, uint8_t g, uint8_t b)
    {
        std::vector<uint8_t> bytes(k1x1_red_bmp, k1x1_red_bmp + sizeof(k1x1_red_bmp));
        bytes[54] = b;
        bytes[55] = g;
        bytes[56] = r;
        return bytes;
    }

    const scene::Image &image_of(const scene::Scene &scene, const scene::TextureRef &ref)
    {
        ASSERT_TRUE(ref.texture < scene.textures.size());
        const uint32_t image = scene.textures[ref.texture].image;
        ASSERT_TRUE(image < scene.images.size());
        return scene.images[image];
    }

    const scene::UvTransform &transform_of(const scene::TextureRef &ref)
    {
        ASSERT_TRUE(ref.valid());
        ASSERT_TRUE(ref.transform.has_value());
        return *ref.transform;
    }

    const scene::Phong &phong_of(const scene::Material &material)
    {
        ASSERT_TRUE(material.phong.has_value());
        return *material.phong;
    }

    const scene::Sampler *sampler_of(const scene::Scene &scene, const scene::TextureRef &ref)
    {
        ASSERT_TRUE(ref.texture < scene.textures.size());
        const uint32_t sampler = scene.textures[ref.texture].sampler;
        return sampler == scene::NONE ? nullptr : &scene.samplers[sampler];
    }
} // namespace

// Faces before the first usemtl, and every face of a file that never names one, have no
// material even when a library defines some.
TEST(obj_scene, faces_without_usemtl_have_no_material)
{
    TmpFile plain(tmp_path("obj_scene_no_mtl.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
    const scene::Scene plain_scene = import_scene_or_fail(plain.path);
    ASSERT_TRUE(plain_scene.materials.empty());
    ASSERT_EQ(plain_scene.meshes[0].primitives[0].material, scene::NONE);

    const MtlModel unused("obj_scene_unused_mtl", "newmtl M\nKd 1 0 0\n", "f 1 2 3\n");
    const scene::Scene unused_scene = import_scene_or_fail(unused.obj.path);
    ASSERT_EQ(unused_scene.meshes[0].primitives.size(), size_t{ 1 });
    ASSERT_EQ(unused_scene.meshes[0].primitives[0].material, scene::NONE);

    const MtlModel later("obj_scene_later_mtl", "newmtl red\nKd 1 0 0\n", "f 1 2 3\nusemtl red\nf 3 2 1\n");
    const scene::Scene later_scene = import_scene_or_fail(later.obj.path);
    const std::vector<scene::Primitive> &primitives = later_scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 2 });
    ASSERT_EQ(primitives[0].material, scene::NONE);
    ASSERT_EQ(primitives[1].material, uint32_t{ 0 });
    ASSERT_NEAR(phong_of(later_scene.materials[0]).diffuse.x, 1.0f, 1e-6f);
    ASSERT_NEAR(phong_of(later_scene.materials[0]).diffuse.z, 0.0f, 1e-6f);
}

// A failed import hands back an empty scene, not what the loader built before the failure.
TEST(obj_scene, failed_import_returns_an_empty_scene)
{
    const MtlModel model("obj_scene_failed", "newmtl M\nmap_Kd obj_scene_failed.bmp\n", "usemtl M\nf 1 2 3\nf 1 2 9\n");
    TmpFile image(tmp_path("obj_scene_failed.bmp"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const importer::ImportResult result = importer::import_scene(model.obj.path, importer::ImportOptions{});
    ASSERT_FALSE(result.ok);
    ASSERT_FALSE(result.error.empty());
    ASSERT_TRUE(result.scene.nodes.empty());
    ASSERT_TRUE(result.scene.meshes.empty());
    ASSERT_TRUE(result.scene.materials.empty());
    ASSERT_TRUE(result.scene.textures.empty());
    ASSERT_TRUE(result.scene.images.empty());
}

// A map statement between two factor statements takes only its own arguments.
TEST(obj_scene, map_between_factors_leaves_them_alone)
{
    const MtlModel model(
        "obj_scene_map_between", "newmtl M\nKd 0.5 0.5 0.5\nmap_Ks no_such_specular.png\nKs 0.7 0.7 0.7\n"
    );
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_NEAR(material.phong->diffuse.x, 0.5f, 1e-6f);
    ASSERT_NEAR(material.phong->specular.x, 0.7f, 1e-6f);
    ASSERT_TRUE(image_uri(scene, material.phong->specular_texture) == "no_such_specular.png");
    ASSERT_TRUE(image_of(scene, material.phong->specular_texture).levels.empty());
}

// The PBR statements switch the model but keep the classic maps a renderer still draws.
TEST(obj_scene, pbr_material_keeps_bump_and_opacity_maps)
{
    const MtlModel model(
        "obj_scene_pbr_maps", "newmtl M\nKd 1 1 1\nPr 0.5\nd 0.5\nmap_d mask.png\nmap_Bump bump.png\n"
    );
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_EQ(material.model, scene::ShadingModel::MetallicRoughness);
    ASSERT_TRUE(image_uri(scene, material.bump_texture) == "bump.png");
    ASSERT_TRUE(image_uri(scene, material.opacity_texture) == "mask.png");
    ASSERT_NEAR(material.base_color.w, 0.5f, 1e-6f);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Blend);
}

// map_d without d is still an opacity map, and the material says it blends.
TEST(obj_scene, opacity_map_alone_blends)
{
    const MtlModel model("obj_scene_map_d", "newmtl M\nKd 1 1 1\nmap_d mask.png\n");
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(image_uri(scene, material.opacity_texture) == "mask.png");
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_NEAR(material.phong->opacity, 1.0f, 1e-6f);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Blend);
}

// Maps whose files are missing keep their references, options included, and do not disturb a
// map that decodes.
TEST(obj_scene, missing_maps_are_not_fatal)
{
    TmpFile diffuse(tmp_path("obj_scene_missing_maps_kd.bmp"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const MtlModel model(
        "obj_scene_missing_maps", "newmtl M\nKd 1 1 1\nKe 1 1 1\n"
                                  "map_Ke obj_scene_missing_ke.bmp\n"
                                  "map_Kd obj_scene_missing_maps_kd.bmp\n"
                                  "map_Bump obj_scene_missing_bump.bmp\n"
                                  "map_Kn obj_scene_missing_kn.bmp\n"
                                  "map_Ks -s 2 2 1 obj_scene_missing_ks.bmp\n"
    );
    const importer::ImportResult result = importer::import_scene(model.obj.path, importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    const scene::Scene &scene = result.scene;
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_EQ(image_of(scene, material.phong->diffuse_texture).levels.size(), size_t{ 1 });
    ASSERT_TRUE(image_of(scene, material.emissive_texture).levels.empty());
    ASSERT_TRUE(image_of(scene, material.bump_texture).levels.empty());
    ASSERT_TRUE(image_of(scene, material.normal_texture).levels.empty());
    ASSERT_TRUE(image_of(scene, material.phong->specular_texture).levels.empty());
    ASSERT_NEAR(transform_of(material.phong->specular_texture).scale.x, 2.0f, 1e-6f);
    ASSERT_FALSE(result.diagnostics.empty());
}

// The scene stores the emissive factor as the file states it: map_Ke without Ke is a map
// times zero, and absent Ke and map_Ke leave no emission.
TEST(obj_scene, emissive_factor_is_as_authored)
{
    const MtlModel dark("obj_scene_ke_dark", "newmtl M\nKd 1 1 1\nmap_Ke glow.png\n");
    const scene::Scene dark_scene = import_scene_or_fail(dark.obj.path);
    const scene::Material &dark_material = only_material(dark_scene);
    ASSERT_TRUE(image_uri(dark_scene, dark_material.emissive_texture) == "glow.png");
    ASSERT_NEAR(dark_material.emissive.x, 0.0f, 0.0f);
    ASSERT_NEAR(dark_material.emissive.y, 0.0f, 0.0f);
    ASSERT_NEAR(dark_material.emissive.z, 0.0f, 0.0f);

    const MtlModel none("obj_scene_ke_none", "newmtl M\nKd 0.5 0.5 0.5\n");
    const scene::Scene none_scene = import_scene_or_fail(none.obj.path);
    const scene::Material &none_material = only_material(none_scene);
    ASSERT_FALSE(none_material.emissive_texture.valid());
    ASSERT_NEAR(none_material.emissive.x, 0.0f, 0.0f);
    // Ka is not copied from Kd: an absent Ka keeps the scene default.
    ASSERT_TRUE(none_material.phong.has_value());
    ASSERT_NEAR(none_material.phong->ambient.x, 0.0f, 0.0f);
    ASSERT_NEAR(none_material.phong->ambient.y, 0.0f, 0.0f);
    ASSERT_NEAR(none_material.phong->ambient.z, 0.0f, 0.0f);
}

// The scene keeps a negative Ke channel as authored; clamping emission is the consumer's job.
TEST(obj_scene, negative_emissive_channels_are_kept_as_authored)
{
    const MtlModel model("obj_scene_ke_negative", "newmtl M\nKe 0.5 -1.0 -0.2\n");
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_NEAR(material.emissive.x, 0.5f, 1e-6f);
    ASSERT_NEAR(material.emissive.y, -1.0f, 1e-6f);
    ASSERT_NEAR(material.emissive.z, -0.2f, 1e-6f);
}

// A negative -s flips the texture; neither it nor a negative -o is clamped.
TEST(obj_scene, negative_texture_options_are_kept)
{
    const MtlModel model("obj_scene_texopt_negative", "newmtl M\nmap_Kd -s -1 2 1 -o -0.5 0 0 d.png\n");
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    const scene::UvTransform &transform = transform_of(material.phong->diffuse_texture);
    ASSERT_NEAR(transform.scale.x, -1.0f, 1e-6f);
    ASSERT_NEAR(transform.scale.y, 2.0f, 1e-6f);
    ASSERT_NEAR(transform.offset.x, -0.5f, 1e-6f);
    ASSERT_NEAR(transform.offset.y, 1.0f - 0.0f - 2.0f, 1e-6f);
    ASSERT_NEAR(transform.rotation, 0.0f, 0.0f);
}

// Options that leave u and v alone: an explicit identity, turbulence (procedural noise no UV
// transform can express) and a map with no options at all.
TEST(obj_scene, identity_texture_options_leave_no_transform)
{
    const MtlModel model(
        "obj_scene_texopt_identity", "newmtl M\nmap_Kd -s 1 1 1 -o 0 0 0 d.png\nmap_Ks s.png\nmap_Ka -t 1 1 1 a.png\n"
    );
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_TRUE(material.phong->diffuse_texture.valid());
    ASSERT_FALSE(material.phong->diffuse_texture.transform.has_value());
    ASSERT_TRUE(material.phong->specular_texture.valid());
    ASSERT_FALSE(material.phong->specular_texture.transform.has_value());
    ASSERT_TRUE(material.phong->ambient_texture.valid());
    ASSERT_FALSE(material.phong->ambient_texture.transform.has_value());
}

// The third -s value scales w, which 2D textures do not have, and -t is turbulence.
TEST(obj_scene, texture_scale_ignores_w_and_turbulence)
{
    const MtlModel model("obj_scene_texopt_w", "newmtl M\nmap_Kd -s 2 2 9 -t 1 1 1 d.png\n");
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    const scene::UvTransform &transform = transform_of(material.phong->diffuse_texture);
    ASSERT_NEAR(transform.scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(transform.scale.y, 2.0f, 1e-6f);
    ASSERT_NEAR(transform.offset.x, 0.0f, 1e-6f);
    ASSERT_NEAR(transform.offset.y, 1.0f - 2.0f, 1e-6f);
}

TEST(obj_scene, texture_options_per_slot)
{
    const MtlModel model(
        "obj_scene_texopt_slots", "newmtl M\nKe 1 1 1\n"
                                  "map_Kd -s 2 2 1 d.png\n"
                                  "map_Ks -o 0.5 0.25 0 d.png\n"
                                  "norm -s 3 3 1 -o 0.2 0.4 0 n.png\n"
                                  "map_Bump -s 4 4 1 -o 0.1 0 0 b.png\n"
                                  "map_Ke -s 2 5 1 e.png\n"
    );
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());

    const scene::UvTransform &diffuse = transform_of(material.phong->diffuse_texture);
    ASSERT_NEAR(diffuse.scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(diffuse.offset.x, 0.0f, 1e-6f);

    const scene::UvTransform &specular = transform_of(material.phong->specular_texture);
    ASSERT_NEAR(specular.scale.x, 1.0f, 1e-6f);
    ASSERT_NEAR(specular.offset.x, 0.5f, 1e-6f);
    ASSERT_NEAR(specular.offset.y, 1.0f - 0.25f - 1.0f, 1e-6f);

    const scene::UvTransform &normal = transform_of(material.normal_texture);
    ASSERT_NEAR(normal.scale.x, 3.0f, 1e-6f);
    ASSERT_NEAR(normal.scale.y, 3.0f, 1e-6f);
    ASSERT_NEAR(normal.offset.x, 0.2f, 1e-6f);
    ASSERT_NEAR(normal.offset.y, 1.0f - 0.4f - 3.0f, 1e-6f);

    const scene::UvTransform &bump = transform_of(material.bump_texture);
    ASSERT_NEAR(bump.scale.x, 4.0f, 1e-6f);
    ASSERT_NEAR(bump.offset.x, 0.1f, 1e-6f);

    const scene::UvTransform &emissive = transform_of(material.emissive_texture);
    ASSERT_NEAR(emissive.scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(emissive.scale.y, 5.0f, 1e-6f);
}

// One file named by several maps is one image, whatever the options, the slots or the
// materials that use it; the image keeps its decoded texels.
TEST(obj_scene, maps_of_one_file_share_an_image)
{
    const std::vector<uint8_t> gray = bmp_1x1(128, 128, 128);
    TmpFile image(tmp_path("obj_scene_shared_gray.bmp"), gray.data(), gray.size());
    const MtlModel model(
        "obj_scene_shared_image",
        "newmtl A\nmap_Kd -s 2 2 1 obj_scene_shared_gray.bmp\n"
        "newmtl B\nmap_Kd -s 5 5 1 obj_scene_shared_gray.bmp\n"
        "map_Bump obj_scene_shared_gray.bmp\n",
        "usemtl A\nf 1 2 3\nusemtl B\nf 3 2 1\n"
    );
    const scene::Scene scene = import_scene_or_fail(model.obj.path);
    ASSERT_EQ(scene.images.size(), size_t{ 1 });
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    const scene::Material &a = scene.materials[0];
    const scene::Material &b = scene.materials[1];
    ASSERT_TRUE(a.phong.has_value() && b.phong.has_value());
    ASSERT_EQ(scene.textures[a.phong->diffuse_texture.texture].image, uint32_t{ 0 });
    ASSERT_EQ(scene.textures[b.phong->diffuse_texture.texture].image, uint32_t{ 0 });
    ASSERT_EQ(scene.textures[b.bump_texture.texture].image, uint32_t{ 0 });
    ASSERT_NEAR(transform_of(a.phong->diffuse_texture).scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(transform_of(b.phong->diffuse_texture).scale.x, 5.0f, 1e-6f);
    ASSERT_EQ(scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_EQ(scene.images[0].levels[0].pixels[0], uint8_t{ 128 });
    ASSERT_EQ(scene.images[0].levels[0].pixels[2], uint8_t{ 128 });
}

// -clamp belongs to the texture that samples an image, not to the image: one file clamped in
// one material and tiled in another is one image under two wrap modes.
TEST(obj_scene, clamp_is_per_map)
{
    TmpFile image(tmp_path("obj_scene_clamp.bmp"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const MtlModel split(
        "obj_scene_clamp_split",
        "newmtl A\nmap_Kd -clamp on obj_scene_clamp.bmp\n"
        "newmtl B\nmap_Kd obj_scene_clamp.bmp\n",
        "usemtl A\nf 1 2 3\nusemtl B\nf 3 2 1\n"
    );
    const scene::Scene split_scene = import_scene_or_fail(split.obj.path);
    ASSERT_EQ(split_scene.images.size(), size_t{ 1 });
    const scene::Sampler *clamped = sampler_of(split_scene, phong_of(split_scene.materials[0]).diffuse_texture);
    ASSERT_TRUE(clamped != nullptr);
    ASSERT_EQ(clamped->wrap_s, scene::Wrap::ClampToEdge);
    const scene::Sampler *tiled = sampler_of(split_scene, phong_of(split_scene.materials[1]).diffuse_texture);
    ASSERT_TRUE(tiled == nullptr || (tiled->wrap_s == scene::Wrap::Repeat && tiled->wrap_t == scene::Wrap::Repeat));

    const MtlModel both(
        "obj_scene_clamp_both",
        "newmtl A\nmap_Kd -clamp on obj_scene_clamp.bmp\n"
        "newmtl B\nmap_Kd -clamp on obj_scene_clamp.bmp\n",
        "usemtl A\nf 1 2 3\nusemtl B\nf 3 2 1\n"
    );
    const scene::Scene both_scene = import_scene_or_fail(both.obj.path);
    ASSERT_EQ(both_scene.images.size(), size_t{ 1 });
    for (const scene::Material &material : both_scene.materials)
    {
        const scene::Sampler *sampler = sampler_of(both_scene, phong_of(material).diffuse_texture);
        ASSERT_TRUE(sampler != nullptr);
        ASSERT_EQ(sampler->wrap_s, scene::Wrap::ClampToEdge);
        ASSERT_EQ(sampler->wrap_t, scene::Wrap::ClampToEdge);
    }
}

TEST(obj_scene, images_decode_on_several_threads)
{
    TmpFile first(tmp_path("obj_scene_par_a.bmp"), k1x1_red_bmp, sizeof(k1x1_red_bmp));
    const std::vector<uint8_t> green = bmp_1x1(0, 255, 0);
    TmpFile second(tmp_path("obj_scene_par_b.bmp"), green.data(), green.size());
    const MtlModel model(
        "obj_scene_parallel", "newmtl A\nmap_Kd obj_scene_par_a.bmp\nnewmtl B\nmap_Kd obj_scene_par_b.bmp\n",
        "usemtl A\nf 1 2 3\nusemtl B\nf 3 2 1\n"
    );
    platform::ThreadPool pool(4);
    importer::ImportOptions options;
    options.pool = &pool;
    const importer::ImportResult result = importer::import_scene(model.obj.path, options);
    ASSERT_TRUE(result.ok);
    const scene::Scene &scene = result.scene;
    ASSERT_EQ(scene.images.size(), size_t{ 2 });
    const scene::Image &a = image_of(scene, phong_of(scene.materials[0]).diffuse_texture);
    const scene::Image &b = image_of(scene, phong_of(scene.materials[1]).diffuse_texture);
    ASSERT_EQ(a.levels.size(), size_t{ 1 });
    ASSERT_EQ(b.levels.size(), size_t{ 1 });
    ASSERT_EQ(a.levels[0].pixels[0], uint8_t{ 255 });
    ASSERT_EQ(b.levels[0].pixels[1], uint8_t{ 255 });
    ASSERT_EQ(b.levels[0].pixels[0], uint8_t{ 0 });
}

// Corners split by a texture seam each take the color of the v line they came from.
TEST(obj_scene, seam_split_vertices_keep_their_color)
{
    TmpFile obj(
        tmp_path("obj_scene_seam_colors.obj"), "v 0 0 0 0.8 0.2 0.1\nv 1 0 0 0.8 0.2 0.1\n"
                                               "v 0 1 0 0.8 0.2 0.1\nv 0 0 1 0.8 0.2 0.1\n"
                                               "vt 0 0\nvt 1 0\nvt 0 1\nvt 0.5 0.5\nvt 0.6 0.6\nvt 0.2 0.8\n"
                                               "f 1/1 2/2 3/3\nf 2/5 1/4 4/6\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    ASSERT_EQ(primitive.vertices.colors[0].values.size(), primitive.vertices.count());
    size_t at_origin = 0;
    for (size_t i = 0; i < primitive.vertices.count(); i++)
    {
        if (primitive.vertices.source_position[i] == 0)
        {
            at_origin++;
            const vec4 &color = primitive.vertices.colors[0].values[i];
            ASSERT_NEAR(color.x, 0.8f, 1e-6f);
            ASSERT_NEAR(color.y, 0.2f, 1e-6f);
            ASSERT_NEAR(color.z, 0.1f, 1e-6f);
        }
    }
    ASSERT_EQ(at_origin, size_t{ 2 });
}

// A file whose faces are all `s off` states smoothing, every group 0, which is not the same as a
// file with no `s` at all; a `# s 1` comment states nothing.
TEST(obj_scene, smoothing_directives_reach_every_face)
{
    const auto groups_of = [](const char *name, const std::string &contents)
    {
        TmpFile obj(tmp_path(name), contents);
        const scene::Scene scene = import_scene_or_fail(obj.path);
        ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
        std::vector<uint32_t> groups;
        for (const scene::Primitive &primitive : scene.meshes[0].primitives)
        {
            ASSERT_EQ(primitive.faces.smoothing_kind, scene::SmoothingKind::Ids);
            groups.insert(
                groups.end(), primitive.faces.smoothing_groups.begin(), primitive.faces.smoothing_groups.end()
            );
        }
        return groups;
    };
    const std::string fold = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 -1 0.2\n";

    const std::vector<uint32_t> split = groups_of("obj_scene_sg_split.obj", fold + "s 1\nf 1 2 3\ns 2\nf 2 1 4\n");
    ASSERT_EQ(split.size(), size_t{ 2 });
    ASSERT_EQ(split[0], uint32_t{ 1 });
    ASSERT_EQ(split[1], uint32_t{ 2 });

    const std::vector<uint32_t> off = groups_of("obj_scene_sg_off.obj", fold + "s off\nf 1 2 3\nf 2 1 4\n");
    ASSERT_EQ(off.size(), size_t{ 2 });
    ASSERT_EQ(off[0], uint32_t{ 0 });
    ASSERT_EQ(off[1], uint32_t{ 0 });

    ASSERT_TRUE(groups_of("obj_scene_sg_comment.obj", "# s 1\n" + fold + "f 1 2 3\nf 2 1 4\n").empty());

    const std::vector<uint32_t> across =
        groups_of("obj_scene_sg_shapes.obj", fold + "s 1\ng shapeA\nf 1 2 3\ng shapeB\nf 2 1 4\n");
    ASSERT_EQ(across.size(), size_t{ 2 });
    ASSERT_EQ(across[0], uint32_t{ 1 });
    ASSERT_EQ(across[1], uint32_t{ 1 });
}

// Exporters write Ni 0 for an unset index. Phong keeps the raw value, which prep filters; the
// PBR index stays at its default, since only glTF can author ior 0.
TEST(obj_scene, ni_zero_leaves_the_ior_unset)
{
    TmpFile mtl(tmp_path("obj_scene_ni0.mtl"), "newmtl m\nKd 1 1 1\nNi 0\n");
    TmpFile obj(
        tmp_path("obj_scene_ni0.obj"), "mtllib obj_scene_ni0.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_NEAR(material.phong.value_or(scene::Phong{}).optical_density.value_or(-1.0f), 0.0f, 0.0f);
    ASSERT_NEAR(material.ior, 1.5f, 0.0f);
}

// MTL has no sidedness key, and Ni is optional.
TEST(obj_scene, mtl_without_ni_states_no_sidedness_or_optical_density)
{
    TmpFile mtl(tmp_path("obj_scene_sided.mtl"), "newmtl m\nKd 1 1 1\n");
    TmpFile obj(
        tmp_path("obj_scene_sided.obj"), "mtllib obj_scene_sided.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    ASSERT_EQ(scene.materials[0].sidedness, scene::Sidedness::Unstated);
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    ASSERT_FALSE(scene.materials[0].phong.value_or(scene::Phong{}).optical_density.has_value());
}
