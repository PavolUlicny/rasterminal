#include "tests/inline_bmp.h"
#include "tests/loader_util.h"
#include "tests/test.h"

#include "src/import/import.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <cmath>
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

    size_t origin_vertices = 0;
    for (size_t i = 0; i < primitive.vertices.positions.size(); i++)
    {
        const vec3 &position = primitive.vertices.positions[i];
        if (position.x == 0.0f && position.y == 0.0f && position.z == 0.0f)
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

    TmpFile white(
        tmp_path("obj_scene_white_colors.obj"), "v 0 0 0 1 1 1\n"
                                                "v 1 0 0 1 1 1\n"
                                                "v 0 1 0 1 1 1\n"
                                                "f 1 2 3\n"
    );
    const scene::Scene white_scene = import_scene_or_fail(white.path);
    ASSERT_TRUE(white_scene.meshes[0].primitives[0].vertices.colors.empty());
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
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Unspecified);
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
    ASSERT_NEAR(phong.optical_density, 1.33f, 1e-6f);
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
    ASSERT_NEAR(material.roughness, 0.0f, 1e-6f);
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
            ASSERT_TRUE(property.value == std::to_string(0.125f));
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
    // tinyobjloader's -o/-s parsers read up to three values, so the unused third component is
    // explicit before the next option.
    TmpFile mtl(
        tmp_path("obj_scene_texopt.mtl"), "newmtl M\n"
                                          "map_Kd -clamp on -o 0.25 0.5 0 -s 2 3 1 d.png\n"
                                          "map_Bump -bm 0.5 -imfchan z h.png\n"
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

// Keys a material's block does not state keep the scene's Phong defaults, not
// tinyobjloader's: diffuse 0.8, shininess 0, transmission filter 1 and illum -1. A map does
// not state the factor it scales, so `bare` keeps the defaults beside its texture.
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

// Keys tinyobjloader does not map become the material's properties, in file order.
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

// LoadMtl names an unknown key up to its first space, so a tab before it stays in the name.
TEST(obj_scene, unknown_mtl_key_with_a_tab_keeps_loadmtl_name)
{
    TmpFile mtl(tmp_path("obj_scene_tabkey.mtl"), "newmtl U\nzebra\t1 2\n");
    TmpFile obj(
        tmp_path("obj_scene_tabkey.obj"), "mtllib obj_scene_tabkey.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl U\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_EQ(material.extras.properties.size(), size_t{ 1 });
    ASSERT_TRUE(material.extras.properties[0].name == "zebra\t1");
}

// A NUL inside a newmtl name ends the name for LoadMtl but not for the key scan; the import
// still loads and keeps tinyobjloader's values.
TEST(obj_scene, mtl_scan_disagreement_does_not_fail_the_import)
{
    const std::string text("newmtl \0junk\nnewmtl A\nKd 1 0 0\n", 31);
    TmpFile mtl(tmp_path("obj_scene_nulname.mtl"), text);
    TmpFile obj(
        tmp_path("obj_scene_nulname.obj"),
        "mtllib obj_scene_nulname.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl A\nf 1 2 3\n"
    );
    const scene::Scene scene = import_scene_or_fail(obj.path);
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_NEAR(material.phong->diffuse.x, 1.0f, 1e-6f);
}

// tinyobjloader ends a line at a bare carriage return too, so the continuation pre-scan does.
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
    if (std::filesystem::exists(std::filesystem::u8path(tmp_path("obj_scene_resolve.mtl"))))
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
