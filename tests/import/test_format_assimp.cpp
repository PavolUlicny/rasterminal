#include "tests/test.h"

#include "src/import/context.h"
#include "src/import/formats/formats.h"
#include "src/import/import.h"
#include "src/import/registry.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>

namespace
{
    const importer::FormatHandler ASSIMP_TABLE[] = {
        { "Assimp test", { ".dae", ".off", ".ac", ".x" }, importer::load_assimp },
    };

    importer::ImportResult import_path(const std::string &path)
    {
        return importer::import_scene(
            path, importer::ImportOptions{}, importer::HandlerTable{ ASSIMP_TABLE, std::size(ASSIMP_TABLE) }
        );
    }

    class TempModel
    {
      public:
        TempModel(const std::string &name, const std::string &contents)
            : path_((std::filesystem::temp_directory_path() / name).u8string())
        {
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(contents.data(), 1, contents.size(), out);
            const int closed = std::fclose(out);
            if (written != contents.size() || closed != 0)
            {
                std::remove(path_.c_str());
                ASSERT_FAIL("short write while building an Assimp fixture");
            }
        }
        ~TempModel()
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
        TempModel(const TempModel &) = delete;
        TempModel &operator=(const TempModel &) = delete;
        TempModel(TempModel &&) = delete;
        TempModel &operator=(TempModel &&) = delete;

        [[nodiscard]] const std::string &path() const noexcept { return path_; }

      private:
        std::string path_;
    };

    scene::Scene import_scene_ok(const std::string &name, const std::string &contents, const char *suffix = "")
    {
        const TempModel file(name + suffix, contents);
        importer::ImportResult result = import_path(file.path());
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + name + " failed: " + result.error);
        }
        return std::move(result.scene);
    }

    // The lead checked this file against Assimp: one triangle mesh (the quad and the
    // triangle) and one line mesh, on the parent and its child.
    std::string collada_model(const std::string &matrix)
    {
        return R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><authoring_tool>rasterminal test</authoring_tool></contributor>
    <unit name="centimeter" meter="0.01"/>
    <up_axis>Y_UP</up_axis>
  </asset>
  <library_geometries>
    <geometry id="shape" name="Shape">
      <mesh>
        <source id="shape-pos">
          <float_array id="shape-pos-array" count="15">0 0 0 1 0 0 1 1 0 0 1 0 2 0 0</float_array>
          <technique_common>
            <accessor source="#shape-pos-array" count="5" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="shape-vtx">
          <input semantic="POSITION" source="#shape-pos"/>
        </vertices>
        <polylist count="2">
          <input semantic="VERTEX" source="#shape-vtx" offset="0"/>
          <vcount>4 3</vcount>
          <p>0 1 2 3 1 4 2</p>
        </polylist>
        <lines count="1">
          <input semantic="VERTEX" source="#shape-vtx" offset="0"/>
          <p>0 4</p>
        </lines>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="scene" name="Scene">
      <node id="parent" name="Parent">
        <matrix>)" +
               matrix + R"(</matrix>
        <instance_geometry url="#shape"/>
        <node id="child" name="Child">
          <translate>0 0 5</translate>
          <instance_geometry url="#shape"/>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#scene"/>
  </scene>
</COLLADA>
)";
    }

    constexpr const char *kAc3dTriangle = "AC3Db\n"
                                          "MATERIAL \"mat\" rgb 1 1 1 amb 0.2 0.2 0.2 emis 0 0 0 spec 0 0 0 "
                                          "shi 0 trans 0\n"
                                          "OBJECT world\n"
                                          "kids 1\n"
                                          "OBJECT poly\n"
                                          "mat 0\n"
                                          "numvert 3\n"
                                          "0 0 0\n"
                                          "1 0 0\n"
                                          "0 -1 2\n"
                                          "numsurf 1\n"
                                          "SURF 0x10\n"
                                          "mat 0\n"
                                          "refs 3\n"
                                          "0 0 0\n"
                                          "1 0 0\n"
                                          "2 0 0\n"
                                          "kids 0\n";

    constexpr const char *kOffByteColors = "COFF\n"
                                           "3 1 0\n"
                                           "0 0 0 255 0 0 255\n"
                                           "1 0 0 0 255 0 255\n"
                                           "0 1 0 0 0 255 255\n"
                                           "3 0 1 2 0 0 0 255\n";

    constexpr const char *kOffByteAlpha = "COFF\n"
                                          "3 1 0\n"
                                          "0 0 0 255 0 0 128\n"
                                          "1 0 0 0 255 0 128\n"
                                          "0 1 0 0 0 255 128\n"
                                          "3 0 1 2 0 0 0 128\n";

    // The middle normal is zero, so the whole primitive keeps no normals.
    constexpr const char *kXZeroNormal = R"(xof 0303txt 0032
Frame Root {
  Mesh Triangle {
    3;
    0;0;0;,
    1;0;0;,
    0;1;0;;
    1;
    3;0,1,2;;
    MeshNormals {
      3;
      0;1;0;,
      0;0;0;,
      0;0;1;;
      1;
      3;0,1,2;;
    }
  }
}
)";

    const scene::Primitive &only_primitive(const scene::Scene &scene)
    {
        ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
        ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 1 });
        return scene.meshes[0].primitives[0];
    }

    bool has_property(const scene::Extras &extras, const std::string &name, const std::string &value)
    {
        return std::any_of(
            extras.properties.begin(), extras.properties.end(), [&name, &value](const scene::Property &property)
            { return property.name == name && property.value == value; }
        );
    }
} // namespace

TEST(assimp_scene, hierarchy_and_instancing)
{
    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_hierarchy", collada_model("1 0 0 1 0 1 0 2 0 0 1 3 0 0 0 1"), ".dae");

    ASSERT_EQ(scene.nodes.size(), size_t{ 3 });
    ASSERT_TRUE(scene.nodes[0].name == "scene");
    ASSERT_TRUE(scene.nodes[1].name == "parent");
    ASSERT_TRUE(scene.nodes[2].name == "child");

    ASSERT_EQ(scene.nodes[0].parent, scene::NONE);
    ASSERT_EQ(scene.nodes[1].parent, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[2].parent, uint32_t{ 1 });
    ASSERT_EQ(scene.nodes[0].children.size(), size_t{ 1 });
    ASSERT_EQ(scene.nodes[0].children[0], uint32_t{ 1 });
    ASSERT_EQ(scene.nodes[1].children.size(), size_t{ 1 });
    ASSERT_EQ(scene.nodes[1].children[0], uint32_t{ 2 });
    ASSERT_TRUE(scene.nodes[2].children.empty());

    ASSERT_FALSE(scene.nodes[0].local.matrix.has_value());
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.x, 0.01, 1e-9);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.y, 0.01, 1e-9);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.z, 0.01, 1e-9);

    ASSERT_FALSE(scene.nodes[1].local.matrix.has_value());
    ASSERT_NEAR(scene.nodes[1].local.trs.translation.x, 1.0, 1e-9);
    ASSERT_NEAR(scene.nodes[1].local.trs.translation.y, 2.0, 1e-9);
    ASSERT_NEAR(scene.nodes[1].local.trs.translation.z, 3.0, 1e-9);

    ASSERT_TRUE(scene.nodes[1].mesh != scene::NONE);
    ASSERT_EQ(scene.nodes[1].mesh, scene.nodes[2].mesh);
    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    ASSERT_TRUE(scene.meshes[0].name == "shape");
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 2 });

    const scene::Primitive &triangles = scene.meshes[0].primitives[0];
    ASSERT_EQ(triangles.topology, scene::Topology::Triangles);
    ASSERT_EQ(triangles.indices.size(), size_t{ 9 });
    ASSERT_EQ(triangles.vertices.positions.size(), size_t{ 5 });
    ASSERT_TRUE(triangles.vertices.normals.empty());

    const scene::Primitive &lines = scene.meshes[0].primitives[1];
    ASSERT_EQ(lines.topology, scene::Topology::Lines);
    ASSERT_EQ(lines.indices.size(), size_t{ 2 });
    ASSERT_EQ(lines.vertices.positions.size(), size_t{ 2 });
    ASSERT_TRUE(lines.vertices.normals.empty());

    ASSERT_EQ(scene.scenes.size(), size_t{ 1 });
    ASSERT_EQ(scene.default_scene, uint32_t{ 0 });
    ASSERT_EQ(scene.scenes[0].nodes.size(), size_t{ 1 });
    ASSERT_EQ(scene.scenes[0].nodes[0], uint32_t{ 0 });

    ASSERT_TRUE(scene.source.format == "Assimp");
    ASSERT_TRUE(scene.source.generator == "rasterminal test");
    ASSERT_TRUE(has_property(scene.extras, "assimp_importer", "Collada Importer"));
    ASSERT_TRUE(has_property(scene.extras, "assimp_format", "Collada Importer"));
}

TEST(assimp_scene, sheared_matrix_kept)
{
    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_sheared", collada_model("1 0.5 0 0 0 1 0 0 0 0 1 0 0 0 0 1"), ".dae");

    ASSERT_EQ(scene.nodes.size(), size_t{ 3 });
    ASSERT_TRUE(scene.nodes[1].local.matrix.has_value());
    const scene::dmat4 matrix = scene.nodes[1].local.matrix.value_or(scene::dmat4{});
    ASSERT_EQ(matrix.m.size(), size_t{ 16 });
    ASSERT_NEAR(matrix.m[0], 1.0, 0.0);
    ASSERT_NEAR(matrix.m[1], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[2], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[3], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[4], 0.5, 0.0);
    ASSERT_NEAR(matrix.m[5], 1.0, 0.0);
    ASSERT_NEAR(matrix.m[6], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[7], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[8], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[9], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[10], 1.0, 0.0);
    ASSERT_NEAR(matrix.m[11], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[12], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[13], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[14], 0.0, 0.0);
    ASSERT_NEAR(matrix.m[15], 1.0, 0.0);
}

TEST(assimp_scene, zup_root_rotation)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_zup", kAc3dTriangle, ".ac");

    ASSERT_EQ(scene.nodes.size(), size_t{ 2 });
    ASSERT_FALSE(scene.nodes[0].local.matrix.has_value());
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.x, -0.70710678118654752, 1e-12);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.y, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.z, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.w, 0.70710678118654752, 1e-12);
    ASSERT_NEAR(scene.nodes[0].local.trs.translation.x, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.translation.y, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.translation.z, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.x, 1.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.y, 1.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.z, 1.0, 0.0);
    ASSERT_EQ(scene.source.up, scene::Axis::PosZ);
}

TEST(assimp_scene, off_byte_colors)
{
    const scene::Scene bytes = import_scene_ok("rasterminal_assimp_off_bytes", kOffByteColors, ".off");
    const scene::Primitive &byte_primitive = only_primitive(bytes);
    ASSERT_EQ(byte_primitive.vertices.colors.size(), size_t{ 1 });
    const scene::ColorSet &byte_colors = byte_primitive.vertices.colors[0];
    ASSERT_EQ(byte_colors.values.size(), size_t{ 3 });
    ASSERT_FALSE(byte_colors.has_alpha);
    for (const vec4 &color : byte_colors.values)
    {
        ASSERT_TRUE(color.x >= 0.0f && color.x <= 1.0f);
        ASSERT_TRUE(color.y >= 0.0f && color.y <= 1.0f);
        ASSERT_TRUE(color.z >= 0.0f && color.z <= 1.0f);
    }
    ASSERT_NEAR(byte_colors.values[0].x, 1.0f, 1e-6f);
    ASSERT_NEAR(byte_colors.values[0].y, 0.0f, 0.0f);
    ASSERT_NEAR(byte_colors.values[0].z, 0.0f, 0.0f);
    ASSERT_NEAR(byte_colors.values[0].w, 1.0f, 0.0f);

    const scene::Scene alpha = import_scene_ok("rasterminal_assimp_off_alpha", kOffByteAlpha, ".off");
    const scene::Primitive &alpha_primitive = only_primitive(alpha);
    ASSERT_EQ(alpha_primitive.vertices.colors.size(), size_t{ 1 });
    const scene::ColorSet &alpha_colors = alpha_primitive.vertices.colors[0];
    ASSERT_EQ(alpha_colors.values.size(), size_t{ 3 });
    ASSERT_TRUE(alpha_colors.has_alpha);
    ASSERT_NEAR(alpha_colors.values[0].w, 128.0f / 255.0f, 1e-6f);
}

TEST(assimp_scene, normals_all_or_none)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_zero_normal", kXZeroNormal, ".x");
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_TRUE(primitive.vertices.normals.empty());
    ASSERT_TRUE(primitive.vertices.tangents.empty());
}

TEST(assimp_scene, precheck_reason_is_the_error)
{
    const TempModel file("rasterminal_assimp_oversized.off", "OFF\n999999999 1 0\n");
    const importer::ImportResult result = import_path(file.path());
    ASSERT_FALSE(result.ok);
    const std::string expected = "declared vertex or face count in '" + file.path() + "' exceeds the file size";
    ASSERT_TRUE(result.error == expected);
}

TEST(assimp_scene, unsupported_extension)
{
    const TempModel file("rasterminal_assimp_unsupported.qqq", "anything");
    importer::ImportContext ctx;
    ctx.path = file.path();
    ctx.extension = ".qqq";
    scene::Scene scene;
    ASSERT_FALSE(importer::load_assimp(ctx, scene));
    ASSERT_TRUE(ctx.error == "Assimp does not read '.qqq' files");
}
