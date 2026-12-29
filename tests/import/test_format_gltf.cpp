#include "tests/draco_cube_alpha.h"
#include "tests/draco_cube_bitstream.h"
#include "tests/draco_cube_color.h"
#include "tests/draco_tri_uv1.h"
#include "tests/image_fixtures.h"
#include "tests/ktx2_fixtures.h"
#include "tests/test.h"
#include "tests/webp_fixtures.h"

#include "src/import/byte_reader.h"
#include "src/import/decode/draco.h"
#include "src/import/formats/formats.h"
#include "src/import/import.h"
#include "src/import/registry.h"
#include "src/scene/attributes.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/platform/path.h"
#include "tests/import/gltf_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "meshoptimizer.h"

namespace
{
    using gltf_test::make_glb;
    using gltf_test::make_padded_glb;
    using gltf_test::put_f32_le;
    using gltf_test::put_u16_le;
    using gltf_test::put_u8;
    using gltf_test::text_bytes;

    const importer::FormatHandler GLTF_TABLE[] = {
        { "glTF", { ".gltf", ".glb" }, importer::load_gltf },
    };

    // -ffast-math in Release turns the accessors' normalizing division into a reciprocal
    // multiply, which can land one ulp away from the constant the test divides.
    constexpr float normalized_tolerance = 1e-6f;

    void put_floats(std::vector<uint8_t> &out, const std::vector<float> &values)
    {
        for (const float value : values)
        {
            put_f32_le(out, value);
        }
    }

    class GltfFile
    {
      public:
        GltfFile(const std::string &name, const std::vector<uint8_t> &bytes)
            : path_(platform::path_utf8(std::filesystem::temp_directory_path() / ("rasterminal_format_gltf_" + name)))
        {
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            // An empty vector's data() may be null, which fwrite rejects even for zero bytes.
            const size_t written = bytes.empty() ? 0 : std::fwrite(bytes.data(), 1, bytes.size(), out);
            const int closed = std::fclose(out);
            if (written != bytes.size() || closed != 0)
            {
                std::remove(path_.c_str());
                ASSERT_FAIL("short write while building a glTF fixture");
            }
        }
        ~GltfFile()
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
        GltfFile(const GltfFile &) = delete;
        GltfFile &operator=(const GltfFile &) = delete;
        GltfFile(GltfFile &&) = delete;
        GltfFile &operator=(GltfFile &&) = delete;

        [[nodiscard]] const std::string &path() const noexcept { return path_; }

      private:
        std::string path_;
    };

    // A file a fixture writes beside the glTF, which lives in the system temporary directory.
    class ExternalFile
    {
      public:
        ExternalFile(std::filesystem::path path, const std::vector<uint8_t> &bytes) : path_(std::move(path))
        {
            std::error_code ec;
            std::filesystem::create_directories(path_.parent_path(), ec);
            std::FILE *out = std::fopen(platform::path_utf8(path_).c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            // An empty vector's data() may be null, which fwrite rejects even for zero bytes.
            const size_t written = bytes.empty() ? 0 : std::fwrite(bytes.data(), 1, bytes.size(), out);
            const int closed = std::fclose(out);
            if (written != bytes.size() || closed != 0)
            {
                std::remove(platform::path_utf8(path_).c_str());
                ASSERT_FAIL("short write while building an external file fixture");
            }
        }
        ~ExternalFile()
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
            std::filesystem::remove(path_.parent_path(), ec);
        }
        ExternalFile(const ExternalFile &) = delete;
        ExternalFile &operator=(const ExternalFile &) = delete;
        ExternalFile(ExternalFile &&) = delete;
        ExternalFile &operator=(ExternalFile &&) = delete;

      private:
        std::filesystem::path path_;
    };

    importer::ImportResult import_path(const std::string &path)
    {
        return importer::import_scene(
            path, importer::ImportOptions{}, importer::HandlerTable{ GLTF_TABLE, std::size(GLTF_TABLE) }
        );
    }

    importer::ImportResult import_glb(const std::string &name, const std::string &json, const std::vector<uint8_t> &bin)
    {
        const GltfFile file(name + ".glb", make_padded_glb(json, bin));
        return import_path(file.path());
    }

    importer::ImportResult import_json(const std::string &name, const std::string &json)
    {
        const GltfFile file(name + ".gltf", text_bytes(json));
        return import_path(file.path());
    }

    scene::Scene import_json_ok(const std::string &name, const std::string &json)
    {
        importer::ImportResult result = import_json(name, json);
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + name + " failed: " + result.error);
        }
        return std::move(result.scene);
    }

    bool has_note(const importer::ImportResult &result, const std::string &expected)
    {
        const std::vector<std::string> &messages = result.diagnostics.messages();
        return std::ranges::any_of(messages, [&expected](const std::string &message) { return message == expected; });
    }

    std::string base64_encode(const std::vector<uint8_t> &bytes)
    {
        constexpr char ALPHABET[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        for (size_t i = 0; i < bytes.size(); i += 3)
        {
            const size_t remaining = bytes.size() - i;
            const uint32_t first = bytes[i];
            const uint32_t second = remaining > 1 ? bytes[i + 1] : 0;
            const uint32_t third = remaining > 2 ? bytes[i + 2] : 0;
            const uint32_t triple = (first << 16U) | (second << 8U) | third;
            out.push_back(ALPHABET[(triple >> 18U) & 0x3FU]);
            out.push_back(ALPHABET[(triple >> 12U) & 0x3FU]);
            out.push_back(remaining > 1 ? ALPHABET[(triple >> 6U) & 0x3FU] : '=');
            out.push_back(remaining > 2 ? ALPHABET[triple & 0x3FU] : '=');
        }
        return out;
    }

    scene::Scene import_glb_ok(const std::string &name, const std::string &json, const std::vector<uint8_t> &bin)
    {
        importer::ImportResult result = import_glb(name, json, bin);
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + name + " failed: " + result.error);
        }
        return std::move(result.scene);
    }

    // One accessor in a generated fixture, encoded in its own buffer view.
    struct AttributeData
    {
        std::string attribute;
        std::string type;
        int component_type = 5126;
        bool normalized = false;
        std::vector<uint8_t> data;
    };

    // A GLB with one triangle-list primitive over `vertex_count` vertices: every accessor
    // gets a tightly packed little-endian view, and `indices` becomes a UNSIGNED_SHORT one.
    importer::ImportResult import_attributes(
        const std::string &name,
        size_t vertex_count,
        const std::vector<AttributeData> &attributes,
        const std::vector<uint16_t> &indices,
        int mode = 4,
        const std::string &extensions = "",
        int material = -1,
        const std::string &material_json = "{}",
        const std::string &root_json = ""
    )
    {
        std::vector<uint8_t> bin;
        std::string names;
        std::string accessors;
        std::string views;
        for (size_t i = 0; i < attributes.size(); ++i)
        {
            const AttributeData &attribute = attributes[i];
            while (bin.size() % 4 != 0)
            {
                bin.push_back(0);
            }
            const size_t offset = bin.size();
            bin.insert(bin.end(), attribute.data.begin(), attribute.data.end());
            if (i != 0)
            {
                names += ",";
                accessors += ",";
                views += ",";
            }
            names += R"(")" + attribute.attribute + R"(":)" + std::to_string(i);
            accessors += R"({"bufferView":)" + std::to_string(i) + R"(,"componentType":)" +
                         std::to_string(attribute.component_type);
            if (attribute.normalized)
            {
                accessors += R"(,"normalized":true)";
            }
            accessors += R"(,"count":)" + std::to_string(vertex_count) + R"(,"type":")" + attribute.type + R"("})";
            views += R"({"buffer":0,"byteOffset":)" + std::to_string(offset) + R"(,"byteLength":)" +
                     std::to_string(attribute.data.size()) + "}";
        }
        std::string primitive = R"({"attributes":{)" + names + "}";
        if (material >= 0)
        {
            primitive += R"(,"material":)" + std::to_string(material);
        }
        if (!indices.empty())
        {
            std::string extra_accessor;
            std::string extra_view;
            while (bin.size() % 4 != 0)
            {
                bin.push_back(0);
            }
            const size_t offset = bin.size();
            for (const uint16_t index : indices)
            {
                put_u16_le(bin, index);
            }
            const std::string accessor_index = std::to_string(attributes.size());
            primitive += R"(,"indices":)" + accessor_index;
            extra_accessor = R"(,{"bufferView":)" + std::to_string(attributes.size()) +
                             R"(,"componentType":5123,"count":)" + std::to_string(indices.size()) +
                             R"(,"type":"SCALAR"})";
            extra_view = R"(,{"buffer":0,"byteOffset":)" + std::to_string(offset) + R"(,"byteLength":)" +
                         std::to_string(indices.size() * 2) + "}";
            views += extra_view;
            accessors += extra_accessor;
        }
        primitive += R"(,"mode":)" + std::to_string(mode);
        if (!extensions.empty())
        {
            primitive += R"(,"extensions":{)" + extensions + "}";
        }
        primitive += "}";

        const std::string materials = material >= 0 ? R"("materials":[)" + material_json + "]," + root_json : "";
        const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                                 R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)" +
                                 materials + R"("meshes":[{"primitives":[)" + primitive + R"(]}],"accessors":[)" +
                                 accessors + R"(],"bufferViews":[)" + views + R"(],"buffers":[{"byteLength":)" +
                                 std::to_string(bin.size()) + "}]}";
        return import_glb(name, json, bin);
    }

    std::vector<float> quad_positions()
    {
        return { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f };
    }

    std::vector<uint8_t> floats(std::initializer_list<float> values)
    {
        std::vector<uint8_t> out;
        for (const float value : values)
        {
            put_f32_le(out, value);
        }
        return out;
    }

    const scene::CustomAttribute *custom_attribute(const scene::Primitive &primitive, const std::string &name)
    {
        for (const scene::CustomAttribute &attribute : primitive.vertices.custom)
        {
            if (attribute.name == name)
            {
                return &attribute;
            }
        }
        return nullptr;
    }

    // One primitive of `spec.mode` with positions at (i, i + 0.5, 2i) and optional indices.
    struct PrimitiveSpec
    {
        size_t vertices = 0;
        int mode = 4;
        std::vector<uint16_t> indices;
    };

    importer::ImportResult import_primitive(const std::string &name, const PrimitiveSpec &spec)
    {
        std::vector<uint8_t> bin;
        for (size_t i = 0; i < spec.vertices; ++i)
        {
            put_f32_le(bin, static_cast<float>(i));
            put_f32_le(bin, static_cast<float>(i) + 0.5f);
            put_f32_le(bin, static_cast<float>(i * 2));
        }
        const size_t position_bytes = bin.size();
        for (const uint16_t index : spec.indices)
        {
            put_u16_le(bin, index);
        }

        std::string primitive = R"({"attributes":{"POSITION":0},"mode":)" + std::to_string(spec.mode);
        std::string index_accessor;
        std::string index_view;
        if (!spec.indices.empty())
        {
            primitive += R"(,"indices":1)";
            index_accessor = R"(,{"bufferView":1,"componentType":5123,"count":)" + std::to_string(spec.indices.size()) +
                             R"(,"type":"SCALAR"})";
            index_view = R"(,{"buffer":0,"byteOffset":)" + std::to_string(position_bytes) + R"(,"byteLength":)" +
                         std::to_string(spec.indices.size() * 2) + "}";
        }
        primitive += "}";
        const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                                 R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                                 R"("meshes":[{"primitives":[)" +
                                 primitive + R"(]}],"accessors":[{"bufferView":0,"componentType":5126,"count":)" +
                                 std::to_string(spec.vertices) + R"(,"type":"VEC3"})" + index_accessor +
                                 R"(],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" +
                                 std::to_string(position_bytes) + "}" + index_view + R"(],"buffers":[{"byteLength":)" +
                                 std::to_string(bin.size()) + "}]}";
        return import_glb(name, json, bin);
    }

    void
    check_indices(const importer::ImportResult &result, scene::Topology topology, const std::vector<uint32_t> &expected)
    {
        if (!result.ok)
        {
            ASSERT_FAIL("import failed: " + result.error);
        }
        ASSERT_EQ(result.scene.meshes.size(), size_t{ 1 });
        ASSERT_EQ(result.scene.meshes[0].primitives.size(), size_t{ 1 });
        const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
        ASSERT_EQ(primitive.topology, topology);
        ASSERT_EQ(primitive.indices.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
        {
            ASSERT_EQ(primitive.indices[i], expected[i]);
        }
    }

    void check_no_optional_material_blocks(const scene::Material &material)
    {
        ASSERT_FALSE(material.specular_glossiness.has_value());
        ASSERT_FALSE(material.clearcoat.has_value());
        ASSERT_FALSE(material.sheen.has_value());
        ASSERT_FALSE(material.transmission.has_value());
        ASSERT_FALSE(material.volume.has_value());
        ASSERT_FALSE(material.specular.has_value());
        ASSERT_FALSE(material.iridescence.has_value());
        ASSERT_FALSE(material.anisotropy.has_value());
        ASSERT_FALSE(material.diffuse_transmission.has_value());
        ASSERT_FALSE(material.phong.has_value());
        ASSERT_FALSE(material.subsurface.has_value());
    }

    std::string material_extensions_json()
    {
        std::string textures;
        for (int i = 0; i < 16; ++i)
        {
            textures += i == 0 ? "" : ",";
            textures += R"({"name":"t)" + std::to_string(i) + R"("})";
        }

        const auto extension_material =
            [](const std::string &name, const std::string &extension, const std::string &body)
        { return R"({"name":")" + name + R"(","extensions":{")" + extension + R"(":{)" + body + "}}}"; };

        std::vector<std::string> materials;
        materials.push_back(extension_material(
            "specular_glossiness", "KHR_materials_pbrSpecularGlossiness",
            R"("diffuseFactor":[0.1,0.2,0.3,0.4],"diffuseTexture":{"index":0},)"
            R"("specularFactor":[0.5,0.6,0.7],"glossinessFactor":0.2,)"
            R"("specularGlossinessTexture":{"index":1})"
        ));
        materials.push_back(extension_material(
            "clearcoat", "KHR_materials_clearcoat",
            R"("clearcoatFactor":0.3,"clearcoatTexture":{"index":2},)"
            R"("clearcoatRoughnessFactor":0.4,"clearcoatRoughnessTexture":{"index":3},)"
            R"("clearcoatNormalTexture":{"index":4,"scale":0.8})"
        ));
        materials.push_back(extension_material(
            "sheen", "KHR_materials_sheen",
            R"("sheenColorFactor":[0.2,0.4,0.6],"sheenColorTexture":{"index":5},)"
            R"("sheenRoughnessFactor":0.7,"sheenRoughnessTexture":{"index":6})"
        ));
        materials.push_back(extension_material(
            "transmission", "KHR_materials_transmission",
            R"("transmissionFactor":0.4,"transmissionTexture":{"index":7})"
        ));
        materials.push_back(extension_material(
            "volume", "KHR_materials_volume",
            R"("thicknessFactor":0.6,"thicknessTexture":{"index":8},)"
            R"("attenuationDistance":3.5,"attenuationColor":[0.1,0.2,0.3])"
        ));
        materials.push_back(extension_material(
            "specular", "KHR_materials_specular",
            R"("specularFactor":0.5,"specularTexture":{"index":9},)"
            R"("specularColorFactor":[0.2,0.3,0.4],"specularColorTexture":{"index":10})"
        ));
        materials.push_back(extension_material(
            "iridescence", "KHR_materials_iridescence",
            R"("iridescenceFactor":0.6,"iridescenceTexture":{"index":11},"iridescenceIor":1.4,)"
            R"("iridescenceThicknessMinimum":200.0,"iridescenceThicknessMaximum":600.0,)"
            R"("iridescenceThicknessTexture":{"index":12})"
        ));
        materials.push_back(extension_material(
            "anisotropy", "KHR_materials_anisotropy",
            R"("anisotropyStrength":0.8,"anisotropyRotation":0.7,)"
            R"("anisotropyTexture":{"index":13})"
        ));
        materials.push_back(extension_material(
            "diffuse_transmission", "KHR_materials_diffuse_transmission",
            R"("diffuseTransmissionFactor":0.9,"diffuseTransmissionTexture":{"index":14},)"
            R"("diffuseTransmissionColorFactor":[0.1,0.2,0.3],)"
            R"("diffuseTransmissionColorTexture":{"index":15})"
        ));
        materials.emplace_back(R"({"name":"none"})");

        std::string joined;
        for (const std::string &material : materials)
        {
            if (!joined.empty())
            {
                joined += ',';
            }
            joined += material;
        }
        return R"({"asset":{"version":"2.0"},"textures":[)" + textures + R"(],"materials":[)" + joined + "]}";
    }
} // namespace

TEST(gltf_scene, indexed_triangle)
{
    std::vector<uint8_t> bin;
    const float positions[] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f };
    const float normals[] = { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f };
    const float uvs[] = { 0.25f, 0.25f, 0.5f, 0.5f, 0.75f, 0.75f };
    put_floats(bin, std::vector<float>(positions, positions + 9));
    put_floats(bin, std::vector<float>(normals, normals + 9));
    put_floats(bin, std::vector<float>(uvs, uvs + 6));
    put_u16_le(bin, 2);
    put_u16_le(bin, 0);
    put_u16_le(bin, 1);

    const std::string json = R"({"asset":{"version":"2.0","generator":"unit test","copyright":"none"},)"
                             R"("scene":0,"scenes":[{"name":"scene","nodes":[0]}],)"
                             R"("nodes":[{"name":"node","mesh":0}],)"
                             R"("meshes":[{"name":"triangle","primitives":[{"attributes":)"
                             R"({"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],)"
                             R"("materials":[{"name":"material"}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"},)"
                             R"({"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}],)"
                             R"("bufferViews":[)"
                             R"({"buffer":0,"byteOffset":0,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":36,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":72,"byteLength":24},)"
                             R"({"buffer":0,"byteOffset":96,"byteLength":6}],)"
                             R"("buffers":[{"byteLength":102}]})";
    const scene::Scene scene = import_glb_ok("indexed_triangle", json, bin);

    ASSERT_TRUE(scene.source.format == "glTF");
    ASSERT_TRUE(scene.source.version == "2.0");
    ASSERT_TRUE(scene.source.generator == "unit test");
    ASSERT_TRUE(scene.source.copyright == "none");
    ASSERT_EQ(scene.source.up, scene::Axis::PosY);
    ASSERT_EQ(scene.source.front, scene::Axis::PosZ);
    ASSERT_EQ(scene.source.handedness, scene::Handedness::Right);
    ASSERT_EQ(scene.source.meters_per_unit, 1.0);

    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    ASSERT_TRUE(scene.meshes[0].name == "triangle");
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 1 });
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_TRUE(primitive.name.empty());
    ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
    ASSERT_EQ(primitive.material, uint32_t{ 0 });
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 3 });
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    ASSERT_EQ(primitive.vertices.uvs[0].values.size(), size_t{ 3 });
    for (size_t i = 0; i < 3; ++i)
    {
        ASSERT_EQ(primitive.vertices.positions[i].x, positions[(i * 3) + 0]);
        ASSERT_EQ(primitive.vertices.positions[i].y, positions[(i * 3) + 1]);
        ASSERT_EQ(primitive.vertices.positions[i].z, positions[(i * 3) + 2]);
        ASSERT_EQ(primitive.vertices.normals[i].z, normals[(i * 3) + 2]);
        ASSERT_EQ(primitive.vertices.uvs[0].values[i].x, uvs[(i * 2) + 0]);
        ASSERT_EQ(primitive.vertices.uvs[0].values[i].y, 1.0f - uvs[(i * 2) + 1]);
    }
    ASSERT_EQ(primitive.indices.size(), size_t{ 3 });
    ASSERT_EQ(primitive.indices[0], uint32_t{ 2 });
    ASSERT_EQ(primitive.indices[1], uint32_t{ 0 });
    ASSERT_EQ(primitive.indices[2], uint32_t{ 1 });

    ASSERT_EQ(scene.nodes.size(), size_t{ 1 });
    ASSERT_TRUE(scene.nodes[0].name == "node");
    ASSERT_EQ(scene.nodes[0].mesh, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[0].parent, scene::NONE);
    ASSERT_TRUE(scene.nodes[0].children.empty());
    ASSERT_EQ(scene.scenes.size(), size_t{ 1 });
    ASSERT_TRUE(scene.scenes[0].name == "scene");
    ASSERT_EQ(scene.scenes[0].nodes.size(), size_t{ 1 });
    ASSERT_EQ(scene.scenes[0].nodes[0], uint32_t{ 0 });
    ASSERT_EQ(scene.default_scene, uint32_t{ 0 });
}

TEST(gltf_scene, topologies)
{
    // The seven modes, indexed and not, against the glTF expansion rules.
    PrimitiveSpec spec;
    spec.mode = 0;
    spec.vertices = 5;
    spec.indices = { 0, 2, 4, 1, 3 };
    check_indices(import_primitive("topology_points_indexed", spec), scene::Topology::Points, { 0, 2, 4, 1, 3 });
    spec.indices.clear();
    check_indices(import_primitive("topology_points_list", spec), scene::Topology::Points, {});

    spec.mode = 1;
    spec.vertices = 4;
    spec.indices = { 0, 1, 2, 3 };
    check_indices(import_primitive("topology_lines_indexed", spec), scene::Topology::Lines, { 0, 1, 2, 3 });
    spec.indices.clear();
    check_indices(import_primitive("topology_lines_list", spec), scene::Topology::Lines, {});

    spec.mode = 2;
    spec.vertices = 4;
    spec.indices = { 0, 1, 2, 3 };
    check_indices(
        import_primitive("topology_line_loop_indexed", spec), scene::Topology::Lines, { 0, 1, 1, 2, 2, 3, 3, 0 }
    );
    spec.indices.clear();
    check_indices(
        import_primitive("topology_line_loop_list", spec), scene::Topology::Lines, { 0, 1, 1, 2, 2, 3, 3, 0 }
    );

    spec.mode = 3;
    spec.indices = { 0, 1, 2, 3 };
    check_indices(import_primitive("topology_line_strip_indexed", spec), scene::Topology::Lines, { 0, 1, 1, 2, 2, 3 });
    spec.indices.clear();
    check_indices(import_primitive("topology_line_strip_list", spec), scene::Topology::Lines, { 0, 1, 1, 2, 2, 3 });

    spec.mode = 4;
    spec.vertices = 3;
    spec.indices = { 2, 0, 1 };
    check_indices(import_primitive("topology_triangles_indexed", spec), scene::Topology::Triangles, { 2, 0, 1 });
    spec.indices.clear();
    check_indices(import_primitive("topology_triangles_list", spec), scene::Topology::Triangles, {});

    spec.mode = 5;
    spec.vertices = 4;
    spec.indices = { 0, 1, 2, 3 };
    check_indices(
        import_primitive("topology_triangle_strip_indexed", spec), scene::Topology::Triangles, { 0, 1, 2, 2, 1, 3 }
    );
    spec.indices.clear();
    check_indices(
        import_primitive("topology_triangle_strip_list", spec), scene::Topology::Triangles, { 0, 1, 2, 2, 1, 3 }
    );

    spec.mode = 6;
    spec.indices = { 0, 1, 2, 3 };
    check_indices(
        import_primitive("topology_triangle_fan_indexed", spec), scene::Topology::Triangles, { 0, 1, 2, 0, 2, 3 }
    );
    spec.indices.clear();
    check_indices(
        import_primitive("topology_triangle_fan_list", spec), scene::Topology::Triangles, { 0, 1, 2, 0, 2, 3 }
    );

    PrimitiveSpec too_short;
    too_short.mode = 3;
    too_short.vertices = 1;
    const importer::ImportResult dropped = import_primitive("topology_too_short", too_short);
    ASSERT_TRUE(dropped.ok);
    ASSERT_EQ(dropped.scene.meshes[0].primitives.size(), size_t{ 0 });
    ASSERT_EQ(dropped.diagnostics.messages().size(), size_t{ 1 });
    ASSERT_TRUE(dropped.diagnostics.messages()[0] == "mesh 0 primitive 0: too few vertices for one element");

    PrimitiveSpec ragged;
    ragged.mode = 4;
    ragged.vertices = 4;
    const importer::ImportResult failed = import_primitive("topology_ragged_triangles", ragged);
    ASSERT_FALSE(failed.ok);
    ASSERT_TRUE(failed.error == "mesh 0 primitive 0: 4 indices are not a multiple of 3");
}

TEST(gltf_scene, empty_index_accessors_are_rejected)
{
    // Without the check, count 0 reads as no indices and the three positions become one
    // triangle listed in vertex order.
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
                             R"("accessors":[)"
                             R"({"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"componentType":5123,"count":0,"type":"SCALAR"}]})";
    const importer::ImportResult result = import_json("empty_index_accessor", json);
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "mesh 0 primitive 0: accessor 1: count is 0");
}

TEST(gltf_scene, zero_filled_accessors_are_bounded)
{
    // A few hundred bytes of JSON ask for 1.2 GB of zero indices; the import stops before the
    // accessor allocates anything.
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
                             R"("accessors":[)"
                             R"({"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"componentType":5125,"count":300000000,"type":"SCALAR"}]})";
    const importer::ImportResult huge = import_json("zero_fill_huge_indices", json);
    ASSERT_FALSE(huge.ok);
    ASSERT_TRUE(
        huge.error == "mesh 0 primitive 0: accessor 1: 300000000 zero-filled elements exceed what the file can justify"
    );

    // A ragged count is rejected before the indices are read, so it fails on the count and
    // never reaches the budget.
    std::string ragged_json = json;
    const std::string count = R"("count":300000000)";
    ragged_json.replace(ragged_json.find(count), count.size(), R"("count":300000001)");
    const importer::ImportResult ragged = import_json("zero_fill_ragged_indices", ragged_json);
    ASSERT_FALSE(ragged.ok);
    ASSERT_TRUE(ragged.error == "mesh 0 primitive 0: 300000001 indices are not a multiple of 3");

    // Without indices or position data, a strip's index expansion is sized by the declared
    // count alone, so it draws from the same budget before anything is allocated.
    const std::string strip = R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                              R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"mode":5}]}],)"
                              R"("accessors":[{"componentType":5126,"count":300000000,"type":"VEC3"}]})";
    const importer::ImportResult strip_result = import_json("zero_fill_strip", strip);
    ASSERT_FALSE(strip_result.ok);
    ASSERT_TRUE(
        strip_result.error ==
        "mesh 0 primitive 0: 300000000 zero-filled vertices expand to more indices than the file can justify"
    );
}

// glTF tangents serve the normal texture, so they follow the set it samples.
TEST(gltf_scene, tangents_follow_the_normal_texture_set)
{
    std::vector<AttributeData> attributes(4);
    attributes[0].attribute = "POSITION";
    attributes[0].type = "VEC3";
    put_floats(attributes[0].data, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    attributes[1].attribute = "TANGENT";
    attributes[1].type = "VEC4";
    put_floats(attributes[1].data, { 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f });
    attributes[2].attribute = "TEXCOORD_0";
    attributes[2].type = "VEC2";
    put_floats(attributes[2].data, { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f });
    attributes[3] = attributes[2];
    attributes[3].attribute = "TEXCOORD_1";

    const importer::ImportResult result = import_attributes(
        "tangent_set", 3, attributes, {}, 4, "", 0, R"({"normalTexture":{"index":0,"texCoord":1}})",
        R"("textures":[{"source":0}],"images":[{"uri":"missing.png"}],)"
    );
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.meshes[0].primitives[0].vertices.tangent_uv_set, uint32_t{ 1 });
}

// TANGENT's w is a sign: values near it snap to +1 or -1, and 0 names neither.
TEST(gltf_scene, tangent_w_is_a_sign)
{
    std::vector<AttributeData> attributes(2);
    attributes[0].attribute = "POSITION";
    attributes[0].type = "VEC3";
    put_floats(attributes[0].data, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    attributes[1].attribute = "TANGENT";
    attributes[1].type = "VEC4";
    put_floats(attributes[1].data, { 1.0f, 0.0f, 0.0f, 0.9999f, 1.0f, 0.0f, 0.0f, -0.98f, 1.0f, 0.0f, 0.0f, 1.0f });
    const importer::ImportResult result = import_attributes("tangent_sign", 3, attributes, {});
    ASSERT_TRUE(result.ok);
    const std::vector<vec4> &tangents = result.scene.meshes[0].primitives[0].vertices.tangents;
    ASSERT_EQ(tangents[0].w, 1.0f);
    ASSERT_EQ(tangents[1].w, -1.0f);

    attributes[1].data.clear();
    put_floats(attributes[1].data, { 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f });
    const importer::ImportResult zero = import_attributes("tangent_zero_sign", 3, attributes, {});
    ASSERT_FALSE(zero.ok);
    ASSERT_TRUE(zero.error == "mesh 0 primitive 0: TANGENT 1 has a w that is not a sign");
}

// Exporters write NaN for the normal of a triangle without area.
TEST(gltf_scene, normals_not_finite_become_zero)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<AttributeData> attributes(2);
    attributes[0].attribute = "POSITION";
    attributes[0].type = "VEC3";
    put_floats(attributes[0].data, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    attributes[1].attribute = "NORMAL";
    attributes[1].type = "VEC3";
    put_floats(attributes[1].data, { 0.0f, 0.0f, 1.0f, nan, nan, nan, 0.0f, nan, 1.0f });
    const importer::ImportResult result = import_attributes("nan_normals", 3, attributes, {});
    ASSERT_TRUE(result.ok);
    const std::vector<vec3> &normals = result.scene.meshes[0].primitives[0].vertices.normals;
    ASSERT_EQ(normals.size(), size_t{ 3 });
    ASSERT_EQ(normals[0].z, 1.0f);
    for (const size_t v : { size_t{ 1 }, size_t{ 2 } })
    {
        ASSERT_TRUE(normals[v].x == 0.0f && normals[v].y == 0.0f && normals[v].z == 0.0f);
    }
    ASSERT_TRUE(has_note(result, "mesh 0 primitive 0: 2 normals are not finite, ignored"));
}

TEST(gltf_scene, attribute_sets)
{
    std::vector<AttributeData> attributes;
    AttributeData position;
    position.attribute = "POSITION";
    position.type = "VEC3";
    put_floats(position.data, { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f });
    attributes.push_back(position);

    AttributeData normal;
    normal.attribute = "NORMAL";
    normal.type = "VEC3";
    put_floats(normal.data, { 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f });
    attributes.push_back(normal);

    AttributeData tangent;
    tangent.attribute = "TANGENT";
    tangent.type = "VEC4";
    put_floats(
        tangent.data,
        { 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, -1.0f }
    );
    attributes.push_back(tangent);

    AttributeData uv0;
    uv0.attribute = "TEXCOORD_0";
    uv0.type = "VEC2";
    put_floats(uv0.data, { 0.0f, 0.0f, 0.25f, 0.25f, 0.5f, 0.5f, 0.75f, 0.75f });
    attributes.push_back(uv0);

    AttributeData uv1;
    uv1.attribute = "TEXCOORD_1";
    uv1.type = "VEC2";
    put_floats(uv1.data, { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f });
    attributes.push_back(uv1);

    AttributeData color0;
    color0.attribute = "COLOR_0";
    color0.type = "VEC3";
    put_floats(color0.data, { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.5f });
    attributes.push_back(color0);

    AttributeData color1;
    color1.attribute = "COLOR_1";
    color1.type = "VEC4";
    color1.component_type = 5121;
    color1.normalized = true;
    put_u8(color1.data, 255u);
    put_u8(color1.data, 0u);
    put_u8(color1.data, 0u);
    put_u8(color1.data, 255u);
    put_u8(color1.data, 0u);
    put_u8(color1.data, 255u);
    put_u8(color1.data, 0u);
    put_u8(color1.data, 128u);
    put_u8(color1.data, 0u);
    put_u8(color1.data, 0u);
    put_u8(color1.data, 255u);
    put_u8(color1.data, 64u);
    put_u8(color1.data, 128u);
    put_u8(color1.data, 128u);
    put_u8(color1.data, 128u);
    put_u8(color1.data, 0u);
    attributes.push_back(color1);

    AttributeData joints0;
    joints0.attribute = "JOINTS_0";
    joints0.type = "VEC4";
    joints0.component_type = 5123;
    for (size_t i = 0; i < 16; ++i)
    {
        put_u16_le(joints0.data, static_cast<uint16_t>(i));
    }
    attributes.push_back(joints0);

    AttributeData weights0;
    weights0.attribute = "WEIGHTS_0";
    weights0.type = "VEC4";
    for (size_t i = 0; i < 4; ++i)
    {
        put_floats(weights0.data, { 0.5f, 0.25f, 0.125f, 0.125f });
    }
    attributes.push_back(weights0);

    AttributeData joints1;
    joints1.attribute = "JOINTS_1";
    joints1.type = "VEC4";
    joints1.component_type = 5121;
    for (size_t i = 0; i < 16; ++i)
    {
        put_u8(joints1.data, static_cast<uint8_t>(i));
    }
    attributes.push_back(joints1);

    AttributeData weights1;
    weights1.attribute = "WEIGHTS_1";
    weights1.type = "VEC4";
    for (size_t i = 0; i < 4; ++i)
    {
        put_floats(weights1.data, { 0.1f, 0.2f, 0.3f, 0.4f });
    }
    attributes.push_back(weights1);

    AttributeData temperature;
    temperature.attribute = "_TEMPERATURE";
    temperature.type = "SCALAR";
    put_floats(temperature.data, { 36.5f, 37.0f, 37.5f, 38.0f });
    attributes.push_back(temperature);

    const importer::ImportResult result = import_attributes("attribute_sets", 4, attributes, { 0, 1, 2 });
    ASSERT_TRUE(result.ok);
    const scene::Scene &scene = result.scene;
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    const scene::VertexData &vertices = primitive.vertices;

    ASSERT_EQ(vertices.positions.size(), size_t{ 4 });
    // No index names vertex 3; it is kept.
    ASSERT_EQ(vertices.positions[3].x, 10.0f);
    ASSERT_EQ(vertices.normals.size(), size_t{ 4 });
    ASSERT_EQ(vertices.tangents.size(), size_t{ 4 });
    ASSERT_EQ(vertices.tangents[1].w, -1.0f);
    ASSERT_EQ(vertices.uvs.size(), size_t{ 2 });
    ASSERT_EQ(vertices.uvs[0].values.size(), size_t{ 4 });
    ASSERT_EQ(vertices.uvs[0].values[1].x, 0.25f);
    ASSERT_EQ(vertices.uvs[0].values[1].y, 0.75f);
    ASSERT_EQ(vertices.uvs[1].values.size(), size_t{ 4 });
    ASSERT_EQ(vertices.uvs[1].values[0].x, 0.1f);
    ASSERT_EQ(vertices.uvs[1].values[0].y, 0.8f);

    ASSERT_EQ(vertices.colors.size(), size_t{ 2 });
    ASSERT_EQ(vertices.colors[0].space, scene::ColorSpace::Linear);
    ASSERT_FALSE(vertices.colors[0].has_alpha);
    ASSERT_EQ(vertices.colors[0].values.size(), size_t{ 4 });
    ASSERT_EQ(vertices.colors[0].values[0].x, 1.0f);
    ASSERT_EQ(vertices.colors[0].values[0].w, 1.0f);
    ASSERT_TRUE(vertices.colors[1].has_alpha);
    ASSERT_EQ(vertices.colors[1].values.size(), size_t{ 4 });
    ASSERT_NEAR(vertices.colors[1].values[0].x, 1.0f, normalized_tolerance);
    ASSERT_NEAR(vertices.colors[1].values[1].w, 128.0f / 255.0f, normalized_tolerance);
    ASSERT_NEAR(vertices.colors[1].values[2].w, 64.0f / 255.0f, normalized_tolerance);
    ASSERT_NEAR(vertices.colors[1].values[3].w, 0.0f, normalized_tolerance);
    ASSERT_NEAR(vertices.colors[1].values[3].x, 128.0f / 255.0f, normalized_tolerance);

    ASSERT_EQ(vertices.joints.size(), size_t{ 2 });
    ASSERT_EQ(vertices.joints[0].joints.size(), size_t{ 4 });
    ASSERT_EQ(vertices.joints[0].weights.size(), size_t{ 4 });
    ASSERT_EQ(vertices.joints[0].joints[0][0], uint16_t{ 0 });
    ASSERT_EQ(vertices.joints[0].joints[3][3], uint16_t{ 15 });
    ASSERT_EQ(vertices.joints[0].weights[0].x, 0.5f);
    ASSERT_EQ(vertices.joints[1].joints.size(), size_t{ 4 });
    ASSERT_EQ(vertices.joints[1].joints[1][2], uint16_t{ 6 });
    ASSERT_EQ(vertices.joints[1].weights[2].z, 0.3f);

    ASSERT_EQ(vertices.custom.size(), size_t{ 1 });
    ASSERT_TRUE(vertices.custom[0].name == "_TEMPERATURE");
    ASSERT_EQ(vertices.custom[0].components, uint32_t{ 1 });
    ASSERT_EQ(vertices.custom[0].values.size(), size_t{ 4 });
    ASSERT_EQ(vertices.custom[0].values[2], 37.5f);

    AttributeData position_data;
    position_data.attribute = "POSITION";
    position_data.type = "VEC3";
    put_floats(position_data.data, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });

    AttributeData texcoord0;
    texcoord0.attribute = "TEXCOORD_0";
    texcoord0.type = "VEC2";
    put_floats(texcoord0.data, { 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f });

    AttributeData texcoord2;
    texcoord2.attribute = "TEXCOORD_2";
    texcoord2.type = "VEC2";
    put_floats(texcoord2.data, { 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f });

    const importer::ImportResult gap =
        import_attributes("attribute_sets_gap", 3, { position_data, texcoord0, texcoord2 }, {});
    ASSERT_FALSE(gap.ok);
    ASSERT_TRUE(gap.error.find("TEXCOORD sets have a gap at 1") != std::string::npos);

    AttributeData joints_only;
    joints_only.attribute = "JOINTS_0";
    joints_only.type = "VEC4";
    joints_only.component_type = 5123;
    for (uint16_t v = 0; v < 12; ++v)
    {
        put_u16_le(joints_only.data, v);
    }
    const importer::ImportResult missing_weights =
        import_attributes("attribute_sets_joints_only", 3, { position_data, joints_only }, {});
    ASSERT_FALSE(missing_weights.ok);
    ASSERT_TRUE(missing_weights.error.find("JOINTS_0 has no WEIGHTS_0") != std::string::npos);
}

TEST(gltf_scene, attribute_component_types_follow_the_semantic)
{
    const auto import_attributes_json = [](const std::string &name, const std::string &extensions_used,
                                           const std::string &attributes, const std::string &accessors)
    {
        std::string json = R"({"asset":{"version":"2.0"},)";
        if (!extensions_used.empty())
        {
            json += R"("extensionsUsed":)" + extensions_used + ",";
        }
        json += R"("meshes":[{"primitives":[{"attributes":{)" + attributes + "}}]}],";
        json += R"("accessors":[)" + accessors + "]}";
        return import_json(name, json);
    };
    const auto expect_error = [](const importer::ImportResult &result, const std::string &error)
    {
        ASSERT_FALSE(result.ok);
        ASSERT_TRUE(result.error == error);
    };

    // The core table: every integer semantic needs its own type, regardless of normalization.
    expect_error(
        import_attributes_json(
            "types_short_position", "", R"("POSITION":0)", R"({"componentType":5122,"count":3,"type":"VEC3"})"
        ),
        "mesh 0 primitive 0: POSITION component type SHORT is not allowed"
    );
    expect_error(
        import_attributes_json(
            "types_unorm_texcoord", "", R"("POSITION":0,"TEXCOORD_0":1)",
            R"({"componentType":5126,"count":3,"type":"VEC3"},)"
            R"({"componentType":5121,"count":3,"type":"VEC2"})"
        ),
        "mesh 0 primitive 0: TEXCOORD_0 component type UNSIGNED_BYTE is not allowed"
    );
    expect_error(
        import_attributes_json(
            "types_float_joints", "", R"("POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2)",
            R"({"componentType":5126,"count":3,"type":"VEC3"},)"
            R"({"componentType":5126,"count":3,"type":"VEC4"},)"
            R"({"componentType":5126,"count":3,"type":"VEC4"})"
        ),
        "mesh 0 primitive 0: JOINTS_0 component type FLOAT is not allowed"
    );
    expect_error(
        import_attributes_json(
            "types_unorm_weights", "", R"("POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2)",
            R"({"componentType":5126,"count":3,"type":"VEC3"},)"
            R"({"componentType":5123,"count":3,"type":"VEC4"},)"
            R"({"componentType":5121,"count":3,"type":"VEC4"})"
        ),
        "mesh 0 primitive 0: WEIGHTS_0 component type UNSIGNED_BYTE is not allowed"
    );

    // KHR_mesh_quantization widens POSITION and TEXCOORD to any byte or short, and NORMAL and
    // TANGENT to normalized byte or short.
    const importer::ImportResult quantized = import_attributes_json(
        "types_quantized", R"(["KHR_mesh_quantization"])", R"("POSITION":0,"NORMAL":1,"TEXCOORD_0":2)",
        R"({"componentType":5122,"count":3,"type":"VEC3"},)"
        R"({"componentType":5122,"normalized":true,"count":3,"type":"VEC3"},)"
        R"({"componentType":5123,"count":3,"type":"VEC2"})"
    );
    ASSERT_TRUE(quantized.ok);
    ASSERT_EQ(quantized.scene.meshes[0].primitives[0].vertices.positions.size(), size_t{ 3 });
    // These accessors have no buffer view, so TANGENT reads as zeros: its type passes, and the
    // zero w that is no sign fails after it.
    expect_error(
        import_attributes_json(
            "types_quantized_tangent", R"(["KHR_mesh_quantization"])", R"("POSITION":0,"TANGENT":1)",
            R"({"componentType":5122,"count":3,"type":"VEC3"},)"
            R"({"componentType":5122,"normalized":true,"count":3,"type":"VEC4"})"
        ),
        "mesh 0 primitive 0: TANGENT 0 has a w that is not a sign"
    );
    // Extension names are JSON strings, so an escaped spelling still names the extension.
    const importer::ImportResult escaped = import_attributes_json(
        "types_quantized_escaped", R"(["KHR_mesh_quanti\u007aation"])", R"("POSITION":0)",
        R"({"componentType":5122,"count":3,"type":"VEC3"})"
    );
    ASSERT_TRUE(escaped.ok);
    expect_error(
        import_attributes_json(
            "types_quantized_unorm_normal", R"(["KHR_mesh_quantization"])", R"("POSITION":0,"NORMAL":1)",
            R"({"componentType":5126,"count":3,"type":"VEC3"},)"
            R"({"componentType":5122,"count":3,"type":"VEC3"})"
        ),
        "mesh 0 primitive 0: NORMAL component type SHORT is not allowed"
    );

    // Custom attributes keep their own rules, and a normalized unsigned TEXCOORD is core.
    const importer::ImportResult custom = import_attributes_json(
        "types_custom", "", R"("POSITION":0,"_TEMPERATURE":1)",
        R"({"componentType":5126,"count":3,"type":"VEC3"},)"
        R"({"componentType":5122,"count":3,"type":"SCALAR"})"
    );
    ASSERT_TRUE(custom.ok);
    ASSERT_EQ(custom.scene.meshes[0].primitives[0].vertices.custom.size(), size_t{ 1 });
    const importer::ImportResult normalized_texcoord = import_attributes_json(
        "types_normalized_texcoord", "", R"("POSITION":0,"TEXCOORD_0":1)",
        R"({"componentType":5126,"count":3,"type":"VEC3"},)"
        R"({"componentType":5123,"normalized":true,"count":3,"type":"VEC2"})"
    );
    ASSERT_TRUE(normalized_texcoord.ok);

    // EXT_mesh_gpu_instancing: TRANSLATION and SCALE are float, ROTATION may be normalized
    // byte or short.
    const importer::ImportResult short_rotation = import_json(
        "types_short_rotation",
        R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_mesh_gpu_instancing"],)"
        R"("nodes":[{"mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"ROTATION":0}}}}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":1},"mode":0}]}],)"
        R"("accessors":[{"componentType":5122,"count":3,"type":"VEC4"},)"
        R"({"componentType":5126,"count":3,"type":"VEC3"}]})"
    );
    ASSERT_TRUE(short_rotation.error == "node 0: ROTATION component type SHORT is not allowed");
    const importer::ImportResult non_float_translation = import_json(
        "types_non_float_translation",
        R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_mesh_gpu_instancing"],)"
        R"("nodes":[{"mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"TRANSLATION":0}}}}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":1},"mode":0}]}],)"
        R"("accessors":[{"componentType":5122,"normalized":true,"count":3,"type":"VEC3"},)"
        R"({"componentType":5126,"count":3,"type":"VEC3"}]})"
    );
    ASSERT_TRUE(non_float_translation.error == "node 0: TRANSLATION component type SHORT is not allowed");

    // Only a custom attribute: the instances keep identity transforms but are still two.
    const importer::ImportResult custom_only = import_json(
        "instancing_custom_only",
        R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_mesh_gpu_instancing"],)"
        R"("nodes":[{"mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"_ID":0}}}}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":1},"mode":0}]}],)"
        R"("accessors":[{"componentType":5121,"count":2,"type":"SCALAR"},)"
        R"({"componentType":5126,"count":3,"type":"VEC3"}]})"
    );
    ASSERT_TRUE(custom_only.ok);
    ASSERT_EQ(custom_only.scene.nodes[0].instances.size(), size_t{ 2 });
    ASSERT_TRUE(has_note(custom_only, "node 0: instance attribute _ID is not supported"));

    // The custom attribute is never read, so its declared count alone would size 80 GB of
    // identity instances.
    const importer::ImportResult custom_huge = import_json(
        "instancing_custom_huge",
        R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_mesh_gpu_instancing"],)"
        R"("nodes":[{"mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"_ID":0}}}}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":1},"mode":0}]}],)"
        R"("accessors":[{"componentType":5121,"count":1000000000,"type":"SCALAR"},)"
        R"({"componentType":5126,"count":3,"type":"VEC3"}]})"
    );
    ASSERT_FALSE(custom_huge.ok);
    ASSERT_TRUE(custom_huge.error == "node 0: 1000000000 instances exceed what the file can justify");

    // The 60 MB of zeros for these translations fit the budget, the 400 MB of transforms do not.
    const importer::ImportResult zero_translations = import_json(
        "instancing_zero_translations",
        R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_mesh_gpu_instancing"],)"
        R"("nodes":[{"mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"TRANSLATION":0}}}}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":1},"mode":0}]}],)"
        R"("accessors":[{"componentType":5126,"count":5000000,"type":"VEC3"},)"
        R"({"componentType":5126,"count":3,"type":"VEC3"}]})"
    );
    ASSERT_FALSE(zero_translations.ok);
    ASSERT_TRUE(zero_translations.error == "node 0: 5000000 instances exceed what the file can justify");
}

TEST(gltf_scene, morph_targets)
{
    std::vector<uint8_t> bin;
    const size_t base_positions = 0;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    const size_t base_normals = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f });
    const size_t base_uvs = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f });
    const size_t base_colors = bin.size();
    put_floats(bin, { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f });

    const size_t target0_positions = bin.size();
    put_floats(bin, { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f });
    const size_t target0_normals = bin.size();
    put_floats(bin, { 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, -1.0f });
    const size_t target0_uvs = bin.size();
    put_floats(bin, { 0.05f, 0.1f, 0.15f, 0.2f, 0.25f, 0.3f });
    const size_t target0_colors = bin.size();
    put_floats(bin, { 0.5f, 0.25f, 0.125f, 0.25f, 0.5f, 0.125f, 0.125f, 0.25f, 0.5f });

    const size_t target1_positions = bin.size();
    put_floats(bin, { -0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f, -0.7f, -0.8f, -0.9f });
    const size_t target1_normals = bin.size();
    put_floats(bin, { 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f });
    const size_t target1_uvs = bin.size();
    put_floats(bin, { -0.05f, -0.1f, -0.15f, -0.2f, -0.25f, -0.3f });
    const size_t target1_colors = bin.size();
    put_floats(bin, { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.2f, 0.4f, 0.6f });

    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"weights":[0.5,0.5]}],)"
                             R"("meshes":[{"weights":[0.25,0.75],"extras":{"targetNames":["smile","frown"]},)"
                             R"("primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":3},)"
                             R"("targets":[)"
                             R"({"POSITION":4,"NORMAL":5,"TEXCOORD_0":6,"COLOR_0":7},)"
                             R"({"POSITION":8,"NORMAL":9,"TEXCOORD_0":10,"COLOR_0":11}]}]}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"},)"
                             R"({"bufferView":3,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":4,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":5,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":6,"componentType":5126,"count":3,"type":"VEC2"},)"
                             R"({"bufferView":7,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":8,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":9,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":10,"componentType":5126,"count":3,"type":"VEC2"},)"
                             R"({"bufferView":11,"componentType":5126,"count":3,"type":"VEC4"}],)"
                             R"("bufferViews":[)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(base_positions) +
                             R"(,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(base_normals) +
                             R"(,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(base_uvs) +
                             R"(,"byteLength":24},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(base_colors) +
                             R"(,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(target0_positions) +
                             R"(,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(target0_normals) +
                             R"(,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(target0_uvs) +
                             R"(,"byteLength":24},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(target0_colors) +
                             R"(,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(target1_positions) +
                             R"(,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(target1_normals) +
                             R"(,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(target1_uvs) +
                             R"(,"byteLength":24},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(target1_colors) +
                             R"(,"byteLength":48}],)"
                             R"("buffers":[{"byteLength":)" +
                             std::to_string(bin.size()) + R"(}]})";
    const scene::Scene scene = import_glb_ok("morph_targets", json, bin);

    ASSERT_EQ(scene.meshes[0].morph_weights.size(), size_t{ 2 });
    ASSERT_EQ(scene.meshes[0].morph_weights[0], 0.25f);
    ASSERT_EQ(scene.meshes[0].morph_weights[1], 0.75f);
    ASSERT_EQ(scene.nodes[0].morph_weights.size(), size_t{ 2 });
    ASSERT_EQ(scene.nodes[0].morph_weights[0], 0.5f);

    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.targets.size(), size_t{ 2 });
    ASSERT_TRUE(primitive.targets[0].name == "smile");
    ASSERT_TRUE(primitive.targets[1].name == "frown");
    for (const scene::MorphTarget &target : primitive.targets)
    {
        ASSERT_EQ(target.shapes.size(), size_t{ 1 });
        ASSERT_EQ(target.shapes[0].weight, 1.0f);
        ASSERT_TRUE(target.shapes[0].vertices.empty());
    }

    const scene::MorphShape &smile = primitive.targets[0].shapes[0];
    ASSERT_EQ(smile.positions.size(), size_t{ 3 });
    ASSERT_NEAR(smile.positions[0].x, 0.1f, 1e-6f);
    ASSERT_NEAR(smile.positions[1].y, 0.5f, 1e-6f);
    ASSERT_NEAR(smile.positions[2].z, 0.9f, 1e-6f);
    ASSERT_EQ(smile.normals.size(), size_t{ 3 });
    ASSERT_EQ(smile.normals[0].z, -1.0f);
    ASSERT_EQ(smile.tangents.size(), size_t{ 0 });
    ASSERT_EQ(smile.uvs.size(), size_t{ 1 });
    ASSERT_EQ(smile.uvs[0].size(), size_t{ 3 });
    ASSERT_NEAR(smile.uvs[0][0].x, 0.05f, 1e-6f);
    ASSERT_NEAR(smile.uvs[0][0].y, -0.1f, 1e-6f);
    ASSERT_NEAR(smile.uvs[0][2].y, -0.3f, 1e-6f);
    ASSERT_EQ(smile.colors.size(), size_t{ 1 });
    ASSERT_EQ(smile.colors[0].size(), size_t{ 3 });
    ASSERT_EQ(smile.colors[0][0].w, 0.0f);
    ASSERT_NEAR(smile.colors[0][1].y, 0.5f, 1e-6f);

    const scene::MorphShape &frown = primitive.targets[1].shapes[0];
    ASSERT_EQ(frown.positions.size(), size_t{ 3 });
    ASSERT_NEAR(frown.positions[0].x, -0.1f, 1e-6f);
    ASSERT_EQ(frown.normals.size(), size_t{ 3 });
    ASSERT_EQ(frown.uvs.size(), size_t{ 1 });
    ASSERT_EQ(frown.uvs[0].size(), size_t{ 3 });
    ASSERT_NEAR(frown.uvs[0][1].y, 0.2f, 1e-6f);
    ASSERT_EQ(frown.colors.size(), size_t{ 1 });
    ASSERT_EQ(frown.colors[0].size(), size_t{ 3 });
    ASSERT_NEAR(frown.colors[0][0].w, 0.4f, 1e-6f);
    ASSERT_NEAR(frown.colors[0][2].w, 0.6f, 1e-6f);
}

TEST(gltf_scene, morph_target_sets_must_exist_on_the_base)
{
    // A target set index sizes an array, so the largest index must fail before it allocates;
    // the accessors have no buffer views, so this stays a small JSON-only fixture.
    const std::string texcoord = R"({"asset":{"version":"2.0"},"scene":0,)"
                                 R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                                 R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},)"
                                 R"("targets":[{"POSITION":2,"TEXCOORD_2147483647":3}]}]}],)"
                                 R"("accessors":[)"
                                 R"({"componentType":5126,"count":3,"type":"VEC3"},)"
                                 R"({"componentType":5126,"count":3,"type":"VEC2"},)"
                                 R"({"componentType":5126,"count":3,"type":"VEC3"},)"
                                 R"({"componentType":5126,"count":3,"type":"VEC2"}]})";
    const importer::ImportResult huge = import_json("morph_target_texcoord_gap", texcoord);
    ASSERT_FALSE(huge.ok);
    ASSERT_TRUE(huge.error == "mesh 0 primitive 0 target 0: TEXCOORD_2147483647 has no base set");

    const std::string color = R"({"asset":{"version":"2.0"},"scene":0,)"
                              R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                              R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1},)"
                              R"("targets":[{"POSITION":2,"COLOR_1":3}]}]}],)"
                              R"("accessors":[)"
                              R"({"componentType":5126,"count":3,"type":"VEC3"},)"
                              R"({"componentType":5126,"count":3,"type":"VEC4"},)"
                              R"({"componentType":5126,"count":3,"type":"VEC3"},)"
                              R"({"componentType":5126,"count":3,"type":"VEC4"}]})";
    const importer::ImportResult gap = import_json("morph_target_color_gap", color);
    ASSERT_FALSE(gap.ok);
    ASSERT_TRUE(gap.error == "mesh 0 primitive 0 target 0: COLOR_1 has no base set");
}

TEST(gltf_scene, hierarchy_and_scenes)
{
    const std::string json =
        R"({"asset":{"version":"2.0"},"scene":1,)"
        R"("scenes":[{"name":"first","nodes":[3]},{"name":"second","nodes":[0,4]}],)"
        R"("nodes":[)"
        R"({"name":"root","children":[1],"translation":[1,2,3],"rotation":[0,0,0,1],"scale":[2,2,2]},)"
        R"({"name":"middle","children":[2]},)"
        R"({"name":"leaf","translation":[4,5,6]},)"
        R"({"name":"trs","translation":[7,8,9],"rotation":[0.5,0.5,0.5,0.5],"scale":[1,2,3]},)"
        R"({"name":"matrix","matrix":[1,0,0,0,0,1,0,0,0,0,1,0,10,20,30,1]}]})";
    const importer::ImportResult result = import_json("hierarchy_and_scenes", json);
    ASSERT_TRUE(result.ok);
    const scene::Scene &scene = result.scene;

    ASSERT_EQ(scene.scenes.size(), size_t{ 2 });
    ASSERT_TRUE(scene.scenes[0].name == "first");
    ASSERT_TRUE(scene.scenes[1].name == "second");
    ASSERT_EQ(scene.scenes[0].nodes.size(), size_t{ 1 });
    ASSERT_EQ(scene.scenes[0].nodes[0], uint32_t{ 3 });
    ASSERT_EQ(scene.scenes[1].nodes.size(), size_t{ 2 });
    ASSERT_EQ(scene.scenes[1].nodes[0], uint32_t{ 0 });
    ASSERT_EQ(scene.scenes[1].nodes[1], uint32_t{ 4 });
    ASSERT_EQ(scene.default_scene, uint32_t{ 1 });

    ASSERT_EQ(scene.nodes.size(), size_t{ 5 });
    ASSERT_TRUE(scene.nodes[0].name == "root");
    ASSERT_EQ(scene.nodes[0].parent, scene::NONE);
    ASSERT_EQ(scene.nodes[0].children.size(), size_t{ 1 });
    ASSERT_EQ(scene.nodes[0].children[0], uint32_t{ 1 });
    ASSERT_EQ(scene.nodes[0].local.trs.translation.x, 1.0);
    ASSERT_EQ(scene.nodes[0].local.trs.translation.y, 2.0);
    ASSERT_EQ(scene.nodes[0].local.trs.translation.z, 3.0);
    ASSERT_EQ(scene.nodes[0].local.trs.scale.x, 2.0);
    ASSERT_FALSE(scene.nodes[0].local.matrix.has_value());

    ASSERT_TRUE(scene.nodes[1].name == "middle");
    ASSERT_EQ(scene.nodes[1].parent, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[1].children.size(), size_t{ 1 });
    ASSERT_EQ(scene.nodes[1].children[0], uint32_t{ 2 });
    ASSERT_TRUE(scene.nodes[2].name == "leaf");
    ASSERT_EQ(scene.nodes[2].parent, uint32_t{ 1 });
    ASSERT_EQ(scene.nodes[2].local.trs.translation.x, 4.0);

    ASSERT_EQ(scene.nodes[3].local.trs.translation.y, 8.0);
    ASSERT_EQ(scene.nodes[3].local.trs.rotation.x, 0.5);
    ASSERT_EQ(scene.nodes[3].local.trs.rotation.w, 0.5);
    ASSERT_EQ(scene.nodes[3].local.trs.scale.z, 3.0);

    ASSERT_TRUE(scene.nodes[4].name == "matrix");
    ASSERT_TRUE(scene.nodes[4].local.matrix.has_value());
    const scene::dmat4 matrix = scene.nodes[4].local.matrix.value_or(scene::dmat4{});
    ASSERT_EQ(matrix.m[12], 10.0);
    ASSERT_EQ(matrix.m[13], 20.0);
    ASSERT_EQ(matrix.m[14], 30.0);
    ASSERT_EQ(matrix.m[0], 1.0);
    ASSERT_EQ(matrix.m[15], 1.0);
    ASSERT_EQ(scene.nodes[4].local.trs.translation.x, 0.0);
    ASSERT_EQ(scene.nodes[4].local.trs.rotation.w, 1.0);
    ASSERT_EQ(scene.nodes[4].local.trs.scale.x, 1.0);

    const std::string no_default = R"({"asset":{"version":"2.0"},)"
                                   R"("scenes":[{"name":"a"},{"name":"b"}],"nodes":[{"name":"n"}]})";
    const importer::ImportResult first = import_json("hierarchy_default_scene", no_default);
    ASSERT_TRUE(first.ok);
    ASSERT_EQ(first.scene.scenes.size(), size_t{ 2 });
    ASSERT_EQ(first.scene.default_scene, uint32_t{ 0 });
}

TEST(gltf_scene, gpu_instancing)
{
    std::vector<uint8_t> bin;
    put_floats(bin, quad_positions());
    const size_t translations = bin.size();
    put_floats(bin, { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f });
    const size_t rotations = bin.size();
    put_u16_le(bin, 0);
    put_u16_le(bin, 0);
    put_u16_le(bin, 0);
    put_u16_le(bin, 32767);
    put_u16_le(bin, 0);
    put_u16_le(bin, 0);
    put_u16_le(bin, 23170);
    put_u16_le(bin, 23170);
    const size_t scales = bin.size();
    put_floats(bin, { 2.0f, 2.0f, 2.0f, 0.5f, 0.5f, 0.5f });
    const size_t ids = bin.size();
    put_u8(bin, 7u);
    put_u8(bin, 9u);
    while (bin.size() % 4 != 0)
    {
        bin.push_back(0);
    }
    const size_t translations2 = bin.size();
    put_floats(bin, { 10.0f, 0.0f, 0.0f, 20.0f, 0.0f, 0.0f });

    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("extensionsUsed":["EXT_mesh_gpu_instancing"],)"
                             R"("scene":0,"scenes":[{"nodes":[0,1]}],)"
                             R"("nodes":[)"
                             R"({"name":"many","mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":)"
                             R"({"TRANSLATION":1,"ROTATION":2,"SCALE":3,"_ID":4}}}},)"
                             R"({"name":"one","mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":)"
                             R"({"TRANSLATION":5}}}}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"mode":0}]}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"},)"
                             R"({"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"},)"
                             R"({"bufferView":2,"componentType":5122,"normalized":true,"count":2,"type":"VEC4"},)"
                             R"({"bufferView":3,"componentType":5126,"count":2,"type":"VEC3"},)"
                             R"({"bufferView":4,"componentType":5121,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":5,"componentType":5126,"count":2,"type":"VEC3"}],)"
                             R"("bufferViews":[)"
                             R"({"buffer":0,"byteOffset":0,"byteLength":48},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(translations) +
                             R"(,"byteLength":24},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(rotations) +
                             R"(,"byteLength":16},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(scales) +
                             R"(,"byteLength":24},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(ids) +
                             R"(,"byteLength":2},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(translations2) +
                             R"(,"byteLength":24}],)"
                             R"("buffers":[{"byteLength":)" +
                             std::to_string(bin.size()) + R"(}]})";
    const importer::ImportResult result = import_glb("gpu_instancing", json, bin);
    if (!result.ok)
    {
        ASSERT_FAIL("gpu_instancing import failed: " + result.error);
    }
    const scene::Scene &scene = result.scene;

    ASSERT_EQ(scene.nodes.size(), size_t{ 2 });
    ASSERT_EQ(scene.nodes[0].instances.size(), size_t{ 2 });
    ASSERT_EQ(scene.nodes[0].instances[0].translation.x, 1.0);
    ASSERT_EQ(scene.nodes[0].instances[0].translation.z, 3.0);
    ASSERT_EQ(scene.nodes[0].instances[1].translation.y, 5.0);
    ASSERT_NEAR(scene.nodes[0].instances[0].rotation.w, 1.0, normalized_tolerance);
    ASSERT_NEAR(scene.nodes[0].instances[1].rotation.z, 0.70710678, 1e-3);
    ASSERT_NEAR(scene.nodes[0].instances[1].rotation.w, 0.70710678, 1e-3);
    ASSERT_EQ(scene.nodes[0].instances[0].scale.x, 2.0);
    ASSERT_EQ(scene.nodes[0].instances[1].scale.x, 0.5);

    ASSERT_EQ(scene.nodes[1].instances.size(), size_t{ 2 });
    ASSERT_EQ(scene.nodes[1].instances[0].translation.x, 10.0);
    ASSERT_EQ(scene.nodes[1].instances[1].translation.x, 20.0);
    ASSERT_EQ(scene.nodes[1].instances[0].rotation.x, 0.0);
    ASSERT_EQ(scene.nodes[1].instances[0].rotation.y, 0.0);
    ASSERT_EQ(scene.nodes[1].instances[0].rotation.z, 0.0);
    ASSERT_EQ(scene.nodes[1].instances[0].rotation.w, 1.0);
    ASSERT_EQ(scene.nodes[1].instances[0].scale.x, 1.0);
    ASSERT_EQ(scene.nodes[1].instances[0].scale.y, 1.0);
    ASSERT_EQ(scene.nodes[1].instances[0].scale.z, 1.0);

    ASSERT_EQ(result.diagnostics.messages().size(), size_t{ 1 });
    const std::string &note = result.diagnostics.messages()[0];
    ASSERT_TRUE(note.find("node 0") != std::string::npos);
    ASSERT_TRUE(note.find("_ID") != std::string::npos);
}

TEST(gltf_scene, draco_cube)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts; see big_endian_hosts_refuse
    }
    const std::string accessors =
        R"("accessors":[{"componentType":5126,"count":24,"type":"VEC3","min":[-1,-1,-1],"max":[1,1,1]},)"
        R"({"componentType":5126,"count":24,"type":"VEC3"},)"
        R"({"componentType":5126,"count":24,"type":"VEC2"},)"
        R"({"componentType":5125,"count":36,"type":"SCALAR"}],)";
    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("extensionsUsed":["KHR_draco_mesh_compression"],)"
                             R"("extensionsRequired":["KHR_draco_mesh_compression"],)"
                             R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},)"
                             R"("indices":3,"mode":4,)"
                             R"("extensions":{"KHR_draco_mesh_compression":{"bufferView":0,)"
                             R"("attributes":{"POSITION":0,"NORMAL":2,"TEXCOORD_0":1}}}}]}],)" +
                             accessors + R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" +
                             std::to_string(draco_cube_drc_len) + R"(}],"buffers":[{"byteLength":)" +
                             std::to_string(draco_cube_drc_len) + R"(}]})";
    const std::vector<uint8_t> bin(draco_cube_drc, draco_cube_drc + draco_cube_drc_len);
    const importer::ImportResult result = import_glb("draco_cube", json, bin);
    ASSERT_TRUE(result.ok);

    // A Draco id names an attribute inside the bitstream, not an accessor: id 99 is valid with
    // four accessors.
    std::vector<uint8_t> renumbered = bin;
    const uint8_t position_entry[] = { 0, 9, 3, 0, 0 };
    const auto at = std::ranges::search(renumbered, position_entry).begin();
    ASSERT_TRUE(at != renumbered.end());
    at[4] = 99;
    std::string renumbered_json = json;
    const std::string position_id = R"("attributes":{"POSITION":0,"NORMAL":2)";
    renumbered_json.replace(
        renumbered_json.find(position_id), position_id.size(), R"("attributes":{"POSITION":99,"NORMAL":2)"
    );
    const importer::ImportResult renumbered_result = import_glb("draco_cube_renumbered", renumbered_json, renumbered);
    ASSERT_TRUE(renumbered_result.ok);
    const std::vector<vec3> &moved = renumbered_result.scene.meshes[0].primitives[0].vertices.positions;
    const std::vector<vec3> &original = result.scene.meshes[0].primitives[0].vertices.positions;
    ASSERT_EQ(moved.size(), original.size());
    for (size_t i = 0; i < moved.size(); ++i)
    {
        ASSERT_TRUE(moved[i].x == original[i].x && moved[i].y == original[i].y && moved[i].z == original[i].z);
    }

    // Exporters leave the index accessor's count as it was before encoding.
    std::string miscounted = json;
    const std::string index_count = R"({"componentType":5125,"count":36,)";
    miscounted.replace(miscounted.find(index_count), index_count.size(), R"({"componentType":5125,"count":0,)");
    const importer::ImportResult miscounted_result = import_glb("draco_cube_miscounted", miscounted, bin);
    ASSERT_TRUE(miscounted_result.ok);
    ASSERT_EQ(miscounted_result.scene.meshes[0].primitives[0].indices.size(), size_t{ 36 });

    // A triangle strip's index accessor counts strip corners; Draco hands back the strip's
    // triangles as a list, which are kept as decoded.
    std::string strip = json;
    strip.replace(strip.find(R"("mode":4)"), 8, R"("mode":5)");
    strip.replace(strip.find(index_count), index_count.size(), R"({"componentType":5125,"count":14,)");
    const importer::ImportResult strip_result = import_glb("draco_cube_strip", strip, bin);
    ASSERT_TRUE(strip_result.ok);
    ASSERT_EQ(strip_result.scene.meshes[0].primitives[0].indices.size(), size_t{ 36 });

    std::string fan = json;
    fan.replace(fan.find(R"("mode":4)"), 8, R"("mode":6)");
    const importer::ImportResult fan_result = import_glb("draco_cube_fan", fan, bin);
    ASSERT_FALSE(fan_result.ok);
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.topology, scene::Topology::Triangles);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 24 });
    ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 24 });
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    ASSERT_EQ(primitive.vertices.uvs[0].values.size(), size_t{ 24 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 36 });

    // The raw decode pins the attribute order the loader must keep, and the v flip.
    std::vector<importer::decode::DracoAttribute> attributes(3);
    attributes[0].unique_id = 0;
    attributes[0].components = 3;
    attributes[1].unique_id = 2;
    attributes[1].components = 3;
    attributes[2].unique_id = 1;
    attributes[2].components = 2;
    importer::decode::DracoGeometry geometry;
    std::string error;
    ASSERT_TRUE(importer::decode::decode_draco(draco_cube_drc, draco_cube_drc_len, attributes, geometry, error));
    ASSERT_EQ(geometry.points, size_t{ 24 });
    ASSERT_EQ(geometry.indices.size(), primitive.indices.size());
    for (size_t i = 0; i < primitive.indices.size(); ++i)
    {
        ASSERT_EQ(primitive.indices[i], geometry.indices[i]);
    }
    for (size_t i = 0; i < 24; ++i)
    {
        ASSERT_NEAR(primitive.vertices.positions[i].x, attributes[0].floats[(i * 3) + 0], 1e-6f);
        ASSERT_NEAR(primitive.vertices.positions[i].y, attributes[0].floats[(i * 3) + 1], 1e-6f);
        ASSERT_NEAR(primitive.vertices.positions[i].z, attributes[0].floats[(i * 3) + 2], 1e-6f);
        ASSERT_NEAR(primitive.vertices.normals[i].x, attributes[1].floats[(i * 3) + 0], 1e-6f);
        ASSERT_NEAR(primitive.vertices.uvs[0].values[i].x, attributes[2].floats[(i * 2) + 0], 1e-6f);
        ASSERT_NEAR(primitive.vertices.uvs[0].values[i].y, 1.0f - attributes[2].floats[(i * 2) + 1], 1e-6f);
    }

    const std::string wrong_count =
        R"({"asset":{"version":"2.0"},)"
        R"("extensionsUsed":["KHR_draco_mesh_compression"],)"
        R"("extensionsRequired":["KHR_draco_mesh_compression"],)"
        R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},)"
        R"("indices":3,"mode":4,)"
        R"("extensions":{"KHR_draco_mesh_compression":{"bufferView":0,)"
        R"("attributes":{"POSITION":0,"NORMAL":2,"TEXCOORD_0":1}}}}]}],)"
        R"("accessors":[{"componentType":5126,"count":23,"type":"VEC3"},)"
        R"({"componentType":5126,"count":23,"type":"VEC3"},)"
        R"({"componentType":5126,"count":23,"type":"VEC2"},)"
        R"({"componentType":5125,"count":36,"type":"SCALAR"}],)"
        R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" +
        std::to_string(draco_cube_drc_len) + R"(}],)" + R"("buffers":[{"byteLength":)" +
        std::to_string(draco_cube_drc_len) + R"(}]})";
    const importer::ImportResult mismatch = import_glb("draco_cube_count", wrong_count, bin);
    ASSERT_TRUE(mismatch.ok);
    ASSERT_EQ(mismatch.scene.meshes[0].primitives[0].vertices.positions.size(), size_t{ 24 });
    ASSERT_EQ(mismatch.scene.meshes[0].primitives[0].vertices.normals.size(), size_t{ 24 });

    // A morph target's accessor holds the accessors' vertices, not the decoded ones.
    std::string morphed = wrong_count;
    morphed.replace(morphed.find(R"("mode":4,)"), 9, R"("mode":4,"targets":[{"POSITION":4}],)");
    const std::string accessors_end = R"({"componentType":5125,"count":36,"type":"SCALAR"}],)";
    morphed.replace(
        morphed.find(accessors_end), accessors_end.size(),
        R"({"componentType":5125,"count":36,"type":"SCALAR"},{"componentType":5126,"count":23,"type":"VEC3"}],)"
    );
    const importer::ImportResult morphed_result = import_glb("draco_cube_count_morphed", morphed, bin);
    ASSERT_FALSE(morphed_result.ok);
    ASSERT_TRUE(morphed_result.error == "mesh 0 primitive 0: Draco decoded 24 points, the accessors hold 23");
}

TEST(gltf_scene, big_endian_neutral_fixture)
{
    // Positions, texcoords and indices whose little-endian bytes all change when byte-swapped.
    const float positions[] = { 1.0f, 2.5f, -3.75f, 4.25f, -5.5f, 6.125f, -7.0625f, 8.375f, -9.75f };
    const uint16_t uvs[] = { 0x0102u, 0x0304u, 0x1234u, 0x8000u, 0x4001u, 0xABCDu };
    std::vector<uint8_t> bin;
    put_floats(bin, std::vector<float>(positions, positions + 9));
    for (const uint16_t value : uvs)
    {
        put_u16_le(bin, value);
    }
    put_u16_le(bin, 2);
    put_u16_le(bin, 1);
    put_u16_le(bin, 0);

    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},)"
                             R"("indices":2}]}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":1,"componentType":5123,"normalized":true,"count":3,"type":"VEC2"},)"
                             R"({"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],)"
                             R"("bufferViews":[)"
                             R"({"buffer":0,"byteOffset":0,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":36,"byteLength":12},)"
                             R"({"buffer":0,"byteOffset":48,"byteLength":6}],)"
                             R"("buffers":[{"byteLength":54}]})";
    const scene::Scene scene = import_glb_ok("big_endian_neutral_fixture", json, bin);

    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_EQ(primitive.vertices.positions[0].x, positions[0]);
    ASSERT_EQ(primitive.vertices.positions[0].y, positions[1]);
    ASSERT_EQ(primitive.vertices.positions[0].z, positions[2]);
    ASSERT_EQ(primitive.vertices.positions[1].x, positions[3]);
    ASSERT_EQ(primitive.vertices.positions[1].y, positions[4]);
    ASSERT_EQ(primitive.vertices.positions[1].z, positions[5]);
    ASSERT_EQ(primitive.vertices.positions[2].x, positions[6]);
    ASSERT_EQ(primitive.vertices.positions[2].y, positions[7]);
    ASSERT_EQ(primitive.vertices.positions[2].z, positions[8]);
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    ASSERT_EQ(primitive.vertices.uvs[0].values.size(), size_t{ 3 });
    for (size_t i = 0; i < 3; ++i)
    {
        ASSERT_NEAR(primitive.vertices.uvs[0].values[i].x, static_cast<float>(uvs[(i * 2) + 0]) / 65535.0f, 1e-6f);
        ASSERT_NEAR(
            primitive.vertices.uvs[0].values[i].y, 1.0f - (static_cast<float>(uvs[(i * 2) + 1]) / 65535.0f), 1e-6f
        );
    }
    ASSERT_EQ(primitive.indices.size(), size_t{ 3 });
    ASSERT_EQ(primitive.indices[0], uint32_t{ 2 });
    ASSERT_EQ(primitive.indices[1], uint32_t{ 1 });
    ASSERT_EQ(primitive.indices[2], uint32_t{ 0 });
}

// cgltf copies JSON strings verbatim, so every name the loader keeps must be unescaped.
TEST(gltf_scene, escaped_strings_are_decoded)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f });
    put_floats(bin, { 1.0f, 2.0f, 3.0f });
    const std::string json =
        R"({"asset":{"version":"2.0","generator":"gen \"x\"","copyright":"a\/b"},"scene":0,)"
        R"("scenes":[{"name":"tab\there","nodes":[0]}],"nodes":[{"name":"Café","mesh":0}],)"
        R"("meshes":[{"name":"m\/1","extras":{"targetNames":["t1"]},)"
        R"("primitives":[{"attributes":{"POSITION":0,"_TEMP":2},"targets":[{"POSITION":1}]}]}],)"
        R"("accessors":[)"
        R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
        R"({"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},)"
        R"({"bufferView":2,"componentType":5126,"count":3,"type":"SCALAR"}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":36},)"
        R"({"buffer":0,"byteOffset":72,"byteLength":12}],)"
        R"("buffers":[{"byteLength":84}]})";
    const scene::Scene scene = import_glb_ok("escaped_strings_are_decoded", json, bin);

    ASSERT_TRUE(scene.source.generator == "gen \"x\"");
    ASSERT_TRUE(scene.source.copyright == "a/b");
    ASSERT_TRUE(scene.scenes[0].name == "tab\there");
    ASSERT_TRUE(scene.nodes[0].name == "Caf\xc3\xa9");
    ASSERT_TRUE(scene.meshes[0].name == "m/1");
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_TRUE(primitive.targets[0].name == "t1");
    ASSERT_EQ(primitive.vertices.custom.size(), size_t{ 1 });
    ASSERT_TRUE(primitive.vertices.custom[0].name == "_TEMP");
}

TEST(gltf_scene, images_from_every_source)
{
    const std::vector<uint8_t> buffer_png(k_png8_rgb_2x2, k_png8_rgb_2x2 + k_png8_rgb_2x2_len);
    const std::vector<uint8_t> data_png(k_png16_rgba_2x1, k_png16_rgba_2x1 + k_png16_rgba_2x1_len);
    const std::filesystem::path external = std::filesystem::temp_directory_path() / "tex" / "my image.png";
    const ExternalFile external_file(external, buffer_png);

    const std::string data_uri = "data:image/png;base64," + base64_encode(data_png);
    const std::string json = R"({"asset":{"version":"2.0"},"images":[)"
                             R"({"name":"buffer","mimeType":"image/png","bufferView":0},)"
                             R"({"name":"data","uri":")" +
                             data_uri +
                             R"("},)"
                             R"({"name":"file","uri":"tex\/my%20image.png","mimeType":"image/png"},)"
                             R"({"name":"missing","uri":"tex\/missing%20image.png"}],)"
                             R"("textures":[{"name":"t0","source":0},{"name":"t1","source":1},)"
                             R"({"name":"t2","source":2},{"name":"t3","source":3}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" +
                             std::to_string(buffer_png.size()) +
                             R"(}],)"
                             R"("buffers":[{"byteLength":)" +
                             std::to_string(buffer_png.size()) + "}]}";
    const GltfFile file("images_from_every_source.glb", make_padded_glb(json, buffer_png));

    importer::ImportContext ctx;
    ctx.path = file.path();
    ctx.resources = importer::Resources(file.path());
    scene::Scene registered;
    ASSERT_TRUE(importer::load_gltf(ctx, registered));

    ASSERT_EQ(registered.images.size(), size_t{ 4 });
    ASSERT_TRUE(registered.images[0].uri.empty());
    ASSERT_TRUE(registered.images[0].path.empty());
    ASSERT_TRUE(registered.images[0].mime_type == "image/png");
    ASSERT_TRUE(registered.images[0].bytes == buffer_png);
    ASSERT_TRUE(registered.images[1].uri.empty());
    ASSERT_TRUE(registered.images[1].mime_type == "image/png");
    ASSERT_TRUE(registered.images[1].bytes == data_png);
    ASSERT_TRUE(registered.images[2].uri == "tex/my%20image.png");
    ASSERT_TRUE(registered.images[2].bytes.empty());
    ASSERT_TRUE(platform::utf8_path(registered.images[2].path).lexically_normal() == external.lexically_normal());
    ASSERT_TRUE(registered.images[2].mime_type == "image/png");
    ASSERT_TRUE(registered.images[3].uri == "tex/missing%20image.png");
    ASSERT_TRUE(registered.images[3].bytes.empty());
    ASSERT_TRUE(registered.images[3].path.empty());
    ASSERT_TRUE(registered.images[3].mime_type.empty());

    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.images.size(), size_t{ 4 });
    ASSERT_FALSE(result.scene.images[0].levels.empty());
    ASSERT_FALSE(result.scene.images[1].levels.empty());
    ASSERT_FALSE(result.scene.images[2].levels.empty());
    ASSERT_TRUE(result.scene.images[3].levels.empty());
    ASSERT_TRUE(has_note(result, "image 'tex/missing%20image.png' not found"));
}

TEST(gltf_scene, sampler_filters_and_wraps)
{
    const std::string json = R"({"asset":{"version":"2.0"},"samplers":[)"
                             R"({"name":"defaults"},)"
                             R"({"name":"nearest","magFilter":9728,"minFilter":9728,"wrapS":33071,"wrapT":33071},)"
                             R"({"name":"linear","minFilter":9729},)"
                             R"({"name":"nearest_mipmap_nearest","minFilter":9984},)"
                             R"({"name":"linear_mipmap_nearest","minFilter":9985},)"
                             R"({"name":"nearest_mipmap_linear","minFilter":9986},)"
                             R"({"name":"linear_mipmap_linear","minFilter":9987},)"
                             R"({"name":"mirrored","wrapS":33648,"magFilter":9729},)"
                             R"({"name":"clamped_t","wrapT":33071}]})";
    const scene::Scene scene = import_json_ok("sampler_filters_and_wraps", json);
    ASSERT_EQ(scene.samplers.size(), size_t{ 9 });

    const scene::Sampler &defaults = scene.samplers[0];
    ASSERT_TRUE(defaults.name == "defaults");
    ASSERT_EQ(defaults.wrap_s, scene::Wrap::Repeat);
    ASSERT_EQ(defaults.wrap_t, scene::Wrap::Repeat);
    ASSERT_EQ(defaults.mag, scene::Filter::Unspecified);
    ASSERT_EQ(defaults.min, scene::Filter::Unspecified);
    ASSERT_EQ(defaults.mip, scene::MipFilter::Unspecified);

    const scene::Sampler &nearest = scene.samplers[1];
    ASSERT_EQ(nearest.mag, scene::Filter::Nearest);
    ASSERT_EQ(nearest.min, scene::Filter::Nearest);
    ASSERT_EQ(nearest.mip, scene::MipFilter::None);
    ASSERT_EQ(nearest.wrap_s, scene::Wrap::ClampToEdge);
    ASSERT_EQ(nearest.wrap_t, scene::Wrap::ClampToEdge);

    const scene::Sampler &linear = scene.samplers[2];
    ASSERT_EQ(linear.min, scene::Filter::Linear);
    ASSERT_EQ(linear.mip, scene::MipFilter::None);

    const scene::Sampler &nearest_nearest = scene.samplers[3];
    ASSERT_EQ(nearest_nearest.min, scene::Filter::Nearest);
    ASSERT_EQ(nearest_nearest.mip, scene::MipFilter::Nearest);

    const scene::Sampler &linear_nearest = scene.samplers[4];
    ASSERT_EQ(linear_nearest.min, scene::Filter::Linear);
    ASSERT_EQ(linear_nearest.mip, scene::MipFilter::Nearest);

    const scene::Sampler &nearest_linear = scene.samplers[5];
    ASSERT_EQ(nearest_linear.min, scene::Filter::Nearest);
    ASSERT_EQ(nearest_linear.mip, scene::MipFilter::Linear);

    const scene::Sampler &linear_linear = scene.samplers[6];
    ASSERT_EQ(linear_linear.min, scene::Filter::Linear);
    ASSERT_EQ(linear_linear.mip, scene::MipFilter::Linear);

    const scene::Sampler &mirrored = scene.samplers[7];
    ASSERT_EQ(mirrored.mag, scene::Filter::Linear);
    ASSERT_EQ(mirrored.wrap_s, scene::Wrap::MirroredRepeat);
    ASSERT_EQ(mirrored.wrap_t, scene::Wrap::Repeat);

    const scene::Sampler &clamped_t = scene.samplers[8];
    ASSERT_EQ(clamped_t.wrap_s, scene::Wrap::Repeat);
    ASSERT_EQ(clamped_t.wrap_t, scene::Wrap::ClampToEdge);
}

TEST(gltf_scene, texture_sources_and_fallbacks)
{
    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("images":[)"
                             R"({"uri":"core.png"},{"uri":"ktx_core.png"},{"uri":"ktx.png"},)"
                             R"({"uri":"webp_core.png"},{"uri":"webp.png"},{"uri":"ktx_only.png"},)"
                             R"({"uri":"sampled.png"},{"uri":"unsampled.png"}],)"
                             R"("samplers":[{"name":"sampler"}],)"
                             R"("textures":[)"
                             R"({"name":"core","source":0},)"
                             R"({"name":"ktx_fallback","source":1,"extensions":{"KHR_texture_basisu":{"source":2}}},)"
                             R"({"name":"webp_fallback","source":3,"extensions":{"EXT_texture_webp":{"source":4}}},)"
                             R"({"name":"ktx_only","extensions":{"KHR_texture_basisu":{"source":5}}},)"
                             R"({"name":"sampled","source":6,"sampler":0},)"
                             R"({"name":"no_sampler","source":7}]})";
    const importer::ImportResult result = import_json("texture_sources_and_fallbacks", json);
    ASSERT_TRUE(result.ok);
    const scene::Scene &scene = result.scene;
    ASSERT_EQ(scene.textures.size(), size_t{ 6 });

    ASSERT_TRUE(scene.textures[0].name == "core");
    ASSERT_EQ(scene.textures[0].image, uint32_t{ 0 });
    ASSERT_EQ(scene.textures[0].fallback, scene::NONE);
    ASSERT_EQ(scene.textures[0].sampler, scene::NONE);

    ASSERT_EQ(scene.textures[1].image, uint32_t{ 2 });
    ASSERT_EQ(scene.textures[1].fallback, uint32_t{ 1 });

    ASSERT_EQ(scene.textures[2].image, uint32_t{ 4 });
    ASSERT_EQ(scene.textures[2].fallback, uint32_t{ 3 });

    ASSERT_EQ(scene.textures[3].image, uint32_t{ 5 });
    ASSERT_EQ(scene.textures[3].fallback, scene::NONE);

    ASSERT_EQ(scene.textures[4].image, uint32_t{ 6 });
    ASSERT_EQ(scene.textures[4].sampler, uint32_t{ 0 });

    ASSERT_EQ(scene.textures[5].image, uint32_t{ 7 });
    ASSERT_EQ(scene.textures[5].sampler, scene::NONE);
}

TEST(gltf_scene, texture_without_a_readable_source_is_noted)
{
    const importer::ImportResult result = import_json(
        "texture_avif_only", R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_texture_avif"],)"
                             R"("images":[{"uri":"a.avif"},{"uri":"a.png"}],"textures":[)"
                             R"({"source":1,"extensions":{"EXT_texture_avif":{"source":0}}},)"
                             R"({"extensions":{"EXT_texture_avif":{"source":0}}}]})"
    );
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.textures[1].image, scene::NONE);
    ASSERT_FALSE(has_note(result, "texture 0: no image source this loader reads"));
    ASSERT_TRUE(has_note(result, "texture 1: no image source this loader reads"));
}

// KHR_texture_transform values past float range reach cgltf as infinities; the optional
// extension is ignored, its texCoord override with it as for a viewer without the extension,
// and the file still loads.
TEST(gltf_scene, out_of_range_texture_transform_is_ignored)
{
    const std::string json = R"({"asset":{"version":"2.0"},"textures":[{"name":"t"}],)"
                             R"("materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,)"
                             R"("extensions":{"KHR_texture_transform":{"scale":[1e39,1],"texCoord":1}}}}}]})";
    const importer::ImportResult result = import_json("texture_transform_out_of_range", json);
    ASSERT_TRUE(result.ok);
    const scene::TextureRef &ref = result.scene.materials[0].base_color_texture;
    ASSERT_FALSE(ref.transform.has_value());
    ASSERT_EQ(ref.uv_set, uint32_t{ 0 });
    ASSERT_TRUE(has_note(
        result, "material 0: KHR_texture_transform scale is out of range, ignored, so texCoord 0 is used, not 1"
    ));

    // No texCoord is used when the base one is negative, which fails the file.
    std::string negative = json;
    negative.replace(negative.find(R"("index":0,)"), 10, R"("index":0,"texCoord":-1,)");
    const importer::ImportResult failed = import_json("texture_transform_negative_base", negative);
    ASSERT_FALSE(failed.ok);
    ASSERT_TRUE(failed.error == "material 0: texture texCoord is negative");
    ASSERT_TRUE(has_note(failed, "material 0: KHR_texture_transform scale is out of range, ignored"));
}

TEST(gltf_scene, texture_references)
{
    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("textures":[{"name":"t0"},{"name":"t1"},{"name":"t2"},{"name":"t3"},{"name":"t4"}],)"
                             R"("materials":[{"name":"refs",)"
                             R"("pbrMetallicRoughness":{)"
                             R"("baseColorTexture":{"index":0,"texCoord":1},)"
                             R"("metallicRoughnessTexture":{"index":2,"texCoord":1,)"
                             R"("extensions":{"KHR_texture_transform":{"texCoord":2}}}},)"
                             R"("emissiveTexture":{"index":1,)"
                             R"("extensions":{"KHR_texture_transform":{)"
                             R"("offset":[0.1,0.2],"rotation":0.5,"scale":[2.0,3.0]}}},)"
                             R"("normalTexture":{"index":3,"scale":0.75},)"
                             R"("occlusionTexture":{"index":4,"strength":0.25},)"
                             R"("extensions":{"KHR_materials_specular":{"specularTexture":{)"
                             R"("extensions":{"KHR_texture_transform":{"offset":[0.5,0.5]}}}}}}]})";
    const scene::Scene scene = import_json_ok("texture_references", json);
    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    const scene::Material &material = scene.materials[0];

    const scene::TextureRef &base_color = material.base_color_texture;
    ASSERT_EQ(base_color.texture, uint32_t{ 0 });
    ASSERT_EQ(base_color.uv_set, uint32_t{ 1 });
    ASSERT_FALSE(base_color.transform.has_value());
    ASSERT_NEAR(base_color.scale, 1.0f, 1e-6f);

    const scene::TextureRef &mr = material.metallic_roughness_texture;
    ASSERT_EQ(mr.texture, uint32_t{ 2 });
    ASSERT_EQ(mr.uv_set, uint32_t{ 2 });
    ASSERT_TRUE(mr.transform.has_value());
    ASSERT_NEAR(mr.transform->offset.x, 0.0f, 1e-6f);
    ASSERT_NEAR(mr.transform->rotation, 0.0f, 1e-6f);
    ASSERT_NEAR(mr.transform->scale.x, 1.0f, 1e-6f);

    const scene::TextureRef &emissive = material.emissive_texture;
    ASSERT_EQ(emissive.texture, uint32_t{ 1 });
    ASSERT_EQ(emissive.uv_set, uint32_t{ 0 });
    ASSERT_TRUE(emissive.transform.has_value());
    ASSERT_NEAR(emissive.transform->offset.x, 0.1f, 1e-6f);
    ASSERT_NEAR(emissive.transform->offset.y, 0.2f, 1e-6f);
    ASSERT_NEAR(emissive.transform->rotation, 0.5f, 1e-6f);
    ASSERT_NEAR(emissive.transform->scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(emissive.transform->scale.y, 3.0f, 1e-6f);
    ASSERT_NEAR(emissive.scale, 1.0f, 1e-6f);

    ASSERT_EQ(material.normal_texture.texture, uint32_t{ 3 });
    ASSERT_NEAR(material.normal_texture.scale, 0.75f, 1e-6f);

    ASSERT_EQ(material.occlusion_texture.texture, uint32_t{ 4 });
    ASSERT_NEAR(material.occlusion_texture.scale, 0.25f, 1e-6f);

    ASSERT_TRUE(material.specular.has_value());
    ASSERT_EQ(material.specular->texture.texture, scene::NONE);
    ASSERT_FALSE(material.specular->texture.transform.has_value());
}

TEST(gltf_scene, core_material)
{
    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("textures":[{"name":"t0"},{"name":"t1"},{"name":"t2"},{"name":"t3"},{"name":"t4"}],)"
                             R"("materials":[{"name":"core\/material",)"
                             R"("pbrMetallicRoughness":{)"
                             R"("baseColorFactor":[0.1,0.2,0.3,0.4],)"
                             R"("baseColorTexture":{"index":0,"texCoord":1},)"
                             R"("metallicFactor":0.25,"roughnessFactor":0.75,)"
                             R"("metallicRoughnessTexture":{"index":1}},)"
                             R"("normalTexture":{"index":2,"scale":0.5},)"
                             R"("occlusionTexture":{"index":3,"strength":0.9},)"
                             R"("emissiveFactor":[1.0,2.0,3.0],)"
                             R"("emissiveTexture":{"index":4},)"
                             R"("alphaMode":"MASK","alphaCutoff":0.3,"doubleSided":true,)"
                             R"("extensions":{)"
                             R"("KHR_materials_emissive_strength":{"emissiveStrength":5.0},)"
                             R"("KHR_materials_ior":{"ior":1.7},)"
                             R"("KHR_materials_dispersion":{"dispersion":0.4}}},)"
                             R"({"name":"opaque","alphaMode":"OPAQUE"},)"
                             R"({"name":"blend","alphaMode":"BLEND"},)"
                             R"({"name":"implicit"}]})";
    const scene::Scene scene = import_json_ok("core_material", json);
    ASSERT_EQ(scene.materials.size(), size_t{ 4 });

    const scene::Material &material = scene.materials[0];
    ASSERT_TRUE(material.name == "core/material");
    ASSERT_NEAR(material.base_color.x, 0.1f, 1e-6f);
    ASSERT_NEAR(material.base_color.y, 0.2f, 1e-6f);
    ASSERT_NEAR(material.base_color.z, 0.3f, 1e-6f);
    ASSERT_NEAR(material.base_color.w, 0.4f, 1e-6f);
    ASSERT_EQ(material.base_color_texture.texture, uint32_t{ 0 });
    ASSERT_EQ(material.base_color_texture.uv_set, uint32_t{ 1 });
    ASSERT_NEAR(material.metallic, 0.25f, 1e-6f);
    ASSERT_NEAR(material.roughness, 0.75f, 1e-6f);
    ASSERT_EQ(material.metallic_roughness_texture.texture, uint32_t{ 1 });
    ASSERT_EQ(material.normal_texture.texture, uint32_t{ 2 });
    ASSERT_NEAR(material.normal_texture.scale, 0.5f, 1e-6f);
    ASSERT_EQ(material.occlusion_texture.texture, uint32_t{ 3 });
    ASSERT_NEAR(material.occlusion_texture.scale, 0.9f, 1e-6f);
    ASSERT_NEAR(material.emissive.x, 1.0f, 1e-6f);
    ASSERT_NEAR(material.emissive.y, 2.0f, 1e-6f);
    ASSERT_NEAR(material.emissive.z, 3.0f, 1e-6f);
    ASSERT_EQ(material.emissive_texture.texture, uint32_t{ 4 });
    ASSERT_NEAR(material.emissive_strength, 5.0f, 1e-6f);
    ASSERT_NEAR(material.ior, 1.7f, 1e-6f);
    ASSERT_NEAR(material.dispersion, 0.4f, 1e-6f);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Mask);
    ASSERT_NEAR(material.alpha_cutoff, 0.3f, 1e-6f);
    ASSERT_EQ(material.sidedness, scene::Sidedness::Double);
    ASSERT_EQ(material.model, scene::ShadingModel::MetallicRoughness);
    ASSERT_EQ(material.roughness_texture.texture, scene::NONE);
    ASSERT_EQ(material.metallic_texture.texture, scene::NONE);
    ASSERT_EQ(material.lightmap_texture.texture, scene::NONE);
    ASSERT_FALSE(material.specular_glossiness.has_value());
    ASSERT_FALSE(material.clearcoat.has_value());
    ASSERT_FALSE(material.sheen.has_value());
    ASSERT_FALSE(material.transmission.has_value());
    ASSERT_FALSE(material.volume.has_value());
    ASSERT_FALSE(material.specular.has_value());
    ASSERT_FALSE(material.iridescence.has_value());
    ASSERT_FALSE(material.anisotropy.has_value());
    ASSERT_FALSE(material.diffuse_transmission.has_value());

    ASSERT_EQ(scene.materials[1].alpha_mode, scene::AlphaMode::Opaque);
    ASSERT_EQ(scene.materials[2].alpha_mode, scene::AlphaMode::Blend);
    ASSERT_EQ(scene.materials[3].alpha_mode, scene::AlphaMode::Opaque);
}

TEST(gltf_scene, material_extensions)
{
    const scene::Scene scene = import_json_ok("material_extensions", material_extensions_json());
    ASSERT_EQ(scene.materials.size(), size_t{ 10 });

    const scene::Material &specular_glossiness = scene.materials[0];
    ASSERT_EQ(specular_glossiness.model, scene::ShadingModel::SpecularGlossiness);
    ASSERT_TRUE(specular_glossiness.specular_glossiness.has_value());
    ASSERT_NEAR(specular_glossiness.specular_glossiness->diffuse.x, 0.1f, 1e-6f);
    ASSERT_NEAR(specular_glossiness.specular_glossiness->diffuse.y, 0.2f, 1e-6f);
    ASSERT_NEAR(specular_glossiness.specular_glossiness->diffuse.z, 0.3f, 1e-6f);
    ASSERT_NEAR(specular_glossiness.specular_glossiness->diffuse.w, 0.4f, 1e-6f);
    ASSERT_EQ(specular_glossiness.specular_glossiness->diffuse_texture.texture, uint32_t{ 0 });
    ASSERT_NEAR(specular_glossiness.specular_glossiness->specular.x, 0.5f, 1e-6f);
    ASSERT_NEAR(specular_glossiness.specular_glossiness->specular.y, 0.6f, 1e-6f);
    ASSERT_NEAR(specular_glossiness.specular_glossiness->specular.z, 0.7f, 1e-6f);
    ASSERT_NEAR(specular_glossiness.specular_glossiness->glossiness, 0.2f, 1e-6f);
    ASSERT_EQ(specular_glossiness.specular_glossiness->specular_glossiness_texture.texture, uint32_t{ 1 });
    ASSERT_FALSE(specular_glossiness.clearcoat.has_value());

    const scene::Material &clearcoat = scene.materials[1];
    ASSERT_TRUE(clearcoat.clearcoat.has_value());
    ASSERT_NEAR(clearcoat.clearcoat->factor, 0.3f, 1e-6f);
    ASSERT_EQ(clearcoat.clearcoat->texture.texture, uint32_t{ 2 });
    ASSERT_NEAR(clearcoat.clearcoat->roughness, 0.4f, 1e-6f);
    ASSERT_EQ(clearcoat.clearcoat->roughness_texture.texture, uint32_t{ 3 });
    ASSERT_EQ(clearcoat.clearcoat->normal_texture.texture, uint32_t{ 4 });
    ASSERT_NEAR(clearcoat.clearcoat->normal_texture.scale, 0.8f, 1e-6f);
    ASSERT_NEAR(clearcoat.clearcoat->color.x, 1.0f, 1e-6f);
    ASSERT_NEAR(clearcoat.clearcoat->color.y, 1.0f, 1e-6f);
    ASSERT_NEAR(clearcoat.clearcoat->color.z, 1.0f, 1e-6f);
    ASSERT_NEAR(clearcoat.clearcoat->ior, 1.5f, 1e-6f);
    ASSERT_FALSE(clearcoat.sheen.has_value());

    const scene::Material &sheen = scene.materials[2];
    ASSERT_TRUE(sheen.sheen.has_value());
    ASSERT_NEAR(sheen.sheen->color.x, 0.2f, 1e-6f);
    ASSERT_NEAR(sheen.sheen->color.y, 0.4f, 1e-6f);
    ASSERT_NEAR(sheen.sheen->color.z, 0.6f, 1e-6f);
    ASSERT_EQ(sheen.sheen->color_texture.texture, uint32_t{ 5 });
    ASSERT_NEAR(sheen.sheen->roughness, 0.7f, 1e-6f);
    ASSERT_EQ(sheen.sheen->roughness_texture.texture, uint32_t{ 6 });
    ASSERT_FALSE(sheen.transmission.has_value());

    const scene::Material &transmission = scene.materials[3];
    ASSERT_TRUE(transmission.transmission.has_value());
    ASSERT_NEAR(transmission.transmission->factor, 0.4f, 1e-6f);
    ASSERT_EQ(transmission.transmission->texture.texture, uint32_t{ 7 });
    ASSERT_FALSE(transmission.volume.has_value());

    const scene::Material &volume = scene.materials[4];
    ASSERT_TRUE(volume.volume.has_value());
    ASSERT_NEAR(volume.volume->thickness, 0.6f, 1e-6f);
    ASSERT_EQ(volume.volume->thickness_texture.texture, uint32_t{ 8 });
    ASSERT_NEAR(volume.volume->attenuation_distance, 3.5f, 1e-6f);
    ASSERT_NEAR(volume.volume->attenuation_color.x, 0.1f, 1e-6f);
    ASSERT_NEAR(volume.volume->attenuation_color.y, 0.2f, 1e-6f);
    ASSERT_NEAR(volume.volume->attenuation_color.z, 0.3f, 1e-6f);
    ASSERT_FALSE(volume.specular.has_value());

    const scene::Material &specular = scene.materials[5];
    ASSERT_TRUE(specular.specular.has_value());
    ASSERT_NEAR(specular.specular->factor, 0.5f, 1e-6f);
    ASSERT_EQ(specular.specular->texture.texture, uint32_t{ 9 });
    ASSERT_NEAR(specular.specular->color.x, 0.2f, 1e-6f);
    ASSERT_NEAR(specular.specular->color.y, 0.3f, 1e-6f);
    ASSERT_NEAR(specular.specular->color.z, 0.4f, 1e-6f);
    ASSERT_EQ(specular.specular->color_texture.texture, uint32_t{ 10 });
    ASSERT_FALSE(specular.iridescence.has_value());

    const scene::Material &iridescence = scene.materials[6];
    ASSERT_TRUE(iridescence.iridescence.has_value());
    ASSERT_NEAR(iridescence.iridescence->factor, 0.6f, 1e-6f);
    ASSERT_EQ(iridescence.iridescence->texture.texture, uint32_t{ 11 });
    ASSERT_NEAR(iridescence.iridescence->ior, 1.4f, 1e-6f);
    ASSERT_NEAR(iridescence.iridescence->thickness_min, 200.0f, 1e-6f);
    ASSERT_NEAR(iridescence.iridescence->thickness_max, 600.0f, 1e-6f);
    ASSERT_EQ(iridescence.iridescence->thickness_texture.texture, uint32_t{ 12 });
    ASSERT_FALSE(iridescence.anisotropy.has_value());

    const scene::Material &anisotropy = scene.materials[7];
    ASSERT_TRUE(anisotropy.anisotropy.has_value());
    ASSERT_NEAR(anisotropy.anisotropy->strength, 0.8f, 1e-6f);
    ASSERT_NEAR(anisotropy.anisotropy->rotation, 0.7f, 1e-6f);
    ASSERT_EQ(anisotropy.anisotropy->texture.texture, uint32_t{ 13 });
    ASSERT_FALSE(anisotropy.diffuse_transmission.has_value());

    const scene::Material &diffuse_transmission = scene.materials[8];
    ASSERT_TRUE(diffuse_transmission.diffuse_transmission.has_value());
    ASSERT_NEAR(diffuse_transmission.diffuse_transmission->factor, 0.9f, 1e-6f);
    ASSERT_EQ(diffuse_transmission.diffuse_transmission->texture.texture, uint32_t{ 14 });
    ASSERT_NEAR(diffuse_transmission.diffuse_transmission->color.x, 0.1f, 1e-6f);
    ASSERT_NEAR(diffuse_transmission.diffuse_transmission->color.y, 0.2f, 1e-6f);
    ASSERT_NEAR(diffuse_transmission.diffuse_transmission->color.z, 0.3f, 1e-6f);
    ASSERT_EQ(diffuse_transmission.diffuse_transmission->color_texture.texture, uint32_t{ 15 });

    const scene::Material &none = scene.materials[9];
    ASSERT_EQ(none.model, scene::ShadingModel::MetallicRoughness);
    check_no_optional_material_blocks(none);
}

TEST(gltf_scene, shading_models)
{
    const std::string json = R"({"asset":{"version":"2.0"},"materials":[)"
                             R"({"name":"unlit","extensions":{"KHR_materials_unlit":{},)"
                             R"("KHR_materials_pbrSpecularGlossiness":{"diffuseFactor":[0.5,0.5,0.5,1.0]}}},)"
                             R"({"name":"spec_gloss","extensions":{"KHR_materials_pbrSpecularGlossiness":{)"
                             R"("diffuseFactor":[0.5,0.5,0.5,1.0]}},)"
                             R"("pbrMetallicRoughness":{"metallicFactor":0.1}},)"
                             R"({"name":"metallic_roughness"}]})";
    const scene::Scene scene = import_json_ok("shading_models", json);
    ASSERT_EQ(scene.materials.size(), size_t{ 3 });
    ASSERT_EQ(scene.materials[0].model, scene::ShadingModel::Unlit);
    ASSERT_EQ(scene.materials[1].model, scene::ShadingModel::SpecularGlossiness);
    ASSERT_EQ(scene.materials[2].model, scene::ShadingModel::MetallicRoughness);
}

// The spec defaults doubleSided to false, so glTF always states sidedness.
TEST(gltf_scene, sidedness_is_always_stated)
{
    const std::string json = R"({"asset":{"version":"2.0"},"materials":[)"
                             R"({"doubleSided":true},{"doubleSided":false},{}]})";
    const scene::Scene scene = import_json_ok("sidedness", json);
    ASSERT_EQ(scene.materials.size(), size_t{ 3 });
    ASSERT_EQ(scene.materials[0].sidedness, scene::Sidedness::Double);
    ASSERT_EQ(scene.materials[1].sidedness, scene::Sidedness::Single);
    ASSERT_EQ(scene.materials[2].sidedness, scene::Sidedness::Single);
}

TEST(gltf_scene, primitive_material_index)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[)"
                             R"({"attributes":{"POSITION":0},"material":0},)"
                             R"({"attributes":{"POSITION":0},"material":1}]}],)"
                             R"("materials":[{"name":"first"},{"name":"second"}],)"
                             R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],)"
                             R"("buffers":[{"byteLength":36}]})";
    const scene::Scene scene = import_glb_ok("primitive_material_index", json, bin);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    ASSERT_TRUE(scene.materials[0].name == "first");
    ASSERT_TRUE(scene.materials[1].name == "second");
    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 2 });
    ASSERT_EQ(scene.meshes[0].primitives[0].material, uint32_t{ 0 });
    ASSERT_EQ(scene.meshes[0].primitives[1].material, uint32_t{ 1 });
}

// cgltf stores FLT_MAX for an absent attenuationDistance; the scene's default is infinity.
TEST(gltf_scene, volume_without_attenuation_distance_is_infinite)
{
    const std::string json = R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_materials_volume"],)"
                             R"("materials":[{"extensions":{"KHR_materials_volume":{"thicknessFactor":1}}}]})";
    const importer::ImportResult result = import_json("volume_without_attenuation_distance", json);
    ASSERT_TRUE(result.ok);
    const scene::Material &material = result.scene.materials[0];
    ASSERT_TRUE(material.volume.has_value());
    ASSERT_TRUE(std::isinf(material.volume->attenuation_distance));
}

TEST(gltf_scene, skins)
{
    std::vector<uint8_t> bin;
    put_floats(
        bin, { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f,  2.0f, 3.0f, 1.0f,
               2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f, 0.0f, -4.0f, 0.5f, 8.0f, 1.0f }
    );
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],)"
                             R"("nodes":[{"name":"armature","children":[1,2],"skin":0},)"
                             R"({"name":"first_joint"},{"name":"second_joint"},{"name":"unbound","skin":1}],)"
                             R"("skins":[{"name":"rig","joints":[1,2],"skeleton":0,"inverseBindMatrices":0},)"
                             R"({"name":"identity","joints":[2]}],)"
                             R"("accessors":[{"bufferView":0,"componentType":5126,"count":2,"type":"MAT4"}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":128}],)"
                             R"("buffers":[{"byteLength":128}]})";
    const scene::Scene scene = import_glb_ok("skins", json, bin);

    ASSERT_EQ(scene.skins.size(), size_t{ 2 });
    const scene::Skin &rig = scene.skins[0];
    ASSERT_TRUE(rig.name == "rig");
    ASSERT_TRUE(rig.method == scene::SkinningMethod::Linear);
    ASSERT_EQ(rig.joints.size(), size_t{ 2 });
    ASSERT_EQ(rig.joints[0], uint32_t{ 1 });
    ASSERT_EQ(rig.joints[1], uint32_t{ 2 });
    ASSERT_EQ(rig.skeleton, uint32_t{ 0 });
    ASSERT_EQ(rig.inverse_bind_matrices.size(), size_t{ 2 });
    ASSERT_EQ(rig.inverse_bind_matrices[0].m[0], 1.0);
    ASSERT_EQ(rig.inverse_bind_matrices[0].m[5], 1.0);
    ASSERT_EQ(rig.inverse_bind_matrices[0].m[12], 1.0);
    ASSERT_EQ(rig.inverse_bind_matrices[0].m[13], 2.0);
    ASSERT_EQ(rig.inverse_bind_matrices[0].m[14], 3.0);
    ASSERT_EQ(rig.inverse_bind_matrices[0].m[15], 1.0);
    ASSERT_EQ(rig.inverse_bind_matrices[1].m[0], 2.0);
    ASSERT_EQ(rig.inverse_bind_matrices[1].m[5], 0.5);
    ASSERT_EQ(rig.inverse_bind_matrices[1].m[10], 4.0);
    ASSERT_EQ(rig.inverse_bind_matrices[1].m[12], -4.0);
    ASSERT_EQ(rig.inverse_bind_matrices[1].m[13], 0.5);
    ASSERT_EQ(rig.inverse_bind_matrices[1].m[14], 8.0);

    // No inverse bind matrices: the scene keeps identity matrices as an empty list.
    const scene::Skin &identity = scene.skins[1];
    ASSERT_TRUE(identity.name == "identity");
    ASSERT_EQ(identity.joints.size(), size_t{ 1 });
    ASSERT_EQ(identity.joints[0], uint32_t{ 2 });
    ASSERT_EQ(identity.inverse_bind_matrices.size(), size_t{ 0 });
    ASSERT_EQ(identity.skeleton, scene::NONE);

    ASSERT_EQ(scene.nodes[0].skin, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[3].skin, uint32_t{ 1 });

    const std::string invalid = R"({"asset":{"version":"2.0"},)"
                                R"("nodes":[{"name":"joint"}],)"
                                R"("skins":[{"name":"bad","joints":[0],"inverseBindMatrices":0}],)"
                                R"("accessors":[{"componentType":5126,"count":2,"type":"MAT3"}]})";
    const importer::ImportResult result = import_json("skins_mat3", invalid);
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "skin 0: inverse bind matrices are not float MAT4");

    // More matrices than joints is valid glTF: joint i uses matrix i and the rest go unused.
    // Fewer is not.
    const auto matrices = [](size_t count)
    {
        return R"({"asset":{"version":"2.0"},"nodes":[{"name":"joint"}],)"
               R"("skins":[{"joints":[0],"inverseBindMatrices":0}],)"
               R"("accessors":[{"componentType":5126,"count":)" +
               std::to_string(count) + R"(,"type":"MAT4"}]})";
    };
    const importer::ImportResult surplus = import_json("skins_surplus", matrices(2));
    ASSERT_TRUE(surplus.ok);
    ASSERT_EQ(surplus.scene.skins[0].inverse_bind_matrices.size(), size_t{ 1 });
    const importer::ImportResult short_list = import_json(
        "skins_short", R"({"asset":{"version":"2.0"},"nodes":[{"name":"a"},{"name":"b"}],)"
                       R"("skins":[{"joints":[0,1],"inverseBindMatrices":0}],)"
                       R"("accessors":[{"componentType":5126,"count":1,"type":"MAT4"}]})"
    );
    ASSERT_FALSE(short_list.ok);
    ASSERT_TRUE(short_list.error == "skin 0: 1 inverse bind matrices for 2 joints");

    const importer::ImportResult no_joints = import_json(
        "skins_no_joints", R"({"asset":{"version":"2.0"},"nodes":[{"name":"joint"}],"skins":[{"name":"empty"}]})"
    );
    ASSERT_FALSE(no_joints.ok);
    ASSERT_TRUE(no_joints.error == "skin 0: has no joints");
}

TEST(gltf_scene, cameras)
{
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0,1,2]}],)"
                             R"("nodes":[{"camera":0},{"camera":1},{"camera":2}],)"
                             R"("cameras":[)"
                             R"({"name":"perspective","type":"perspective",)"
                             R"("perspective":{"yfov":0.7,"znear":0.1,"aspectRatio":1.5,"zfar":100}},)"
                             R"({"name":"perspective_open","type":"perspective",)"
                             R"("perspective":{"yfov":0.9,"znear":0.05}},)"
                             R"({"name":"orthographic","type":"orthographic",)"
                             R"("orthographic":{"xmag":2,"ymag":3,"znear":0.5,"zfar":20}}]})";
    const scene::Scene scene = import_json_ok("cameras", json);

    ASSERT_EQ(scene.cameras.size(), size_t{ 3 });
    const scene::Camera &perspective_camera = scene.cameras[0];
    ASSERT_TRUE(perspective_camera.name == "perspective");
    ASSERT_TRUE(perspective_camera.projection == scene::Projection::Perspective);
    ASSERT_NEAR(perspective_camera.yfov, 0.7, 1e-6);
    ASSERT_NEAR(perspective_camera.znear, 0.1, 1e-6);
    ASSERT_NEAR(perspective_camera.aspect_ratio, 1.5, 1e-6);
    ASSERT_NEAR(perspective_camera.zfar, 100.0, 1e-9);

    const scene::Camera &open = scene.cameras[1];
    ASSERT_TRUE(open.name == "perspective_open");
    ASSERT_TRUE(open.projection == scene::Projection::Perspective);
    ASSERT_EQ(open.aspect_ratio, 0.0);
    ASSERT_TRUE(std::isinf(open.zfar));
    ASSERT_NEAR(open.yfov, 0.9, 1e-6);

    const scene::Camera &orthographic = scene.cameras[2];
    ASSERT_TRUE(orthographic.name == "orthographic");
    ASSERT_TRUE(orthographic.projection == scene::Projection::Orthographic);
    ASSERT_NEAR(orthographic.xmag, 2.0, 1e-6);
    ASSERT_NEAR(orthographic.ymag, 3.0, 1e-6);
    ASSERT_NEAR(orthographic.znear, 0.5, 1e-6);
    ASSERT_NEAR(orthographic.zfar, 20.0, 1e-6);

    ASSERT_EQ(scene.nodes[0].camera, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[1].camera, uint32_t{ 1 });
    ASSERT_EQ(scene.nodes[2].camera, uint32_t{ 2 });
}

TEST(gltf_scene, negative_magnifications_read_as_positive_with_a_note)
{
    const importer::ImportResult result = import_json(
        "camera_negative_magnification",
        R"({"asset":{"version":"2.0"},"cameras":[)"
        R"({"type":"orthographic","orthographic":{"xmag":-2,"ymag":-3,"znear":0,"zfar":1}}]})"
    );
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.cameras[0].xmag, 2.0);
    ASSERT_EQ(result.scene.cameras[0].ymag, 3.0);
    ASSERT_TRUE(has_note(result, "camera 0: negative magnification read as positive"));
}

TEST(gltf_scene, cameras_without_their_required_values_fail)
{
    const struct
    {
        const char *camera;
        const char *error;
    } cases[] = {
        { R"({"type":"perspective","perspective":{}})", "perspective" },
        { R"({"type":"perspective","perspective":{"yfov":1}})", "perspective" },
        { R"({"type":"perspective","perspective":{"yfov":1,"znear":2,"zfar":1}})", "perspective" },
        { R"({"type":"orthographic","orthographic":{"xmag":1,"znear":0,"zfar":1}})", "orthographic" },
        { R"({"type":"orthographic","orthographic":{"xmag":1,"ymag":1,"znear":1,"zfar":1}})", "orthographic" },
        // cgltf reads the absent znear as 0, which an orthographic camera may author.
        { R"({"type":"orthographic","orthographic":{"xmag":1,"ymag":1,"zfar":1}})", "orthographic" },
    };
    for (const auto &entry : cases)
    {
        const importer::ImportResult result = import_json(
            "camera_required_values", std::string(R"({"asset":{"version":"2.0"},"cameras":[)") + entry.camera + "]}"
        );
        ASSERT_FALSE(result.ok);
        ASSERT_TRUE(result.error == std::string("camera 0: ") + entry.error + " values are missing or out of range");
    }
    const scene::Scene zero_znear = import_json_ok(
        "camera_zero_znear", R"({"asset":{"version":"2.0"},"cameras":[)"
                             R"({"type":"orthographic","orthographic":{"xmag":1,"ymag":1,"znear":0,"zfar":1}}]})"
    );
    ASSERT_EQ(zero_znear.cameras[0].znear, 0.0);

    // Planes 1e-8 apart are one float apart or less; as authored they are still ordered.
    const scene::Scene close = import_json_ok(
        "camera_close_planes",
        R"({"asset":{"version":"2.0"},"cameras":[)"
        R"({"type":"perspective","perspective":{"yfov":1,"znear":1,"zfar":1.00000001}},)"
        R"({"type":"orthographic","orthographic":{"xmag":1,"ymag":1,"znear":1,"zfar":1.00000001}}]})"
    );
    for (const scene::Camera &camera : close.cameras)
    {
        ASSERT_EQ(camera.znear, 1.0);
        ASSERT_EQ(camera.zfar, 1.00000001);
    }
}

TEST(gltf_scene, asset_extensions_pass_through)
{
    const scene::Scene scene = import_json_ok(
        "asset_extensions",
        R"({"asset":{"version":"2.0","extensions":{"KHR_xmp_json_ld":{"packet":0}}},"extensionsUsed":["KHR_xmp_json_ld"]})"
    );
    ASSERT_EQ(scene.extras.properties.size(), size_t{ 1 });
    ASSERT_TRUE(scene.extras.properties[0].name == "asset.extensions.KHR_xmp_json_ld");
    ASSERT_TRUE(scene.extras.properties[0].value == R"({"packet":0})");
}

TEST(gltf_scene, punctual_lights)
{
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("extensionsUsed":["KHR_lights_punctual"],)"
                             R"("scenes":[{"nodes":[0,1,2,3,4]}],)"
                             R"("nodes":[)"
                             R"({"extensions":{"KHR_lights_punctual":{"light":0}}},)"
                             R"({"extensions":{"KHR_lights_punctual":{"light":1}}},)"
                             R"({"extensions":{"KHR_lights_punctual":{"light":2}}},)"
                             R"({"extensions":{"KHR_lights_punctual":{"light":3}}},)"
                             R"({"extensions":{"KHR_lights_punctual":{"light":4}}}],)"
                             R"("extensions":{"KHR_lights_punctual":{"lights":[)"
                             R"({"name":"sun","type":"directional","color":[1,0.9,0.8],"intensity":5},)"
                             R"({"name":"bulb","type":"point","intensity":10,"range":12.5},)"
                             R"({"name":"spot","type":"spot","intensity":2,"range":8,)"
                             R"("spot":{"innerConeAngle":0.1,"outerConeAngle":0.4}},)"
                             R"({"name":"default_spot","type":"spot"},)"
                             R"({"name":"no_range","type":"point"}]}}})";
    const scene::Scene scene = import_json_ok("punctual_lights", json);

    ASSERT_EQ(scene.lights.size(), size_t{ 5 });
    const scene::Light &sun = scene.lights[0];
    ASSERT_TRUE(sun.name == "sun");
    ASSERT_TRUE(sun.type == scene::LightType::Directional);
    ASSERT_NEAR(sun.color.x, 1.0f, 1e-6f);
    ASSERT_NEAR(sun.color.y, 0.9f, 1e-6f);
    ASSERT_NEAR(sun.color.z, 0.8f, 1e-6f);
    ASSERT_EQ(sun.intensity, 5.0f);
    ASSERT_TRUE(sun.unit == scene::LightUnit::Photometric);
    ASSERT_TRUE(sun.decay == scene::LightDecay::None);
    ASSERT_TRUE(std::isinf(sun.range));

    const scene::Light &bulb = scene.lights[1];
    ASSERT_TRUE(bulb.name == "bulb");
    ASSERT_TRUE(bulb.type == scene::LightType::Point);
    ASSERT_TRUE(bulb.decay == scene::LightDecay::Quadratic);
    ASSERT_EQ(bulb.intensity, 10.0f);
    ASSERT_EQ(bulb.range, 12.5f);

    const scene::Light &spot = scene.lights[2];
    ASSERT_TRUE(spot.name == "spot");
    ASSERT_TRUE(spot.type == scene::LightType::Spot);
    ASSERT_NEAR(spot.inner_cone, 0.1f, 1e-6f);
    ASSERT_NEAR(spot.outer_cone, 0.4f, 1e-6f);
    ASSERT_EQ(spot.range, 8.0f);

    const scene::Light &default_spot = scene.lights[3];
    ASSERT_TRUE(default_spot.type == scene::LightType::Spot);
    ASSERT_EQ(default_spot.inner_cone, 0.0f);
    ASSERT_NEAR(default_spot.outer_cone, 0.7853982f, 1e-6f);

    ASSERT_TRUE(std::isinf(scene.lights[4].range));
    ASSERT_TRUE(scene.lights[4].type == scene::LightType::Point);

    ASSERT_EQ(scene.nodes[0].light, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[1].light, uint32_t{ 1 });
    ASSERT_EQ(scene.nodes[2].light, uint32_t{ 2 });
    ASSERT_EQ(scene.nodes[3].light, uint32_t{ 3 });
    ASSERT_EQ(scene.nodes[4].light, uint32_t{ 4 });
}

TEST(gltf_scene, object_names_are_decoded)
{
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("extensionsUsed":["KHR_lights_punctual"],)"
                             R"("scenes":[{"nodes":[0]}],)"
                             R"("nodes":[{"skin":0,"camera":0,"light":0},{"name":"joint"}],)"
                             R"("skins":[{"name":"rig\tA\/B","joints":[1]}],)"
                             R"("cameras":[{"name":"cam \"x\"","type":"perspective",)"
                             R"("perspective":{"yfov":1,"znear":0.1}}],)"
                             R"("extensions":{"KHR_lights_punctual":{"lights":[)"
                             R"({"name":"l\u00e9","type":"point"}]}}})";
    const scene::Scene scene = import_json_ok("object_names_are_decoded", json);

    ASSERT_TRUE(scene.skins[0].name == "rig\tA/B");
    ASSERT_TRUE(scene.cameras[0].name == "cam \"x\"");
    ASSERT_TRUE(scene.lights[0].name == "l\xc3\xa9");
}

TEST(gltf_scene, material_variants)
{
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,"extensionsUsed":["KHR_materials_variants"],)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0,)"
                             R"("extensions":{"KHR_materials_variants":{"mappings":[)"
                             R"({"material":0,"variants":[2]},)"
                             R"({"material":1,"variants":[1]},)"
                             R"({"material":0,"variants":[0]}]}}}]}],)"
                             R"("materials":[{"name":"red"},{"name":"blue"}],)"
                             R"("accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                             R"("extensions":{"KHR_materials_variants":{"variants":[)"
                             R"({"name":"low"},{"name":"mid"},{"name":"high"}]}}})";
    const scene::Scene scene = import_json_ok("material_variants", json);

    ASSERT_EQ(scene.variants.size(), size_t{ 3 });
    ASSERT_TRUE(scene.variants[0] == "low");
    ASSERT_TRUE(scene.variants[1] == "mid");
    ASSERT_TRUE(scene.variants[2] == "high");

    const std::vector<scene::VariantMapping> &mappings = scene.meshes[0].primitives[0].variants;
    ASSERT_EQ(mappings.size(), size_t{ 2 });
    ASSERT_EQ(mappings[0].material, uint32_t{ 0 });
    ASSERT_EQ(mappings[0].variants.size(), size_t{ 2 });
    ASSERT_EQ(mappings[0].variants[0], uint32_t{ 2 });
    ASSERT_EQ(mappings[0].variants[1], uint32_t{ 0 });
    ASSERT_EQ(mappings[1].material, uint32_t{ 1 });
    ASSERT_EQ(mappings[1].variants.size(), size_t{ 1 });
    ASSERT_EQ(mappings[1].variants[0], uint32_t{ 1 });
}

TEST(gltf_scene, animation_samplers_and_channels)
{
    std::vector<uint8_t> bin;
    const size_t base_positions = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    const size_t target0_positions = bin.size();
    put_floats(bin, { 0.1f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f });
    const size_t target1_positions = bin.size();
    put_floats(bin, { 0.0f, 0.2f, 0.0f, 0.0f, 0.2f, 0.0f, 0.0f, 0.2f, 0.0f });
    const size_t translation_times = bin.size();
    put_floats(bin, { 0.0f, 1.0f });
    const size_t translation_values = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f });
    const size_t rotation_times = bin.size();
    put_floats(bin, { 0.0f, 0.5f });
    const size_t rotation_values = bin.size();
    put_u16_le(bin, 0);
    put_u16_le(bin, 0);
    put_u16_le(bin, 0);
    put_u16_le(bin, 32767);
    put_u16_le(bin, 32767);
    put_u16_le(bin, 0);
    put_u16_le(bin, 0);
    put_u16_le(bin, 0);
    const size_t scale_times = bin.size();
    put_floats(bin, { 0.0f, 1.0f });
    const size_t scale_values = bin.size();
    put_floats(
        bin,
        { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f }
    );
    const size_t weights_times = bin.size();
    put_floats(bin, { 0.0f, 2.0f });
    const size_t weights_values = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 1.0f, 0.5f });

    const std::string json =
        R"({"asset":{"version":"2.0"},"scene":0,)"
        R"("scenes":[{"nodes":[0,1]}],"nodes":[{"mesh":0},{"name":"bone"}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},)"
        R"("targets":[{"POSITION":1},{"POSITION":2}]}]}],)"
        R"("animations":[{"name":"wiggle","samplers":[)"
        R"({"input":3,"output":4},)"
        R"({"input":5,"output":6,"interpolation":"STEP"},)"
        R"({"input":7,"output":8,"interpolation":"CUBICSPLINE"},)"
        R"({"input":9,"output":10}],)"
        R"("channels":[)"
        R"({"sampler":0,"target":{"node":0,"path":"translation"}},)"
        R"({"sampler":1,"target":{"node":1,"path":"rotation"}},)"
        R"({"sampler":2,"target":{"node":1,"path":"scale"}},)"
        R"({"sampler":3,"target":{"node":0,"path":"weights"}}]}],)"
        R"("accessors":[)"
        R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
        R"({"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},)"
        R"({"bufferView":2,"componentType":5126,"count":3,"type":"VEC3"},)"
        R"({"bufferView":3,"componentType":5126,"count":2,"type":"SCALAR"},)"
        R"({"bufferView":4,"componentType":5126,"count":2,"type":"VEC3"},)"
        R"({"bufferView":5,"componentType":5126,"count":2,"type":"SCALAR"},)"
        R"({"bufferView":6,"componentType":5122,"normalized":true,"count":2,"type":"VEC4"},)"
        R"({"bufferView":7,"componentType":5126,"count":2,"type":"SCALAR"},)"
        R"({"bufferView":8,"componentType":5126,"count":6,"type":"VEC3"},)"
        R"({"bufferView":9,"componentType":5126,"count":2,"type":"SCALAR"},)"
        R"({"bufferView":10,"componentType":5126,"count":4,"type":"SCALAR"}],)"
        R"("bufferViews":[)"
        R"({"buffer":0,"byteOffset":)" +
        std::to_string(base_positions) + R"(,"byteLength":36},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(target0_positions) + R"(,"byteLength":36},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(target1_positions) + R"(,"byteLength":36},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(translation_times) + R"(,"byteLength":8},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(translation_values) + R"(,"byteLength":24},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(rotation_times) + R"(,"byteLength":8},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(rotation_values) + R"(,"byteLength":16},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(scale_times) + R"(,"byteLength":8},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(scale_values) + R"(,"byteLength":72},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(weights_times) + R"(,"byteLength":8},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(weights_values) + R"(,"byteLength":16}],)" + R"("buffers":[{"byteLength":)" +
        std::to_string(bin.size()) + R"(}]})";
    const scene::Scene scene = import_glb_ok("animation_samplers_and_channels", json, bin);

    ASSERT_EQ(scene.animations.size(), size_t{ 1 });
    const scene::Animation &animation = scene.animations[0];
    ASSERT_TRUE(animation.name == "wiggle");
    ASSERT_TRUE(std::isnan(animation.start));
    ASSERT_TRUE(std::isnan(animation.end));
    ASSERT_EQ(animation.samplers.size(), size_t{ 4 });

    const scene::AnimationSampler &translation = animation.samplers[0];
    ASSERT_EQ(translation.times.size(), size_t{ 2 });
    ASSERT_EQ(translation.times[0], 0.0);
    ASSERT_EQ(translation.times[1], 1.0);
    ASSERT_EQ(translation.values.size(), size_t{ 6 });
    ASSERT_EQ(translation.values[4], 2.0f);
    ASSERT_EQ(translation.components, uint32_t{ 3 });
    ASSERT_TRUE(translation.interpolation == scene::Interpolation::Linear);

    const scene::AnimationSampler &rotation = animation.samplers[1];
    ASSERT_EQ(rotation.values.size(), size_t{ 8 });
    ASSERT_EQ(rotation.values[3], 1.0f);
    ASSERT_EQ(rotation.values[4], 1.0f);
    ASSERT_EQ(rotation.components, uint32_t{ 4 });
    ASSERT_TRUE(rotation.interpolation == scene::Interpolation::Step);

    const scene::AnimationSampler &scale = animation.samplers[2];
    ASSERT_EQ(scale.values.size(), size_t{ 18 });
    ASSERT_EQ(scale.values[3], 1.0f);
    ASSERT_EQ(scale.values[12], 2.0f);
    ASSERT_EQ(scale.components, uint32_t{ 3 });
    ASSERT_TRUE(scale.interpolation == scene::Interpolation::CubicSpline);

    const scene::AnimationSampler &weights = animation.samplers[3];
    ASSERT_EQ(weights.values.size(), size_t{ 4 });
    ASSERT_EQ(weights.values[3], 0.5f);
    ASSERT_EQ(weights.components, uint32_t{ 2 });

    ASSERT_EQ(animation.channels.size(), size_t{ 4 });
    ASSERT_EQ(animation.channels[0].sampler, uint32_t{ 0 });
    ASSERT_EQ(animation.channels[0].node, uint32_t{ 0 });
    ASSERT_TRUE(animation.channels[0].path == scene::AnimationPath::Translation);
    ASSERT_EQ(animation.channels[1].sampler, uint32_t{ 1 });
    ASSERT_EQ(animation.channels[1].node, uint32_t{ 1 });
    ASSERT_TRUE(animation.channels[1].path == scene::AnimationPath::Rotation);
    ASSERT_EQ(animation.channels[2].sampler, uint32_t{ 2 });
    ASSERT_EQ(animation.channels[2].node, uint32_t{ 1 });
    ASSERT_TRUE(animation.channels[2].path == scene::AnimationPath::Scale);
    ASSERT_EQ(animation.channels[3].sampler, uint32_t{ 3 });
    ASSERT_EQ(animation.channels[3].node, uint32_t{ 0 });
    ASSERT_TRUE(animation.channels[3].path == scene::AnimationPath::Weights);
}

TEST(gltf_scene, matrix_node_transform_channels_are_skipped)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 1.0f });
    const size_t values = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f });

    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("nodes":[{"matrix":[1,0,0,0,0,1,0,0,0,0,1,0,10,20,30,1]},{"name":"trs"}],)"
                             R"("animations":[{"samplers":[{"input":0,"output":1},{"input":0,"output":1}],)"
                             R"("channels":[)"
                             R"({"sampler":0,"target":{"node":0,"path":"translation"}},)"
                             R"({"sampler":1,"target":{"node":1,"path":"translation"}}]}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":8},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(values) +
                             R"(,"byteLength":24}],)"
                             R"("buffers":[{"byteLength":)" +
                             std::to_string(bin.size()) + R"(}]})";
    const importer::ImportResult result = import_glb("matrix_node_transform_channels", json, bin);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.animations.size(), size_t{ 1 });
    const scene::Animation &animation = result.scene.animations[0];
    ASSERT_EQ(animation.samplers.size(), size_t{ 2 });
    ASSERT_TRUE(animation.samplers[0].times.empty());
    ASSERT_EQ(animation.samplers[1].components, uint32_t{ 3 });
    ASSERT_EQ(animation.channels.size(), size_t{ 1 });
    ASSERT_EQ(animation.channels[0].sampler, uint32_t{ 1 });
    ASSERT_EQ(animation.channels[0].node, uint32_t{ 1 });
    ASSERT_TRUE(has_note(result, "animation 0 channel 0: node 0 has a matrix, channel skipped"));
}

// The pointer may move the translation of a matrix, and nothing else of it.
TEST(gltf_scene, matrix_node_pointer_channels)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 1.0f });
    const size_t values = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f });

    const std::string json = R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_animation_pointer"],)"
                             R"("nodes":[{"matrix":[1,0,0,0,0,1,0,0,0,0,1,0,10,20,30,1]}],)"
                             R"("animations":[{"samplers":[{"input":0,"output":1}],"channels":[)"
                             R"({"sampler":0,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":)"
                             R"({"pointer":"/nodes/0/translation"}}}},)"
                             R"({"sampler":0,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":)"
                             R"({"pointer":"/nodes/0/scale"}}}}]}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":8},)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(values) +
                             R"(,"byteLength":24}],)"
                             R"("buffers":[{"byteLength":)" +
                             std::to_string(bin.size()) + R"(}]})";
    const importer::ImportResult result = import_glb("matrix_node_pointer_channels", json, bin);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.animations.size(), size_t{ 1 });
    ASSERT_EQ(result.scene.animations[0].channels.size(), size_t{ 1 });
    ASSERT_TRUE(result.scene.animations[0].channels[0].pointer == "/nodes/0/translation");
    ASSERT_TRUE(
        has_note(result, "animation 0 channel 1: targets /nodes/0/scale, the scale of a node with a matrix, skipped")
    );
}

// glTF ignores a channel without a target node. Only its target would say that this sampler
// holds two values per key.
TEST(gltf_scene, skipped_channels_leave_the_animation_playing)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 1.0f });
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f });
    const importer::ImportResult result = import_glb(
        "skipped_channel",
        R"({"asset":{"version":"2.0"},"nodes":[{}],"animations":[{)"
        R"("samplers":[{"input":0,"output":2},{"input":0,"output":1}],"channels":[)"
        R"({"sampler":0,"target":{"path":"weights"}},)"
        R"({"sampler":1,"target":{"node":0,"path":"translation"}}]}],)"
        R"("accessors":[{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"},)"
        R"({"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"},)"
        R"({"bufferView":1,"componentType":5126,"count":4,"type":"SCALAR"}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":8},{"buffer":0,"byteOffset":8,"byteLength":24}],)"
        R"("buffers":[{"byteLength":32}]})",
        bin
    );
    ASSERT_TRUE(result.ok);
    const scene::Animation &animation = result.scene.animations[0];
    ASSERT_EQ(animation.channels.size(), size_t{ 1 });
    ASSERT_EQ(animation.channels[0].sampler, uint32_t{ 1 });
    ASSERT_EQ(animation.samplers.size(), size_t{ 2 });
    ASSERT_TRUE(animation.samplers[0].times.empty());
    ASSERT_EQ(animation.samplers[1].times.size(), size_t{ 2 });
}

TEST(gltf_scene, animation_channel_and_sampler_extras)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 1.0f });
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f });

    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"n"}],)"
                             R"("animations":[{"name":"a",)"
                             R"("extras":{"animation":4},)"
                             R"("samplers":[{"input":0,"output":1,"extras":{"sampler":1},)"
                             R"("extensions":{"EXT_sampler":{"a":2}}}],)"
                             // cgltf skips the channel object's own extras and keeps the target's.
                             R"("channels":[{"sampler":0,"extras":"channel text",)"
                             R"("target":{"node":0,"path":"translation","extras":"target text"}}]}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":8},)"
                             R"({"buffer":0,"byteOffset":8,"byteLength":24}],)"
                             R"("buffers":[{"byteLength":32}]})";
    const scene::Scene scene = import_glb_ok("animation_channel_and_sampler_extras", json, bin);

    ASSERT_EQ(scene.animations.size(), size_t{ 1 });
    const scene::Animation &animation = scene.animations[0];
    ASSERT_TRUE(animation.extras.json == R"({"animation":4})");
    ASSERT_EQ(animation.samplers.size(), size_t{ 1 });
    ASSERT_TRUE(animation.samplers[0].extras.json == R"({"sampler":1})");
    ASSERT_EQ(animation.samplers[0].extras.extensions.size(), size_t{ 1 });
    ASSERT_TRUE(animation.samplers[0].extras.extensions[0].name == "EXT_sampler");
    ASSERT_TRUE(animation.samplers[0].extras.extensions[0].value == R"({"a":2})");
    ASSERT_EQ(animation.channels.size(), size_t{ 1 });
    ASSERT_TRUE(animation.channels[0].extras.json.empty());
    ASSERT_EQ(animation.channels[0].extras.properties.size(), size_t{ 1 });
    ASSERT_TRUE(animation.channels[0].extras.properties[0].name == "target.extras");
    ASSERT_TRUE(animation.channels[0].extras.properties[0].value == R"("target text")");
}

TEST(gltf_scene, animation_pointer_channels)
{
    std::vector<uint8_t> bin;
    const size_t times = bin.size();
    put_floats(bin, { 0.0f, 1.0f });
    const size_t colour_values = bin.size();
    put_floats(bin, { 1.0f, 0.5f, 0.25f, 1.0f, 0.0f, 0.5f, 1.0f, 0.5f });
    const size_t visibility_values = bin.size();
    put_u8(bin, 0u);
    put_u8(bin, 255u);

    const std::string json =
        R"({"asset":{"version":"2.0"},"scene":0,)"
        R"("extensionsUsed":["KHR_animation_pointer","KHR_node_visibility"],)"
        R"("scenes":[{"nodes":[0]}],)"
        R"("nodes":[{"name":"n","extensions":{"KHR_node_visibility":{"visible":false}}}],)"
        R"("materials":[{"name":"m"}],)"
        R"("animations":[)"
        R"({"name":"pointers","samplers":[{"input":0,"output":1},{"input":0,"output":2,"interpolation":"STEP"}],)"
        R"("channels":[)"
        R"({"sampler":0,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":)"
        R"({"pointer":"/materials/0/pbrMetallicRoughness/baseColorFactor"}}}},)"
        R"({"sampler":1,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":)"
        R"({"pointer":"/nodes/0/extensions/KHR_node_visibility/visible"}}}}]},)"
        R"({"name":"empty_pointer","samplers":[{"input":0,"output":1}],)"
        R"("channels":[{"sampler":0,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":{"pointer":""}}}}]},)"
        R"({"name":"no_pointer","samplers":[{"input":0,"output":1}],)"
        R"("channels":[{"sampler":0,"target":{"path":"pointer"}}]}],)"
        R"("accessors":[)"
        R"({"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"},)"
        R"({"bufferView":1,"componentType":5126,"count":2,"type":"VEC4"},)"
        R"({"bufferView":2,"componentType":5121,"count":2,"type":"SCALAR"}],)"
        R"("bufferViews":[)"
        R"({"buffer":0,"byteOffset":)" +
        std::to_string(times) + R"(,"byteLength":8},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(colour_values) + R"(,"byteLength":32},)" + R"({"buffer":0,"byteOffset":)" +
        std::to_string(visibility_values) + R"(,"byteLength":2}],)" + R"("buffers":[{"byteLength":)" +
        std::to_string(bin.size()) + R"(}]})";
    const importer::ImportResult result = import_glb("animation_pointer_channels", json, bin);
    ASSERT_TRUE(result.ok);
    ASSERT_FALSE(result.scene.nodes[0].visible);

    ASSERT_EQ(result.scene.animations.size(), size_t{ 3 });
    const scene::Animation &pointers = result.scene.animations[0];
    ASSERT_TRUE(pointers.name == "pointers");
    ASSERT_EQ(pointers.samplers.size(), size_t{ 2 });
    ASSERT_EQ(pointers.samplers[0].components, uint32_t{ 4 });
    ASSERT_EQ(pointers.samplers[1].components, uint32_t{ 1 });
    ASSERT_TRUE(pointers.samplers[1].interpolation == scene::Interpolation::Step);
    ASSERT_TRUE(pointers.samplers[1].values == (std::vector<float>{ 0.0f, 255.0f }));
    ASSERT_EQ(pointers.channels.size(), size_t{ 2 });
    ASSERT_EQ(pointers.channels[0].sampler, uint32_t{ 0 });
    ASSERT_EQ(pointers.channels[0].node, scene::NONE);
    ASSERT_TRUE(pointers.channels[0].path == scene::AnimationPath::Pointer);
    ASSERT_TRUE(pointers.channels[0].pointer == "/materials/0/pbrMetallicRoughness/baseColorFactor");
    ASSERT_EQ(pointers.channels[1].sampler, uint32_t{ 1 });
    ASSERT_EQ(pointers.channels[1].node, scene::NONE);
    ASSERT_TRUE(pointers.channels[1].path == scene::AnimationPath::Pointer);
    ASSERT_TRUE(pointers.channels[1].pointer == "/nodes/0/extensions/KHR_node_visibility/visible");

    const scene::Animation &empty_pointer = result.scene.animations[1];
    ASSERT_EQ(empty_pointer.samplers.size(), size_t{ 1 });
    ASSERT_EQ(empty_pointer.channels.size(), size_t{ 0 });
    ASSERT_TRUE(has_note(result, "animation 1 channel 0: KHR_animation_pointer pointer is empty, skipped"));

    const scene::Animation &no_pointer = result.scene.animations[2];
    ASSERT_EQ(no_pointer.samplers.size(), size_t{ 1 });
    ASSERT_EQ(no_pointer.channels.size(), size_t{ 0 });
    ASSERT_TRUE(has_note(result, "animation 2 channel 0: no node target and no KHR_animation_pointer, skipped"));
}

// A pointer at a node's weights takes one value per morph target, three groups of them per
// key for CUBICSPLINE.
TEST(gltf_scene, weights_pointer_takes_the_target_count)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    const size_t times = bin.size();
    put_floats(bin, { 0.0f, 1.0f });
    const size_t values = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f });

    const std::string json =
        R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_animation_pointer"],)"
        R"("nodes":[{"mesh":0}],"meshes":[{"weights":[0,0],"primitives":[{"attributes":{"POSITION":0},)"
        R"("targets":[{"POSITION":0},{"POSITION":0}]}]}],)"
        R"("animations":[{"samplers":[{"input":1,"output":2,"interpolation":"CUBICSPLINE"}],"channels":[)"
        R"({"sampler":0,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":)"
        R"({"pointer":"/nodes/0/weights"}}}}]}],)"
        R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
        R"({"bufferView":1,"componentType":5126,"count":2,"type":"SCALAR"},)"
        R"({"bufferView":2,"componentType":5126,"count":12,"type":"SCALAR"}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":)" +
        std::to_string(times) + R"(,"byteLength":8},{"buffer":0,"byteOffset":)" + std::to_string(values) +
        R"(,"byteLength":48}],"buffers":[{"byteLength":)" + std::to_string(bin.size()) + "}]}";
    const importer::ImportResult result = import_glb("weights_pointer", json, bin);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.animations.size(), size_t{ 1 });
    const scene::Animation &animation = result.scene.animations[0];
    ASSERT_EQ(animation.channels.size(), size_t{ 1 });
    ASSERT_EQ(animation.samplers[0].components, uint32_t{ 2 });
}

// A bad sampler drops its whole clip, the valid channel beside it included, so the clip never
// plays in part; the empty clip keeps its index.
TEST(gltf_scene, malformed_animation_keeps_its_slot)
{
    std::vector<uint8_t> bin;
    const size_t good_times = bin.size();
    put_floats(bin, { 0.0f, 1.0f });
    const size_t good_values = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f });
    const size_t bad_times = bin.size();
    put_floats(bin, { 0.0f, 0.0f });
    const size_t bad_values = bin.size();
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f });

    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"name":"n"}],)"
                             R"("animations":[)"
                             R"({"name":"good","samplers":[{"input":0,"output":1}],)"
                             R"("channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}]},)"
                             R"({"name":"bad","samplers":[{"input":2,"output":3},{"input":0,"output":1}],)"
                             R"("channels":[{"sampler":1,"target":{"node":0,"path":"translation"}},)"
                             R"({"sampler":0,"target":{"node":0,"path":"scale"}}]}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"},)"
                             R"({"bufferView":2,"componentType":5126,"count":2,"type":"SCALAR"},)"
                             R"({"bufferView":3,"componentType":5126,"count":2,"type":"VEC3"}],)"
                             R"("bufferViews":[)"
                             R"({"buffer":0,"byteOffset":)" +
                             std::to_string(good_times) + R"(,"byteLength":8},)" + R"({"buffer":0,"byteOffset":)" +
                             std::to_string(good_values) + R"(,"byteLength":24},)" + R"({"buffer":0,"byteOffset":)" +
                             std::to_string(bad_times) + R"(,"byteLength":8},)" + R"({"buffer":0,"byteOffset":)" +
                             std::to_string(bad_values) + R"(,"byteLength":24}],)" + R"("buffers":[{"byteLength":)" +
                             std::to_string(bin.size()) + R"(}]})";
    const importer::ImportResult result = import_glb("malformed_animation_keeps_its_slot", json, bin);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.animations.size(), size_t{ 2 });

    const scene::Animation &good = result.scene.animations[0];
    ASSERT_TRUE(good.name == "good");
    ASSERT_EQ(good.samplers.size(), size_t{ 1 });
    ASSERT_EQ(good.channels.size(), size_t{ 1 });

    const scene::Animation &bad = result.scene.animations[1];
    ASSERT_TRUE(bad.name == "bad");
    ASSERT_EQ(bad.samplers.size(), size_t{ 0 });
    ASSERT_EQ(bad.channels.size(), size_t{ 0 });
    ASSERT_TRUE(has_note(result, "animation 1: sampler 0 times are not strictly increasing at times[1], skipped"));
}

// Each malformed animation goes with a note and the static scene stays: count mismatches,
// times below 0 or not finite, and a one-key cubic spline.
TEST(gltf_scene, animation_rules_drop_only_the_animation)
{
    const auto import_animation = [](const std::string &name, const std::vector<float> &times,
                                     const std::vector<float> &values, const std::string &interpolation,
                                     const std::string &channels)
    {
        std::vector<uint8_t> bin;
        put_floats(bin, times);
        const size_t value_offset = bin.size();
        put_floats(bin, values);
        const std::string json =
            R"({"asset":{"version":"2.0"},"nodes":[{"name":"n"}],"animations":[{"samplers":[{"input":0,"output":1,)"
            R"("interpolation":")" +
            interpolation + R"("}],"channels":[)" + channels + R"(]}],)" +
            R"("accessors":[{"bufferView":0,"componentType":5126,"count":)" + std::to_string(times.size()) +
            R"(,"type":"SCALAR"},{"bufferView":1,"componentType":5126,"count":)" + std::to_string(values.size() / 3) +
            R"(,"type":"VEC3"}],)" + R"("bufferViews":[{"buffer":0,"byteLength":)" + std::to_string(value_offset) +
            R"(},{"buffer":0,"byteOffset":)" + std::to_string(value_offset) + R"(,"byteLength":)" +
            std::to_string(bin.size() - value_offset) + R"(}],"buffers":[{"byteLength":)" + std::to_string(bin.size()) +
            "}]}";
        return import_glb(name, json, bin);
    };
    const std::string translation = R"({"sampler":0,"target":{"node":0,"path":"translation"}})";
    const struct
    {
        const char *name;
        std::vector<float> times;
        std::vector<float> values;
        const char *interpolation;
        std::string channels;
        const char *note;
    } cases[] = {
        { "anim_counts",
          { 0.0f, 1.0f },
          std::vector<float>(9, 0.0f),
          "LINEAR",
          translation,
          "animation 0: sampler 0 has 9 values for 2 keys of 3 components, skipped" },
        { "anim_negative",
          { -1.0f, 0.0f },
          std::vector<float>(6, 0.0f),
          "LINEAR",
          translation,
          "animation 0: sampler 0 times start below 0, skipped" },
        { "anim_nan_time",
          { 0.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f },
          std::vector<float>(9, 0.0f),
          "LINEAR",
          translation,
          "animation 0: sampler 0 times[1] is not finite, skipped" },
        { "anim_infinite_value",
          { 0.0f, 1.0f },
          { 0.0f, 0.0f, 0.0f, 0.0f, std::numeric_limits<float>::infinity(), 0.0f },
          "LINEAR",
          translation,
          "animation 0: sampler 0 values[4] is not finite, skipped" },
        { "anim_cubic_one_key",
          { 0.0f },
          std::vector<float>(9, 0.0f),
          "CUBICSPLINE",
          translation,
          "animation 0: sampler 0 is CUBICSPLINE with fewer than two keys, skipped" },
    };
    for (const auto &test_case : cases)
    {
        const importer::ImportResult result = import_animation(
            test_case.name, test_case.times, test_case.values, test_case.interpolation, test_case.channels
        );
        ASSERT_TRUE(result.ok);
        ASSERT_EQ(result.scene.nodes.size(), size_t{ 1 });
        ASSERT_TRUE(result.scene.animations[0].channels.empty());
        ASSERT_TRUE(has_note(result, test_case.note));
    }
}

// cgltf compares only the float total for pointer channels and the element count for node
// paths, so a SCALAR output of three floats per key would read as a translation. Core paths
// take float, rotation also normalized integers; a pointer converts any component type but
// its booleans are unsigned bytes. The outputs have no buffer view and read as zeros.
TEST(gltf_scene, animation_output_types_follow_the_target)
{
    const auto import_output = [](const std::string &name, const std::string &target, const std::string &output,
                                  const std::string &interpolation)
    {
        std::vector<uint8_t> bin;
        put_floats(bin, { 0.0f, 1.0f });
        const std::string json =
            R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_animation_pointer","KHR_node_visibility"],)"
            R"("nodes":[{"name":"n","extensions":{"KHR_node_visibility":{"visible":true}}}],)"
            R"("animations":[{"samplers":[{"input":0,"output":1,"interpolation":")" +
            interpolation + R"("}],"channels":[{"sampler":0,"target":)" + target + "}]}]," +
            R"("accessors":[{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"},)" + output +
            R"(],"bufferViews":[{"buffer":0,"byteLength":8}],"buffers":[{"byteLength":8}]})";
        return import_glb(name, json, bin);
    };
    const auto pointer = [](const std::string &path)
    { return R"({"path":"pointer","extensions":{"KHR_animation_pointer":{"pointer":")" + path + R"("}}})"; };
    const std::string translation = R"({"node":0,"path":"translation"})";
    const std::string rotation = R"({"node":0,"path":"rotation"})";
    const std::string visible = pointer("/nodes/0/extensions/KHR_node_visibility/visible");

    const struct
    {
        const char *name;
        std::string target;
        std::string output;
        const char *note; // nullptr when the channel loads
    } cases[] = {
        { "output_scalar_translation", translation, R"({"componentType":5126,"count":6,"type":"SCALAR"})",
          "animation 0: channel 0 output is SCALAR, expected VEC3, skipped" },
        { "output_mat2_rotation", rotation, R"({"componentType":5126,"count":2,"type":"MAT2"})",
          "animation 0: channel 0 output is MAT2, expected VEC4, skipped" },
        { "output_normalized_translation", translation,
          R"({"componentType":5122,"normalized":true,"count":2,"type":"VEC3"})",
          "animation 0: channel 0 output component type normalized SHORT is not allowed, skipped" },
        { "output_short_rotation", rotation, R"({"componentType":5122,"count":2,"type":"VEC4"})",
          "animation 0: channel 0 output component type SHORT is not allowed, skipped" },
        { "output_normalized_rotation", rotation, R"({"componentType":5122,"normalized":true,"count":2,"type":"VEC4"})",
          nullptr },
        { "output_scalar_pointer", pointer("/nodes/0/translation"),
          R"({"componentType":5126,"count":6,"type":"SCALAR"})",
          "animation 0 channel 0: output is SCALAR, expected VEC3, skipped" },
        { "output_short_pointer", pointer("/nodes/0/translation"), R"({"componentType":5122,"count":2,"type":"VEC3"})",
          nullptr },
        { "output_float_boolean", visible, R"({"componentType":5126,"count":2,"type":"SCALAR"})",
          "animation 0 channel 0: output component type FLOAT is not allowed, skipped" },
        { "output_byte_boolean", visible, R"({"componentType":5121,"count":2,"type":"SCALAR"})", nullptr },
    };
    for (const auto &test_case : cases)
    {
        const importer::ImportResult result = import_output(test_case.name, test_case.target, test_case.output, "STEP");
        ASSERT_TRUE(result.ok);
        ASSERT_EQ(result.scene.animations.size(), size_t{ 1 });
        if (test_case.note == nullptr)
        {
            ASSERT_EQ(result.scene.animations[0].channels.size(), size_t{ 1 });
        }
        else
        {
            ASSERT_TRUE(result.scene.animations[0].channels.empty());
            ASSERT_TRUE(has_note(result, test_case.note));
        }
    }

    // KHR_animation_pointer requires STEP for booleans; LINEAR would blend true and false.
    const importer::ImportResult linear_boolean = import_output(
        "output_linear_boolean", visible, R"({"componentType":5121,"count":2,"type":"SCALAR"})", "LINEAR"
    );
    ASSERT_TRUE(linear_boolean.ok);
    ASSERT_TRUE(linear_boolean.scene.animations[0].channels.empty());
    ASSERT_TRUE(has_note(linear_boolean, "animation 0 channel 0: drives a boolean and is not STEP, skipped"));
}

namespace
{
    // A file with one animation. Its nodes: 0 and 1 with mesh 0, 2 with mesh 0 and its own weights, 3
    // without a mesh. Mesh 0 has two morph targets. Material 0 has a texture, the light is a spot. The
    // samplers are 0 one float, 1 two floats (two weights), 2 a VEC3, 3 STEP bytes, 4 a VEC2.
    importer::ImportResult import_channels(const std::string &name, const std::vector<std::string> &pointers)
    {
        std::vector<uint8_t> bin;
        put_floats(bin, { 0.0f, 1.0f });
        std::string channels;
        for (const std::string &entry : pointers)
        {
            // "sampler:pointer", or "sampler:=path of node 0"
            const std::string target = entry[2] == '='
                                           ? R"({"node":0,"path":")" + entry.substr(3) + "\"}"
                                           : R"({"path":"pointer","extensions":{"KHR_animation_pointer":{"pointer":")" +
                                                 entry.substr(2) + R"("}}})";
            channels += (channels.empty() ? "" : ",") + std::string(R"({"sampler":)") + entry[0] + R"(,"target":)" +
                        target + "}";
        }
        return import_glb(
            name,
            R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_animation_pointer","KHR_lights_punctual"],)"
            R"("nodes":[{"mesh":0},{"mesh":0},{"mesh":0,"weights":[0,0]},{}],)"
            R"("meshes":[{"primitives":[{"attributes":{"POSITION":4},"targets":[{"POSITION":4},{"POSITION":4}]}]}],)"
            R"("materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],)"
            R"("textures":[{"source":0}],"images":[{"uri":"missing.png"}],)"
            R"("extensions":{"KHR_lights_punctual":{"lights":[{"type":"spot","spot":{}}]}},)"
            R"("animations":[{"samplers":[{"input":0,"output":0},{"input":0,"output":1},{"input":0,"output":2},)"
            R"({"input":0,"output":3,"interpolation":"STEP"},{"input":0,"output":5}],"channels":[)" +
                channels +
                R"(]}],"accessors":[{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR"},)"
                R"({"componentType":5126,"count":4,"type":"SCALAR"},{"componentType":5126,"count":2,"type":"VEC3"},)"
                R"({"componentType":5121,"count":2,"type":"SCALAR"},{"componentType":5126,"count":3,"type":"VEC3"},)"
                R"({"componentType":5126,"count":2,"type":"VEC2"}],)"
                R"("bufferViews":[{"buffer":0,"byteLength":8}],"buffers":[{"byteLength":8}]})",
            bin
        );
    }

    size_t notes_with(const importer::ImportResult &result, const std::string &text)
    {
        return static_cast<size_t>(std::ranges::count_if(
            result.diagnostics.messages(), [&](const std::string &note) { return note.find(text) != std::string::npos; }
        ));
    }

} // namespace

TEST(gltf_scene, a_faulty_pointer_skips_only_its_channel)
{
    const std::string material = "/materials/0/";
    const struct
    {
        const char *name;
        std::string channel;
        std::string note;
    } cases[] = {
        { "pointer_unknown", "0:" + material + "doubleSided",
          "targets /materials/0/doubleSided, a property that cannot be animated, skipped" },
        { "pointer_element", "0:" + material + "emissiveFactor/0",
          "targets /materials/0/emissiveFactor/0, a property that cannot be animated, skipped" },
        { "pointer_index", "2:/materials/7/emissiveFactor",
          "targets /materials/7/emissiveFactor, a material that does not exist, skipped" },
        { "pointer_block", "0:" + material + "extensions/KHR_materials_clearcoat/clearcoatFactor",
          "a property the material does not have, skipped" },
        { "pointer_texture", "4:" + material + "normalTexture/extensions/KHR_texture_transform/offset",
          "a texture the material does not have, skipped" },
        { "pointer_type", "0:" + material + "emissiveFactor", "output is SCALAR, expected VEC3, skipped" },
        { "pointer_no_mesh", "1:/nodes/3/weights", "targets weights on a node without a mesh, skipped" },
        { "pointer_weight", "0:/nodes/0/weights/2", "targets a weight past the mesh's morph targets, skipped" },
        { "pointer_mesh", "1:/meshes/4/weights", "targets /meshes/4/weights, a mesh that does not exist, skipped" },
    };
    for (const auto &c : cases)
    {
        const importer::ImportResult result = import_channels(c.name, { c.channel, "2:=translation" });
        ASSERT_TRUE(result.ok);
        ASSERT_EQ(result.scene.animations[0].channels.size(), size_t{ 1 });
        ASSERT_TRUE(result.scene.animations[0].channels[0].path == scene::AnimationPath::Translation);
        ASSERT_EQ(notes_with(result, "animation 0 channel 0: "), size_t{ 1 });
        ASSERT_EQ(notes_with(result, c.note), size_t{ 1 });
    }
}

TEST(gltf_scene, the_later_of_two_channels_for_one_property_plays)
{
    const std::string note = ": a later channel animates the same property and wins";
    const std::string offset =
        "4:/materials/0/pbrMetallicRoughness/baseColorTexture/extensions/KHR_texture_transform/offset";
    importer::ImportResult result = import_channels(
        "duplicates", { offset, "2:/nodes/0/translation", "2:/materials/0/emissiveFactor", offset, "2:=translation" }
    );
    ASSERT_TRUE(result.ok);
    const std::vector<scene::AnimationChannel> &channels = result.scene.animations[0].channels;
    ASSERT_EQ(channels.size(), size_t{ 3 });
    ASSERT_TRUE(channels[0].pointer == "/materials/0/emissiveFactor");
    ASSERT_TRUE(channels[1].pointer == offset.substr(2));
    ASSERT_TRUE(channels[2].path == scene::AnimationPath::Translation);
    ASSERT_TRUE(has_note(result, "animation 0 channel 0" + note));
    ASSERT_TRUE(has_note(result, "animation 0 channel 1" + note));
    ASSERT_EQ(notes_with(result, note), size_t{ 2 });

    // All weights and then one of them leaves the others to the first channel.
    result = import_channels("weights_then_one", { "1:=weights", "0:/nodes/0/weights/1" });
    ASSERT_EQ(result.scene.animations[0].channels.size(), size_t{ 2 });
    ASSERT_TRUE(has_note(result, "animation 0 channel 0" + note));
    result = import_channels("one_then_weights", { "0:/nodes/0/weights/1", "1:=weights" });
    ASSERT_EQ(result.scene.animations[0].channels.size(), size_t{ 1 });
    ASSERT_TRUE(has_note(result, "animation 0 channel 0" + note));
}

// The weights of a mesh are the default for nodes without their own.
TEST(gltf_scene, weights_of_a_mesh_move_its_nodes)
{
    using enum scene::AnimationPath;
    for (const bool mesh_first : { true, false })
    {
        std::vector<std::string> pointers{ "1:/meshes/0/weights", "1:=weights", "0:/nodes/1/weights/0" };
        if (!mesh_first)
        {
            std::ranges::reverse(pointers);
        }
        const importer::ImportResult result =
            import_channels(mesh_first ? "mesh_weights_first" : "mesh_weights_last", pointers);
        ASSERT_TRUE(result.ok);
        const std::vector<scene::AnimationChannel> &channels = result.scene.animations[0].channels;
        // What animates a node's own weights comes later and so wins.
        ASSERT_EQ(channels.size(), size_t{ 4 });
        ASSERT_TRUE(channels[0].path == Weights && channels[0].node == 0);
        ASSERT_TRUE(channels[1].path == Weights && channels[1].node == 1);
        ASSERT_EQ(notes_with(result, "animation 0 channel"), size_t{ 0 });
    }
}

// Each animation of a mesh's weights becomes a channel per node, so a small file could fill the memory.
TEST(gltf_scene, weights_of_a_mesh_stop_at_the_import_budget)
{
    constexpr size_t nodes = 4000;
    constexpr size_t animations = 400;
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 1.0f, 0.5f, 1.0f });
    const auto repeated = [](size_t count, const std::string &text)
    {
        std::string out = "[" + text;
        for (size_t i = 1; i < count; ++i)
        {
            out.append(",").append(text);
        }
        return out + "]";
    };
    const std::string json =
        R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_animation_pointer"],"nodes":)" +
        repeated(nodes, R"({"mesh":0})") +
        R"(,"meshes":[{"primitives":[{"attributes":{"POSITION":2},"targets":[{"POSITION":2}]}]}],"animations":)" +
        repeated(
            animations, R"({"samplers":[{"input":0,"output":1}],"channels":[{"sampler":0,"target":{"path":"pointer",)"
                        R"("extensions":{"KHR_animation_pointer":{"pointer":"/meshes/0/weights"}}}}]})"
        ) +
        R"(,"accessors":[{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},)"
        R"({"bufferView":0,"byteOffset":8,"componentType":5126,"count":2,"type":"SCALAR"},)"
        R"({"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0,0,0]}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":16}],"buffers":[{"byteLength":16}]})";
    const importer::ImportResult result = import_glb("mesh_weights_budget", json, bin);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.animations[0].channels.size(), nodes);
    ASSERT_TRUE(result.scene.animations.back().channels.empty());
    ASSERT_TRUE(notes_with(result, "channel 0: moves too many nodes for the file's size, skipped") > 0);
}

TEST(gltf_scene, pointers_that_need_no_note)
{
    const importer::ImportResult result = import_channels(
        "accepted_pointers",
        { "3:/nodes/0/extensions/KHR_node_selectability/selectable",
          "3:/nodes/1/extensions/KHR_node_hoverability/hoverable", "3:/nodes/3/extensions/KHR_node_visibility/visible",
          "3:/materials/0/extensions/KHR_materials_ior/ior",
          "0:/extensions/KHR_lights_punctual/lights/0/spot.outerConeAngle" }
    );
    ASSERT_TRUE(result.ok);
    const std::vector<scene::AnimationChannel> &channels = result.scene.animations[0].channels;
    ASSERT_EQ(channels.size(), size_t{ 3 });
    // Visibility and the ior share a sampler, though one is a boolean.
    ASSERT_EQ(channels[0].sampler, channels[1].sampler);
    ASSERT_TRUE(channels[2].pointer == "/extensions/KHR_lights_punctual/lights/0/spot/outerConeAngle");
    ASSERT_EQ(notes_with(result, "animation 0"), size_t{ 0 });
}

TEST(gltf_scene, node_object_references)
{
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,"extensionsUsed":["KHR_lights_punctual"],)"
                             R"("scenes":[{"nodes":[0]}],)"
                             R"("nodes":[)"
                             R"({"name":"everything","mesh":0,"skin":0,"camera":0,)"
                             R"("extensions":{"KHR_lights_punctual":{"light":0}}},{"name":"joint"}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
                             R"("skins":[{"name":"rig","joints":[1]}],)"
                             R"("cameras":[{"name":"cam","type":"perspective","perspective":{"yfov":1,"znear":0.1}}],)"
                             R"("accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],)"
                             R"("extensions":{"KHR_lights_punctual":{"lights":[{"name":"lamp","type":"point"}]}}})";
    const scene::Scene scene = import_json_ok("node_object_references", json);

    ASSERT_EQ(scene.nodes.size(), size_t{ 2 });
    ASSERT_EQ(scene.nodes[0].mesh, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[0].skin, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[0].camera, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[0].light, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[1].mesh, scene::NONE);
    ASSERT_EQ(scene.nodes[1].skin, scene::NONE);
    ASSERT_EQ(scene.skins[0].joints.size(), size_t{ 1 });
    ASSERT_EQ(scene.skins[0].joints[0], uint32_t{ 1 });
}

TEST(gltf_scene, extras_and_unknown_extensions_pass_through)
{
    const std::string json = R"({"asset":{"version":"2.0","extras":{"generator_note":[1,2]}},)"
                             R"("extras":{"document":true,"count":3},"extensions":{"EXT_example":{"value":"doc"}},)"
                             R"("scene":0,"scenes":[{"name":"s","nodes":[0],"extras":{"scene":1},)"
                             R"("extensions":{"EXT_scene":{"s":2}}}],)"
                             R"("nodes":[{"mesh":0,"extras":{"node":{"a":1}},)"
                             R"("extensions":{"EXT_example":{"value":"node"}}}],)"
                             R"("meshes":[{"extras":{"mesh":"yes"},"primitives":[{"attributes":{"POSITION":0},)"
                             R"("extras":{"primitive":[1,2,3]}}]}],)"
                             R"("materials":[{"extras":{"material":0.5}}],)"
                             R"("accessors":[{"componentType":5126,"count":3,"type":"VEC3"}]})";
    const scene::Scene scene = import_json_ok("extras_and_unknown_extensions_pass_through", json);

    ASSERT_TRUE(scene.extras.json == R"({"document":true,"count":3})");
    ASSERT_EQ(scene.extras.extensions.size(), size_t{ 1 });
    ASSERT_TRUE(scene.extras.extensions[0].name == "EXT_example");
    ASSERT_TRUE(scene.extras.extensions[0].value == R"({"value":"doc"})");
    ASSERT_EQ(scene.extras.properties.size(), size_t{ 1 });
    ASSERT_TRUE(scene.extras.properties[0].name == "asset.extras");
    ASSERT_TRUE(scene.extras.properties[0].value == R"({"generator_note":[1,2]})");

    ASSERT_TRUE(scene.scenes[0].extras.json == R"({"scene":1})");
    ASSERT_EQ(scene.scenes[0].extras.extensions.size(), size_t{ 1 });
    ASSERT_TRUE(scene.scenes[0].extras.extensions[0].name == "EXT_scene");
    ASSERT_TRUE(scene.scenes[0].extras.extensions[0].value == R"({"s":2})");

    ASSERT_TRUE(scene.nodes[0].extras.json == R"({"node":{"a":1}})");
    ASSERT_EQ(scene.nodes[0].extras.extensions.size(), size_t{ 1 });
    ASSERT_TRUE(scene.nodes[0].extras.extensions[0].name == "EXT_example");
    ASSERT_TRUE(scene.nodes[0].extras.extensions[0].value == R"({"value":"node"})");

    ASSERT_TRUE(scene.meshes[0].extras.json == R"({"mesh":"yes"})");
    ASSERT_TRUE(scene.meshes[0].primitives[0].extras.json == R"({"primitive":[1,2,3]})");
    ASSERT_TRUE(scene.materials[0].extras.json == R"({"material":0.5})");
}

TEST(gltf_scene, string_extras_keep_their_quotes)
{
    const std::string json = R"({"asset":{"version":"2.0","extras":"asset text"},"extras":"document\\tail","scene":0,)"
                             R"("scenes":[{"nodes":[0],"extras":"scene text"}],)"
                             R"("nodes":[{"extras":"node text"}],)"
                             R"("meshes":[{"extras":"mesh text","primitives":[{"attributes":{"POSITION":0},)"
                             R"("extras":"primitive text"}]}],)"
                             R"("materials":[{"extras":"material text"}],)"
                             R"("accessors":[{"componentType":5126,"count":3,"type":"VEC3"}]})";
    const scene::Scene scene = import_json_ok("string_extras", json);

    ASSERT_TRUE(scene.extras.json == R"("document\\tail")");
    ASSERT_EQ(scene.extras.properties.size(), size_t{ 1 });
    ASSERT_TRUE(scene.extras.properties[0].name == "asset.extras");
    ASSERT_TRUE(scene.extras.properties[0].value == R"("asset text")");
    ASSERT_TRUE(scene.scenes[0].extras.json == R"("scene text")");
    ASSERT_TRUE(scene.nodes[0].extras.json == R"("node text")");
    ASSERT_TRUE(scene.meshes[0].extras.json == R"("mesh text")");
    ASSERT_TRUE(scene.meshes[0].primitives[0].extras.json == R"("primitive text")");
    ASSERT_TRUE(scene.materials[0].extras.json == R"("material text")");
}

TEST(gltf_scene, node_visibility)
{
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0,1,2]}],)"
                             R"("nodes":[)"
                             R"({"extensions":{"KHR_node_visibility":{"visible":false},"EXT_example":{"x":1}}},)"
                             R"({"extensions":{"KHR_node_visibility":{"visible":true}}},)"
                             R"({"name":"default"}]})";
    const scene::Scene scene = import_json_ok("node_visibility", json);

    ASSERT_EQ(scene.nodes.size(), size_t{ 3 });
    ASSERT_FALSE(scene.nodes[0].visible);
    ASSERT_TRUE(scene.nodes[1].visible);
    ASSERT_TRUE(scene.nodes[2].visible);
    ASSERT_EQ(scene.nodes[0].extras.extensions.size(), size_t{ 1 });
    ASSERT_TRUE(scene.nodes[0].extras.extensions[0].name == "EXT_example");

    const importer::ImportResult bad = import_json(
        "node_visibility_not_boolean",
        R"({"asset":{"version":"2.0"},"nodes":[{"extensions":{"KHR_node_visibility":{"visible":1}}}]})"
    );
    ASSERT_FALSE(bad.ok);
    ASSERT_TRUE(bad.error == "node 0: KHR_node_visibility visible is not a boolean");
}

TEST(gltf_scene, unread_material_extensions_are_noted)
{
    const importer::ImportResult result = import_json(
        "unread_material_extensions", R"({"asset":{"version":"2.0"},"materials":[)"
                                      R"({"extensions":{"KHR_materials_volume_scatter":{"scatterAnisotropy":0.4},)"
                                      R"("KHR_materials_scatter":{},"KHR_materials_volume":{"thicknessFactor":1}}},)"
                                      R"({"extensions":{"KHR_materials_scatter":{},"EXT_unknown_thing":{},)"
                                      R"("MSFT_lod":{"ids":[0]}}},)"
                                      R"({"extensions":{"KHR_materials_dispersion":{"dispersion":1}}}]})"
    );
    ASSERT_TRUE(result.ok);
    const std::vector<std::string> expected = {
        "KHR_materials_scatter is not supported, ignored on 2 materials",
        "KHR_materials_volume_scatter is not supported, ignored on 1 material",
    };
    ASSERT_TRUE(result.diagnostics.messages() == expected);
    ASSERT_EQ(result.scene.materials[0].extras.extensions.size(), size_t{ 2 });
}

TEST(gltf_scene, dds_texture_source)
{
    const std::string json = R"({"asset":{"version":"2.0"},)"
                             R"("images":[{"uri":"core.png"},{"uri":"dds.dds"},{"uri":"ktx.ktx2"}],)"
                             R"("textures":[)"
                             R"({"name":"dds_core","source":0,"extras":{"texture":1},)"
                             R"("extensions":{"MSFT_texture_dds":{"source":1},"EXT_example":{"x":1}}},)"
                             R"({"name":"dds_ktx_core","source":0,)"
                             R"("extensions":{"MSFT_texture_dds":{"source":1},"KHR_texture_basisu":{"source":2}}}]})";
    const scene::Scene scene = import_json_ok("dds_texture_source", json);

    ASSERT_EQ(scene.textures.size(), size_t{ 2 });
    ASSERT_EQ(scene.textures[0].image, uint32_t{ 1 });
    ASSERT_EQ(scene.textures[0].fallback, uint32_t{ 0 });
    ASSERT_TRUE(scene.textures[0].extras.json == R"({"texture":1})");
    ASSERT_EQ(scene.textures[0].extras.extensions.size(), size_t{ 1 });
    ASSERT_TRUE(scene.textures[0].extras.extensions[0].name == "EXT_example");
    ASSERT_EQ(scene.textures[1].image, uint32_t{ 1 });
    ASSERT_EQ(scene.textures[1].fallback, uint32_t{ 0 });
    ASSERT_TRUE(scene.textures[1].extras.extensions.empty());

    const importer::ImportResult bad = import_json(
        "dds_texture_source_out_of_range",
        R"({"asset":{"version":"2.0"},"images":[{"uri":"a.dds"}],)"
        R"("textures":[{"source":0,"extensions":{"MSFT_texture_dds":{"source":9}}}]})"
    );
    ASSERT_FALSE(bad.ok);
    ASSERT_TRUE(bad.error == "texture 0: MSFT_texture_dds source is out of range");
}

TEST(gltf_scene, msft_lod)
{
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0,1,2,3]}],)"
                             R"("nodes":[)"
                             R"({"name":"lod0","extensions":{"MSFT_lod":{"ids":[1,2]}},)"
                             R"("extras":{"MSFT_screencoverage":[0.5,0.1,0.01]}},)"
                             R"({"name":"lod1","extensions":{"MSFT_lod":{"ids":[2]}}},)"
                             R"({"name":"lod2"},)"
                             R"({"name":"short","extensions":{"MSFT_lod":{"ids":[1,2]}},)"
                             R"("extras":{"MSFT_screencoverage":[0.5]}}]})";
    const importer::ImportResult result = import_json("msft_lod", json);
    ASSERT_TRUE(result.ok);
    const scene::Scene &scene = result.scene;

    const scene::Node &first = scene.nodes[0];
    ASSERT_TRUE(first.lod.has_value());
    ASSERT_EQ(first.lod->levels.size(), size_t{ 3 });
    ASSERT_EQ(first.lod->levels[0], uint32_t{ 0 });
    ASSERT_EQ(first.lod->levels[1], uint32_t{ 1 });
    ASSERT_EQ(first.lod->levels[2], uint32_t{ 2 });
    ASSERT_EQ(first.lod->thresholds.size(), size_t{ 2 });
    ASSERT_EQ(first.lod->thresholds[0], 0.5);
    ASSERT_EQ(first.lod->thresholds[1], 0.1);
    // The last value of one per level is where the group stops drawing.
    ASSERT_EQ(first.lod->cull, 0.01);
    ASSERT_TRUE(first.lod->metric == scene::LodMetric::ScreenCoverage);
    ASSERT_TRUE(first.extras.json == R"({"MSFT_screencoverage":[0.5,0.1,0.01]})");
    ASSERT_TRUE(first.extras.extensions.empty());

    const scene::Node &second = scene.nodes[1];
    ASSERT_TRUE(second.lod.has_value());
    ASSERT_EQ(second.lod->levels.size(), size_t{ 2 });
    ASSERT_EQ(second.lod->levels[0], uint32_t{ 1 });
    ASSERT_EQ(second.lod->levels[1], uint32_t{ 2 });
    ASSERT_TRUE(second.lod->thresholds.empty());
    ASSERT_TRUE(std::isnan(second.lod->cull));
    ASSERT_TRUE(second.lod->metric == scene::LodMetric::Unspecified);

    ASSERT_FALSE(scene.nodes[2].lod.has_value());

    const scene::Node &short_coverage = scene.nodes[3];
    ASSERT_TRUE(short_coverage.lod.has_value());
    ASSERT_EQ(short_coverage.lod->levels.size(), size_t{ 3 });
    ASSERT_TRUE(short_coverage.lod->thresholds.empty());
    ASSERT_TRUE(std::isnan(short_coverage.lod->cull));
    ASSERT_TRUE(short_coverage.lod->metric == scene::LodMetric::ScreenCoverage);
    ASSERT_TRUE(has_note(result, "node 3: MSFT_screencoverage has 1 values for 3 LOD levels, thresholds are empty"));

    const importer::ImportResult bad = import_json(
        "msft_lod_out_of_range", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
                                 R"("nodes":[{"extensions":{"MSFT_lod":{"ids":[1,9]}}},{"name":"a"},{"name":"b"}]})"
    );
    ASSERT_FALSE(bad.ok);
    ASSERT_TRUE(bad.error == "node 0: MSFT_lod id 9 is out of range");

    // A node listed twice, the group's own node included, is no list of levels.
    const importer::ImportResult twice = import_json(
        "msft_lod_twice", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
                          R"("nodes":[{"extensions":{"MSFT_lod":{"ids":[1,0]}}},{"name":"a"}]})"
    );
    ASSERT_FALSE(twice.ok);
    ASSERT_TRUE(twice.error == "node 0: MSFT_lod lists node 0 twice");
    const importer::ImportResult first_repeat = import_json(
        "msft_lod_first_repeat", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
                                 R"("nodes":[{"extensions":{"MSFT_lod":{"ids":[1,2,1,0]}}},{"name":"a"},{"name":"b"}]})"
    );
    ASSERT_FALSE(first_repeat.ok);
    ASSERT_TRUE(first_repeat.error == "node 0: MSFT_lod lists node 1 twice");

    // Coverage shrinks from level to level; a rising or negative array switches nothing. The
    // cull value is judged on its own: 0.01 still lies below every switch.
    for (const auto &[values, cull] : { std::pair<const char *, double>{ "[0.1,0.5,0.01]", 0.01 },
                                        std::pair<const char *, double>{ "[0.5,-0.1,-0.2]", -1.0 } })
    {
        const importer::ImportResult rising = import_json(
            "msft_lod_rising", std::string(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
                                           R"("nodes":[{"extensions":{"MSFT_lod":{"ids":[1,2]}},)"
                                           R"("extras":{"MSFT_screencoverage":)") +
                                   values + R"(}},{"name":"a"},{"name":"b"}]})"
        );
        ASSERT_TRUE(rising.ok);
        const std::optional<scene::LodGroup> &lod = rising.scene.nodes[0].lod;
        ASSERT_TRUE(lod.has_value());
        ASSERT_TRUE(lod->thresholds.empty());
        ASSERT_TRUE(has_note(rising, "node 0: MSFT_screencoverage values are negative or rise, thresholds are empty"));
        if (cull < 0.0)
        {
            ASSERT_TRUE(std::isnan(lod->cull));
            ASSERT_TRUE(has_note(
                rising, "node 0: MSFT_screencoverage cull value is negative or above a switch, nothing is culled"
            ));
        }
        else
        {
            ASSERT_NEAR(lod->cull, cull, 0.0);
        }
    }

    // The cull value follows the last switch; values past it, here a rising 0.5, change
    // nothing.
    const importer::ImportResult surplus = import_json(
        "msft_lod_surplus", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
                            R"("nodes":[{"extensions":{"MSFT_lod":{"ids":[1,2]}},)"
                            R"("extras":{"MSFT_screencoverage":[0.8,0.3,0.1,0.5]}},{"name":"a"},{"name":"b"}]})"
    );
    ASSERT_TRUE(surplus.ok);
    const std::optional<scene::LodGroup> &trimmed = surplus.scene.nodes[0].lod;
    ASSERT_TRUE(trimmed.has_value());
    ASSERT_EQ(trimmed->thresholds.size(), size_t{ 2 });
    ASSERT_NEAR(trimmed->cull, 0.1, 0.0);
    ASSERT_TRUE(has_note(
        surplus, "node 0: MSFT_screencoverage has 4 values for 3 LOD levels, values after the cull value are ignored"
    ));

    // Only the cull value rises, so the switches stay.
    const importer::ImportResult cull_rises = import_json(
        "msft_lod_cull_rises", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
                               R"("nodes":[{"extensions":{"MSFT_lod":{"ids":[1,2]}},)"
                               R"("extras":{"MSFT_screencoverage":[0.8,0.3,0.5]}},{"name":"a"},{"name":"b"}]})"
    );
    ASSERT_TRUE(cull_rises.ok);
    const std::optional<scene::LodGroup> &switches = cull_rises.scene.nodes[0].lod;
    ASSERT_TRUE(switches.has_value());
    ASSERT_EQ(switches->thresholds.size(), size_t{ 2 });
    ASSERT_NEAR(switches->thresholds[0], 0.8, 0.0);
    ASSERT_NEAR(switches->thresholds[1], 0.3, 0.0);
    ASSERT_TRUE(std::isnan(switches->cull));
    ASSERT_TRUE(
        has_note(cull_rises, "node 0: MSFT_screencoverage cull value is negative or above a switch, nothing is culled")
    );

    // A level that is an ancestor of its group would loop; the optional group goes, the file
    // stays.
    const importer::ImportResult ancestor = import_json(
        "msft_lod_ancestor", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
                             R"("nodes":[{"name":"parent","children":[1]},)"
                             R"({"name":"group","extensions":{"MSFT_lod":{"ids":[0]}}}]})"
    );
    ASSERT_TRUE(ancestor.ok);
    ASSERT_FALSE(ancestor.scene.nodes[1].lod.has_value());
    ASSERT_TRUE(has_note(ancestor, "node 1: MSFT_lod level 0 leads back to the node, LOD group dropped"));

    // Two groups naming each other loop the same way; dropping one breaks the cycle.
    const importer::ImportResult mutual = import_json(
        "msft_lod_mutual", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],)"
                           R"("nodes":[{"extensions":{"MSFT_lod":{"ids":[1]}}},)"
                           R"({"extensions":{"MSFT_lod":{"ids":[0]}}}]})"
    );
    ASSERT_TRUE(mutual.ok);
    ASSERT_TRUE(mutual.scene.nodes[0].lod.has_value() != mutual.scene.nodes[1].lod.has_value());
    ASSERT_TRUE(has_note(mutual, "node 1: MSFT_lod level 0 leads back to the node, LOD group dropped"));

    // Node 0's group closes the loop through its parent 1 and goes. Node 2's group then leads
    // to node 0, which no longer leads anywhere, so it stays: the walk must not still count
    // node 0 as on the path.
    const importer::ImportResult loop_then_level = import_json(
        "msft_lod_second_group", R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[1]}],)"
                                 R"("nodes":[{"name":"child","extensions":{"MSFT_lod":{"ids":[1]}}},)"
                                 R"({"name":"parent","children":[0],"extensions":{"MSFT_lod":{"ids":[2]}}},)"
                                 R"({"name":"other","extensions":{"MSFT_lod":{"ids":[0]}}}]})"
    );
    ASSERT_TRUE(loop_then_level.ok);
    ASSERT_FALSE(loop_then_level.scene.nodes[0].lod.has_value());
    ASSERT_TRUE(loop_then_level.scene.nodes[1].lod.has_value());
    ASSERT_TRUE(loop_then_level.scene.nodes[2].lod.has_value());
    ASSERT_TRUE(has_note(loop_then_level, "node 0: MSFT_lod level 1 leads back to the node, LOD group dropped"));
}

// A primitive without morph targets beside ones that have them has the same targets, none of
// which move it; the mesh's weights count the others' targets.
TEST(gltf_scene, primitives_without_targets_beside_morphing_ones)
{
    const scene::Scene scene = import_json_ok(
        "mixed_targets", R"({"asset":{"version":"2.0"},"nodes":[{"mesh":0,"weights":[0,1]}],)"
                         R"("meshes":[{"weights":[0,0],"primitives":[{"attributes":{"POSITION":0}},)"
                         R"({"attributes":{"POSITION":0},"targets":[{"POSITION":0},{"POSITION":0}]}]}],)"
                         R"("accessors":[{"componentType":5126,"count":3,"type":"VEC3"}]})"
    );
    ASSERT_EQ(scene.meshes[0].primitives.size(), size_t{ 2 });
    const std::vector<scene::MorphTarget> &still = scene.meshes[0].primitives[0].targets;
    ASSERT_EQ(still.size(), size_t{ 2 });
    ASSERT_EQ(still[0].shapes.size(), size_t{ 1 });
    ASSERT_TRUE(still[0].shapes[0].positions.empty());
    ASSERT_EQ(scene.meshes[0].primitives[1].targets[0].shapes[0].positions.size(), size_t{ 3 });

    const importer::ImportResult differing = import_json(
        "differing_targets",
        R"({"asset":{"version":"2.0"},"meshes":[{"primitives":[)"
        R"({"attributes":{"POSITION":0},"targets":[{"POSITION":0}]},{"attributes":{"POSITION":0}},)"
        R"({"attributes":{"POSITION":0},"targets":[{"POSITION":0},{"POSITION":0}]}]}],)"
        R"("accessors":[{"componentType":5126,"count":3,"type":"VEC3"}]})"
    );
    ASSERT_FALSE(differing.ok);
    ASSERT_TRUE(differing.error == "mesh 0 primitive 2: targets count disagrees with the mesh's");
}

// A required extension the import cannot carry fails the file; the same content with the
// extension optional loads with a note.
TEST(gltf_scene, required_extensions_do_not_degrade)
{
    const auto import_with =
        [](const std::string &name, const std::string &extension, bool required, const std::string &rest)
    {
        const std::string list = "[\"" + extension + "\"]";
        return import_json(
            name, R"({"asset":{"version":"2.0"},"extensionsUsed":)" + list +
                      (required ? R"(,"extensionsRequired":)" + list : std::string()) + rest + "}"
        );
    };
    const struct
    {
        const char *extension;
        std::string rest;
        const char *error;
    } cases[] = {
        { "MSFT_lod", R"(,"materials":[{"extensions":{"MSFT_lod":{"ids":[1]}}},{}])",
          "material 0: material MSFT_lod is required but not supported" },
        { "MSFT_lod", R"(,"nodes":[{"extensions":{"MSFT_lod":{"ids":[1]}}},{"extensions":{"MSFT_lod":{"ids":[0]}}}])",
          "node 1: MSFT_lod level 0 leads back to the node, LOD group dropped, and the file requires MSFT_lod" },
        { "EXT_lights_image_based", R"(,"extensions":{"EXT_lights_image_based":{"lights":[{}]}})", nullptr },
        { "EXT_lights_image_based", R"(,"scenes":[{"extensions":{"EXT_lights_image_based":{"light":4}}}])",
          "scene 0: EXT_lights_image_based light 4 is out of range, and the file requires EXT_lights_image_based" },
        { "KHR_texture_transform",
          R"(,"images":[{"uri":"gone.png"}],"textures":[{"source":0}],"materials":[{"emissiveTexture":{"index":0,)"
          R"("extensions":{"KHR_texture_transform":{"scale":[1e39,1],"texCoord":1}}}}])",
          "material 0: KHR_texture_transform scale is out of range, ignored, and the file requires "
          "KHR_texture_transform" },
        { "KHR_gaussian_splatting",
          R"(,"accessors":[{"componentType":5126,"count":1,"type":"VEC3"}],"meshes":[{"primitives":[{"mode":0,)"
          R"("attributes":{"POSITION":0},"extensions":{"KHR_gaussian_splatting":{}}}]}])",
          nullptr },
    };
    size_t index = 0;
    for (const auto &test_case : cases)
    {
        const std::string name = "required_extension_" + std::to_string(index++);
        const importer::ImportResult optional = import_with(name, test_case.extension, false, test_case.rest);
        ASSERT_TRUE(optional.ok);
        const importer::ImportResult required = import_with(name, test_case.extension, true, test_case.rest);
        ASSERT_FALSE(required.ok);
        if (test_case.error != nullptr)
        {
            ASSERT_TRUE(required.error == test_case.error);
        }
    }
}

// With the extension optional and the accessors backed by data, a host that cannot decode
// Draco reads the accessors. Sparse values over zeros are data too; only an accessor with
// neither a buffer view nor sparse values is one Draco must fill.
TEST(gltf_scene, optional_draco_falls_back_where_draco_cannot_decode)
{
    std::vector<uint8_t> bin(draco_cube_drc, draco_cube_drc + draco_cube_drc_len);
    while (bin.size() % 4 != 0)
    {
        bin.push_back(0);
    }
    const size_t positions = bin.size();
    bin.resize(positions + (size_t{ 24 } * 12) + (size_t{ 36 } * 4), 0);
    const size_t sparse_index = bin.size();
    put_u8(bin, 0);
    bin.resize(sparse_index + 4, 0);
    const size_t sparse_value = bin.size();
    put_floats(bin, { 7.0f, 7.0f, 7.0f });
    const std::string buffered_position = R"({"bufferView":1,"componentType":5126,"count":24,"type":"VEC3"})";
    const auto import_cube = [&](const std::string &name, const std::string &required, const std::string &position)
    {
        return import_glb(
            name,
            R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_draco_mesh_compression"],)" + required +
                R"("accessors":[)" + position + "," +
                R"({"bufferView":2,"componentType":5125,"count":36,"type":"SCALAR"}],)"
                R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"extensions":)"
                R"({"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0}}}}]}],)"
                R"("bufferViews":[{"buffer":0,"byteLength":)" +
                std::to_string(draco_cube_drc_len) + R"(},{"buffer":0,"byteOffset":)" + std::to_string(positions) +
                R"(,"byteLength":288},{"buffer":0,"byteOffset":)" + std::to_string(positions + 288) +
                R"(,"byteLength":144},{"buffer":0,"byteOffset":)" + std::to_string(sparse_index) +
                R"(,"byteLength":1},{"buffer":0,"byteOffset":)" + std::to_string(sparse_value) +
                R"(,"byteLength":12}],"buffers":[{"byteLength":)" + std::to_string(bin.size()) + "}]}",
            bin
        );
    };
    constexpr bool kDecodes = importer::HOST_ORDER == importer::ByteOrder::Little;
    const importer::ImportResult optional = import_cube("draco_optional", "", buffered_position);
    ASSERT_TRUE(optional.ok);
    const std::vector<vec3> &read = optional.scene.meshes[0].primitives[0].vertices.positions;
    ASSERT_EQ(read.size(), size_t{ 24 });
    ASSERT_TRUE((read[0].x != 0.0f) == kDecodes);
    const importer::ImportResult required =
        import_cube("draco_required", R"("extensionsRequired":["KHR_draco_mesh_compression"],)", buffered_position);
    ASSERT_EQ(required.ok, kDecodes);

    const importer::ImportResult sparse = import_cube(
        "draco_optional_sparse", "",
        R"({"componentType":5126,"count":24,"type":"VEC3","sparse":{"count":1,)"
        R"("indices":{"bufferView":3,"componentType":5121},"values":{"bufferView":4}}})"
    );
    ASSERT_TRUE(sparse.ok);
    const std::vector<vec3> &sparse_read = sparse.scene.meshes[0].primitives[0].vertices.positions;
    ASSERT_EQ(sparse_read.size(), size_t{ 24 });
    ASSERT_TRUE((sparse_read[0].x == 7.0f) == !kDecodes);
}

// JSON escapes may spell any key or enum value; cgltf compares bytes, so the importer
// unescapes them first and the extension is still recognized.
// Sparse substitution replaces the base index 99 with 1 before the indices are used, so only
// the effective indices must lie inside the vertex count.
TEST(gltf_scene, sparse_indices_are_checked_after_substitution)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    const size_t base = bin.size();
    for (const uint16_t index : { uint16_t{ 0 }, uint16_t{ 99 }, uint16_t{ 2 }, uint16_t{ 0 } })
    {
        put_u16_le(bin, index);
    }
    const size_t sparse = bin.size();
    for (const uint16_t value : { uint16_t{ 1 }, uint16_t{ 1 } })
    {
        put_u16_le(bin, value);
    }
    const auto json = [&](uint16_t replacement)
    {
        std::vector<uint8_t> data = bin;
        data[sparse + 2] = static_cast<uint8_t>(replacement);
        const std::string text =
            R"({"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
            R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
            R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR",)"
            R"("sparse":{"count":1,"indices":{"bufferView":2,"componentType":5123},"values":{"bufferView":3}}}],)"
            R"("bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":)" +
            std::to_string(base) + R"(,"byteLength":6},{"buffer":0,"byteOffset":)" + std::to_string(sparse) +
            R"(,"byteLength":2},{"buffer":0,"byteOffset":)" + std::to_string(sparse + 2) +
            R"(,"byteLength":2}],"buffers":[{"byteLength":)" + std::to_string(data.size()) + "}]}";
        return std::make_pair(text, data);
    };

    const auto [valid_json, valid_bin] = json(1);
    const importer::ImportResult valid = import_glb("sparse_indices", valid_json, valid_bin);
    ASSERT_TRUE(valid.ok);
    ASSERT_TRUE(valid.scene.meshes[0].primitives[0].indices == (std::vector<uint32_t>{ 0, 1, 2 }));

    const auto [bad_json, bad_bin] = json(7);
    const importer::ImportResult bad = import_glb("sparse_indices_bad", bad_json, bad_bin);
    ASSERT_FALSE(bad.ok);
    ASSERT_TRUE(bad.error == "mesh 0 primitive 0: an index is past the vertex count");
}

// A SHORT MAT3 pads each column to 8 bytes, but the last column ends at byte 22: a view that
// stops there holds the whole element.
TEST(gltf_scene, padded_matrix_needs_no_trailing_padding)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f });
    const size_t matrix = bin.size();
    for (int column = 0; column < 3; ++column)
    {
        for (int row = 0; row < 3; ++row)
        {
            put_u16_le(bin, static_cast<uint16_t>((column * 3) + row));
        }
        if (column < 2)
        {
            put_u16_le(bin, 0);
        }
    }
    const std::string json =
        R"({"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":0,"_M":1},"mode":0}]}],)"
        R"("accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"VEC3"},)"
        R"({"bufferView":1,"componentType":5122,"count":1,"type":"MAT3"}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":12},{"buffer":0,"byteOffset":)" +
        std::to_string(matrix) + R"(,"byteLength":22}],"buffers":[{"byteLength":)" + std::to_string(bin.size()) + "}]}";
    const importer::ImportResult result = import_glb("padded_matrix", json, bin);
    ASSERT_TRUE(result.ok);
    const scene::CustomAttribute *custom = custom_attribute(result.scene.meshes[0].primitives[0], "_M");
    ASSERT_TRUE(custom != nullptr);
    ASSERT_TRUE(custom->values == (std::vector<float>{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }));
}

// 16777217 is not a float; the scene's double transform keeps it exact, and a matrix too.
TEST(gltf_scene, node_transforms_keep_double_precision)
{
    const importer::ImportResult result = import_json(
        "node_double_precision", R"({"asset":{"version":"2.0"},"nodes":[{"translation":[16777217,0.1,0]},)"
                                 R"({"matrix":[1,0,0,0,0,1,0,0,0,0,1,0,16777217,0,0,1]}]})"
    );
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.scene.nodes[0].local.trs.translation.x == 16777217.0);
    ASSERT_TRUE(result.scene.nodes[0].local.trs.translation.y == 0.1);
    ASSERT_TRUE(result.scene.nodes[1].local.matrix.has_value());
    ASSERT_TRUE(result.scene.nodes[1].local.matrix.value_or(scene::dmat4{}).m[12] == 16777217.0);
}

// Every value our own parse supplies would be missing if it rejected the padding.
TEST(gltf_scene, glb_json_padded_with_zero_bytes)
{
    std::string json = R"({"asset":{"version":"2.0"},"nodes":[{"translation":[0,0.1,0]}]})";
    json.append(4 - (json.size() % 4), '\0');
    const GltfFile file("zero_padded_json.glb", make_glb(json, std::vector<uint8_t>(4)));
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.scene.nodes[0].local.trs.translation.y == 0.1);
}

// A repeated extension key keeps its last value, as a repeated member does.
TEST(gltf_scene, repeated_extension_keeps_the_last)
{
    const scene::Scene scene = import_json_ok(
        "repeated_extension",
        R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_node_visibility"],"nodes":[{"extensions":{)"
        R"("KHR_node_visibility":{"visible":false},"KHR_node_visibility":{"visible":true}}}]})"
    );
    ASSERT_TRUE(scene.nodes[0].visible);

    // cgltf parses both transforms into one struct; merged, the first one's offset and
    // rotation would survive under the second one's scale.
    const scene::Scene transform = import_json_ok(
        "repeated_texture_transform",
        R"({"asset":{"version":"2.0"},"textures":[{"name":"t"}],)"
        R"("materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"extensions":{)"
        R"("KHR_texture_transform":{"offset":[1,2],"rotation":0.5},)"
        R"("KHR_texture_transform":{"scale":[2,3]}}}}}]})"
    );
    const std::optional<scene::UvTransform> &last = transform.materials[0].base_color_texture.transform;
    ASSERT_TRUE(last.has_value());
    ASSERT_EQ(last->offset.x, 0.0f);
    ASSERT_EQ(last->rotation, 0.0f);
    ASSERT_EQ(last->scale.x, 2.0f);
    ASSERT_EQ(last->scale.y, 3.0f);
}

// The accessor, not the bitstream's own flag, says how integers normalize: BYTE -128 is -1.
// The triangle is one normalized int8 attribute, x values -128, 127 and 0.
TEST(gltf_scene, draco_integers_normalize_as_their_accessor_says)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts
    }
    const std::string payload = "RFJBQ08CAgEAAAABAwEAAQIBAQABAwEAAQABAQAJA1UVF60qA/tvgf8AAOn3BwCA////fwAAAA==";
    const auto import_triangle = [&](const std::string &name, const char *normalized)
    {
        return import_json(
            name,
            R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_draco_mesh_compression","KHR_mesh_quantization"],)"
            R"("extensionsRequired":["KHR_draco_mesh_compression","KHR_mesh_quantization"],)"
            R"("buffers":[{"byteLength":55,"uri":"data:application/gltf-buffer;base64,)" +
                payload + R"("}],"bufferViews":[{"buffer":0,"byteLength":55}],)" +
                R"("accessors":[{"componentType":5120,"normalized":)" + normalized +
                R"(,"type":"VEC3","count":3},{"componentType":5123,"type":"SCALAR","count":3}],)" +
                R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"extensions":)" +
                R"({"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0}}}}]}]})"
        );
    };
    const auto min_x = [](const importer::ImportResult &result)
    {
        const std::vector<vec3> &positions = result.scene.meshes[0].primitives[0].vertices.positions;
        float lowest = positions[0].x;
        for (const vec3 &position : positions)
        {
            lowest = std::min(lowest, position.x);
        }
        return lowest;
    };
    const importer::ImportResult normalized = import_triangle("draco_normalized", "true");
    ASSERT_TRUE(normalized.ok);
    ASSERT_EQ(min_x(normalized), -1.0f);
    const importer::ImportResult raw = import_triangle("draco_not_normalized", "false");
    ASSERT_TRUE(raw.ok);
    ASSERT_EQ(min_x(raw), -128.0f);
}

TEST(gltf_scene, escaped_extension_keys_are_recognized)
{
    const importer::ImportResult result = import_json(
        "escaped_extension_keys",
        R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_lights_punctual"],)"
        R"("extensionsRequired":["KHR_lights_punctual"],"scene":0,"scenes":[{"nodes":[0]}],)"
        R"("nodes":[{"extensions":{"KHR_lights_punctu\u0061l":{"light":0}}}],)"
        R"("extensions":{"KHR_lights_punctu\u0061l":{"lights":[{"type":"p\u006fint","intensity":12}]}}})"
    );
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.lights.size(), size_t{ 1 });
    ASSERT_TRUE(result.scene.lights[0].type == scene::LightType::Point);
    ASSERT_EQ(result.scene.nodes[0].light, uint32_t{ 0 });
}

// The splat color takes colors[0]; the file's own fallback color stays, as the last set.
TEST(gltf_scene, splats_keep_the_authored_fallback_color)
{
    const std::vector<AttributeData> attributes = {
        { "POSITION", "VEC3", 5126, false, floats({ 0.0f, 0.0f, 0.0f }) },
        { "COLOR_0", "VEC4", 5126, false, floats({ 0.1f, 0.2f, 0.3f, 0.4f }) },
        { "KHR_gaussian_splatting:ROTATION", "VEC4", 5126, false, floats({ 0.0f, 0.0f, 0.0f, 1.0f }) },
        { "KHR_gaussian_splatting:SCALE", "VEC3", 5126, false, floats({ 1.0f, 1.0f, 1.0f }) },
        { "KHR_gaussian_splatting:OPACITY", "SCALAR", 5126, false, floats({ 0.5f }) },
        { "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0", "VEC3", 5126, false, floats({ 0.0f, 0.0f, 0.0f }) },
    };
    const importer::ImportResult result = import_attributes(
        "splat_fallback_color", 1, attributes, {}, 0,
        R"("KHR_gaussian_splatting":{"kernel":"ellipse","colorSpace":"srgb_rec709_display"})"
    );
    ASSERT_TRUE(result.ok);
    const std::vector<scene::ColorSet> &colors = result.scene.meshes[0].primitives[0].vertices.colors;
    ASSERT_EQ(colors.size(), size_t{ 2 });
    ASSERT_TRUE(colors[0].space == scene::ColorSpace::SRGB);
    ASSERT_EQ(colors[0].values[0].x, 0.5f);
    ASSERT_TRUE(colors[1].name == "COLOR_0");
    ASSERT_TRUE(colors[1].space == scene::ColorSpace::Linear);
    ASSERT_EQ(colors[1].values[0].x, 0.1f);
}

// The authored COLOR_0's morph delta moves with it; left at set 0 it would morph the splat
// color. The accessors have no buffer view: only where the delta lands matters.
TEST(gltf_scene, splat_fallback_color_keeps_its_morph_delta)
{
    const std::string json =
        R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_gaussian_splatting"],)"
        R"("meshes":[{"primitives":[{"mode":0,"attributes":{"POSITION":0,"COLOR_0":1,)"
        R"("KHR_gaussian_splatting:ROTATION":2,"KHR_gaussian_splatting:SCALE":3,)"
        R"("KHR_gaussian_splatting:OPACITY":4,"KHR_gaussian_splatting:SH_DEGREE_0_COEF_0":5},)"
        R"("targets":[{"COLOR_0":6}],)"
        R"("extensions":{"KHR_gaussian_splatting":{"kernel":"ellipse","colorSpace":"srgb_rec709_display"}}}]}],)"
        R"("buffers":[{"byteLength":16,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPw=="}],)"
        R"("bufferViews":[{"buffer":0,"byteLength":16}],)"
        R"("accessors":[{"componentType":5126,"count":1,"type":"VEC3"},)"
        R"({"componentType":5126,"count":1,"type":"VEC4"},)"
        R"({"bufferView":0,"componentType":5126,"count":1,"type":"VEC4"},)"
        R"({"componentType":5126,"count":1,"type":"VEC3"},{"componentType":5126,"count":1,"type":"SCALAR"},)"
        R"({"componentType":5126,"count":1,"type":"VEC3"},{"componentType":5126,"count":1,"type":"VEC4"}]})";
    // The rotation is the identity; zero-filled accessors stand in for the rest.
    const importer::ImportResult result = import_json("splat_color_morph", json);
    ASSERT_TRUE(result.ok);
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 2 });
    ASSERT_EQ(primitive.targets.size(), size_t{ 1 });
    const std::vector<std::vector<vec4>> &deltas = primitive.targets[0].shapes[0].colors;
    ASSERT_EQ(deltas.size(), size_t{ 2 });
    ASSERT_TRUE(deltas[0].empty());
    ASSERT_EQ(deltas[1].size(), size_t{ 1 });
}

TEST(gltf_scene, gaussian_splats)
{
    const std::vector<AttributeData> attributes = {
        { "POSITION", "VEC3", 5126, false, floats({ 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f }) },
        { "KHR_gaussian_splatting:ROTATION", "VEC4", 5126, false,
          floats({ 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, -0.5f, 0.5f, 0.5f }) },
        { "KHR_gaussian_splatting:SCALE", "VEC3", 5126, false, floats({ 0.1f, 0.2f, 0.3f, 1.0f, 2.0f, 3.0f }) },
        { "KHR_gaussian_splatting:OPACITY", "SCALAR", 5126, false, floats({ 0.25f, 0.75f }) },
        { "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0", "VEC3", 5126, false,
          floats({ 2.0f, 0.0f, -2.0f, 0.2f, -0.2f, 0.0f }) },
        { "KHR_gaussian_splatting:SH_DEGREE_1_COEF_0", "VEC3", 5126, false,
          floats({ 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f }) },
        { "KHR_gaussian_splatting:SH_DEGREE_1_COEF_1", "VEC3", 5126, false,
          floats({ 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f }) },
        { "KHR_gaussian_splatting:SH_DEGREE_1_COEF_2", "VEC3", 5126, false,
          floats({ 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f }) },
    };
    const std::string splat_body = R"({"kernel":"ellipse","colorSpace":"srgb_rec709_display",)"
                                   R"("projection":"perspective","sortingMethod":"cameraDistance"})";
    const importer::ImportResult result =
        import_attributes("gaussian_splats", 2, attributes, {}, 0, R"("KHR_gaussian_splatting":)" + splat_body, 0);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.meshes.size(), size_t{ 1 });
    ASSERT_EQ(result.scene.meshes[0].primitives.size(), size_t{ 1 });
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.topology, scene::Topology::Points);
    ASSERT_EQ(primitive.material, uint32_t{ 0 });
    // The whole splat extension body survives, including the values the scene does not model.
    ASSERT_TRUE(primitive.extras.json.empty());
    ASSERT_EQ(primitive.extras.extensions.size(), size_t{ 1 });
    ASSERT_TRUE(primitive.extras.extensions[0].name == "KHR_gaussian_splatting");
    ASSERT_TRUE(primitive.extras.extensions[0].value == splat_body);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 2 });
    ASSERT_NEAR(primitive.vertices.positions[1].z, 3.0f, 0.0f);

    ASSERT_EQ(primitive.vertices.custom.size(), size_t{ 4 });
    const scene::CustomAttribute *scale = custom_attribute(primitive, "splat:scale");
    const scene::CustomAttribute *rotation = custom_attribute(primitive, "splat:rotation");
    const scene::CustomAttribute *opacity = custom_attribute(primitive, "splat:opacity");
    const scene::CustomAttribute *sh = custom_attribute(primitive, "splat:sh");
    ASSERT_TRUE(scale != nullptr);
    ASSERT_TRUE(rotation != nullptr);
    ASSERT_TRUE(opacity != nullptr);
    ASSERT_TRUE(sh != nullptr);
    ASSERT_TRUE(primitive.vertices.custom[0].name == "splat:scale");
    ASSERT_TRUE(primitive.vertices.custom[1].name == "splat:rotation");
    ASSERT_TRUE(primitive.vertices.custom[2].name == "splat:opacity");
    ASSERT_TRUE(primitive.vertices.custom[3].name == "splat:sh");
    ASSERT_EQ(scale->components, 3u);
    ASSERT_EQ(scale->values.size(), size_t{ 6 });
    ASSERT_NEAR(scale->values[0], 0.1f, 1e-6f);
    ASSERT_NEAR(scale->values[4], 2.0f, 0.0f);
    ASSERT_EQ(rotation->components, 4u);
    ASSERT_EQ(rotation->values.size(), size_t{ 8 });
    ASSERT_NEAR(rotation->values[3], 1.0f, 0.0f);
    ASSERT_NEAR(rotation->values[4], 0.5f, 0.0f);
    ASSERT_EQ(opacity->components, 1u);
    ASSERT_EQ(opacity->values.size(), size_t{ 2 });
    ASSERT_NEAR(opacity->values[0], 0.25f, 0.0f);
    ASSERT_NEAR(opacity->values[1], 0.75f, 0.0f);
    ASSERT_EQ(sh->components, 9u);
    ASSERT_EQ(sh->values.size(), size_t{ 18 });
    const float first_vertex[] = { 1.0f, 2.0f, 3.0f, 7.0f, 8.0f, 9.0f, 13.0f, 14.0f, 15.0f };
    const float second_vertex[] = { 4.0f, 5.0f, 6.0f, 10.0f, 11.0f, 12.0f, 16.0f, 17.0f, 18.0f };
    for (size_t i = 0; i < 9; ++i)
    {
        ASSERT_NEAR(sh->values[i], first_vertex[i], 0.0f);
        ASSERT_NEAR(sh->values[9 + i], second_vertex[i], 0.0f);
    }
    for (const scene::CustomAttribute &attribute : primitive.vertices.custom)
    {
        ASSERT_TRUE(attribute.name.find("KHR_gaussian_splatting") == std::string::npos);
    }

    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    const scene::ColorSet &colors = primitive.vertices.colors[0];
    ASSERT_TRUE(colors.has_alpha);
    ASSERT_EQ(colors.space, scene::ColorSpace::SRGB);
    ASSERT_EQ(colors.values.size(), size_t{ 2 });
    constexpr float sh_base = 0.2820947917738781f;
    // Degree 0 reaches past [0, 1]: the loader keeps the value, as the PLY loader does.
    ASSERT_NEAR(colors.values[0].x, 0.5f + (sh_base * 2.0f), 1e-6f);
    ASSERT_NEAR(colors.values[0].y, 0.5f, 1e-6f);
    ASSERT_NEAR(colors.values[0].z, 0.5f - (sh_base * 2.0f), 1e-6f);
    ASSERT_TRUE(colors.values[0].x > 1.0f);
    ASSERT_TRUE(colors.values[0].z < 0.0f);
    ASSERT_NEAR(colors.values[0].w, 0.25f, 0.0f);
    ASSERT_NEAR(colors.values[1].x, 0.5f + (sh_base * 0.2f), 1e-6f);
    ASSERT_NEAR(colors.values[1].y, 0.5f - (sh_base * 0.2f), 1e-6f);
    ASSERT_NEAR(colors.values[1].z, 0.5f, 1e-6f);
    ASSERT_NEAR(colors.values[1].w, 0.75f, 0.0f);
    for (const std::string &message : result.diagnostics.messages())
    {
        ASSERT_TRUE(message.find("KHR_gaussian_splatting") == std::string::npos);
    }

    const importer::ImportResult linear = import_attributes(
        "gaussian_splats_linear", 2, attributes, {}, 0,
        R"("KHR_gaussian_splatting":{"kernel":"ellipse","colorSpace":"lin_rec709_display"})", 0
    );
    ASSERT_TRUE(linear.ok);
    ASSERT_EQ(linear.scene.meshes[0].primitives[0].vertices.colors[0].space, scene::ColorSpace::Linear);
}

TEST(gltf_scene, gaussian_splats_quantized)
{
    std::vector<uint8_t> rotation;
    put_u16_le(rotation, 0);
    put_u16_le(rotation, 0);
    put_u16_le(rotation, 0);
    put_u16_le(rotation, 32767);
    std::vector<uint8_t> scale;
    put_u16_le(scale, 65535);
    put_u16_le(scale, 0);
    put_u16_le(scale, 32768);
    const std::vector<AttributeData> attributes = {
        { "POSITION", "VEC3", 5126, false, floats({ 0.0f, 0.0f, 0.0f }) },
        { "KHR_gaussian_splatting:ROTATION", "VEC4", 5122, true, std::move(rotation) },
        { "KHR_gaussian_splatting:SCALE", "VEC3", 5123, false, std::move(scale) },
        { "KHR_gaussian_splatting:OPACITY", "SCALAR", 5121, true, { 128 } },
        { "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0", "VEC3", 5126, false, floats({ 0.0f, 0.0f, 0.0f }) },
    };
    const importer::ImportResult result = import_attributes(
        "gaussian_splats_quantized", 1, attributes, {}, 0,
        R"("KHR_gaussian_splatting":{"kernel":"ellipse","colorSpace":"srgb_rec709_display"})"
    );
    ASSERT_TRUE(result.ok);
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    const scene::CustomAttribute *rotation_attribute = custom_attribute(primitive, "splat:rotation");
    const scene::CustomAttribute *scale_attribute = custom_attribute(primitive, "splat:scale");
    const scene::CustomAttribute *opacity_attribute = custom_attribute(primitive, "splat:opacity");
    ASSERT_TRUE(rotation_attribute != nullptr);
    ASSERT_TRUE(scale_attribute != nullptr);
    ASSERT_TRUE(opacity_attribute != nullptr);
    ASSERT_NEAR(rotation_attribute->values[0], 0.0f, 0.0f);
    ASSERT_NEAR(rotation_attribute->values[3], 1.0f, normalized_tolerance);
    ASSERT_NEAR(scale_attribute->values[0], 65535.0f, 0.0f);
    ASSERT_NEAR(scale_attribute->values[1], 0.0f, 0.0f);
    ASSERT_NEAR(scale_attribute->values[2], 32768.0f, 0.0f);
    ASSERT_NEAR(opacity_attribute->values[0], 128.0f / 255.0f, normalized_tolerance);
    ASSERT_NEAR(primitive.vertices.colors[0].values[0].w, 128.0f / 255.0f, normalized_tolerance);
}

TEST(gltf_scene, gaussian_splat_values_are_checked)
{
    const auto splat = [](std::vector<uint8_t> rotation, int rotation_type, float scale, float opacity)
    {
        return std::vector<AttributeData>{
            { "POSITION", "VEC3", 5126, false, floats({ 0.0f, 0.0f, 0.0f }) },
            { "KHR_gaussian_splatting:ROTATION", "VEC4", rotation_type, rotation_type != 5126, std::move(rotation) },
            { "KHR_gaussian_splatting:SCALE", "VEC3", 5126, false, floats({ scale, 1.0f, 1.0f }) },
            { "KHR_gaussian_splatting:OPACITY", "SCALAR", 5126, false, floats({ opacity }) },
            { "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0", "VEC3", 5126, false, floats({ 0.0f, 0.0f, 0.0f }) },
        };
    };
    const std::string body = R"("KHR_gaussian_splatting":{"kernel":"ellipse","colorSpace":"srgb_rec709_display"})";
    const std::vector<uint8_t> unit = floats({ 0.0f, 0.0f, 0.0f, 1.0f });

    // snorm8 stores 0.5 as 64 / 127, a length of 1.008: rounding, which the import removes.
    const importer::ImportResult rounded =
        import_attributes("splat_snorm8", 1, splat({ 64, 64, 64, 64 }, 5120, 1.0f, 0.5f), {}, 0, body);
    ASSERT_TRUE(rounded.ok);
    const scene::CustomAttribute *rotation = custom_attribute(rounded.scene.meshes[0].primitives[0], "splat:rotation");
    ASSERT_TRUE(rotation != nullptr);
    for (size_t c = 0; c < 4; ++c)
    {
        ASSERT_NEAR(rotation->values[c], 0.5f, 1e-6f);
    }

    // The loader normalizes a length within 0.01 of 1 and rejects one further away.
    const importer::ImportResult long_rotation = import_attributes(
        "splat_long_rotation", 1, splat(floats({ 0.0f, 0.0f, 0.0f, 1.009f }), 5126, 1.0f, 0.5f), {}, 0, body
    );
    ASSERT_TRUE(long_rotation.ok);
    const scene::CustomAttribute *normalized =
        custom_attribute(long_rotation.scene.meshes[0].primitives[0], "splat:rotation");
    ASSERT_TRUE(normalized != nullptr);
    ASSERT_NEAR(normalized->values[3], 1.0f, 1e-6f);
    const importer::ImportResult longer_rotation = import_attributes(
        "splat_longer_rotation", 1, splat(floats({ 0.0f, 0.0f, 0.0f, 1.011f }), 5126, 1.0f, 0.5f), {}, 0, body
    );
    ASSERT_FALSE(longer_rotation.ok);
    ASSERT_TRUE(
        longer_rotation.error == "mesh 0 primitive 0: KHR_gaussian_splatting:ROTATION 0 is not a unit quaternion"
    );

    const importer::ImportResult zero_rotation = import_attributes(
        "splat_zero_rotation", 1, splat(floats({ 0.0f, 0.0f, 0.0f, 0.0f }), 5126, 1.0f, 0.5f), {}, 0, body
    );
    ASSERT_FALSE(zero_rotation.ok);
    ASSERT_TRUE(
        zero_rotation.error == "mesh 0 primitive 0: KHR_gaussian_splatting:ROTATION 0 is not a unit quaternion"
    );

    const importer::ImportResult opaque =
        import_attributes("splat_opacity", 1, splat(unit, 5126, 1.0f, 1.5f), {}, 0, body);
    ASSERT_FALSE(opaque.ok);
    ASSERT_TRUE(opaque.error.find("opacity outside [0, 1]") != std::string::npos);

    const importer::ImportResult negative =
        import_attributes("splat_scale", 1, splat(unit, 5126, -1.0f, 0.5f), {}, 0, body);
    ASSERT_FALSE(negative.ok);
    ASSERT_TRUE(negative.error.find("negative scale") != std::string::npos);
}

TEST(gltf_scene, gaussian_splat_fallbacks)
{
    const auto splat_attributes = [](bool opacity, bool degree_one, bool degree_two)
    {
        std::vector<AttributeData> attributes = {
            { "POSITION", "VEC3", 5126, false, floats({ 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f }) },
            { "KHR_gaussian_splatting:ROTATION", "VEC4", 5126, false,
              floats({ 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f }) },
            { "KHR_gaussian_splatting:SCALE", "VEC3", 5126, false,
              floats({ 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f }) },
            { "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0", "VEC3", 5126, false,
              floats({ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }) },
        };
        if (opacity)
        {
            attributes.push_back({ "KHR_gaussian_splatting:OPACITY", "SCALAR", 5126, false,
                                   floats({ 0.5f, 0.5f, 0.5f }) });
        }
        if (degree_one)
        {
            for (unsigned coefficient = 0; coefficient < 3; ++coefficient)
            {
                attributes.push_back({ "KHR_gaussian_splatting:SH_DEGREE_1_COEF_" + std::to_string(coefficient), "VEC3",
                                       5126, false, floats({ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }) });
            }
        }
        if (degree_two)
        {
            for (unsigned coefficient = 0; coefficient < 5; ++coefficient)
            {
                attributes.push_back({ "KHR_gaussian_splatting:SH_DEGREE_2_COEF_" + std::to_string(coefficient), "VEC3",
                                       5126, false, floats({ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }) });
            }
        }
        return attributes;
    };

    const auto check_fallback = [](const importer::ImportResult &result, const std::string &reason,
                                   scene::Topology topology, const std::string &body)
    {
        ASSERT_TRUE(result.ok);
        ASSERT_EQ(result.scene.meshes.size(), size_t{ 1 });
        ASSERT_EQ(result.scene.meshes[0].primitives.size(), size_t{ 1 });
        const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
        ASSERT_EQ(primitive.topology, topology);
        ASSERT_TRUE(
            has_note(result, "mesh 0 primitive 0: KHR_gaussian_splatting " + reason + ", loaded as plain points")
        );
        ASSERT_EQ(primitive.extras.extensions.size(), size_t{ 1 });
        ASSERT_TRUE(primitive.extras.extensions[0].name == "KHR_gaussian_splatting");
        ASSERT_TRUE(primitive.extras.extensions[0].value == body);
        ASSERT_TRUE(custom_attribute(primitive, "splat:scale") == nullptr);
    };

    const std::string srgb = R"({"kernel":"ellipse","colorSpace":"srgb_rec709_display"})";
    check_fallback(
        import_attributes(
            "gaussian_splat_triangles", 3, splat_attributes(true, true, false), {}, 4,
            R"("KHR_gaussian_splatting":)" + srgb
        ),
        "mode is not POINTS", scene::Topology::Triangles, srgb
    );
    check_fallback(
        import_attributes(
            "gaussian_splat_box", 3, splat_attributes(true, true, false), {}, 0,
            R"("KHR_gaussian_splatting":{"kernel":"box","colorSpace":"srgb_rec709_display"})"
        ),
        R"(kernel "box" is not "ellipse")", scene::Topology::Points,
        R"({"kernel":"box","colorSpace":"srgb_rec709_display"})"
    );
    check_fallback(
        import_attributes(
            "gaussian_splat_no_opacity", 3, splat_attributes(false, false, false), {}, 0,
            R"("KHR_gaussian_splatting":)" + srgb
        ),
        "OPACITY is missing", scene::Topology::Points, srgb
    );
    check_fallback(
        import_attributes(
            "gaussian_splat_degree_gap", 3, splat_attributes(true, false, true), {}, 0,
            R"("KHR_gaussian_splatting":)" + srgb
        ),
        "SH_DEGREE_2 is present without SH_DEGREE_1", scene::Topology::Points, srgb
    );
}

TEST(gltf_scene, image_based_light)
{
    const std::vector<uint8_t> rgb(k_png8_rgb_2x2, k_png8_rgb_2x2 + k_png8_rgb_2x2_len);
    const std::vector<uint8_t> rgba(k_png16_rgba_2x1, k_png16_rgba_2x1 + k_png16_rgba_2x1_len);
    const std::string rgb_uri = "data:image/png;base64," + base64_encode(rgb);
    const std::string rgba_uri = "data:image/png;base64," + base64_encode(rgba);

    std::string images;
    for (int i = 0; i < 12; ++i)
    {
        if (i != 0)
        {
            images += ',';
        }
        images += R"({"uri":")" + (i < 6 ? rgb_uri : rgba_uri) + R"("})";
    }

    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[],"extensions":{"EXT_lights_image_based":{"light":0}}}],)"
                             R"("images":[)" +
                             images +
                             R"(],)"
                             R"("extensions":{"EXT_lights_image_based":{"lights":[)"
                             R"({"name":"studio","rotation":[0,0,0.7071067811865476,0.7071067811865476],)"
                             R"("intensity":2.5,)"
                             R"("irradianceCoefficients":[[1,2,3],[4,5,6],[7,8,9],[10,11,12],[13,14,15],)"
                             R"([16,17,18],[19,20,21],[22,23,24],[25,26,27]],)"
                             R"("specularImageSize":2,)"
                             R"("specularImages":[[0,1,2,3,4,5],[6,7,8,9,10,11]]}]}}})";
    const scene::Scene scene = import_json_ok("image_based_light", json);

    ASSERT_EQ(scene.image_based_lights.size(), size_t{ 1 });
    const scene::ImageBasedLight &light = scene.image_based_lights[0];
    ASSERT_EQ(light.extras.properties.size(), size_t{ 1 });
    ASSERT_TRUE(light.extras.properties[0].name == "specularImageSize");
    ASSERT_TRUE(light.extras.properties[0].value == "2");
    ASSERT_TRUE(light.name == "studio");
    ASSERT_NEAR(light.rotation.z, 0.7071067811865476, 1e-9);
    ASSERT_NEAR(light.rotation.w, 0.7071067811865476, 1e-9);
    ASSERT_NEAR(light.intensity, 2.5f, 0.0f);
    ASSERT_NEAR(light.irradiance_coefficients[0].x, 1.0f, 0.0f);
    ASSERT_NEAR(light.irradiance_coefficients[2].z, 9.0f, 0.0f);
    ASSERT_NEAR(light.irradiance_coefficients[8].z, 27.0f, 0.0f);
    ASSERT_EQ(light.specular_images.size(), size_t{ 2 });
    for (size_t i = 0; i < 6; ++i)
    {
        ASSERT_EQ(light.specular_images[0][i], static_cast<uint32_t>(i));
        ASSERT_EQ(light.specular_images[1][i], static_cast<uint32_t>(i + 6));
    }
    ASSERT_EQ(scene.scenes[0].image_based_light, uint32_t{ 0 });
    ASSERT_TRUE(scene.extras.extensions.empty());
    ASSERT_TRUE(scene.scenes[0].extras.extensions.empty());
    ASSERT_EQ(scene.images.size(), size_t{ 12 });
    ASSERT_EQ(scene.images[0].source_channels, scene::SourceChannels::RGB);
    ASSERT_EQ(scene.images[6].source_channels, scene::SourceChannels::RGBA);
    ASSERT_FALSE(scene.images[0].levels.empty());
    ASSERT_FALSE(scene.images[6].levels.empty());
}

TEST(gltf_scene, malformed_image_based_light)
{
    const std::vector<uint8_t> rgb(k_png8_rgb_2x2, k_png8_rgb_2x2 + k_png8_rgb_2x2_len);
    const std::string image = R"({"uri":"data:image/png;base64,)" + base64_encode(rgb) + R"("})";
    const std::string coefficients = R"([[1,2,3],[4,5,6],[7,8,9],[10,11,12],[13,14,15],)"
                                     R"([16,17,18],[19,20,21],[22,23,24],[25,26,27]])";
    const std::string eight_rows = R"([[1,2,3],[4,5,6],[7,8,9],[10,11,12],[13,14,15],)"
                                   R"([16,17,18],[19,20,21],[22,23,24]])";

    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[],"extensions":{"EXT_lights_image_based":{"light":3}}}],)"
                             R"("images":[)" +
                             image +
                             R"(],)"
                             R"("extensions":{"EXT_lights_image_based":{"lights":[)"
                             R"({"name":"eight_rows","irradianceCoefficients":)" +
                             eight_rows +
                             R"(,"specularImageSize":2,"specularImages":[[0,0,0,0,0,0]]},)"
                             R"({"name":"five_faces","irradianceCoefficients":)" +
                             coefficients +
                             R"(,"specularImageSize":2,"specularImages":[[0,0,0,0,0]]},)"
                             R"({"name":"bad_index","irradianceCoefficients":)" +
                             coefficients +
                             R"(,"specularImageSize":2,"specularImages":[[0,0,0,0,0,7]]},)"
                             R"({"name":"good","irradianceCoefficients":)" +
                             coefficients +
                             R"(,"specularImageSize":2,"specularImages":[[0,0,0,0,0,0]]},)"
                             R"({"name":"negative","intensity":-1,"irradianceCoefficients":)" +
                             coefficients +
                             R"(,"specularImageSize":2,"specularImages":[[0,0,0,0,0,0]]},)"
                             R"({"name":"huge","intensity":1e300,"irradianceCoefficients":)" +
                             coefficients + R"(,"specularImageSize":2,"specularImages":[[0,0,0,0,0,0]]}]}}})";
    const importer::ImportResult result = import_json("malformed_image_based_light", json);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.image_based_lights.size(), size_t{ 6 });
    ASSERT_TRUE(result.scene.image_based_lights[0].name == "eight_rows");
    ASSERT_TRUE(result.scene.image_based_lights[1].name == "five_faces");
    ASSERT_TRUE(result.scene.image_based_lights[2].name == "bad_index");
    ASSERT_TRUE(result.scene.image_based_lights[0].specular_images.empty());
    ASSERT_TRUE(result.scene.image_based_lights[1].specular_images.empty());
    ASSERT_TRUE(result.scene.image_based_lights[2].specular_images.empty());
    ASSERT_EQ(result.scene.image_based_lights[3].specular_images.size(), size_t{ 1 });
    ASSERT_TRUE(has_note(result, "image-based light 0: irradianceCoefficients is not 9 rows of 3 numbers, skipped"));
    ASSERT_TRUE(has_note(result, "image-based light 1: specularImages[0] does not have 6 faces, skipped"));
    ASSERT_TRUE(has_note(result, "image-based light 2: specularImages[0][5] is out of range, skipped"));
    ASSERT_TRUE(has_note(result, "image-based light 4: intensity is negative or too large, skipped"));
    ASSERT_TRUE(has_note(result, "image-based light 5: intensity is negative or too large, skipped"));
    ASSERT_EQ(result.scene.scenes[0].image_based_light, uint32_t{ 3 });

    // A skipped light keeps its slot, so the scene's index is in range but names nothing.
    std::string skipped_json = json;
    const std::string bound = R"({"light":3})";
    skipped_json.replace(skipped_json.find(bound), bound.size(), R"({"light":2})");
    const importer::ImportResult skipped = import_json("image_based_light_skipped", skipped_json);
    ASSERT_TRUE(skipped.ok);
    ASSERT_EQ(skipped.scene.scenes[0].image_based_light, scene::NONE);
    ASSERT_TRUE(has_note(skipped, "scene 0: EXT_lights_image_based light 2 was skipped"));

    const importer::ImportResult out_of_range = import_json(
        "image_based_light_out_of_range",
        R"({"asset":{"version":"2.0"},"scene":0,)"
        R"("scenes":[{"nodes":[],"extensions":{"EXT_lights_image_based":{"light":4}}}],)"
        R"("images":[)" +
            image +
            R"(],)"
            R"("extensions":{"EXT_lights_image_based":{"lights":[)"
            R"({"name":"only","irradianceCoefficients":)" +
            coefficients + R"(,"specularImageSize":2,"specularImages":[[0,0,0,0,0,0]]}]}}})"
    );
    ASSERT_TRUE(out_of_range.ok);
    ASSERT_EQ(out_of_range.scene.scenes[0].image_based_light, scene::NONE);
    ASSERT_TRUE(has_note(out_of_range, "scene 0: EXT_lights_image_based light 4 is out of range"));
}

TEST(gltf_scene, required_extensions)
{
    const scene::Scene supported = import_json_ok(
        "required_supported", R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_lights_punctual"],)"
                              R"("extensionsRequired":["KHR_lights_punctual"]})"
    );
    ASSERT_TRUE(supported.lights.empty());

    const scene::Scene splats = import_json_ok(
        "required_splats", R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_gaussian_splatting"],)"
                           R"("extensionsRequired":["KHR_gaussian_splatting"]})"
    );
    ASSERT_TRUE(splats.image_based_lights.empty());

    const scene::Scene lights = import_json_ok(
        "required_image_based_lights", R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_lights_image_based"],)"
                                       R"("extensionsRequired":["EXT_lights_image_based"]})"
    );
    ASSERT_TRUE(lights.image_based_lights.empty());

    const importer::ImportResult unknown =
        import_json("required_unknown", R"({"asset":{"version":"2.0"},"extensionsRequired":["EXT_unknown_thing"]})");
    ASSERT_FALSE(unknown.ok);
    ASSERT_TRUE(unknown.error == "extension EXT_unknown_thing is required but not supported");
    for (const std::string name : { "KHR_materials_volume_scatter", "KHR_materials_diffuse_roughness" })
    {
        const importer::ImportResult draft =
            import_json("required_draft", R"({"asset":{"version":"2.0"},"extensionsRequired":[")" + name + R"("]})");
        ASSERT_FALSE(draft.ok);
        ASSERT_TRUE(draft.error == "extension " + name + " is required but not supported");
    }

    const scene::Scene used = import_json_ok(
        "required_unknown_used", R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_unknown_thing"],)"
                                 R"("extensions":{"EXT_unknown_thing":{"x":1}}})"
    );
    ASSERT_EQ(used.extras.extensions.size(), size_t{ 1 });
    ASSERT_TRUE(used.extras.extensions[0].name == "EXT_unknown_thing");
    ASSERT_TRUE(used.extras.extensions[0].value == R"({"x":1})");
}

TEST(gltf_scene, factors_without_textures)
{
    const std::string json = R"({"asset":{"version":"2.0"},"materials":[)"
                             R"({"pbrMetallicRoughness":{"baseColorFactor":[0.5,0.2,0.8,1.0],)"
                             R"("metallicFactor":0.3,"roughnessFactor":0.4}},)"
                             R"({"emissiveFactor":[1.0,0.5,0.0]}]})";
    const scene::Scene scene = import_json_ok("factors_without_textures", json);
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });

    const scene::Material &pbr = scene.materials[0];
    ASSERT_NEAR(pbr.base_color.x, 0.5f, 1e-6f);
    ASSERT_NEAR(pbr.base_color.y, 0.2f, 1e-6f);
    ASSERT_NEAR(pbr.base_color.z, 0.8f, 1e-6f);
    ASSERT_NEAR(pbr.metallic, 0.3f, 1e-6f);
    ASSERT_NEAR(pbr.roughness, 0.4f, 1e-6f);
    ASSERT_EQ(pbr.metallic_roughness_texture.texture, scene::NONE);
    ASSERT_EQ(pbr.emissive.x, 0.0f);
    ASSERT_EQ(pbr.emissive.y, 0.0f);
    ASSERT_EQ(pbr.emissive.z, 0.0f);
    ASSERT_EQ(pbr.emissive_texture.texture, scene::NONE);

    const scene::Material &glowing = scene.materials[1];
    ASSERT_NEAR(glowing.emissive.x, 1.0f, 1e-6f);
    ASSERT_NEAR(glowing.emissive.y, 0.5f, 1e-6f);
    ASSERT_NEAR(glowing.emissive.z, 0.0f, 1e-6f);
    ASSERT_EQ(glowing.emissive_texture.texture, scene::NONE);
}

TEST(gltf_scene, emissive_values_outside_the_schema_range)
{
    const std::string json = R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_materials_emissive_strength"],)"
                             R"("materials":[)"
                             R"({"emissiveFactor":[1.0,1.0,1.0],)"
                             R"("extensions":{"KHR_materials_emissive_strength":{"emissiveStrength":-2.0}}},)"
                             R"({"emissiveFactor":[0.5,-1.0,-0.25]},)"
                             R"({"emissiveFactor":[1e400,1e400,1e400]},)"
                             R"({"emissiveFactor":[1.0,1.0,1.0],)"
                             R"("extensions":{"KHR_materials_emissive_strength":{"emissiveStrength":1e400}}}]})";
    const scene::Scene scene = import_json_ok("emissive_outside_schema_range", json);
    ASSERT_EQ(scene.materials.size(), size_t{ 4 });

    // The scene keeps values outside the schema range, infinities included; consumers clamp.
    ASSERT_NEAR(scene.materials[0].emissive_strength, -2.0f, 1e-6f);
    ASSERT_NEAR(scene.materials[1].emissive.x, 0.5f, 1e-6f);
    ASSERT_NEAR(scene.materials[1].emissive.y, -1.0f, 1e-6f);
    ASSERT_NEAR(scene.materials[1].emissive.z, -0.25f, 1e-6f);
    ASSERT_TRUE(std::isinf(scene.materials[2].emissive.x));
    ASSERT_TRUE(std::isinf(scene.materials[2].emissive.y));
    ASSERT_TRUE(std::isinf(scene.materials[2].emissive.z));
    ASSERT_TRUE(std::isinf(scene.materials[3].emissive_strength));
}

// The message names what is wrong with the file, not the parser's result code.
TEST(gltf_scene, unreadable_files_are_rejected)
{
    const auto expect_error = [](const importer::ImportResult &result, const std::string &error)
    {
        ASSERT_FALSE(result.ok);
        if (result.error != error)
        {
            ASSERT_FAIL("error \"" + result.error + "\", not \"" + error + "\"");
        }
    };
    const std::string not_gltf = "not a glTF file: it starts with neither the binary glTF header nor a JSON object";
    expect_error(import_json("empty", ""), "the file is empty");
    const GltfFile empty_glb("empty.glb", {});
    expect_error(import_path(empty_glb.path()), "the file is empty");
    const GltfFile corrupt("corrupt_header.glb", std::vector<uint8_t>(8, 0xFFu));
    expect_error(import_path(corrupt.path()), not_gltf);
    expect_error(import_json("text", "hello\n"), not_gltf);
    expect_error(import_json("cut", " { \"asset\": "), "the glTF JSON did not parse: malformed JSON");
    // Importers may ignore a byte order mark, so the file reads as if it had none.
    const std::string old_version = R"({"asset":{"version":"1.0"}})";
    const std::string version_error = import_json("old_version", old_version).error;
    ASSERT_TRUE(version_error.find("1.0") != std::string::npos);
    expect_error(import_json("bom", "\xEF\xBB\xBF" + old_version), version_error);
}

TEST(gltf_scene, authored_normals_are_kept)
{
    const auto import_normals = [](const std::string &name, std::initializer_list<float> normals)
    {
        std::vector<AttributeData> attributes(2);
        attributes[0].attribute = "POSITION";
        attributes[0].type = "VEC3";
        attributes[0].data = floats({ 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
        attributes[1].attribute = "NORMAL";
        attributes[1].type = "VEC3";
        attributes[1].data = floats(normals);
        importer::ImportResult result = import_attributes(name, 3, attributes, {});
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + name + " failed: " + result.error);
        }
        return std::move(result.scene);
    };

    // The face normal is +Z, so a recomputed normal would lose the authored +X.
    const scene::Scene sideways =
        import_normals("normals_sideways", { 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f });
    const scene::Primitive &primitive = sideways.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 3 });
    for (const auto &normal : primitive.vertices.normals)
    {
        ASSERT_EQ(normal.x, 1.0f);
        ASSERT_EQ(normal.y, 0.0f);
        ASSERT_EQ(normal.z, 0.0f);
    }
    ASSERT_TRUE(primitive.vertices.uvs.empty());

    const scene::Scene zero = import_normals("normals_zero", { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f });
    for (const auto &normal : zero.meshes[0].primitives[0].vertices.normals)
    {
        ASSERT_EQ(normal.x, 0.0f);
        ASSERT_EQ(normal.y, 0.0f);
        ASSERT_EQ(normal.z, 0.0f);
    }
}

TEST(gltf_scene, primitive_without_material_has_none)
{
    std::vector<AttributeData> attributes(1);
    attributes[0].attribute = "POSITION";
    attributes[0].type = "VEC3";
    attributes[0].data = floats({ 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    const importer::ImportResult result = import_attributes("no_material", 3, attributes, {});
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.scene.materials.empty());
    ASSERT_EQ(result.scene.meshes[0].primitives[0].material, scene::NONE);
}

TEST(gltf_scene, primitive_without_position_is_skipped)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[)"
                             R"({"attributes":{"NORMAL":0}},)"
                             R"({"attributes":{"POSITION":0}}]}],)"
                             R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],)"
                             R"("buffers":[{"byteLength":36}]})";
    const importer::ImportResult result = import_glb("primitive_without_position", json, bin);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.meshes[0].primitives.size(), size_t{ 1 });
    ASSERT_EQ(result.scene.meshes[0].primitives[0].vertices.positions.size(), size_t{ 3 });
    ASSERT_TRUE(has_note(result, "mesh 0 primitive 0: no POSITION attribute, skipped"));
}

TEST(gltf_scene, morph_weights_go_with_the_last_skipped_primitive)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    const std::string json = R"({"asset":{"version":"2.0"},"nodes":[{"mesh":0},{"mesh":1,"weights":[0.25]}],)"
                             R"("meshes":[{"weights":[0.5],"primitives":[)"
                             R"({"attributes":{"POSITION":0},"targets":[{"POSITION":0}]}]},)"
                             R"({"weights":[0.5],"primitives":[)"
                             R"({"attributes":{"NORMAL":0},"targets":[{"NORMAL":0}]}]}],)"
                             R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36}]})";
    const importer::ImportResult result = import_glb("skipped_primitive_with_weights", json, bin);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.meshes[0].morph_weights.size(), size_t{ 1 });
    ASSERT_TRUE(result.scene.meshes[1].primitives.empty());
    ASSERT_TRUE(result.scene.meshes[1].morph_weights.empty());
    ASSERT_TRUE(result.scene.nodes[1].morph_weights.empty());
}

TEST(gltf_scene, attribute_component_counts_follow_the_semantic)
{
    const auto expect_error =
        [](const std::string &name, const std::vector<AttributeData> &attributes, const std::string &error)
    {
        const importer::ImportResult result = import_attributes(name, 3, attributes, {});
        ASSERT_FALSE(result.ok);
        if (result.error != error)
        {
            ASSERT_FAIL("unexpected error for " + name + ": " + result.error);
        }
    };
    AttributeData position{ "POSITION", "VEC3", 5126, false,
                            floats({ 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f }) };

    AttributeData wide_position{ "POSITION", "VEC4", 5126, false,
                                 floats({ 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f }) };
    expect_error(
        "components_position", { wide_position }, "mesh 0 primitive 0: attribute POSITION has 4 components, expected 3"
    );

    AttributeData wide_uv{ "TEXCOORD_0", "VEC3", 5126, false,
                           floats({ 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f }) };
    expect_error(
        "components_texcoord", { position, wide_uv },
        "mesh 0 primitive 0: attribute TEXCOORD_0 has 3 components, expected 2"
    );

    AttributeData narrow_normal{ "NORMAL", "VEC2", 5126, false, floats({ 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f }) };
    expect_error(
        "components_normal", { position, narrow_normal },
        "mesh 0 primitive 0: attribute NORMAL has 2 components, expected 3"
    );

    // Sparse values are scattered after the type check, so a sparse VEC4 position fails the same way.
    std::vector<uint8_t> bin = { 0, 1, 2, 0 };
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f });
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
                             R"("accessors":[{"componentType":5126,"count":3,"type":"VEC4",)"
                             R"("sparse":{"count":3,"indices":{"bufferView":0,"componentType":5121},)"
                             R"("values":{"bufferView":1}}}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":3},)"
                             R"({"buffer":0,"byteOffset":4,"byteLength":48}],)"
                             R"("buffers":[{"byteLength":52}]})";
    const importer::ImportResult sparse = import_glb("components_sparse_position", json, bin);
    ASSERT_FALSE(sparse.ok);
    if (sparse.error != "mesh 0 primitive 0: attribute POSITION has 4 components, expected 3")
    {
        ASSERT_FAIL("unexpected error for the sparse position: " + sparse.error);
    }
}

TEST(gltf_scene, file_without_scenes)
{
    // A file with nothing to draw is valid glTF and loads as an empty scene.
    const importer::ImportResult result = import_json("no_scenes", R"({"asset":{"version":"2.0"}})");
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.scene.scenes.empty());
    ASSERT_TRUE(result.scene.meshes.empty());
}

namespace
{
    // One indexed Draco primitive over `drc`. The accessors carry no buffer views, and the
    // index accessor comes last, at slot `index_slot`.
    importer::ImportResult import_draco(
        const std::string &name,
        const unsigned char *drc,
        size_t size,
        const std::string &attributes,
        const std::string &draco_attributes,
        const std::string &accessors,
        size_t index_slot,
        size_t index_count,
        const std::string &material_json = ""
    )
    {
        const std::string materials = material_json.empty() ? "" : R"("materials":[)" + material_json + "],";
        const std::string material = material_json.empty() ? "" : R"("material":0,)";
        const std::string json =
            R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_draco_mesh_compression"],)"
            R"("extensionsRequired":["KHR_draco_mesh_compression"],)"
            R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)" +
            materials + R"("meshes":[{"primitives":[{"attributes":)" + attributes + R"(,"indices":)" +
            std::to_string(index_slot) + "," + material +
            R"("mode":4,"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":)" + draco_attributes +
            R"(}}}]}],"accessors":[)" + accessors + R"(,{"componentType":5125,"count":)" + std::to_string(index_count) +
            R"(,"type":"SCALAR"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" + std::to_string(size) +
            R"(}],"buffers":[{"byteLength":)" + std::to_string(size) + "}]}";
        return import_glb(name, json, std::vector<uint8_t>(drc, drc + size));
    }

    const vec4 *color_at(const scene::Primitive &primitive, float x, float y, float z)
    {
        for (size_t i = 0; i < primitive.vertices.positions.size(); ++i)
        {
            const vec3 &p = primitive.vertices.positions[i];
            if (std::abs(p.x - x) < 1e-3f && std::abs(p.y - y) < 1e-3f && std::abs(p.z - z) < 1e-3f)
            {
                return &primitive.vertices.colors[0].values[i];
            }
        }
        return nullptr;
    }

    constexpr const char *draco_cube_position_accessor = R"({"componentType":5126,"count":24,"type":"VEC3"})";
} // namespace

TEST(gltf_scene, draco_position_only_ignores_undeclared_attributes)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts
    }
    // The bitstream also holds normals and UVs, but the primitive declares only POSITION.
    const importer::ImportResult result = import_draco(
        "draco_position_only", draco_cube_drc, draco_cube_drc_len, R"({"POSITION":0})", R"({"POSITION":0})",
        draco_cube_position_accessor, 1, 36
    );
    if (!result.ok)
    {
        ASSERT_FAIL("import failed: " + result.error);
    }
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 24 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 36 });
    ASSERT_TRUE(primitive.vertices.normals.empty());
    ASSERT_TRUE(primitive.vertices.uvs.empty());
}

TEST(gltf_scene, draco_rejections)
{
    const std::string accessors = std::string(draco_cube_position_accessor) +
                                  R"(,{"componentType":5126,"count":24,"type":"VEC3"})"
                                  R"(,{"componentType":5126,"count":24,"type":"VEC2"})";
    const importer::ImportResult truncated = import_draco(
        "draco_truncated", draco_cube_drc, draco_cube_drc_len / 2, R"({"POSITION":0,"NORMAL":1,"TEXCOORD_0":2})",
        R"({"POSITION":0,"NORMAL":2,"TEXCOORD_0":1})", accessors, 3, 36
    );
    ASSERT_FALSE(truncated.ok);

    const importer::ImportResult no_position = import_draco(
        "draco_no_position", draco_cube_drc, draco_cube_drc_len, R"({"POSITION":0,"NORMAL":1})", R"({"NORMAL":2})",
        std::string(draco_cube_position_accessor) + R"(,{"componentType":5126,"count":24,"type":"VEC3"})", 2, 36
    );
    ASSERT_FALSE(no_position.ok);

    const std::string no_accessors =
        R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_draco_mesh_compression"],)"
        R"("extensionsRequired":["KHR_draco_mesh_compression"],)"
        R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[)"
        R"({"attributes":{"POSITION":0},"mode":4,)"
        R"("extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0}}}}]}],)"
        R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" +
        std::to_string(draco_cube_drc_len) + R"(}],"buffers":[{"byteLength":)" + std::to_string(draco_cube_drc_len) +
        "}]}";
    ASSERT_FALSE(import_glb(
                     "draco_no_accessors", no_accessors,
                     std::vector<uint8_t>(draco_cube_drc, draco_cube_drc + draco_cube_drc_len)
    )
                     .ok);
}

TEST(gltf_scene, draco_vertex_colors)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts
    }
    const std::string accessors = R"({"componentType":5126,"count":8,"type":"VEC3"},)"
                                  R"({"componentType":5126,"count":8,"type":"VEC4"})";
    const importer::ImportResult result = import_draco(
        "draco_color", draco_cube_color_drc, draco_cube_color_drc_len, R"({"POSITION":0,"COLOR_0":1})",
        R"({"POSITION":0,"COLOR_0":1})", accessors, 2, 36
    );
    if (!result.ok)
    {
        ASSERT_FAIL("import failed: " + result.error);
    }
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    ASSERT_EQ(primitive.vertices.colors[0].values.size(), primitive.vertices.positions.size());
    const vec4 *red = color_at(primitive, -1.0f, -1.0f, -1.0f);
    const vec4 *cyan = color_at(primitive, 1.0f, -1.0f, 1.0f);
    ASSERT_TRUE(red != nullptr && cyan != nullptr);
    ASSERT_NEAR(red->x, 1.0f, 1e-2f);
    ASSERT_NEAR(red->y, 0.0f, 1e-2f);
    ASSERT_NEAR(red->z, 0.0f, 1e-2f);
    ASSERT_NEAR(cyan->x, 0.0f, 1e-2f);
    ASSERT_NEAR(cyan->y, 1.0f, 1e-2f);
    ASSERT_NEAR(cyan->z, 1.0f, 1e-2f);

    // The alpha channel is kept under every alpha mode.
    for (const char *mode : { "BLEND", "OPAQUE" })
    {
        const importer::ImportResult alpha = import_draco(
            std::string("draco_alpha_") + mode, draco_cube_alpha_drc, draco_cube_alpha_drc_len,
            R"({"POSITION":0,"COLOR_0":1})", R"({"POSITION":0,"COLOR_0":1})", accessors, 2, 36,
            R"({"alphaMode":")" + std::string(mode) + R"("})"
        );
        if (!alpha.ok)
        {
            ASSERT_FAIL("import failed: " + alpha.error);
        }
        const scene::Primitive &alpha_primitive = alpha.scene.meshes[0].primitives[0];
        ASSERT_EQ(alpha_primitive.vertices.colors.size(), size_t{ 1 });
        ASSERT_TRUE(alpha_primitive.vertices.colors[0].has_alpha);
        const vec4 *low = color_at(alpha_primitive, -1.0f, -1.0f, -1.0f);
        const vec4 *high = color_at(alpha_primitive, 1.0f, 1.0f, 1.0f);
        ASSERT_TRUE(low != nullptr && high != nullptr);
        ASSERT_NEAR(low->w, 64.0f / 255.0f, 2e-3f);
        ASSERT_NEAR(high->w, 192.0f / 255.0f, 2e-3f);
    }
}

TEST(gltf_scene, draco_and_accessor_primitives_share_a_mesh)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts
    }
    std::vector<uint8_t> bin(draco_cube_drc, draco_cube_drc + draco_cube_drc_len);
    while (bin.size() % 4 != 0)
    {
        bin.push_back(0);
    }
    const size_t triangle = bin.size();
    put_floats(bin, { 5.0f, 0.0f, 0.0f, 7.0f, 0.0f, 0.0f, 5.0f, 2.0f, 0.0f });
    const std::string draco_primitive =
        R"({"attributes":{"POSITION":0},"indices":1,"mode":4,)"
        R"("extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0}}}})";
    const std::string json =
        R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_draco_mesh_compression"],)"
        R"("extensionsRequired":["KHR_draco_mesh_compression"],)"
        R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[)" +
        draco_primitive + "," + draco_primitive + R"(,{"attributes":{"POSITION":2},"mode":4}]}],)" +
        R"("accessors":[{"componentType":5126,"count":24,"type":"VEC3"},)"
        R"({"componentType":5125,"count":36,"type":"SCALAR"},)"
        R"({"componentType":5126,"count":3,"type":"VEC3","bufferView":1}],)"
        R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" +
        std::to_string(draco_cube_drc_len) + R"(},{"buffer":0,"byteOffset":)" + std::to_string(triangle) +
        R"(,"byteLength":36}],"buffers":[{"byteLength":)" + std::to_string(bin.size()) + "}]}";
    const importer::ImportResult result = import_glb("draco_mixed", json, bin);
    if (!result.ok)
    {
        ASSERT_FAIL("import failed: " + result.error);
    }
    const std::vector<scene::Primitive> &primitives = result.scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 3 });
    ASSERT_EQ(primitives[0].vertices.positions.size(), size_t{ 24 });
    ASSERT_EQ(primitives[0].indices.size(), size_t{ 36 });
    ASSERT_EQ(primitives[1].vertices.positions.size(), size_t{ 24 });
    ASSERT_EQ(primitives[1].indices.size(), size_t{ 36 });
    ASSERT_EQ(primitives[2].vertices.positions.size(), size_t{ 3 });
    ASSERT_EQ(primitives[2].vertices.positions[1].x, 7.0f);
    ASSERT_TRUE(primitives[2].indices.empty());
}

TEST(gltf_scene, draco_second_uv_set)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts
    }
    const std::string accessors = R"({"componentType":5126,"count":3,"type":"VEC3"},)"
                                  R"({"componentType":5126,"count":3,"type":"VEC2"},)"
                                  R"({"componentType":5126,"count":3,"type":"VEC2"})";
    const importer::ImportResult result = import_draco(
        "draco_second_uv_set", kDracoTriUv1, kDracoTriUv1Len, R"({"POSITION":0,"TEXCOORD_0":1,"TEXCOORD_1":2})",
        R"({"POSITION":0,"TEXCOORD_0":1,"TEXCOORD_1":2})", accessors, 3, 3
    );
    if (!result.ok)
    {
        ASSERT_FAIL("import failed: " + result.error);
    }
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 2 });
    ASSERT_EQ(primitive.vertices.uvs[1].values.size(), size_t{ 3 });
    // The fixture's second set is (0.2, 0.3), (0.8, 0.3), (0.5, 0.9), stored with v flipped and
    // quantized to 16 bits; no first-set UV sits at (0.2, 0.7), so a copy of set 0 would fail.
    bool found = false;
    for (const vec2 &uv : primitive.vertices.uvs[1].values)
    {
        found = found || (std::abs(uv.x - 0.2f) < 1e-3f && std::abs(uv.y - 0.7f) < 1e-3f);
    }
    ASSERT_TRUE(found);
}

namespace
{
    struct EmbeddedImage
    {
        std::string mime_type;
        std::vector<uint8_t> bytes;
    };

    EmbeddedImage embedded(const std::string &mime_type, const unsigned char *bytes, size_t size)
    {
        return { mime_type, std::vector<uint8_t>(bytes, bytes + size) };
    }

    // A GLB whose images are `images`, one buffer view each, under the given textures.
    importer::ImportResult import_textures(
        const std::string &name,
        const std::string &extensions_used,
        const std::string &textures,
        const std::vector<EmbeddedImage> &images
    )
    {
        std::vector<uint8_t> bin;
        std::string image_json;
        std::string views;
        for (size_t i = 0; i < images.size(); ++i)
        {
            while (bin.size() % 4 != 0)
            {
                bin.push_back(0);
            }
            const std::string separator = i == 0 ? "" : ",";
            image_json += separator + R"({"bufferView":)" + std::to_string(i) + R"(,"mimeType":")" +
                          images[i].mime_type + R"("})";
            views += separator + R"({"buffer":0,"byteOffset":)" + std::to_string(bin.size()) + R"(,"byteLength":)" +
                     std::to_string(images[i].bytes.size()) + "}";
            bin.insert(bin.end(), images[i].bytes.begin(), images[i].bytes.end());
        }
        const std::string json = R"({"asset":{"version":"2.0"},"extensionsUsed":)" + extensions_used +
                                 R"(,"textures":)" + textures + R"(,"images":[)" + image_json + R"(],"bufferViews":[)" +
                                 views + R"(],"buffers":[{"byteLength":)" + std::to_string(bin.size()) + "}]}";
        return import_glb(name, json, bin);
    }

    // The decoded top level of the image texture 0 prefers, or nullptr when it did not decode.
    const scene::ImageLevel *texture_level(const importer::ImportResult &result)
    {
        if (!result.ok)
        {
            ASSERT_FAIL("import failed: " + result.error);
        }
        const scene::Image &image = result.scene.images[result.scene.textures[0].image];
        return image.levels.empty() ? nullptr : image.levels.data();
    }

    int channel(const scene::ImageLevel &level, uint32_t x, uint32_t y, uint32_t c)
    {
        return level.pixels[(((size_t{ y } * level.width) + x) * 4) + c];
    }
} // namespace

TEST(gltf_scene, basisu_textures)
{
    const std::string basisu_used = R"(["KHR_texture_basisu"])";
    const std::string basisu_only = R"([{"extensions":{"KHR_texture_basisu":{"source":0}}}])";
    const std::string with_fallback = R"([{"source":0,"extensions":{"KHR_texture_basisu":{"source":1}}}])";
    const EmbeddedImage grid = embedded("image/ktx2", k_ktx2_uastc_grid6, k_ktx2_uastc_grid6_len);
    const EmbeddedImage green_png = embedded("image/png", k_png_fallback_green, k_png_fallback_green_len);
    // The identifier survives but the body is cut off.
    const EmbeddedImage truncated = embedded("image/ktx2", k_ktx2_uastc_grid6, 32);

    // The 6x6 grid is not block aligned, so a wrong crop or row pitch would shuffle its rows:
    // red, green, blue, yellow, cyan, magenta from the top.
    const importer::ImportResult embedded_grid = import_textures("basisu_embedded", basisu_used, basisu_only, { grid });
    const scene::ImageLevel *level = texture_level(embedded_grid);
    ASSERT_TRUE(level != nullptr);
    ASSERT_EQ(level->width, uint32_t{ 6 });
    ASSERT_EQ(level->height, uint32_t{ 6 });
    ASSERT_TRUE(channel(*level, 0, 0, 0) > 200 && channel(*level, 0, 0, 1) < 80);
    ASSERT_TRUE(channel(*level, 5, 1, 1) > 170 && channel(*level, 5, 1, 0) < 80);
    ASSERT_TRUE(channel(*level, 0, 2, 2) > 180 && channel(*level, 0, 2, 0) < 80);
    ASSERT_TRUE(channel(*level, 5, 5, 0) > 180 && channel(*level, 5, 5, 2) > 170);

    const importer::ImportResult preferred =
        import_textures("basisu_preferred", basisu_used, with_fallback, { green_png, grid });
    level = texture_level(preferred);
    ASSERT_TRUE(level != nullptr);
    ASSERT_EQ(level->width, uint32_t{ 6 });
    ASSERT_EQ(preferred.scene.textures[0].fallback, uint32_t{ 0 });
    ASSERT_TRUE(preferred.scene.images[0].levels.empty());

    const importer::ImportResult fell_back =
        import_textures("basisu_fallback", basisu_used, with_fallback, { green_png, truncated });
    ASSERT_TRUE(texture_level(fell_back) == nullptr);
    ASSERT_EQ(fell_back.scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_EQ(fell_back.scene.images[0].levels[0].width, uint32_t{ 2 });
    ASSERT_EQ(fell_back.scene.images[0].levels[0].height, uint32_t{ 2 });

    const importer::ImportResult corrupt = import_textures("basisu_corrupt", basisu_used, basisu_only, { truncated });
    ASSERT_TRUE(texture_level(corrupt) == nullptr);

    // An external file is found through its percent-encoded URI and decoded by its content.
    const ExternalFile external(
        std::filesystem::temp_directory_path() / "rasterminal_basisu" / "grid 6.ktx2", grid.bytes
    );
    const std::string sources[] = { "rasterminal_basisu/grid%206.ktx2",
                                    "data:image/ktx2;base64," + base64_encode(grid.bytes) };
    const std::string basisu_prefix = R"({"asset":{"version":"2.0"},"extensionsUsed":["KHR_texture_basisu"],)"
                                      R"("textures":)" +
                                      basisu_only + R"(,"images":[{"uri":")";
    for (const std::string &uri : sources)
    {
        std::string json = basisu_prefix;
        json += uri;
        json += R"("}]})";
        const importer::ImportResult result = import_json("basisu_uri", json);
        level = texture_level(result);
        ASSERT_TRUE(level != nullptr);
        ASSERT_EQ(level->width, uint32_t{ 6 });
        ASSERT_EQ(level->height, uint32_t{ 6 });
    }
}

TEST(gltf_scene, webp_textures)
{
    const std::string webp_used = R"(["EXT_texture_webp"])";
    const std::string webp_only = R"([{"extensions":{"EXT_texture_webp":{"source":0}}}])";
    const std::string with_fallback = R"([{"source":0,"extensions":{"EXT_texture_webp":{"source":1}}}])";
    const EmbeddedImage rect = embedded("image/webp", k_webp_rect, k_webp_rect_len);
    const EmbeddedImage green_png = embedded("image/png", k_png_fallback_green, k_png_fallback_green_len);
    const EmbeddedImage corrupt_body = embedded("image/webp", k_webp_corrupt_body, k_webp_corrupt_body_len);

    // The 6x2 fixture is lossless: row 0 ramps red and row 1 ramps green, so a transposed or
    // wrongly pitched decode would move these.
    const importer::ImportResult embedded_rect = import_textures("webp_embedded", webp_used, webp_only, { rect });
    const scene::ImageLevel *level = texture_level(embedded_rect);
    ASSERT_TRUE(level != nullptr);
    ASSERT_EQ(level->width, uint32_t{ 6 });
    ASSERT_EQ(level->height, uint32_t{ 2 });
    ASSERT_EQ(channel(*level, 5, 0, 0), 200);
    ASSERT_EQ(channel(*level, 5, 0, 1), 0);
    ASSERT_EQ(channel(*level, 5, 1, 0), 0);
    ASSERT_EQ(channel(*level, 5, 1, 1), 200);

    // The bytes decide the decoder, not the declared type.
    const importer::ImportResult mislabeled = import_textures(
        "webp_mislabeled", webp_used, webp_only,
        { embedded("image/webp", k_png_fallback_green, k_png_fallback_green_len) }
    );
    level = texture_level(mislabeled);
    ASSERT_TRUE(level != nullptr);
    ASSERT_EQ(level->width, uint32_t{ 2 });
    ASSERT_EQ(level->height, uint32_t{ 2 });

    const importer::ImportResult preferred =
        import_textures("webp_preferred", webp_used, with_fallback, { green_png, rect });
    level = texture_level(preferred);
    ASSERT_TRUE(level != nullptr);
    ASSERT_EQ(level->width, uint32_t{ 6 });
    ASSERT_TRUE(preferred.scene.images[0].levels.empty());

    const importer::ImportResult fell_back =
        import_textures("webp_fallback", webp_used, with_fallback, { green_png, corrupt_body });
    ASSERT_TRUE(texture_level(fell_back) == nullptr);
    ASSERT_EQ(fell_back.scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_EQ(fell_back.scene.images[0].levels[0].width, uint32_t{ 2 });

    const importer::ImportResult over_webp = import_textures(
        "basisu_over_webp", R"(["KHR_texture_basisu","EXT_texture_webp"])",
        R"([{"extensions":{"KHR_texture_basisu":{"source":0},"EXT_texture_webp":{"source":1}}}])",
        { embedded("image/ktx2", k_ktx2_uastc_grid6, k_ktx2_uastc_grid6_len),
          embedded("image/webp", k_webp_lossless_quad, k_webp_lossless_quad_len) }
    );
    ASSERT_EQ(over_webp.scene.textures[0].image, uint32_t{ 0 });
    level = texture_level(over_webp);
    ASSERT_TRUE(level != nullptr);
    ASSERT_EQ(level->width, uint32_t{ 6 });
    ASSERT_EQ(level->height, uint32_t{ 6 });

    // Neither a corrupt nor an animated WebP fails the import.
    ASSERT_TRUE(texture_level(import_textures("webp_corrupt", webp_used, webp_only, { corrupt_body })) == nullptr);
    ASSERT_TRUE(
        texture_level(import_textures(
            "webp_animated", webp_used, webp_only, { embedded("image/webp", k_webp_animated, k_webp_animated_len) }
        )) == nullptr
    );

    const ExternalFile external(std::filesystem::temp_directory_path() / "rasterminal_webp" / "rect.webp", rect.bytes);
    const std::string sources[] = { "rasterminal_webp/rect.webp",
                                    "data:image/webp;base64," + base64_encode(rect.bytes) };
    const std::string webp_prefix = R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_texture_webp"],)"
                                    R"("textures":)" +
                                    webp_only + R"(,"images":[{"uri":")";
    for (const std::string &uri : sources)
    {
        std::string json = webp_prefix;
        json += uri;
        json += R"("}]})";
        const importer::ImportResult result = import_json("webp_uri", json);
        level = texture_level(result);
        ASSERT_TRUE(level != nullptr);
        ASSERT_EQ(level->width, uint32_t{ 6 });
        ASSERT_EQ(level->height, uint32_t{ 2 });
    }
}

TEST(gltf_scene, meshopt_positions_beside_plain_indices)
{
    std::vector<uint8_t> vertices;
    put_floats(vertices, quad_positions());
    std::vector<uint8_t> stream(meshopt_encodeVertexBufferBound(4, 12));
    stream.resize(meshopt_encodeVertexBuffer(stream.data(), stream.size(), vertices.data(), 4, 12));
    ASSERT_FALSE(stream.empty());

    const auto import_quad = [](const std::string &name, const std::vector<uint8_t> &compressed)
    {
        // The compressed view's own bytes are a zero fallback no reader needs.
        std::vector<uint8_t> bin(48, 0);
        for (const uint16_t index : std::initializer_list<uint16_t>{ 0, 1, 2, 0, 2, 3 })
        {
            put_u16_le(bin, index);
        }
        const size_t stream_offset = bin.size();
        bin.insert(bin.end(), compressed.begin(), compressed.end());
        const std::string json = R"({"asset":{"version":"2.0"},"extensionsUsed":["EXT_meshopt_compression"],)"
                                 R"("extensionsRequired":["EXT_meshopt_compression"],)"
                                 R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                                 R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
                                 R"("accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"},)"
                                 R"({"bufferView":1,"componentType":5123,"count":6,"type":"SCALAR"}],)"
                                 R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48,"byteStride":12,)"
                                 R"("extensions":{"EXT_meshopt_compression":{"buffer":0,"byteOffset":)" +
                                 std::to_string(stream_offset) + R"(,"byteLength":)" +
                                 std::to_string(compressed.size()) +
                                 R"(,"byteStride":12,"count":4,"mode":"ATTRIBUTES"}}},)"
                                 R"({"buffer":0,"byteOffset":48,"byteLength":12}],)"
                                 R"("buffers":[{"byteLength":)" +
                                 std::to_string(bin.size()) + "}]}";
        return import_glb(name, json, bin);
    };

    const importer::ImportResult result = import_quad("meshopt_plain_indices", stream);
    if (!result.ok)
    {
        ASSERT_FAIL("import failed: " + result.error);
    }
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    const std::vector<float> quad = quad_positions();
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 4 });
    for (size_t i = 0; i < 4; ++i)
    {
        ASSERT_EQ(primitive.vertices.positions[i].x, quad[(i * 3) + 0]);
        ASSERT_EQ(primitive.vertices.positions[i].y, quad[(i * 3) + 1]);
        ASSERT_EQ(primitive.vertices.positions[i].z, quad[(i * 3) + 2]);
    }
    const uint32_t expected[] = { 0, 1, 2, 0, 2, 3 };
    ASSERT_EQ(primitive.indices.size(), std::size(expected));
    for (size_t i = 0; i < std::size(expected); ++i)
    {
        ASSERT_EQ(primitive.indices[i], expected[i]);
    }

    // The first byte carries the codec's header, and half a stream runs out of input.
    std::vector<uint8_t> bad_header = stream;
    bad_header[0] = 0;
    ASSERT_FALSE(import_quad("meshopt_bad_header", bad_header).ok);
    const std::vector<uint8_t> truncated(
        stream.begin(), stream.begin() + static_cast<std::ptrdiff_t>(stream.size() / 2)
    );
    ASSERT_FALSE(import_quad("meshopt_truncated", truncated).ok);
}

TEST(gltf_scene, texture_set_missing_from_the_primitive_still_loads)
{
    std::vector<AttributeData> attributes(2);
    attributes[0].attribute = "POSITION";
    attributes[0].type = "VEC3";
    attributes[0].data = floats({ 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    attributes[1].attribute = "TEXCOORD_0";
    attributes[1].type = "VEC2";
    attributes[1].data = floats({ 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f });
    const importer::ImportResult result = import_attributes(
        "texture_set_missing", 3, attributes, {}, 4, "", 0,
        R"({"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":1}}})", R"("textures":[{"name":"t"}],)"
    );
    if (!result.ok)
    {
        ASSERT_FAIL("import failed: " + result.error);
    }
    // The scene keeps the authored set even though the primitive lacks it; the renderer resolves it.
    ASSERT_EQ(result.scene.materials[0].base_color_texture.uv_set, uint32_t{ 1 });
    ASSERT_EQ(result.scene.meshes[0].primitives[0].vertices.uvs.size(), size_t{ 1 });
}

TEST(gltf_scene, texture_scale_and_strength_defaults)
{
    const std::string json = R"({"asset":{"version":"2.0"},"textures":[{"name":"t"}],"materials":[)"
                             R"({"normalTexture":{"index":0}},)"
                             R"({"occlusionTexture":{"index":0}},)"
                             R"({},)"
                             R"({"occlusionTexture":{"index":0,"strength":2.0}}]})";
    const scene::Scene scene = import_json_ok("texture_scale_defaults", json);
    ASSERT_EQ(scene.materials.size(), size_t{ 4 });
    ASSERT_EQ(scene.materials[0].normal_texture.texture, uint32_t{ 0 });
    ASSERT_NEAR(scene.materials[0].normal_texture.scale, 1.0f, 1e-6f);
    ASSERT_EQ(scene.materials[1].occlusion_texture.texture, uint32_t{ 0 });
    ASSERT_NEAR(scene.materials[1].occlusion_texture.scale, 1.0f, 1e-6f);
    ASSERT_EQ(scene.materials[2].occlusion_texture.texture, scene::NONE);
    // A strength above the schema's 1.0 is kept as authored; consumers clamp.
    ASSERT_NEAR(scene.materials[3].occlusion_texture.scale, 2.0f, 1e-6f);
}

TEST(gltf_scene, data_uri_images)
{
    const auto import_uri = [](const std::string &name, const std::string &uri)
    {
        return import_json(
            name,
            R"({"asset":{"version":"2.0"},"textures":[{"source":0},{"source":0}],"images":[{"uri":")" + uri + R"("}]})"
        );
    };

    const importer::ImportResult shared = import_uri(
        "data_uri_shared", "data:image/png;base64," +
                               base64_encode(std::vector<uint8_t>(k_png8_rgb_2x2, k_png8_rgb_2x2 + k_png8_rgb_2x2_len))
    );
    ASSERT_TRUE(shared.ok);
    ASSERT_EQ(shared.scene.images.size(), size_t{ 1 });
    ASSERT_EQ(shared.scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_EQ(shared.scene.textures[1].image, uint32_t{ 0 });

    // None of these is an image: no base64 marker, bytes outside the alphabet, an empty
    // payload, base64 of text, no comma, and metadata too short to hold ";base64".
    const char *const malformed[] = {
        "data:image/bmp,Qk0",     "data:image/bmp;base64,@@@@",
        "data:image/bmp;base64,", "data:application/octet-stream;base64,aGVsbG8=",
        "data:image/bmp;base64",  "data:,x",
    };
    for (const char *uri : malformed)
    {
        const importer::ImportResult result = import_uri("data_uri_malformed", uri);
        if (!result.ok)
        {
            ASSERT_FAIL(std::string("import failed for ") + uri + ": " + result.error);
        }
        ASSERT_TRUE(result.scene.images[0].levels.empty());
        ASSERT_TRUE(result.scene.images[0].uri.empty());
    }
}

TEST(gltf_scene, strip_and_fan_expansion)
{
    PrimitiveSpec spec;
    spec.mode = 5;
    spec.vertices = 3;
    check_indices(import_primitive("strip_three", spec), scene::Topology::Triangles, { 0, 1, 2 });
    spec.mode = 6;
    check_indices(import_primitive("fan_three", spec), scene::Topology::Triangles, { 0, 1, 2 });

    // Five corners cover an even, an odd and an even triangle.
    spec.mode = 5;
    spec.vertices = 5;
    check_indices(import_primitive("strip_five", spec), scene::Topology::Triangles, { 0, 1, 2, 2, 1, 3, 2, 3, 4 });
    spec.mode = 6;
    spec.indices = { 0, 1, 2, 3, 4 };
    check_indices(import_primitive("fan_five", spec), scene::Topology::Triangles, { 0, 1, 2, 0, 2, 3, 0, 3, 4 });

    // A repeated index stitches in zero-area triangles, which stay.
    spec.mode = 5;
    spec.vertices = 4;
    spec.indices = { 0, 1, 2, 2, 3 };
    check_indices(import_primitive("strip_stitched", spec), scene::Topology::Triangles, { 0, 1, 2, 2, 1, 2, 2, 2, 3 });

    // A strip too short for one triangle drops its primitive with a note; the file still loads.
    PrimitiveSpec two_corners;
    two_corners.mode = 5;
    two_corners.vertices = 2;
    PrimitiveSpec one_index;
    one_index.mode = 5;
    one_index.vertices = 4;
    one_index.indices = { 0 };
    for (const PrimitiveSpec &short_strip : { two_corners, one_index })
    {
        const importer::ImportResult dropped = import_primitive("strip_too_short", short_strip);
        ASSERT_TRUE(dropped.ok);
        ASSERT_TRUE(dropped.scene.meshes[0].primitives.empty());
        ASSERT_TRUE(has_note(dropped, "mesh 0 primitive 0: too few vertices for one element"));
    }
}

TEST(gltf_scene, primitives_keep_their_own_topology)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    for (int i = 0; i < 4; ++i)
    {
        put_floats(bin, { static_cast<float>(i), static_cast<float>(i % 2), 0.0f });
    }
    for (int i = 0; i < 5; ++i)
    {
        put_floats(bin, { static_cast<float>(i), 5.0f, 0.0f });
    }
    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[)"
                             R"({"attributes":{"POSITION":0}},)"
                             R"({"attributes":{"POSITION":1},"mode":5},)"
                             R"({"attributes":{"POSITION":1},"mode":6},)"
                             R"({"attributes":{"POSITION":2},"mode":0}]}],)"
                             R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},)"
                             R"({"bufferView":2,"componentType":5126,"count":5,"type":"VEC3"}],)"
                             R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":36,"byteLength":48},)"
                             R"({"buffer":0,"byteOffset":84,"byteLength":60}],)"
                             R"("buffers":[{"byteLength":144}]})";
    const scene::Scene scene = import_glb_ok("primitives_own_topology", json, bin);
    const std::vector<scene::Primitive> &primitives = scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 4 });

    ASSERT_EQ(primitives[0].topology, scene::Topology::Triangles);
    ASSERT_EQ(primitives[0].vertices.positions.size(), size_t{ 3 });
    ASSERT_TRUE(primitives[0].indices.empty());

    const std::vector<uint32_t> strip = { 0, 1, 2, 2, 1, 3 };
    const std::vector<uint32_t> fan = { 0, 1, 2, 0, 2, 3 };
    ASSERT_EQ(primitives[1].topology, scene::Topology::Triangles);
    ASSERT_EQ(primitives[1].vertices.positions.size(), size_t{ 4 });
    ASSERT_TRUE(primitives[1].indices == strip);
    ASSERT_EQ(primitives[2].topology, scene::Topology::Triangles);
    ASSERT_EQ(primitives[2].vertices.positions.size(), size_t{ 4 });
    ASSERT_TRUE(primitives[2].indices == fan);

    // Points stay points beside the triangle primitives.
    ASSERT_EQ(primitives[3].topology, scene::Topology::Points);
    ASSERT_EQ(primitives[3].vertices.positions.size(), size_t{ 5 });
}

TEST(gltf_scene, strip_keeps_vertex_attributes)
{
    std::vector<AttributeData> attributes(4);
    attributes[0].attribute = "POSITION";
    attributes[0].type = "VEC3";
    attributes[0].data = floats({ 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.0f, 1.0f, 0.0f });
    attributes[1].attribute = "NORMAL";
    attributes[1].type = "VEC3";
    attributes[1].data = floats({ 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f });
    attributes[2].attribute = "TEXCOORD_0";
    attributes[2].type = "VEC2";
    attributes[2].data = floats({ 0.0f, 0.9f, 0.25f, 0.8f, 0.5f, 0.7f, 0.75f, 0.6f });
    attributes[3].attribute = "COLOR_0";
    attributes[3].type = "VEC4";
    attributes[3].data =
        floats({ 0.2f, 0.4f, 0.6f, 0.5f, 0.2f, 0.4f, 0.6f, 0.5f, 0.2f, 0.4f, 0.6f, 0.5f, 0.2f, 0.4f, 0.6f, 0.5f });
    const importer::ImportResult result =
        import_attributes("strip_attributes", 4, attributes, {}, 5, "", 0, R"({"alphaMode":"BLEND"})");
    if (!result.ok)
    {
        ASSERT_FAIL("import failed: " + result.error);
    }
    const scene::Primitive &primitive = result.scene.meshes[0].primitives[0];
    const std::vector<uint32_t> strip = { 0, 1, 2, 2, 1, 3 };
    ASSERT_TRUE(primitive.indices == strip);
    ASSERT_EQ(primitive.material, uint32_t{ 0 });
    ASSERT_EQ(result.scene.materials[0].alpha_mode, scene::AlphaMode::Blend);
    ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 4 });
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    ASSERT_TRUE(primitive.vertices.colors[0].has_alpha);
    for (size_t i = 0; i < 4; ++i)
    {
        ASSERT_EQ(primitive.vertices.normals[i].z, 1.0f);
        ASSERT_EQ(primitive.vertices.positions[i].x, static_cast<float>(i));
        ASSERT_NEAR(primitive.vertices.uvs[0].values[i].x, 0.25f * static_cast<float>(i), 1e-6f);
        ASSERT_NEAR(primitive.vertices.uvs[0].values[i].y, 0.1f * static_cast<float>(i + 1), 1e-6f);
        ASSERT_NEAR(primitive.vertices.colors[0].values[i].x, 0.2f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.colors[0].values[i].y, 0.4f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.colors[0].values[i].z, 0.6f, 1e-6f);
        ASSERT_NEAR(primitive.vertices.colors[0].values[i].w, 0.5f, 1e-6f);
    }
}

TEST(gltf_scene, colors_stay_with_their_primitive)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    put_floats(bin, { 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f });
    // Each order: an uncolored primitive gets no color set, and its neighbour keeps its own.
    const std::string orders[] = { R"({"attributes":{"POSITION":0}},{"attributes":{"POSITION":0,"COLOR_0":1}})",
                                   R"({"attributes":{"POSITION":0,"COLOR_0":1}},{"attributes":{"POSITION":0}})" };
    for (size_t order = 0; order < 2; ++order)
    {
        const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                                 R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                                 R"("meshes":[{"primitives":[)" +
                                 orders[order] +
                                 R"(]}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
                                 R"({"bufferView":1,"componentType":5126,"count":3,"type":"VEC4"}],)"
                                 R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},)"
                                 R"({"buffer":0,"byteOffset":36,"byteLength":48}],)"
                                 R"("buffers":[{"byteLength":84}]})";
        const scene::Scene scene = import_glb_ok("colors_per_primitive", json, bin);
        const std::vector<scene::Primitive> &primitives = scene.meshes[0].primitives;
        ASSERT_EQ(primitives.size(), size_t{ 2 });
        const scene::Primitive &colored = primitives[order == 0 ? 1 : 0];
        const scene::Primitive &plain = primitives[order == 0 ? 0 : 1];
        ASSERT_TRUE(plain.vertices.colors.empty());
        ASSERT_EQ(colored.vertices.colors.size(), size_t{ 1 });
        const std::vector<vec4> &values = colored.vertices.colors[0].values;
        ASSERT_EQ(values.size(), size_t{ 3 });
        ASSERT_EQ(values[0].x, 1.0f);
        ASSERT_EQ(values[0].y, 0.0f);
        ASSERT_EQ(values[1].y, 1.0f);
        ASSERT_EQ(values[2].z, 1.0f);
    }
}
