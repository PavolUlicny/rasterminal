#include "tests/draco_cube_bitstream.h"
#include "tests/image_fixtures.h"
#include "tests/test.h"

#include "src/import/byte_reader.h"
#include "src/import/decode/draco.h"
#include "src/import/formats/formats.h"
#include "src/import/import.h"
#include "src/import/registry.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "meshoptimizer.h"

namespace
{
    const importer::FormatHandler GLTF_TABLE[] = {
        { "glTF", { ".gltf", ".glb" }, importer::load_gltf },
    };

    // -ffast-math in Release turns the accessors' normalizing division into a reciprocal
    // multiply, which can land one ulp away from the constant the test divides.
    constexpr float normalized_tolerance = 1e-6f;

    void put_u32_le(std::vector<uint8_t> &out, uint32_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFu));
    }

    void put_u16_le(std::vector<uint8_t> &out, uint16_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
    }

    void put_u8(std::vector<uint8_t> &out, uint8_t v)
    {
        out.push_back(v);
    }

    // Floats go through an integer, never memcpy'd as host bytes, so the fixture holds on
    // big-endian hosts too.
    void put_f32_le(std::vector<uint8_t> &out, float v)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        put_u32_le(out, bits);
    }

    void put_floats(std::vector<uint8_t> &out, const std::vector<float> &values)
    {
        for (const float value : values)
        {
            put_f32_le(out, value);
        }
    }

    std::vector<uint8_t> text_bytes(const std::string &text)
    {
        return { text.begin(), text.end() };
    }

    // A GLB whose JSON and BIN chunks are padded to the 4-byte boundary the spec requires.
    std::vector<uint8_t> make_glb(const std::string &json, const std::vector<uint8_t> &bin)
    {
        const size_t json_size = (json.size() + 3) & ~size_t{ 3 };
        const size_t bin_size = (bin.size() + 3) & ~size_t{ 3 };
        std::vector<uint8_t> out;
        put_u32_le(out, 0x46546C67u);
        put_u32_le(out, 2u);
        put_u32_le(out, static_cast<uint32_t>(12u + 8u + json_size + 8u + bin_size));
        put_u32_le(out, static_cast<uint32_t>(json_size));
        put_u32_le(out, 0x4E4F534Au);
        out.insert(out.end(), json.begin(), json.end());
        out.insert(out.end(), json_size - json.size(), static_cast<uint8_t>(' '));
        put_u32_le(out, static_cast<uint32_t>(bin_size));
        put_u32_le(out, 0x004E4942u);
        out.insert(out.end(), bin.begin(), bin.end());
        out.insert(out.end(), bin_size - bin.size(), uint8_t{ 0 });
        return out;
    }

    class GltfFile
    {
      public:
        GltfFile(const std::string &name, const std::vector<uint8_t> &bytes)
            : path_((std::filesystem::temp_directory_path() / ("rasterminal_format_gltf_" + name)).u8string())
        {
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(bytes.data(), 1, bytes.size(), out);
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
            std::FILE *out = std::fopen(path_.u8string().c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(bytes.data(), 1, bytes.size(), out);
            const int closed = std::fclose(out);
            if (written != bytes.size() || closed != 0)
            {
                std::remove(path_.u8string().c_str());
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
        const GltfFile file(name + ".glb", make_glb(json, bin));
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
        return std::any_of(
            messages.begin(), messages.end(), [&expected](const std::string &message) { return message == expected; }
        );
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
        const std::vector<uint16_t> &indices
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
        std::string extra_accessor;
        std::string extra_view;
        if (!indices.empty())
        {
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
        primitive += R"(,"mode":4})";

        const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                                 R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                                 R"("meshes":[{"primitives":[)" +
                                 primitive + R"(]}],"accessors":[)" + accessors + R"(],"bufferViews":[)" + views +
                                 R"(],"buffers":[{"byteLength":)" + std::to_string(bin.size()) + "}]}";
        return import_glb(name, json, bin);
    }

    std::vector<float> quad_positions()
    {
        return { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f };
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

    AttributeData high_joints;
    high_joints.attribute = "JOINTS_0";
    high_joints.type = "VEC4";
    high_joints.component_type = 5125;
    put_u32_le(high_joints.data, 70000u);
    for (size_t i = 0; i < 11; ++i)
    {
        put_u32_le(high_joints.data, 0u);
    }
    AttributeData high_weights;
    high_weights.attribute = "WEIGHTS_0";
    high_weights.type = "VEC4";
    for (size_t i = 0; i < 3; ++i)
    {
        put_floats(high_weights.data, { 1.0f, 0.0f, 0.0f, 0.0f });
    }
    const importer::ImportResult past_uint16 =
        import_attributes("attribute_sets_high_joints", 3, { position_data, high_joints, high_weights }, {});
    ASSERT_FALSE(past_uint16.ok);
    ASSERT_TRUE(past_uint16.error.find("70000") != std::string::npos);
    ASSERT_TRUE(past_uint16.error.find("65535") != std::string::npos);

    AttributeData short_normal;
    short_normal.attribute = "NORMAL";
    short_normal.type = "VEC2";
    put_floats(short_normal.data, { 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f });
    const importer::ImportResult wrong_components =
        import_attributes("attribute_sets_short_normal", 3, { position_data, short_normal }, {});
    ASSERT_FALSE(wrong_components.ok);
    ASSERT_TRUE(wrong_components.error.find("NORMAL") != std::string::npos);
    ASSERT_TRUE(wrong_components.error.find("2 components") != std::string::npos);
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

TEST(gltf_scene, meshopt_positions)
{
    const std::vector<float> positions = { 1.5f, -2.25f, 3.75f, -4.5f, 5.0f, -0.25f, 7.125f, 8.0f, -9.5f };
    std::vector<uint8_t> vertices;
    put_floats(vertices, positions);
    std::vector<uint8_t> stream(meshopt_encodeVertexBufferBound(3, 12));
    const size_t stream_size = meshopt_encodeVertexBuffer(stream.data(), stream.size(), vertices.data(), 3, 12);
    ASSERT_TRUE(stream_size > 0);
    stream.resize(stream_size);

    std::vector<uint8_t> bin(36, 0);
    while (bin.size() % 4 != 0)
    {
        bin.push_back(0);
    }
    const size_t stream_offset = bin.size();
    bin.insert(bin.end(), stream.begin(), stream.end());

    const std::string compressed_json =
        R"({"asset":{"version":"2.0"},)"
        R"("extensionsUsed":["EXT_meshopt_compression"],)"
        R"("extensionsRequired":["EXT_meshopt_compression"],)"
        R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
        R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],)"
        R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"byteStride":12,)"
        R"("extensions":{"EXT_meshopt_compression":{"buffer":0,"byteOffset":)" +
        std::to_string(stream_offset) + R"(,"byteLength":)" + std::to_string(stream.size()) +
        R"(,"byteStride":12,"count":3,"mode":"ATTRIBUTES","filter":"NONE"}}}],)"
        R"("buffers":[{"byteLength":)" +
        std::to_string(bin.size()) + R"(}]})";
    const scene::Scene compressed = import_glb_ok("meshopt_positions", compressed_json, bin);

    std::vector<uint8_t> plain_bin;
    put_floats(plain_bin, positions);
    const std::string plain_json =
        R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
        R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
        R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],)"
        R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],)"
        R"("buffers":[{"byteLength":36}]})";
    const scene::Scene plain = import_glb_ok("meshopt_plain", plain_json, plain_bin);

    ASSERT_EQ(compressed.meshes[0].primitives[0].vertices.positions.size(), size_t{ 3 });
    for (size_t i = 0; i < 3; ++i)
    {
        const vec3 &a = compressed.meshes[0].primitives[0].vertices.positions[i];
        const vec3 &b = plain.meshes[0].primitives[0].vertices.positions[i];
        ASSERT_EQ(a.x, b.x);
        ASSERT_EQ(a.y, b.y);
        ASSERT_EQ(a.z, b.z);
        ASSERT_EQ(a.x, positions[(i * 3) + 0]);
        ASSERT_EQ(a.y, positions[(i * 3) + 1]);
        ASSERT_EQ(a.z, positions[(i * 3) + 2]);
    }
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
    ASSERT_FALSE(mismatch.ok);
    ASSERT_TRUE(mismatch.error == "mesh 0 primitive 0: Draco decoded 24 points, the accessors hold 23");
}

TEST(gltf_scene, validation_errors_surface)
{
    std::vector<uint8_t> bin;
    put_floats(bin, { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f });
    put_u16_le(bin, 0);
    put_u16_le(bin, 1);
    put_u16_le(bin, 3);

    const std::string json = R"({"asset":{"version":"2.0"},"scene":0,)"
                             R"("scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
                             R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
                             R"("accessors":[)"
                             R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},)"
                             R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],)"
                             R"("bufferViews":[)"
                             R"({"buffer":0,"byteOffset":0,"byteLength":36},)"
                             R"({"buffer":0,"byteOffset":36,"byteLength":6}],)"
                             R"("buffers":[{"byteLength":42}]})";
    const importer::ImportResult result = import_glb("validation_errors_surface", json, bin);
    ASSERT_FALSE(result.ok);
    if (result.error != "mesh 0 primitive 0: an index is past the vertex count")
    {
        ASSERT_FAIL("unexpected error: " + result.error);
    }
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
    const GltfFile file("images_from_every_source.glb", make_glb(json, buffer_png));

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
    ASSERT_TRUE(registered.images[1].uri == data_uri);
    ASSERT_TRUE(registered.images[1].mime_type == "image/png");
    ASSERT_TRUE(registered.images[1].bytes == data_png);
    ASSERT_TRUE(registered.images[2].uri == "tex/my%20image.png");
    ASSERT_TRUE(registered.images[2].bytes.empty());
    ASSERT_TRUE(std::filesystem::u8path(registered.images[2].path).lexically_normal() == external.lexically_normal());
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
    ASSERT_TRUE(material.double_sided);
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
