#include "tests/inline_bmp.h"
#include "tests/test.h"

#include "src/import/context.h"
#include "src/import/formats/assimp_3mf_scan.h"
#include "src/import/formats/assimp_animation.h"
#include "src/import/formats/assimp_geometry.h"
#include "src/import/formats/assimp_materials.h"
#include "src/import/formats/assimp_objects.h"
#include "src/import/formats/formats.h"
#include "src/import/images.h"
#include "src/import/import.h"
#include "src/import/registry.h"
#include "src/math/dlinalg.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/platform/path.h"

#include "miniz.h"

#include <assimp/AssertHandler.h>
#include <assimp/anim.h>
#include <assimp/material.h>
#include <assimp/mesh.h>
#include <assimp/scene.h>
#include <assimp/texture.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace
{
    const importer::FormatHandler ASSIMP_TABLE[] = {
        { "Assimp test",
          { ".dae", ".zae", ".off", ".ac", ".acc", ".ac3d", ".x", ".amf", ".nff", ".enff", ".ogex", ".3mf", ".xml",
            ".x3d", ".ifc" },
          importer::load_assimp },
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
            : path_(platform::path_utf8(std::filesystem::temp_directory_path() / name))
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

    // The lead checked this file against Assimp: one polygon mesh (the quad), one triangle
    // mesh and one line mesh, on the parent and its child.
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

    // AC3D is Y-up, so the second corner sits on +Y.
    constexpr const char *kAc3dYUpTriangle = "AC3Db\n"
                                             "MATERIAL \"mat\" rgb 1 1 1 amb 0.2 0.2 0.2 emis 0 0 0 spec 0 0 0 "
                                             "shi 0 trans 0\n"
                                             "OBJECT world\n"
                                             "kids 1\n"
                                             "OBJECT poly\n"
                                             "mat 0\n"
                                             "numvert 3\n"
                                             "0 0 0\n"
                                             "1 0 0\n"
                                             "0 2 0\n"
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

    // Three integer components state no alpha at all. Assimp throws on a colour list shorter
    // than four that reaches the line's end, so each line ends with a comment, which the OFF
    // format allows to close the list.
    constexpr const char *kOffThreeByteColors = "COFF\n"
                                                "3 1 0\n"
                                                "0 0 0 255 0 0#\n"
                                                "1 0 0 0 255 0#\n"
                                                "0 1 0 0 0 255#\n"
                                                "3 0 1 2 0 0 0 255\n";

    // The byte alpha of 1 is nearly transparent, not the opaque 1 that Assimp fills in.
    constexpr const char *kOffByteAlphaOne = "COFF\n"
                                             "3 1 0\n"
                                             "0 0 0 255 0 0 1\n"
                                             "1 0 0 0 255 0 1\n"
                                             "0 1 0 0 0 255 1\n"
                                             "3 0 1 2 0 0 0 255\n";

    // Float components are already 0..1, alpha included.
    constexpr const char *kOffFloatColors = "COFF\n"
                                            "3 1 0\n"
                                            "0 0 0 1.0 0.0 0.0 0.5\n"
                                            "1 0 0 0.0 1.0 0.0 0.5\n"
                                            "0 1 0 0.0 0.0 1.0 0.5\n"
                                            "3 0 1 2 0.0 0.0 0.0 1.0\n";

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
        return std::ranges::any_of(
            extras.properties, [&name, &value](const scene::Property &property)
            { return property.name == name && property.value == value; }
        );
    }

    bool has_note(const importer::ImportResult &result, const std::string &message)
    {
        const std::vector<std::string> &messages = result.diagnostics.messages();
        return std::ranges::find(messages, message) != messages.end();
    }

    void put_le(std::string &out, uint32_t value, size_t bytes)
    {
        for (size_t i = 0; i < bytes; i++)
        {
            out.push_back(static_cast<char>((value >> (8 * i)) & 0xFFu));
        }
    }

    // A zip archive, enough for a 3MF package: every entry stored, or every entry deflated.
    std::string zip_archive(const std::vector<std::pair<std::string, std::string>> &entries, bool deflate)
    {
        std::string archive;
        std::string directory;
        for (const auto &[name, data] : entries)
        {
            const auto crc = static_cast<uint32_t>(
                mz_crc32(MZ_CRC32_INIT, reinterpret_cast<const unsigned char *>(data.data()), data.size())
            );
            std::string packed = data;
            if (deflate)
            {
                size_t packed_size = 0;
                void *bytes =
                    tdefl_compress_mem_to_heap(data.data(), data.size(), &packed_size, TDEFL_DEFAULT_MAX_PROBES);
                ASSERT_TRUE(bytes != nullptr);
                packed.assign(static_cast<const char *>(bytes), packed_size);
                mz_free(bytes);
            }
            const uint32_t method = deflate ? 8 : 0;
            const auto offset = static_cast<uint32_t>(archive.size());
            put_le(archive, 0x04034b50u, 4);
            put_le(archive, 20, 2); // version needed
            put_le(archive, 0, 2);  // flags
            put_le(archive, method, 2);
            put_le(archive, 0, 4); // time and date
            put_le(archive, crc, 4);
            put_le(archive, static_cast<uint32_t>(packed.size()), 4);
            put_le(archive, static_cast<uint32_t>(data.size()), 4);
            put_le(archive, static_cast<uint32_t>(name.size()), 2);
            put_le(archive, 0, 2); // extra
            archive += name;
            archive += packed;

            put_le(directory, 0x02014b50u, 4);
            put_le(directory, 20, 2); // version made by
            put_le(directory, 20, 2); // version needed
            put_le(directory, 0, 2);  // flags
            put_le(directory, method, 2);
            put_le(directory, 0, 4); // time and date
            put_le(directory, crc, 4);
            put_le(directory, static_cast<uint32_t>(packed.size()), 4);
            put_le(directory, static_cast<uint32_t>(data.size()), 4);
            put_le(directory, static_cast<uint32_t>(name.size()), 2);
            put_le(directory, 0, 2); // extra
            put_le(directory, 0, 2); // comment
            put_le(directory, 0, 2); // disk
            put_le(directory, 0, 2); // internal attributes
            put_le(directory, 0, 4); // external attributes
            put_le(directory, offset, 4);
            directory += name;
        }
        const auto directory_offset = static_cast<uint32_t>(archive.size());
        archive += directory;
        put_le(archive, 0x06054b50u, 4);
        put_le(archive, 0, 2); // disk
        put_le(archive, 0, 2); // directory disk
        put_le(archive, static_cast<uint32_t>(entries.size()), 2);
        put_le(archive, static_cast<uint32_t>(entries.size()), 2);
        put_le(archive, static_cast<uint32_t>(directory.size()), 4);
        put_le(archive, directory_offset, 4);
        put_le(archive, 0, 2); // comment
        return archive;
    }

    // One triangle whose object uses base material `display` and whose corners take the
    // colorgroup's `colors` in turn. An empty `unit` leaves the attribute out.
    std::string three_mf_package(
        const std::string &display,
        const std::vector<std::string> &colors,
        bool deflate = false,
        const std::string &unit = "millimeter"
    )
    {
        std::string group;
        for (const std::string &color : colors)
        {
            group += R"(<m:color color=")" + color + R"("/>)";
        }
        const std::string unit_attribute = unit.empty() ? "" : R"( unit=")" + unit + R"(")";
        const std::string model = R"(<?xml version="1.0" encoding="UTF-8"?>
<model)" + unit_attribute + R"( xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
       xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">
  <resources>
    <basematerials id="1"><base name="paint" displaycolor=")" +
                                  display + R"("/></basematerials>
    <m:colorgroup id="3">)" + group +
                                  R"(</m:colorgroup>
    <object id="2" type="model" pid="1" pindex="0">
      <mesh>
        <vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices>
        <triangles><triangle v1="0" v2="1" v3="2" pid="3" p1="0" p2="1" p3="1"/></triangles>
      </mesh>
    </object>
  </resources>
  <build><item objectid="2"/></build>
</model>
)";
        return zip_archive(
            {
                { "[Content_Types].xml",
                  R"(<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">)"
                  R"(<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>)"
                  R"(<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>)" },
                { "_rels/.rels",
                  R"(<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">)"
                  R"(<Relationship Target="/3D/3dmodel.model" Id="rel0" )"
                  R"(Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>)" },
                { "3D/3dmodel.model", model },
            },
            deflate
        );
    }

    // Where a helper node's rotation sends the scene's forward direction.
    vec3 rotated_forward(const scene::dquat &rotation)
    {
        const quat value(
            static_cast<float>(rotation.x), static_cast<float>(rotation.y), static_cast<float>(rotation.z),
            static_cast<float>(rotation.w)
        );
        return value.rotate(vec3(0.0f, 0.0f, -1.0f));
    }

    struct ColladaMaterial
    {
        std::string name;
        std::string image_file; // empty: no texture
        std::string body = "<diffuse><color>0.8 0.8 0.8 1</color></diffuse>";
        bool uvs = true;
    };

    // One triangle per material, each bound to it. %TEXTURE% in a body becomes the material's
    // sampler sid, so a body can route a texture through <diffuse> or <bump>.
    std::string collada_with_materials(const std::vector<ColladaMaterial> &materials)
    {
        std::string images;
        std::string effects;
        std::string material_library;
        std::string geometries;
        std::string nodes;
        for (size_t i = 0; i < materials.size(); i++)
        {
            const ColladaMaterial &entry = materials[i];
            const std::string n = std::to_string(i);
            if (!entry.image_file.empty())
            {
                images += R"(    <image id="img)";
                images += n;
                images += R"("><init_from>)";
                images += entry.image_file;
                images += R"(</init_from></image>
)";
            }
            effects += R"(    <effect id="fx)";
            effects += n;
            effects += R"(">
      <profile_COMMON>
)";
            if (!entry.image_file.empty())
            {
                effects += R"(        <newparam sid="surface)";
                effects += n;
                effects += R"("><surface type="2D"><init_from>img)";
                effects += n;
                effects += R"(</init_from></surface></newparam>
        <newparam sid="sampler)";
                effects += n;
                effects += R"("><sampler2D><source>surface)";
                effects += n;
                effects += R"(</source></sampler2D></newparam>
)";
            }
            std::string body = entry.body;
            const std::string placeholder = "%TEXTURE%";
            const size_t at = body.find(placeholder);
            if (at != std::string::npos)
            {
                std::string sampler = "sampler";
                sampler += n;
                body.replace(at, placeholder.size(), sampler);
            }
            effects += R"(        <technique sid="common"><phong>)";
            effects += body;
            effects += R"(</phong></technique>
      </profile_COMMON>
    </effect>
)";
            material_library += R"(    <material id="mat)";
            material_library += n;
            material_library += R"(" name=")";
            material_library += entry.name;
            material_library += R"("><instance_effect url="#fx)";
            material_library += n;
            material_library += R"("/></material>
)";
            geometries += R"(    <geometry id="shape)";
            geometries += n;
            geometries += R"(" name="Shape)";
            geometries += n;
            geometries += R"(">
      <mesh>
        <source id="pos)";
            geometries += n;
            geometries += R"(">
          <float_array id="pos)";
            geometries += n;
            geometries += R"(-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common><accessor source="#pos)";
            geometries += n;
            geometries +=
                R"(-array" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
        </source>
)";
            if (entry.uvs)
            {
                geometries += R"(        <source id="uv)";
                geometries += n;
                geometries += R"(">
          <float_array id="uv)";
                geometries += n;
                geometries += R"(-array" count="6">0 0 1 0 0 1</float_array>
          <technique_common><accessor source="#uv)";
                geometries += n;
                geometries +=
                    R"(-array" count="3" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common>
        </source>
)";
            }
            geometries += R"(        <vertices id="vtx)";
            geometries += n;
            geometries += R"("><input semantic="POSITION" source="#pos)";
            geometries += n;
            geometries += R"("/></vertices>
        <triangles material="mat)";
            geometries += n;
            geometries += R"(" count="1">
          <input semantic="VERTEX" source="#vtx)";
            geometries += n;
            geometries += R"(" offset="0"/>
)";
            if (entry.uvs)
            {
                geometries += R"(          <input semantic="TEXCOORD" source="#uv)";
                geometries += n;
                geometries += R"(" offset="1" set="0"/>
          <p>0 0 1 1 2 2</p>
)";
            }
            else
            {
                geometries += R"(          <p>0 1 2</p>
)";
            }
            geometries += R"(        </triangles>
      </mesh>
    </geometry>
)";
            nodes += R"(    <node id="node)";
            nodes += n;
            nodes += R"(" name="Node)";
            nodes += n;
            nodes += R"(">
      <instance_geometry url="#shape)";
            nodes += n;
            nodes += R"(">
        <bind_material><technique_common>
          <instance_material symbol="mat)";
            nodes += n;
            nodes += R"(" target="#mat)";
            nodes += n;
            nodes += R"("/>
        </technique_common></bind_material>
      </instance_geometry>
    </node>
)";
        }

        std::string out = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><authoring_tool>rasterminal test</authoring_tool></contributor>
    <up_axis>Y_UP</up_axis>
  </asset>
  <library_images>
)";
        out += images;
        out += R"(  </library_images>
  <library_effects>
)";
        out += effects;
        out += R"(  </library_effects>
  <library_materials>
)";
        out += material_library;
        out += R"(  </library_materials>
  <library_geometries>
)";
        out += geometries;
        out += R"(  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="scene" name="Scene">
)";
        out += nodes;
        out += R"(    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#scene"/>
  </scene>
</COLLADA>
)";
        return out;
    }

    const scene::Sampler &sampler_of(const scene::Scene &scene, const scene::TextureRef &ref)
    {
        ASSERT_TRUE(ref.valid());
        ASSERT_TRUE(ref.texture < scene.textures.size());
        const scene::Texture &texture = scene.textures[ref.texture];
        ASSERT_TRUE(texture.sampler < scene.samplers.size());
        return scene.samplers[texture.sampler];
    }

    // Assimp packs AMF's three grayscale texture channels as one raw "rgba8880" buffer.
    constexpr const char *kAmfTexturedTriangle = R"(<?xml version="1.0" encoding="utf-8"?>
<amf unit="millimeter">
  <texture id="rt" width="1" height="1" depth="1" type="grayscale">/w==</texture>
  <texture id="gt" width="1" height="1" depth="1" type="grayscale">gA==</texture>
  <texture id="bt" width="1" height="1" depth="1" type="grayscale">AA==</texture>
  <object id="obj"><mesh>
    <vertices>
      <vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>0</x><y>1</y><z>0</z></coordinates></vertex>
    </vertices>
    <volume>
      <triangle><v1>0</v1><v2>1</v2><v3>2</v3>
        <texmap rtexid="rt" gtexid="gt" btexid="bt">
          <utex1>0</utex1><utex2>1</utex2><utex3>0</utex3>
          <vtex1>0</vtex1><vtex2>0</vtex2><vtex3>1</vtex3>
        </texmap>
      </triangle>
    </volume>
  </mesh></object>
</amf>)";

    // NFF2's _v_ face attribute is the only way these files ask for no shading.
    constexpr const char *kNff2UnlitTriangle = "nff\n"
                                               "version 1\n"
                                               "Triangle\n"
                                               "3\n"
                                               "0 0 0\n"
                                               "1 0 0\n"
                                               "0 1 0\n"
                                               "1\n"
                                               "3 0 1 2 _v_\n";

    constexpr const char *kNffScalarAmbient = "f 1 0 0 0.5 0.1 10 0 1 0.2\n"
                                              "p 3\n"
                                              "0 0 0\n"
                                              "1 0 0\n"
                                              "0 1 0\n";

    // Two bones over one triangle; vertex 0 carries the bones in weight order, so the joint
    // sets prove the decreasing-weight sort.
    constexpr const char *kSkinCollada = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><authoring_tool>rasterminal test</authoring_tool></contributor>
    <up_axis>Y_UP</up_axis>
  </asset>
  <library_geometries>
    <geometry id="skinmesh" name="SkinMesh">
      <mesh>
        <source id="pos">
          <float_array id="pos-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common>
            <accessor source="#pos-array" count="3" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="vtx"><input semantic="POSITION" source="#pos"/></vertices>
        <triangles count="1">
          <input semantic="VERTEX" source="#vtx" offset="0"/>
          <p>0 1 2</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_controllers>
    <controller id="skinctrl">
      <skin source="#skinmesh">
        <bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</bind_shape_matrix>
        <source id="joints">
          <Name_array id="joints-array" count="2">boneA boneB</Name_array>
          <technique_common>
            <accessor source="#joints-array" count="2"><param name="JOINT" type="Name"/></accessor>
          </technique_common>
        </source>
        <source id="ibm">
          <float_array id="ibm-array" count="32">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 1 0 0 1 0 1 0 0 0 0 1 0 0 0 0 1</float_array>
          <technique_common>
            <accessor source="#ibm-array" count="2" stride="16"><param name="TRANSFORM" type="float4x4"/></accessor>
          </technique_common>
        </source>
        <source id="weights">
          <float_array id="weights-array" count="4">0.3 0.7 1 1</float_array>
          <technique_common>
            <accessor source="#weights-array" count="4"><param name="WEIGHT" type="float"/></accessor>
          </technique_common>
        </source>
        <joints>
          <input semantic="JOINT" source="#joints"/>
          <input semantic="INV_BIND_MATRIX" source="#ibm"/>
        </joints>
        <vertex_weights count="3">
          <input semantic="JOINT" source="#joints" offset="0"/>
          <input semantic="WEIGHT" source="#weights" offset="1"/>
          <vcount>2 1 1</vcount>
          <v>0 0 1 1 0 2 1 3</v>
        </vertex_weights>
      </skin>
    </controller>
  </library_controllers>
  <library_visual_scenes>
    <visual_scene id="scene" name="Scene">
      <node id="boneA" name="boneA" type="JOINT">
        <translate>0 0 0</translate>
        <node id="boneB" name="boneB" type="JOINT">
          <translate>1 0 0</translate>
        </node>
      </node>
      <node id="meshnode" name="MeshNode">
        <instance_controller url="#skinctrl"/>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
)";

    // A perspective camera and a spot light; the Collada importer points both down -Z.
    constexpr const char *kCameraLightCollada = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><authoring_tool>rasterminal test</authoring_tool></contributor>
    <up_axis>Y_UP</up_axis>
  </asset>
  <library_geometries>
    <geometry id="camlightmesh" name="CamLightMesh">
      <mesh>
        <source id="pos">
          <float_array id="pos-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common>
            <accessor source="#pos-array" count="3" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="vtx"><input semantic="POSITION" source="#pos"/></vertices>
        <triangles count="1">
          <input semantic="VERTEX" source="#vtx" offset="0"/>
          <p>0 1 2</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_cameras>
    <camera id="cam" name="Camera">
      <optics>
        <technique_common>
          <perspective>
            <xfov>45</xfov>
            <aspect_ratio>1.5</aspect_ratio>
            <znear>0.1</znear>
            <zfar>100</zfar>
          </perspective>
        </technique_common>
      </optics>
    </camera>
  </library_cameras>
  <library_lights>
    <light id="spot" name="Spot">
      <technique_common>
        <spot>
          <color>1 0.5 0.25</color>
          <constant_attenuation>1</constant_attenuation>
          <linear_attenuation>0.1</linear_attenuation>
          <quadratic_attenuation>0.01</quadratic_attenuation>
          <falloff_angle>30</falloff_angle>
          <falloff_exponent>0</falloff_exponent>
        </spot>
      </technique_common>
      <extra>
        <technique profile="FCOLLADA">
          <outer_cone>45</outer_cone>
        </technique>
      </extra>
    </light>
  </library_lights>
  <library_visual_scenes>
    <visual_scene id="scene" name="Scene">
      <node id="meshnode" name="MeshNode">
        <instance_geometry url="#camlightmesh"/>
      </node>
      <node id="camnode" name="CamNode">
        <instance_camera url="#cam"/>
      </node>
      <node id="lightnode" name="LightNode">
        <instance_light url="#spot"/>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
)";

    // Every projection form the Collada schema allows, one camera per node, plus a camera with
    // unusable optics.
    constexpr const char *kColladaCameraOptics = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><authoring_tool>rasterminal test</authoring_tool></contributor>
    <up_axis>Y_UP</up_axis>
  </asset>
  <library_geometries>
    <geometry id="opticsmesh" name="OpticsMesh">
      <mesh>
        <source id="opticspos">
          <float_array id="opticspos-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common>
            <accessor source="#opticspos-array" count="3" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="opticsvtx"><input semantic="POSITION" source="#opticspos"/></vertices>
        <triangles count="1">
          <input semantic="VERTEX" source="#opticsvtx" offset="0"/>
          <p>0 1 2</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_cameras>
    <camera id="bothmags"><optics><technique_common><orthographic>
      <xmag>3</xmag><ymag>2</ymag><znear>0.25</znear><zfar>40</zfar>
    </orthographic></technique_common></optics></camera>
    <camera id="xmagaspect"><optics><technique_common><orthographic>
      <xmag>2</xmag><aspect_ratio>2</aspect_ratio><znear>0.5</znear><zfar>10</zfar>
    </orthographic></technique_common></optics></camera>
    <camera id="twoangles"><optics><technique_common><perspective>
      <xfov>60</xfov><yfov>40</yfov><znear>0.1</znear><zfar>100</zfar>
    </perspective></technique_common></optics></camera>
    <camera id="yonly"><optics><technique_common><perspective>
      <yfov>30</yfov><znear>0.1</znear><zfar>100</zfar>
    </perspective></technique_common></optics></camera>
    <camera id="xonly"><optics><technique_common><perspective>
      <xfov>50</xfov><znear>0.1</znear><zfar>100</zfar>
    </perspective></technique_common></optics></camera>
    <camera id="xmagnoaspect"><optics><technique_common><orthographic>
      <xmag>4</xmag><znear>0.1</znear><zfar>100</zfar>
    </orthographic></technique_common></optics></camera>
    <camera id="unusable" name="Unusable"><optics><technique_common><perspective>
      <xfov>50</xfov><znear>0</znear><zfar>100</zfar>
    </perspective></technique_common></optics></camera>
  </library_cameras>
  <library_visual_scenes>
    <visual_scene id="opticscene" name="Scene">
      <node id="mesh" name="Mesh"><instance_geometry url="#opticsmesh"/></node>
      <node id="bothmagsnode"><instance_camera url="#bothmags"/></node>
      <node id="xmagaspectnode"><instance_camera url="#xmagaspect"/></node>
      <node id="twoanglesnode"><instance_camera url="#twoangles"/></node>
      <node id="yonlynode"><instance_camera url="#yonly"/></node>
      <node id="xonlynode"><instance_camera url="#xonly"/></node>
      <node id="xmagnoaspectnode"><instance_camera url="#xmagnoaspect"/></node>
      <node id="unusablenode"><instance_camera url="#unusable"/></node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#opticscene"/></scene>
</COLLADA>
)";

    // NFF states one horizontal angle; without a resolution line there is no aspect to go with
    // it.
    constexpr const char *kNffOneAngle = "from 0 0 1\n"
                                         "at 0 0 0\n"
                                         "up 0 1 0\n"
                                         "angle 45\n"
                                         "p 3\n"
                                         "0 0 0\n"
                                         "1 0 0\n"
                                         "0 1 0\n";

    // The NFF camera carries the authored look direction the Collada one lacks.
    constexpr const char *kNffCamera = "from 1 2 3\n"
                                       "at 2 2 2\n"
                                       "up 0 1 0\n"
                                       "angle 45\n"
                                       "resolution 800 600\n"
                                       "p 3\n"
                                       "0 0 0\n"
                                       "1 0 0\n"
                                       "0 1 0\n";

    // ColladaLoader keeps an ambient light's color in mColorAmbient and zeroes
    // mColorDiffuse, so the loader must not read the diffuse slot for it.
    constexpr const char *kAmbientLightCollada = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><authoring_tool>rasterminal test</authoring_tool></contributor>
    <up_axis>Y_UP</up_axis>
  </asset>
  <library_geometries>
    <geometry id="mesh" name="Mesh">
      <mesh>
        <source id="pos">
          <float_array id="pos-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common>
            <accessor source="#pos-array" count="3" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="vtx"><input semantic="POSITION" source="#pos"/></vertices>
        <triangles count="1">
          <input semantic="VERTEX" source="#vtx" offset="0"/>
          <p>0 1 2</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_lights>
    <light id="glow" name="Glow">
      <technique_common>
        <ambient>
          <color>1 0.5 0.25</color>
        </ambient>
      </technique_common>
    </light>
  </library_lights>
  <library_visual_scenes>
    <visual_scene id="scene" name="Scene">
      <node id="meshnode" name="MeshNode">
        <instance_geometry url="#mesh"/>
      </node>
      <node id="lightnode" name="LightNode">
        <instance_light url="#glow"/>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
)";

    // TEXCOORD sets 0 and 2 leave channel 1 absent; the material reads channel 2.
    constexpr const char *kColladaGappedUvSets = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><authoring_tool>rasterminal test</authoring_tool></contributor>
    <up_axis>Y_UP</up_axis>
  </asset>
  <library_images><image id="img"><init_from>rasterminal_assimp_uvsets.png</init_from></image></library_images>
  <library_effects><effect id="fx"><profile_COMMON>
    <newparam sid="surface"><surface type="2D"><init_from>img</init_from></surface></newparam>
    <newparam sid="sampler"><sampler2D><source>surface</source></sampler2D></newparam>
    <technique sid="common"><phong>
      <diffuse><texture texture="sampler" texcoord="UVSET2"/></diffuse>
    </phong></technique>
  </profile_COMMON></effect></library_effects>
  <library_materials><material id="mat" name="gapped"><instance_effect url="#fx"/></material></library_materials>
  <library_geometries><geometry id="shape" name="Shape"><mesh>
    <source id="pos"><float_array id="pos-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
      <technique_common><accessor source="#pos-array" count="3" stride="3">
        <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
      </accessor></technique_common>
    </source>
    <source id="uv0"><float_array id="uv0-array" count="6">0 0 1 0 0 1</float_array>
      <technique_common><accessor source="#uv0-array" count="3" stride="2">
        <param name="S" type="float"/><param name="T" type="float"/>
      </accessor></technique_common>
    </source>
    <source id="uv2"><float_array id="uv2-array" count="6">0 0 1 0 0 1</float_array>
      <technique_common><accessor source="#uv2-array" count="3" stride="2">
        <param name="S" type="float"/><param name="T" type="float"/>
      </accessor></technique_common>
    </source>
    <vertices id="vtx"><input semantic="POSITION" source="#pos"/></vertices>
    <triangles material="mat-symbol" count="1">
      <input semantic="VERTEX" source="#vtx" offset="0"/>
      <input semantic="TEXCOORD" source="#uv0" offset="1" set="0"/>
      <input semantic="TEXCOORD" source="#uv2" offset="2" set="2"/>
      <p>0 0 0 1 1 1 2 2 2</p>
    </triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="scene" name="Scene"><node id="node" name="Node">
    <instance_geometry url="#shape"><bind_material><technique_common>
      <instance_material symbol="mat-symbol" target="#mat"/>
    </technique_common></bind_material></instance_geometry>
  </node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
)";

    // AnimTicksPerSecond gives the file's rate; the position and rotation keys survive as
    // authored (the X importer inverts quaternion w when converting to right-handed space).
    constexpr const char *kXNodeAnimation = R"(xof 0303txt 0032
AnimTicksPerSecond {
  24;
}
Frame Root {
  FrameTransformMatrix {
    1.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 1.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 1.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 1.000000;;
  }
  Frame MovingNode {
    FrameTransformMatrix {
      1.000000, 0.000000, 0.000000, 0.000000,
      0.000000, 1.000000, 0.000000, 0.000000,
      0.000000, 0.000000, 1.000000, 0.000000,
      0.000000, 0.000000, 0.000000, 1.000000;;
    }
    Mesh {
      3;
      0;0;0;,
      1;0;0;,
      0;1;0;;
      1;
      3;0,1,2;;
    }
  }
}
AnimationSet Run {
  Animation {
    { MovingNode }
    AnimationKey {
      2;
      2;
      0;3;0.000000, 0.000000, 0.000000;;,
      48;3;2.000000, 0.000000, 0.000000;;;
    }
    AnimationKey {
      0;
      2;
      0;4;1.000000, 0.000000, 0.000000, 0.000000;;,
      48;4;0.92387953, 0.000000, 0.38268343, 0.000000;;;
    }
  }
}
)";

    // The channel's target node does not exist, so the import keeps an empty animation.
    constexpr const char *kXGhostAnimation = R"(xof 0303txt 0032
Frame Root {
  FrameTransformMatrix {
    1.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 1.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 1.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 1.000000;;
  }
  Mesh Triangle {
    3;
    0;0;0;,
    1;0;0;,
    0;1;0;;
    1;
    3;0,1,2;;
  }
}
AnimationSet Broken {
  Animation {
    { GhostNode }
    AnimationKey {
      2;
      1;
      0;3;0.000000, 0.000000, 0.000000;;;
    }
  }
}
)";

    // The OpenGEX spec allows only "y" and "z" for the up metric.
    constexpr const char *kOgexTriangle = R"(Metric (key = "up") {string {"z"}}

GeometryNode $node1
{
	ObjectRef {ref {$geometry1}}
	Transform {float[16] {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}}
}

GeometryObject $geometry1
{
	Mesh (primitive = "triangles")
	{
		VertexArray (attrib = "position") {float[3] {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 2.0}}}
		IndexArray {unsigned_int32[3] {{0, 1, 2}}}
	}
}
)";

    // A 1000 x 1000 x 1000 box on an IFC2x3 site, in the length unit that `units` defines as
    // #1. The string and the comment hold semicolons, which do not end an instance.
    std::string ifc_box(const std::string &units)
    {
        return R"(ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');
FILE_NAME('box;1.ifc','2024-01-01T00:00:00',(''),(''),'','','');
FILE_SCHEMA(('IFC2X3'));
ENDSEC;
DATA;
)" + units + R"(
#2=IFCUNITASSIGNMENT((#1));
/* #2=IFCUNITASSIGNMENT(()); */
#3=IFCCARTESIANPOINT((0.,0.,0.));
#4=IFCAXIS2PLACEMENT3D(#3,$,$);
#5=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#4,$);
#20=IFCPERSON($,$,$,$,$,$,$,$);
#21=IFCORGANIZATION($,'O',$,$,$);
#22=IFCPERSONANDORGANIZATION(#20,#21,$);
#23=IFCAPPLICATION(#21,'1','A','A');
#24=IFCOWNERHISTORY(#22,#23,$,.ADDED.,$,$,$,0);
#6=IFCPROJECT('0YvctVUKr0kugbFTf53O9L',#24,'P;(',$,$,$,$,(#5),#2);
#7=IFCLOCALPLACEMENT($,#4);
#8=IFCSITE('1YvctVUKr0kugbFTf53O9L',#24,'S',$,$,#7,$,$,.ELEMENT.,$,$,$,$,$);
#9=IFCRELAGGREGATES('2YvctVUKr0kugbFTf53O9L',#24,$,$,#6,(#8));
#10=IFCCARTESIANPOINT((0.,0.));
#11=IFCAXIS2PLACEMENT2D(#10,$);
#12=IFCRECTANGLEPROFILEDEF(.AREA.,$,#11,1000.,1000.);
#13=IFCDIRECTION((0.,0.,1.));
#14=IFCEXTRUDEDAREASOLID(#12,#4,#13,1000.);
#15=IFCSHAPEREPRESENTATION(#5,'Body','SweptSolid',(#14));
#16=IFCPRODUCTDEFINITIONSHAPE($,$,(#15));
#17=IFCBUILDINGELEMENTPROXY('3YvctVUKr0kugbFTf53O9L',#24,'B',$,$,#7,#16,$,$);
#18=IFCRELCONTAINEDINSPATIALSTRUCTURE('4YvctVUKr0kugbFTf53O9L',#24,$,$,(#17),#8);
ENDSEC;
END-ISO-10303-21;
)";
    }

    // One triangle in a Collada file that declares `up_axis` and a unit.
    std::string collada_up_triangle(const char *up_axis)
    {
        return std::string(R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <contributor><authoring_tool>rasterminal test</authoring_tool></contributor>
    <unit name="centimeter" meter="0.01"/>
    <up_axis>)") +
               up_axis +
               R"(</up_axis>
  </asset>
  <library_geometries>
    <geometry id="shape" name="Shape"><mesh>
      <source id="pos"><float_array id="pos-array" count="9">0 0 0 1 0 0 0 0 2</float_array>
        <technique_common><accessor source="#pos-array" count="3" stride="3">
          <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
        </accessor></technique_common>
      </source>
      <vertices id="vtx"><input semantic="POSITION" source="#pos"/></vertices>
      <triangles count="1"><input semantic="VERTEX" source="#vtx" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>
  </library_geometries>
  <library_visual_scenes><visual_scene id="scene" name="Scene"><node>
    <instance_geometry url="#shape"/>
  </node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
)";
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
    // Units stay as authored: the importer's unit scale is off and SourceInfo records it.
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.x, 1.0, 1e-12);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.y, 1.0, 1e-12);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.z, 1.0, 1e-12);
    ASSERT_NEAR(scene.source.meters_per_unit, 0.01, 1e-12);
    ASSERT_EQ(scene.source.up, scene::Axis::PosY);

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

// A shear of 0.001 is far above float noise on a unit column; the 1000 translation must not
// widen the tolerance that judges it.
TEST(assimp_scene, small_shear_beside_a_large_translation_is_kept)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_small_shear", collada_model("1 0.001 0 1000 0 1 0 0 0 0 1 0 0 0 0 1"), ".dae"
    );

    ASSERT_TRUE(scene.nodes[1].local.matrix.has_value());
    ASSERT_NEAR(scene.nodes[1].local.matrix.value_or(scene::dmat4{}).m[4], 0.001, 1e-9);
}

// The node turns 90 degrees about Z and flattens its own X to nothing: the free axis is
// completed from the other two, so the rotation stays a unit quaternion.
TEST(assimp_scene, zero_scale_decomposes_to_a_unit_rotation)
{
    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_zero_scale", collada_model("0 -1 0 0 0 0 0 0 0 0 1 0 0 0 0 1"), ".dae");

    const scene::Transform &local = scene.nodes[1].local;
    ASSERT_FALSE(local.matrix.has_value());
    ASSERT_NEAR(local.trs.scale.x, 0.0, 0.0);
    ASSERT_NEAR(local.trs.scale.y, 1.0, 1e-12);
    ASSERT_NEAR(local.trs.scale.z, 1.0, 1e-12);
    ASSERT_NEAR(local.trs.rotation.x, 0.0, 1e-12);
    ASSERT_NEAR(local.trs.rotation.y, 0.0, 1e-12);
    ASSERT_NEAR(local.trs.rotation.z, 0.70710678118654752, 1e-12);
    ASSERT_NEAR(local.trs.rotation.w, 0.70710678118654752, 1e-12);
}

// Assimp evaluates a Collada node's transform stack at every key and decomposes it into all
// three tracks. Where the scale has a zero its quaternion is no rotation, so the key takes the
// node's own rotation, or that of a key with a full scale.
TEST(assimp_scene, rotation_keys_decomposed_from_a_zero_scale_are_rotations)
{
    const auto import_animated = [](const char *target, const char *values)
    {
        std::string dae = collada_model("1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1");
        const std::string matrix = "<matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>";
        dae.replace(
            dae.find(matrix), matrix.size(),
            R"(<translate sid="t">0 0 0</translate><rotate sid="r">0 0 1 90</rotate><scale sid="s">0 1 1</scale>)"
        );
        dae.insert(
            dae.find("<library_visual_scenes>"), std::string(R"(<library_animations><animation id="a">
  <source id="in"><float_array id="in-array" count="2">0 1</float_array><technique_common>
    <accessor source="#in-array" count="2" stride="1"><param name="TIME" type="float"/></accessor>
  </technique_common></source>
  <source id="out"><float_array id="out-array" count="6">)") +
                                                     values + R"(</float_array><technique_common>
    <accessor source="#out-array" count="2" stride="3">
      <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
    </accessor>
  </technique_common></source>
  <sampler id="sampler"><input semantic="INPUT" source="#in"/><input semantic="OUTPUT" source="#out"/></sampler>
  <channel source="#sampler" target=")" + target + R"("/>
</animation></library_animations>
)"
        );
        return import_scene_ok("rasterminal_assimp_zero_scale_keys", dae, ".dae");
    };
    const auto rotation_keys = [](const scene::Scene &scene)
    {
        for (const scene::AnimationChannel &channel : scene.animations.at(0).channels)
        {
            if (channel.path == scene::AnimationPath::Rotation)
            {
                return scene.animations[0].samplers.at(channel.sampler).values;
            }
        }
        return std::vector<float>();
    };
    const std::vector<float> turned = { 0.0f, 0.0f, 0.70710678f, 0.70710678f, 0.0f, 0.0f, 0.70710678f, 0.70710678f };

    // Only the translation moves, so no key has a full scale.
    const std::vector<float> still = rotation_keys(import_animated("parent/t", "0 0 0 1 0 0"));
    ASSERT_EQ(still.size(), turned.size());
    for (size_t i = 0; i < turned.size(); i++)
    {
        ASSERT_NEAR(still[i], turned[i], 1e-6f);
    }

    const std::vector<float> growing = rotation_keys(import_animated("parent/s", "0 1 1 1 1 1"));
    ASSERT_EQ(growing.size(), turned.size());
    for (size_t i = 0; i < turned.size(); i++)
    {
        ASSERT_NEAR(growing[i], turned[i], 1e-6f);
    }
}

TEST(assimp_scene, ac3d_root_is_not_rotated)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_ac3d", kAc3dTriangle, ".ac");

    ASSERT_EQ(scene.nodes.size(), size_t{ 2 });
    ASSERT_FALSE(scene.nodes[0].local.matrix.has_value());
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.x, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.y, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.z, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.w, 1.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.translation.x, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.translation.y, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.translation.z, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.x, 1.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.y, 1.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.scale.z, 1.0, 0.0);
    ASSERT_EQ(scene.source.up, scene::Axis::PosY);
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

// OFF writes a vertex's colours as integers 0..255 or floats 0..1, three or four of them,
// and only a fourth is an alpha. Assimp stores the numbers as written and fills a missing
// alpha with 1, so the form and the alpha's presence have to be read from the file.
TEST(assimp_scene, off_color_forms)
{
    const scene::Scene one = import_scene_ok("rasterminal_assimp_off_byte_alpha_one", kOffByteAlphaOne, ".off");
    const scene::Primitive &one_primitive = only_primitive(one);
    ASSERT_EQ(one_primitive.vertices.colors.size(), size_t{ 1 });
    const scene::ColorSet &one_colors = one_primitive.vertices.colors[0];
    ASSERT_EQ(one_colors.values.size(), size_t{ 3 });
    ASSERT_TRUE(one_colors.has_alpha);
    ASSERT_NEAR(one_colors.values[0].x, 1.0f, 1e-6f);
    ASSERT_NEAR(one_colors.values[0].w, 1.0f / 255.0f, 1e-6f);

    const scene::Scene three = import_scene_ok("rasterminal_assimp_off_three_bytes", kOffThreeByteColors, ".off");
    const scene::Primitive &three_primitive = only_primitive(three);
    ASSERT_EQ(three_primitive.vertices.colors.size(), size_t{ 1 });
    const scene::ColorSet &three_colors = three_primitive.vertices.colors[0];
    ASSERT_EQ(three_colors.values.size(), size_t{ 3 });
    ASSERT_FALSE(three_colors.has_alpha);
    ASSERT_NEAR(three_colors.values[0].x, 1.0f, 1e-6f);
    ASSERT_NEAR(three_colors.values[0].w, 1.0f, 0.0f);

    const scene::Scene floats = import_scene_ok("rasterminal_assimp_off_floats", kOffFloatColors, ".off");
    const scene::Primitive &float_primitive = only_primitive(floats);
    ASSERT_EQ(float_primitive.vertices.colors.size(), size_t{ 1 });
    const scene::ColorSet &float_colors = float_primitive.vertices.colors[0];
    ASSERT_EQ(float_colors.values.size(), size_t{ 3 });
    ASSERT_TRUE(float_colors.has_alpha);
    ASSERT_NEAR(float_colors.values[0].x, 1.0f, 1e-6f);
    ASSERT_NEAR(float_colors.values[0].w, 0.5f, 1e-6f);
}

// Each vertex line states its own form, and after normals Assimp reads the colours one
// component early, so they come from the file. Lines of one or two colour components end in
// '#' because Assimp throws on a short colour list that reaches the end of its line.
TEST(assimp_scene, off_colors_per_line_after_normals)
{
    const scene::Scene mixed = import_scene_ok(
        "rasterminal_assimp_off_mixed_forms",
        "CNOFF\n3 1 0\n"
        "0 0 0 0 0 1 255 0 0 255\n"
        "1 0 0 0 0 1 0 255 0 1\n"
        "0 1 0 0 0 1 0.0 0.0 1.0 0.5\n"
        "3 0 1 2\n",
        ".off"
    );
    const scene::ColorSet &colors = only_primitive(mixed).vertices.colors.at(0);
    ASSERT_TRUE(colors.has_alpha);
    ASSERT_NEAR(colors.values[0].x, 1.0f, 0.0f);
    ASSERT_NEAR(colors.values[0].w, 1.0f, 0.0f);
    ASSERT_NEAR(colors.values[1].y, 1.0f, 0.0f);
    ASSERT_NEAR(colors.values[1].w, 1.0f / 255.0f, 1e-6f);
    ASSERT_NEAR(colors.values[2].z, 1.0f, 0.0f);
    ASSERT_NEAR(colors.values[2].w, 0.5f, 0.0f);

    // A single integer indexes a colormap, which the scene cannot hold.
    const scene::Scene indexed = import_scene_ok(
        "rasterminal_assimp_off_colormap", "COFF\n3 1 0\n0 0 0 3#\n1 0 0 4#\n0 1 0 5#\n3 0 1 2\n", ".off"
    );
    ASSERT_TRUE(only_primitive(indexed).vertices.colors.empty());

    for (const char *line : { "0 0 0 255 0#\n", "0 0 0 255 0 0.5#\n", "0 0 0 256 0 0#\n" })
    {
        const TempModel file(
            "rasterminal_assimp_off_bad_color.off",
            std::string("COFF\n3 1 0\n") + line + "1 0 0 0 255 0 255\n0 1 0 0 0 255 255\n3 0 1 2\n"
        );
        const importer::ImportResult result = import_path(file.path());
        ASSERT_FALSE(result.ok);
        ASSERT_TRUE(result.error == "OFF vertex 0: a colour is 3 or 4 integers 0..255 or 3 or 4 floats 0..1");
    }
}

// Assimp skips a UTF-8 byte order mark before the keyword, so the colour checks see past it too.
TEST(assimp_scene, off_colors_after_byte_order_mark)
{
    const scene::Scene indexed = import_scene_ok(
        "rasterminal_assimp_off_bom_colormap",
        "\xEF\xBB\xBF"
        "COFF\n3 1 0\n0 0 0 3#\n1 0 0 4#\n0 1 0 5#\n3 0 1 2\n",
        ".off"
    );
    ASSERT_TRUE(only_primitive(indexed).vertices.colors.empty());

    const TempModel file(
        "rasterminal_assimp_off_bom_bad_color.off",
        "\xEF\xBB\xBF"
        "COFF\n3 1 0\n0 0 0 255 0 0 300\n1 0 0 0 255 0 255\n0 1 0 0 0 255 255\n3 0 1 2\n"
    );
    ASSERT_FALSE(import_path(file.path()).ok);
}

// SortByPType splits a mesh that mixes lines with polygons and renumbers its vertices, so the
// file's colours go in before it runs and each vertex keeps its own. Assimp gives three
// colour components an alpha of 1, which next to bytes would read as 1/255; the '#' keeps it
// from reading on past the line for a fourth.
TEST(assimp_scene, off_colors_survive_mixed_lines_and_polygons)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_off_mixed_topology",
        "COFF\n4 2 0\n"
        "0 0 0 255 0 0#\n"
        "1 0 0 0 255 0#\n"
        "0 1 0 0 0 255#\n"
        "1 1 0 255 255 255 128\n"
        "3 0 1 2\n"
        "2 2 3\n",
        ".off"
    );
    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    const std::vector<scene::Primitive> &primitives = scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 2 });
    const std::map<std::pair<float, float>, vec4> expected = {
        { { 0.0f, 0.0f }, vec4(1.0f, 0.0f, 0.0f, 1.0f) },
        { { 1.0f, 0.0f }, vec4(0.0f, 1.0f, 0.0f, 1.0f) },
        { { 0.0f, 1.0f }, vec4(0.0f, 0.0f, 1.0f, 1.0f) },
        { { 1.0f, 1.0f }, vec4(1.0f, 1.0f, 1.0f, 128.0f / 255.0f) },
    };
    size_t checked = 0;
    for (const scene::Primitive &primitive : primitives)
    {
        ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
        const scene::ColorSet &colors = primitive.vertices.colors[0];
        ASSERT_EQ(colors.has_alpha, primitive.topology == scene::Topology::Lines);
        for (size_t v = 0; v < primitive.vertices.count(); v++)
        {
            const vec3 &p = primitive.vertices.positions[v];
            const vec4 &want = expected.at({ p.x, p.y });
            ASSERT_NEAR(colors.values[v].x, want.x, 1e-6f);
            ASSERT_NEAR(colors.values[v].y, want.y, 1e-6f);
            ASSERT_NEAR(colors.values[v].z, want.z, 1e-6f);
            ASSERT_NEAR(colors.values[v].w, want.w, 1e-6f);
            checked++;
        }
    }
    ASSERT_EQ(checked, size_t{ 5 });
}

// AC3D is authored Y-up; a +Y corner must stay on +Y, not turn onto -Z.
// Assimp adds loc to the vertices of an object's polygons but copies its line surfaces as
// authored, so the lines take loc too before the mesh origin cancels it for both.
TEST(assimp_scene, ac3d_loc_moves_lines_with_polygons)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_ac3d_lines",
        "AC3Db\n"
        "MATERIAL \"mat\" rgb 1 1 1 amb 0.2 0.2 0.2 emis 0 0 0 spec 0 0 0 shi 0 trans 0\n"
        "OBJECT world\n"
        "kids 1\n"
        "OBJECT poly\n"
        "name \"placed\"\n"
        "loc 5 0 0\n"
        "numvert 3\n"
        "0 0 0\n"
        "1 0 0\n"
        "0 1 0\n"
        "numsurf 2\n"
        "SURF 0x10\n"
        "mat 0\n"
        "refs 3\n"
        "0 0 0\n"
        "1 0 0\n"
        "2 0 0\n"
        "SURF 0x12\n"
        "mat 0\n"
        "refs 2\n"
        "0 0 0\n"
        "1 0 0\n"
        "kids 0\n",
        ".ac"
    );

    ASSERT_EQ(scene.nodes.size(), size_t{ 2 });
    const scene::Node &placed = scene.nodes[1];
    ASSERT_TRUE(placed.mesh != scene::NONE);
    const scene::Mesh &mesh = scene.meshes[placed.mesh];
    ASSERT_NEAR(mesh.origin.x, -5.0, 0.0);
    bool saw_lines = false;
    for (const scene::Primitive &primitive : mesh.primitives)
    {
        saw_lines = saw_lines || primitive.topology == scene::Topology::Lines;
        for (const vec3 &position : primitive.vertices.positions)
        {
            ASSERT_TRUE(position.x >= 5.0f && position.x <= 6.0f);
        }
    }
    ASSERT_TRUE(saw_lines);
}

TEST(assimp_scene, ac3d_y_up_stays_up)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_ac3d_yup", kAc3dYUpTriangle, ".ac3d");

    ASSERT_EQ(scene.source.up, scene::Axis::PosY);
    ASSERT_FALSE(scene.nodes[0].local.matrix.has_value());
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.x, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.y, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.z, 0.0, 0.0);
    ASSERT_NEAR(scene.nodes[0].local.trs.rotation.w, 1.0, 0.0);

    const scene::Primitive &primitive = only_primitive(scene);
    float highest = 0.0f;
    for (const vec3 &position : primitive.vertices.positions)
    {
        highest = std::max(highest, position.y);
        ASSERT_NEAR(position.z, 0.0f, 0.0f);
    }
    ASSERT_NEAR(highest, 2.0f, 1e-6f);
}

// AC3D places an object at loc after its rotation, T(loc) R, and its children in that frame.
// Assimp adds loc to the vertices and keeps only R on the node, so the turned object swings
// about its parent's origin and the child loses loc. The scene gives the node loc back and
// the mesh an origin that cancels the baked offset.
TEST(assimp_scene, ac3d_loc_applies_after_rot)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_ac3d_loc",
        "AC3Db\n"
        "MATERIAL \"mat\" rgb 1 1 1 amb 0.2 0.2 0.2 emis 0 0 0 spec 0 0 0 shi 0 trans 0\n"
        "OBJECT world\n"
        "kids 1\n"
        "OBJECT poly\n"
        "name \"turned\"\n"
        "rot 0 -1 0 1 0 0 0 0 1\n"
        "loc 5 0 0\n"
        "numvert 3\n"
        "0 0 0\n"
        "1 0 0\n"
        "0 1 0\n"
        "numsurf 1\n"
        "SURF 0x10\n"
        "mat 0\n"
        "refs 3\n"
        "0 0 0\n"
        "1 0 0\n"
        "2 0 0\n"
        "kids 1\n"
        "OBJECT group\n"
        "name \"child\"\n"
        "loc 0 2 0\n"
        "kids 0\n",
        ".ac"
    );

    ASSERT_EQ(scene.nodes.size(), size_t{ 3 });
    const scene::Node &turned = scene.nodes[1];
    ASSERT_TRUE(turned.name == "turned");
    ASSERT_FALSE(turned.local.matrix.has_value());
    ASSERT_NEAR(turned.local.trs.translation.x, 5.0, 0.0);
    ASSERT_NEAR(turned.local.trs.translation.y, 0.0, 0.0);
    ASSERT_NEAR(turned.local.trs.translation.z, 0.0, 0.0);
    ASSERT_TRUE(turned.mesh != scene::NONE);
    const scene::Mesh &mesh = scene.meshes[turned.mesh];
    ASSERT_NEAR(mesh.origin.x, -5.0, 0.0);
    // The stored corners are Assimp's v + loc; with the origin they are the authored v.
    for (const vec3 &position : mesh.primitives[0].vertices.positions)
    {
        ASSERT_TRUE(position.x >= 5.0f && position.x <= 6.0f);
    }
    ASSERT_TRUE(scene.nodes[2].name == "child");
    ASSERT_EQ(scene.nodes[2].parent, uint32_t{ 1 });
    ASSERT_NEAR(scene.nodes[2].local.trs.translation.y, 2.0, 0.0);
}

// Without the check the error named a node translation or a vertex Assimp moved by loc, and
// a group's loc reaches only its node. Assimp reads loc as float, so 1e39 becomes inf there.
// An unnamed object is counted in file order from the world.
TEST(assimp_scene, ac3d_unusable_loc_names_the_object)
{
    const struct
    {
        const char *name;
        const char *loc;
        const char *error;
    } cases[] = {
        { "name \"placed\"\n", "nan 0 0", "AC3D object 'placed' loc is not finite" },
        { "name \"placed\"\n", "0 inf 0", "AC3D object 'placed' loc is not finite" },
        { "name \"placed\"\n", "0 0 1e39", "AC3D object 'placed' loc is past float range" },
        { "name \"placed\"\n", "0 0 1e400", "AC3D object 'placed' loc is past float range" },
        { "", "1e39 0 0", "AC3D object 1 loc is past float range" },
    };
    const std::string triangle =
        "numvert 3\n0 0 0\n1 0 0\n0 1 0\nnumsurf 1\nSURF 0x10\nmat 0\nrefs 3\n0 0 0\n1 0 0\n2 0 0\nkids 0\n";
    for (const bool group : { false, true })
    {
        for (const auto &c : cases)
        {
            // The group holds the polygon as a child, so its loc reaches no vertex.
            const std::string body =
                group ? std::string("OBJECT group\n") + c.name + "loc " + c.loc + "\nkids 1\nOBJECT poly\n" + triangle
                      : std::string("OBJECT poly\n") + c.name + "loc " + c.loc + "\n" + triangle;
            const TempModel file(
                "rasterminal_assimp_ac3d_bad_loc.ac",
                "AC3Db\n"
                "MATERIAL \"mat\" rgb 1 1 1 amb 0.2 0.2 0.2 emis 0 0 0 spec 0 0 0 shi 0 trans 0\n"
                "OBJECT world\n"
                "kids 1\n" +
                    body
            );
            const importer::ImportResult result = import_path(file.path());
            ASSERT_FALSE(result.ok);
            ASSERT_TRUE(result.error == c.error);
        }
    }
}

TEST(assimp_scene, normals_all_or_none)
{
    std::string not_finite = kXZeroNormal;
    const std::string zero_row = "      0;0;0;,";
    ASSERT_TRUE(not_finite.find(zero_row) != std::string::npos);
    not_finite.replace(not_finite.find(zero_row), zero_row.size(), "      0;nan;0;,");
    for (const auto &[contents, note] :
         { std::pair<std::string, std::string>{ kXZeroNormal, "Assimp mesh 'Root' normal 1 is zero" },
           std::pair<std::string, std::string>{ not_finite, "Assimp mesh 'Root' normal 1 is not finite" } })
    {
        const TempModel file("rasterminal_assimp_zero_normal.x", contents);
        const importer::ImportResult result = import_path(file.path());
        ASSERT_TRUE(result.ok);
        const scene::Primitive &primitive = only_primitive(result.scene);
        ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
        ASSERT_TRUE(primitive.vertices.normals.empty());
        ASSERT_TRUE(primitive.vertices.tangents.empty());
        ASSERT_TRUE(has_note(result, note + ", so the mesh's normals are generated"));
    }
}

// 3DS splits a mesh per material under one name, which repeated the note once per part, and
// the renderer generates normals for triangles only, so lines lose theirs.
TEST(assimp_scene, unusable_normal_note_once_per_mesh_name)
{
    const auto make = [](unsigned int type)
    {
        auto mesh = std::make_unique<aiMesh>();
        mesh->mName = aiString("Split");
        mesh->mPrimitiveTypes = type;
        const unsigned int corners = type == aiPrimitiveType_TRIANGLE ? 3 : 2;
        mesh->mNumVertices = corners;
        mesh->mVertices = new aiVector3D[corners];
        mesh->mNormals = new aiVector3D[corners]{};
        mesh->mNumFaces = 1;
        mesh->mFaces = new aiFace[1];
        mesh->mFaces[0].mNumIndices = corners;
        mesh->mFaces[0].mIndices = new unsigned int[corners];
        for (unsigned int i = 0; i < corners; i++)
        {
            mesh->mVertices[i] = aiVector3D(static_cast<float>(i == 1), static_cast<float>(i == 2), 0.0f);
            mesh->mFaces[0].mIndices[i] = i;
        }
        return mesh;
    };
    const auto note_count = [](const importer::ImportContext &ctx, const std::string &note)
    {
        const std::vector<std::string> &messages = ctx.diagnostics.messages();
        return std::count(messages.begin(), messages.end(), note);
    };
    {
        importer::ImportContext ctx;
        std::unordered_set<std::string> noted;
        for (int part = 0; part < 2; part++)
        {
            scene::Primitive primitive;
            ASSERT_TRUE(importer::assimp::read_primitive(
                *make(aiPrimitiveType_TRIANGLE), 0, importer::assimp::GeometryFixes{}, noted, ctx, primitive
            ));
            ASSERT_TRUE(primitive.vertices.normals.empty());
        }
        ASSERT_EQ(note_count(ctx, "Assimp mesh 'Split' normal 0 is zero, so the mesh's normals are generated"), 1);
    }
    importer::ImportContext ctx;
    std::unordered_set<std::string> noted;
    scene::Primitive primitive;
    ASSERT_TRUE(importer::assimp::read_primitive(
        *make(aiPrimitiveType_LINE), 0, importer::assimp::GeometryFixes{}, noted, ctx, primitive
    ));
    ASSERT_EQ(note_count(ctx, "Assimp mesh 'Split' normal 0 is zero, so the mesh's normals are dropped"), 1);
}

TEST(assimp_scene, precheck_reason_is_the_error)
{
    const TempModel file("rasterminal_assimp_oversized.off", "OFF\n999999999 1 0\n");
    const importer::ImportResult result = import_path(file.path());
    ASSERT_FALSE(result.ok);
    const std::string expected = "declared vertex or face count in '" + file.path() + "' exceeds the file size";
    ASSERT_TRUE(result.error == expected);
}

// A .zae archive is checked for the document Assimp would read from it, and only that one.
TEST(assimp_scene, collada_archive_depth)
{
    std::string deep = R"(<?xml version="1.0"?><COLLADA version="1.4.1"><library_visual_scenes><visual_scene id="s">)";
    for (size_t i = 0; i < 2048; i++)
    {
        deep += "<node>";
    }
    for (size_t i = 0; i < 2048; i++)
    {
        deep += "</node>";
    }
    deep += "</visual_scene></library_visual_scenes></COLLADA>";
    const std::string model = collada_model("1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1");
    const auto import_archive = [](const char *name, const std::vector<std::pair<std::string, std::string>> &entries)
    {
        const TempModel file(name, zip_archive(entries, true));
        importer::ImportResult result = import_path(file.path());
        return std::pair{ file.path(), std::move(result) };
    };
    const auto too_deep = [](const std::string &path)
    { return "Collada node hierarchy in '" + path + "' is 2049 levels deep, past the supported maximum of 2048"; };

    // Assimp reads the manifest's document, its name trimmed and simplified as the archive keys it.
    const auto [named, named_result] = import_archive(
        "rasterminal_assimp_deep_manifest.zae",
        { { "manifest.xml", "<dae_root> file://./x/sub/../deep.dae </dae_root>" },
          { "model.dae", model },
          { "x/sub/deep.dae", model },
          { "x/deep.dae", deep } }
    );
    ASSERT_FALSE(named_result.ok);
    ASSERT_TRUE(named_result.error == too_deep(named));
    // Without a manifest it reads the first .dae entry by name, whatever the case of its extension.
    const auto [first, first_result] =
        import_archive("rasterminal_assimp_deep_first.zae", { { "b.dae", model }, { "a.DAE", deep } });
    ASSERT_FALSE(first_result.ok);
    ASSERT_TRUE(first_result.error == too_deep(first));
    const auto [later, later_result] =
        import_archive("rasterminal_assimp_deep_later.zae", { { "c.dae", deep }, { "b.dae", model } });
    ASSERT_TRUE(later_result.ok);
    // Assimp dereferences a null node for a manifest without <dae_root>.
    const auto [rootless, rootless_result] = import_archive(
        "rasterminal_assimp_rootless.zae", { { "manifest.xml", "<manifest/>" }, { "model.dae", model } }
    );
    ASSERT_FALSE(rootless_result.ok);
    ASSERT_TRUE(rootless_result.error == "the manifest in '" + rootless + "' names no <dae_root> document");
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

TEST(assimp_scene, collada_phong)
{
    const TempModel image("rasterminal_assimp_phong.png", "");
    std::vector<ColladaMaterial> materials(2);
    materials[0].name = "colored";
    materials[0].body = R"(<emission><color>0.2 0.3 0.4 1</color></emission>)"
                        R"(<diffuse><color>0.2 0.4 0.6 1</color></diffuse>)";
    materials[1].name = "textured";
    materials[1].image_file = "rasterminal_assimp_phong.png";
    materials[1].body = R"(<diffuse><texture texture="%TEXTURE%" texcoord="UVSET2"/>)"
                        R"(<technique profile="MAYA"><wrapU>0</wrapU><wrapV>1</wrapV><mirrorV>1</mirrorV></technique>)"
                        R"(</diffuse>)";

    const scene::Scene scene = import_scene_ok("rasterminal_assimp_phong", collada_with_materials(materials), ".dae");
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    ASSERT_EQ(scene.images.size(), size_t{ 1 });
    ASSERT_EQ(scene.textures.size(), size_t{ 1 });
    ASSERT_EQ(scene.samplers.size(), size_t{ 1 });

    ASSERT_TRUE(scene.materials[0].name == "colored");
    ASSERT_EQ(scene.materials[0].model, scene::ShadingModel::Phong);
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::Phong phong = scene.materials[0].phong.value_or(scene::Phong{});
    ASSERT_NEAR(phong.diffuse.x, 0.2f, 1e-6f);
    ASSERT_NEAR(phong.diffuse.y, 0.4f, 1e-6f);
    ASSERT_NEAR(phong.diffuse.z, 0.6f, 1e-6f);
    // Assimp's defaults for the unstated fields do not reach the scene.
    ASSERT_NEAR(phong.ambient.x, 0.0f, 0.0f);
    ASSERT_NEAR(phong.ambient.y, 0.0f, 0.0f);
    ASSERT_NEAR(phong.ambient.z, 0.0f, 0.0f);
    ASSERT_NEAR(phong.specular.x, 0.0f, 0.0f);
    ASSERT_NEAR(phong.specular.y, 0.0f, 0.0f);
    ASSERT_NEAR(phong.specular.z, 0.0f, 0.0f);
    ASSERT_NEAR(phong.shininess, 0.0f, 0.0f);
    ASSERT_NEAR(phong.opacity, 1.0f, 0.0f);
    ASSERT_NEAR(scene.materials[0].base_color.x, 0.2f, 1e-6f);
    ASSERT_NEAR(scene.materials[0].base_color.y, 0.4f, 1e-6f);
    ASSERT_NEAR(scene.materials[0].base_color.z, 0.6f, 1e-6f);
    ASSERT_NEAR(scene.materials[0].base_color.w, 1.0f, 0.0f);
    ASSERT_NEAR(scene.materials[0].emissive.x, 0.2f, 1e-6f);
    ASSERT_NEAR(scene.materials[0].emissive.y, 0.3f, 1e-6f);
    ASSERT_NEAR(scene.materials[0].emissive.z, 0.4f, 1e-6f);
    ASSERT_NEAR(scene.materials[0].emissive_strength, 1.0f, 0.0f);
    ASSERT_NEAR(scene.materials[0].metallic, 0.0f, 0.0f);
    ASSERT_NEAR(scene.materials[0].roughness, 1.0f, 0.0f);
    ASSERT_EQ(scene.materials[0].alpha_mode, scene::AlphaMode::Unspecified);
    ASSERT_FALSE(phong.diffuse_texture.valid());

    ASSERT_TRUE(scene.materials[1].name == "textured");
    ASSERT_TRUE(scene.materials[1].phong.has_value());
    const scene::Phong textured = scene.materials[1].phong.value_or(scene::Phong{});
    const scene::TextureRef &diffuse = textured.diffuse_texture;
    ASSERT_TRUE(diffuse.valid());
    ASSERT_EQ(diffuse.uv_set, uint32_t{ 2 });
    const scene::Sampler &sampler = sampler_of(scene, diffuse);
    ASSERT_EQ(sampler.wrap_s, scene::Wrap::ClampToEdge);
    ASSERT_EQ(sampler.wrap_t, scene::Wrap::MirroredRepeat);
    const scene::Texture &texture = scene.textures[diffuse.texture];
    ASSERT_TRUE(scene.images[texture.image].path == image.path());
    ASSERT_TRUE(scene.images[texture.image].uri == "rasterminal_assimp_phong.png");
}

// The MAYA technique's texture transform reaches the scene as an authored KHR transform.
TEST(assimp_scene, collada_uv_transform_survives_as_authored)
{
    const TempModel image("rasterminal_assimp_trafo.png", "");
    std::vector<ColladaMaterial> materials(2);
    materials[0].name = "scaled";
    materials[0].image_file = "rasterminal_assimp_trafo.png";
    materials[0].body = R"(<diffuse><texture texture="%TEXTURE%" texcoord="UVSET0"/>)"
                        R"(<technique profile="MAYA"><repeatU>2</repeatU><repeatV>3</repeatV>)"
                        R"(<offsetU>0.25</offsetU><offsetV>0.5</offsetV></technique></diffuse>)";
    materials[1].name = "rotated";
    materials[1].image_file = "rasterminal_assimp_trafo.png";
    materials[1].body = R"(<diffuse><texture texture="%TEXTURE%" texcoord="UVSET0"/>)"
                        R"(<technique profile="MAYA"><rotateUV>0.5</rotateUV></technique></diffuse>)";

    const scene::Scene scene = import_scene_ok("rasterminal_assimp_trafo", collada_with_materials(materials), ".dae");
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });

    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::Phong scaled = scene.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(scaled.diffuse_texture.valid());
    ASSERT_TRUE(scaled.diffuse_texture.transform.has_value());
    const scene::UvTransform transform = scaled.diffuse_texture.transform.value_or(scene::UvTransform{});
    ASSERT_NEAR(transform.scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(transform.scale.y, 3.0f, 1e-6f);
    ASSERT_NEAR(transform.offset.x, 0.0f, 1e-6f);
    ASSERT_NEAR(transform.offset.y, -2.5f, 1e-6f);
    ASSERT_NEAR(transform.rotation, 0.0f, 1e-6f);

    ASSERT_TRUE(scene.materials[1].phong.has_value());
    const scene::Phong rotated = scene.materials[1].phong.value_or(scene::Phong{});
    ASSERT_TRUE(rotated.diffuse_texture.valid());
    ASSERT_TRUE(rotated.diffuse_texture.transform.has_value());
    const scene::UvTransform spun = rotated.diffuse_texture.transform.value_or(scene::UvTransform{});
    ASSERT_NEAR(spun.rotation, 0.5f, 1e-5f);
    ASSERT_NEAR(spun.scale.x, 1.0f, 1e-5f);
    ASSERT_NEAR(spun.scale.y, 1.0f, 1e-5f);
}

// Assimp fills an unstated Collada ambient, specular and shininess with 0.1, 0.4 and 10. The
// first effect states exactly those values, the second states none of them.
TEST(assimp_scene, collada_values_equal_to_assimp_defaults_are_kept)
{
    std::vector<ColladaMaterial> materials(2);
    materials[0].name = "stated";
    materials[0].body = "<ambient><color>0.1 0.1 0.1 1</color></ambient>"
                        "<diffuse><color>0.8 0.8 0.8 1</color></diffuse>"
                        "<specular><color>0.4 0.4 0.4 1</color></specular>"
                        "<shininess><float>10</float></shininess>";
    materials[1].name = "unstated";

    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_defaults", collada_with_materials(materials), ".dae");
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });

    ASSERT_TRUE(scene.materials[0].name == "stated");
    const scene::Phong stated = scene.materials[0].phong.value_or(scene::Phong{});
    ASSERT_NEAR(stated.ambient.x, 0.1f, 0.0f);
    ASSERT_NEAR(stated.specular.x, 0.4f, 0.0f);
    ASSERT_NEAR(stated.shininess, 10.0f, 0.0f);

    ASSERT_TRUE(scene.materials[1].name == "unstated");
    const scene::Phong unstated = scene.materials[1].phong.value_or(scene::Phong{});
    const scene::Phong defaults;
    ASSERT_NEAR(unstated.ambient.x, defaults.ambient.x, 0.0f);
    ASSERT_NEAR(unstated.specular.x, defaults.specular.x, 0.0f);
    ASSERT_NEAR(unstated.shininess, defaults.shininess, 0.0f);
}

namespace
{
    // A Collada material whose effect states <transparency>, under A_ONE with an opaque white
    // transparent color, so the opacity is the value itself as the spec reads it.
    ColladaMaterial collada_transparency(const char *name, const char *value)
    {
        ColladaMaterial material;
        material.name = name;
        material.body = std::string("<diffuse><color>0.8 0.8 0.8 1</color></diffuse>"
                                    "<transparent opaque=\"A_ONE\"><color>1 1 1 1</color></transparent>"
                                    "<transparency><float>") +
                        value + "</float></transparency>";
        return material;
    }

    float opacity_of(const scene::Scene &scene, const std::string &name)
    {
        const auto found = std::ranges::find_if(
            scene.materials, [&name](const scene::Material &material) { return material.name == name; }
        );
        return found != scene.materials.end() ? found->phong.value_or(scene::Phong{}).opacity : -1.0f;
    }
} // namespace

// Older exporters (Blender's Illusoft plugin, FBX COLLADA) write opacity where Collada means
// transparency, so their opaque materials state 0. When most effects state it near 0 the
// file reads as that convention, as OpenSceneGraph decides: the solids stay opaque and the
// window written as 0.4 is 0.6 opaque.
TEST(assimp_scene, collada_transparency_written_as_opacity_is_turned_around)
{
    const std::vector<ColladaMaterial> materials = { collada_transparency("wall", "0"),
                                                     collada_transparency("roof", "0.0"),
                                                     collada_transparency("window", "0.4") };
    const TempModel file("rasterminal_assimp_inverted.dae", collada_with_materials(materials));
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_NEAR(opacity_of(result.scene, "wall"), 1.0f, 1e-6f);
    ASSERT_NEAR(opacity_of(result.scene, "roof"), 1.0f, 1e-6f);
    ASSERT_NEAR(opacity_of(result.scene, "window"), 0.6f, 1e-6f);
    ASSERT_TRUE(has_note(
        result,
        "Collada <transparency> read as opacity: most effects state it near 0, as older exporters write an opaque "
        "material"
    ));
}

// Assimp reads Collada from an .xml file too, and the Collada material reading follows the
// content rather than the extension.
TEST(assimp_scene, collada_as_xml_reads_its_materials_as_collada)
{
    const std::vector<ColladaMaterial> materials = { collada_transparency("wall", "0"),
                                                     collada_transparency("roof", "0.0"),
                                                     collada_transparency("window", "0.4") };
    const TempModel file("rasterminal_assimp_inverted.xml", collada_with_materials(materials));
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);
    ASSERT_NEAR(opacity_of(result.scene, "wall"), 1.0f, 1e-6f);
    ASSERT_NEAR(opacity_of(result.scene, "window"), 0.6f, 1e-6f);
}

// A file that states its opaque materials as 1 follows the spec, and a translucent one keeps
// its value. The FBX exporter in a comma locale writes "0,25", which Assimp reads as 0.
TEST(assimp_scene, collada_transparency_follows_the_spec_and_reads_decimal_commas)
{
    const std::vector<ColladaMaterial> materials = { collada_transparency("solid", "1"),
                                                     collada_transparency("tinted", "0,25") };
    const TempModel file("rasterminal_assimp_spec_transparency.dae", collada_with_materials(materials));
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_NEAR(opacity_of(result.scene, "solid"), 1.0f, 1e-6f);
    ASSERT_NEAR(opacity_of(result.scene, "tinted"), 0.25f, 1e-6f);
    ASSERT_TRUE(has_note(result, "Collada effect values written with a decimal comma, read as a decimal point"));
}

// A <transparent> texture gives the transparent color per texel. A_ONE reads its alpha and
// RGB_ONE its luminance, weighed by <transparency>; Assimp weighs a white stand-in instead, which
// RGB_ZERO turns into opacity 0. The _ZERO modes need 1 - transparency x texel, which an opacity
// map cannot hold.
TEST(assimp_scene, collada_transparent_texture_weighs_opacity_per_texel)
{
    const TempModel image("rasterminal_assimp_transparent.png", "");
    std::vector<ColladaMaterial> materials(3);
    const char *const modes[] = { "A_ONE", "RGB_ONE", "RGB_ZERO" };
    for (size_t i = 0; i < materials.size(); i++)
    {
        materials[i].name = modes[i];
        materials[i].image_file = "rasterminal_assimp_transparent.png";
        materials[i].body = std::string("<transparent opaque=\"") + modes[i] +
                            R"("><texture texture="%TEXTURE%" texcoord="UVSET0"/></transparent>)";
    }
    materials[0].body += "<transparency><float>0.5</float></transparency>";
    const TempModel file("rasterminal_assimp_transparent.dae", collada_with_materials(materials));
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.scene.materials.size(), size_t{ 3 });

    const scene::Material &alpha = result.scene.materials[0];
    ASSERT_NEAR(opacity_of(result.scene, "A_ONE"), 0.5f, 1e-6f);
    ASSERT_TRUE(alpha.opacity_texture.valid());
    ASSERT_EQ(alpha.opacity_texture.channel, scene::Channel::A);

    const scene::Material &rgb = result.scene.materials[1];
    ASSERT_NEAR(opacity_of(result.scene, "RGB_ONE"), 1.0f, 1e-6f);
    ASSERT_TRUE(rgb.opacity_texture.valid());
    ASSERT_EQ(rgb.opacity_texture.channel, scene::Channel::Default);

    ASSERT_NEAR(opacity_of(result.scene, "RGB_ZERO"), 1.0f, 1e-6f);
    ASSERT_FALSE(result.scene.materials[2].opacity_texture.valid());
    ASSERT_TRUE(has_note(
        result,
        "material 'RGB_ZERO': Collada <transparent opaque=\"RGB_ZERO\"> texture cannot be stored as an opacity map, "
        "dropped"
    ));
}

// A Collada <constant> effect draws its emission unlit. Assimp marks it unshaded but keeps its
// 0.6 default diffuse, which the unlit material would show. The emission's texture becomes the
// unlit color's too. A lambert without <diffuse> keeps the scene's default, not Assimp's 0.6.
TEST(assimp_scene, collada_constant_draws_its_emission_unlit)
{
    const TempModel image("rasterminal_assimp_constant.png", "");
    std::vector<ColladaMaterial> materials(3);
    materials[0].name = "glow";
    materials[0].body = "<emission><color>1 0 0 1</color></emission>";
    materials[1].name = "sign";
    materials[1].image_file = "rasterminal_assimp_constant.png";
    materials[1].body = R"(<emission><texture texture="%TEXTURE%" texcoord="UVSET0"/></emission>)";
    materials[2].name = "plain";
    materials[2].body = "<ambient><color>0.2 0.2 0.2 1</color></ambient>";
    std::string collada = collada_with_materials(materials);
    for (const char *body : { "<emission><color>1 0 0 1</color></emission>", "<emission><texture" })
    {
        const size_t at = collada.find(body);
        ASSERT_TRUE(at != std::string::npos);
        const size_t open = collada.rfind("<phong>", at);
        const size_t close = collada.find("</phong>", at);
        collada.replace(close, 8, "</constant>");
        collada.replace(open, 7, "<constant>");
    }
    const std::string plain = "<phong><ambient><color>0.2 0.2 0.2 1</color></ambient></phong>";
    collada.replace(
        collada.find(plain), plain.size(), "<lambert><ambient><color>0.2 0.2 0.2 1</color></ambient></lambert>"
    );
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_constant", collada, ".dae");
    ASSERT_EQ(scene.materials.size(), size_t{ 3 });

    const scene::Material &glow = scene.materials[0];
    ASSERT_EQ(glow.model, scene::ShadingModel::Unlit);
    ASSERT_NEAR(glow.base_color.x, 1.0f, 0.0f);
    ASSERT_NEAR(glow.base_color.y, 0.0f, 0.0f);
    ASSERT_NEAR(glow.base_color.z, 0.0f, 0.0f);
    ASSERT_NEAR(glow.emissive.x, 0.0f, 0.0f);

    const scene::Material &sign = scene.materials[1];
    ASSERT_EQ(sign.model, scene::ShadingModel::Unlit);
    ASSERT_TRUE(sign.base_color_texture.valid());
    ASSERT_FALSE(sign.emissive_texture.valid());
    ASSERT_NEAR(sign.base_color.x, 1.0f, 0.0f);

    const scene::Material &plain_material = scene.materials[2];
    ASSERT_EQ(plain_material.model, scene::ShadingModel::Phong);
    ASSERT_NEAR(plain_material.phong.value_or(scene::Phong{}).diffuse.x, scene::Phong{}.diffuse.x, 0.0f);
}

// The Collada sampler's default transform is the identity, which no reference carries.
TEST(assimp_scene, identity_uv_transform_is_not_stored)
{
    const TempModel image("rasterminal_assimp_identity.png", "");
    std::vector<ColladaMaterial> materials(1);
    materials[0].name = "plain";
    materials[0].image_file = "rasterminal_assimp_identity.png";
    materials[0].body = R"(<diffuse><texture texture="%TEXTURE%" texcoord="UVSET0"/></diffuse>)";

    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_identity", collada_with_materials(materials), ".dae");
    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    const scene::Phong phong = scene.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    ASSERT_FALSE(phong.diffuse_texture.transform.has_value());
}

TEST(assimp_scene, collada_bump_to_bump_slot)
{
    const TempModel image("rasterminal_assimp_bump.png", "");
    std::vector<ColladaMaterial> materials(1);
    materials[0].name = "bumped";
    materials[0].image_file = "rasterminal_assimp_bump.png";
    materials[0].body = R"(<diffuse><color>0.5 0.5 0.5 1</color></diffuse>)"
                        R"(<bump><texture texture="%TEXTURE%" texcoord="UVSET0"/></bump>)";

    const scene::Scene scene = import_scene_ok("rasterminal_assimp_bump", collada_with_materials(materials), ".dae");
    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    ASSERT_EQ(scene.textures.size(), size_t{ 1 });
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::Phong phong = scene.materials[0].phong.value_or(scene::Phong{});
    const scene::TextureRef &bump = scene.materials[0].bump_texture;
    ASSERT_TRUE(bump.valid());
    ASSERT_FALSE(scene.materials[0].normal_texture.valid());
    const scene::Texture &texture = scene.textures[bump.texture];
    ASSERT_TRUE(scene.images[texture.image].path == image.path());
}

TEST(assimp_scene, amf_raw_embedded_texture)
{
    scene::Scene scene = import_scene_ok("rasterminal_assimp_amf_texture", kAmfTexturedTriangle, ".amf");
    ASSERT_EQ(scene.images.size(), size_t{ 1 });
    const scene::Image &image = scene.images[0];
    ASSERT_EQ(image.format, scene::PixelFormat::RGBA8);
    ASSERT_EQ(image.source_channels, scene::SourceChannels::RGB);
    ASSERT_TRUE(image.bytes.empty());
    ASSERT_EQ(image.levels.size(), size_t{ 1 });
    ASSERT_EQ(image.levels[0].width, uint32_t{ 1 });
    ASSERT_EQ(image.levels[0].height, uint32_t{ 1 });
    ASSERT_EQ(image.levels[0].pixels.size(), size_t{ 4 });
    ASSERT_EQ(image.levels[0].pixels[0], uint8_t{ 255 });
    ASSERT_EQ(image.levels[0].pixels[1], uint8_t{ 128 });
    ASSERT_EQ(image.levels[0].pixels[2], uint8_t{ 0 });
    ASSERT_EQ(image.levels[0].pixels[3], uint8_t{ 255 });

    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::Phong phong = scene.materials[0].phong.value_or(scene::Phong{});
    const scene::TextureRef &diffuse = phong.diffuse_texture;
    ASSERT_TRUE(diffuse.valid());
    ASSERT_EQ(sampler_of(scene, diffuse).wrap_s, scene::Wrap::ClampToEdge);
    ASSERT_EQ(sampler_of(scene, diffuse).wrap_t, scene::Wrap::ClampToEdge);

    // The loader filled the levels, so decoding must leave them as they are.
    importer::Diagnostics diagnostics;
    importer::decode_images(scene, nullptr, diagnostics);
    ASSERT_EQ(scene.images[0].source_channels, scene::SourceChannels::RGB);
    ASSERT_EQ(scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_EQ(scene.images[0].levels[0].pixels[1], uint8_t{ 128 });
}

TEST(assimp_scene, no_uvs_no_textures)
{
    std::vector<ColladaMaterial> materials(1);
    materials[0].name = "textured";
    materials[0].image_file = "unused.png";
    materials[0].body = R"(<diffuse><texture texture="%TEXTURE%" texcoord="UVSET0"/></diffuse>)";
    materials[0].uvs = false;

    const scene::Scene scene = import_scene_ok("rasterminal_assimp_no_uvs", collada_with_materials(materials), ".dae");
    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::Phong phong = scene.materials[0].phong.value_or(scene::Phong{});
    ASSERT_FALSE(phong.diffuse_texture.valid());
    ASSERT_FALSE(scene.materials[0].base_color_texture.valid());
    ASSERT_TRUE(scene.textures.empty());
    ASSERT_TRUE(scene.images.empty());
}

// The OFF importer's single unnamed material is a template: the mesh has no material and
// the template itself is not emitted.
TEST(assimp_scene, off_template_material_is_not_emitted)
{
    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_off_template", "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n", ".off");
    ASSERT_TRUE(scene.materials.empty());
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.material, scene::NONE);
}

// The ScenePreprocessor's material is recognized by its exact contents and maps to NONE; a
// material that merely shares its name is authored and stays.
TEST(assimp_scene, default_material_templates_map_to_none)
{
    aiScene invented;
    invented.mNumMaterials = 1;
    invented.mMaterials = new aiMaterial *[1];
    invented.mMaterials[0] = new aiMaterial();
    const aiString template_name("DefaultMaterial");
    const aiColor3D gray(0.6f, 0.6f, 0.6f);
    invented.mMaterials[0]->AddProperty(&gray, 1, AI_MATKEY_COLOR_DIFFUSE);
    invented.mMaterials[0]->AddProperty(&template_name, AI_MATKEY_NAME);

    importer::ImportContext ctx;
    scene::Scene out;
    const std::vector<uint32_t> invented_map =
        importer::assimp::read_materials(invented, ".dae", true, ctx, out).by_material;
    ASSERT_TRUE(out.materials.empty());
    ASSERT_EQ(invented_map.size(), size_t{ 1 });
    ASSERT_EQ(invented_map[0], scene::NONE);

    aiScene authored;
    authored.mNumMaterials = 1;
    authored.mMaterials = new aiMaterial *[1];
    authored.mMaterials[0] = new aiMaterial();
    const aiColor3D red(1.0f, 0.0f, 0.0f);
    const float shininess = 20.0f;
    authored.mMaterials[0]->AddProperty(&red, 1, AI_MATKEY_COLOR_DIFFUSE);
    authored.mMaterials[0]->AddProperty(&shininess, 1, AI_MATKEY_SHININESS);
    authored.mMaterials[0]->AddProperty(&template_name, AI_MATKEY_NAME);

    scene::Scene kept;
    const std::vector<uint32_t> authored_map =
        importer::assimp::read_materials(authored, ".x", false, ctx, kept).by_material;
    ASSERT_EQ(kept.materials.size(), size_t{ 1 });
    ASSERT_EQ(authored_map[0], uint32_t{ 0 });
    ASSERT_NEAR(kept.materials[0].phong.value_or(scene::Phong{}).diffuse.x, 1.0f, 1e-6f);
}

// Phong keys with scene fields arrive as authored: the strength is not folded into the
// specular color, and the bake applies the renderer's fallbacks.
TEST(assimp_scene, phong_keys_are_read_as_authored)
{
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    aiMaterial &material = *(source.mMaterials[0] = new aiMaterial());
    const aiColor3D white(1.0f, 1.0f, 1.0f);
    material.AddProperty(&white, 1, AI_MATKEY_COLOR_SPECULAR);
    const float strength = 2.0f;
    material.AddProperty(&strength, 1, AI_MATKEY_SHININESS_STRENGTH);
    const aiColor3D transparent(0.25f, 0.5f, 0.75f);
    material.AddProperty(&transparent, 1, AI_MATKEY_COLOR_TRANSPARENT);
    const aiColor3D reflective(0.5f, 0.25f, 0.125f);
    material.AddProperty(&reflective, 1, AI_MATKEY_COLOR_REFLECTIVE);
    const float reflectivity = 0.3f;
    material.AddProperty(&reflectivity, 1, AI_MATKEY_REFLECTIVITY);
    const float ior = 1.33f;
    material.AddProperty(&ior, 1, AI_MATKEY_REFRACTI);
    const aiString height("height.png");
    material.AddProperty(&height, AI_MATKEY_TEXTURE_HEIGHT(0));
    const float bump = 4.0f;
    material.AddProperty(&bump, 1, AI_MATKEY_BUMPSCALING);
    source.mNumMeshes = 1;
    source.mMeshes = new aiMesh *[1];
    source.mMeshes[0] = new aiMesh();
    source.mMeshes[0]->mNumVertices = 1;
    source.mMeshes[0]->mTextureCoords[0] = new aiVector3D[1];

    importer::ImportContext ctx;
    scene::Scene out;
    (void)importer::assimp::read_materials(source, ".3ds", false, ctx, out);

    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    const scene::Phong phong = out.materials[0].phong.value_or(scene::Phong{});
    ASSERT_NEAR(phong.specular.x, 1.0f, 0.0f);
    ASSERT_NEAR(phong.shininess_strength, 2.0f, 0.0f);
    ASSERT_NEAR(phong.transmission_filter.y, 0.5f, 0.0f);
    ASSERT_NEAR(phong.reflective.x, 0.5f, 0.0f);
    ASSERT_NEAR(phong.reflectivity, 0.3f, 0.0f);
    ASSERT_TRUE(phong.optical_density.has_value());
    ASSERT_NEAR(phong.optical_density.value_or(0.0f), 1.33f, 0.0f);
    ASSERT_NEAR(out.materials[0].ior, 1.33f, 0.0f);
    ASSERT_TRUE(out.materials[0].bump_texture.valid());
    ASSERT_NEAR(out.materials[0].bump_texture.scale, 4.0f, 0.0f);
}

// TWOSIDED states sidedness either way; a material without it states none. REFRACTI is
// optional too.
TEST(assimp_scene, twosided_and_refracti_are_stated_only_when_present)
{
    aiScene source;
    source.mNumMaterials = 3;
    source.mMaterials = new aiMaterial *[3];
    for (unsigned int i = 0; i < 3; i++)
    {
        source.mMaterials[i] = new aiMaterial();
    }
    const int two_sided = 1;
    source.mMaterials[0]->AddProperty(&two_sided, 1, AI_MATKEY_TWOSIDED);
    const int one_sided = 0;
    source.mMaterials[1]->AddProperty(&one_sided, 1, AI_MATKEY_TWOSIDED);
    const aiColor3D white(1.0f, 1.0f, 1.0f);
    source.mMaterials[2]->AddProperty(&white, 1, AI_MATKEY_COLOR_DIFFUSE);

    importer::ImportContext ctx;
    scene::Scene out;
    (void)importer::assimp::read_materials(source, ".3ds", false, ctx, out);

    ASSERT_EQ(out.materials.size(), size_t{ 3 });
    ASSERT_EQ(out.materials[0].sidedness, scene::Sidedness::Double);
    ASSERT_EQ(out.materials[1].sidedness, scene::Sidedness::Single);
    ASSERT_EQ(out.materials[2].sidedness, scene::Sidedness::Unstated);
    ASSERT_TRUE(out.materials[2].phong.has_value());
    ASSERT_FALSE(out.materials[2].phong.value_or(scene::Phong{}).optical_density.has_value());
    ASSERT_NEAR(out.materials[2].ior, 1.5f, 0.0f);
}

// Only glTF can author ior 0; an Assimp zero means unset.
TEST(assimp_scene, zero_refracti_leaves_the_ior_unset)
{
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    const float ior = 0.0f;
    source.mMaterials[0]->AddProperty(&ior, 1, AI_MATKEY_REFRACTI);

    importer::ImportContext ctx;
    scene::Scene out;
    (void)importer::assimp::read_materials(source, ".3ds", false, ctx, out);

    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    ASSERT_NEAR(out.materials[0].ior, 1.5f, 0.0f);
}

// An LWO-style layer: half strength, added, inverted and untiled, none of which a scene texture
// holds. Its material also pairs a normal map with a height map, as Doom 3's MD5 materials do.
TEST(assimp_scene, texture_state_the_scene_drops_is_noted)
{
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    aiMaterial &material = *source.mMaterials[0];
    const aiString diffuse("layer.png");
    material.AddProperty(&diffuse, AI_MATKEY_TEXTURE_DIFFUSE(0));
    const float blend = 0.5f;
    material.AddProperty(&blend, 1, AI_MATKEY_TEXBLEND_DIFFUSE(0));
    const int operation = aiTextureOp_Add;
    material.AddProperty(&operation, 1, AI_MATKEY_TEXOP_DIFFUSE(0));
    const int flags = aiTextureFlags_Invert;
    material.AddProperty(&flags, 1, AI_MATKEY_TEXFLAGS_DIFFUSE(0));
    const int decal = aiTextureMapMode_Decal;
    material.AddProperty(&decal, 1, AI_MATKEY_MAPPINGMODE_U_DIFFUSE(0));
    const aiString normal("normal.png");
    material.AddProperty(&normal, AI_MATKEY_TEXTURE_NORMALS(0));
    const aiString height("height.png");
    material.AddProperty(&height, AI_MATKEY_TEXTURE_HEIGHT(0));
    source.mNumMeshes = 1;
    source.mMeshes = new aiMesh *[1];
    source.mMeshes[0] = new aiMesh();
    source.mMeshes[0]->mNumVertices = 1;
    source.mMeshes[0]->mTextureCoords[0] = new aiVector3D[1];

    importer::ImportResult result;
    importer::ImportContext ctx;
    scene::Scene out;
    (void)importer::assimp::read_materials(source, ".lwo", false, ctx, out);
    result.diagnostics = ctx.diagnostics;

    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    ASSERT_TRUE(out.materials[0].normal_texture.valid());
    ASSERT_TRUE(out.materials[0].bump_texture.valid());
    ASSERT_TRUE(has_note(result, "texture 'layer.png': blend factor 0.5 dropped, applied at full strength"));
    ASSERT_TRUE(has_note(result, "texture 'layer.png': add blending read as multiply"));
    ASSERT_TRUE(has_note(result, "texture 'layer.png': inversion dropped"));
    ASSERT_TRUE(has_note(result, "texture 'layer.png': decal mapping read as clamped to the edge"));
}

// A 3ds Max diffuse map at full amount replaces the color, a DirectX texture modulates it, and
// a file that states no color shows the texture as it is. A half-amount map blends, which the
// scene cannot carry, so the color stays.
TEST(assimp_scene, diffuse_factor_beside_a_texture_follows_the_format)
{
    struct Case
    {
        const char *extension;
        bool colored;
        float blend; // 1: no blend key
        float expected;
    };
    for (const Case &entry : { Case{ ".3ds", true, 1.0f, 1.0f }, Case{ ".mdl", false, 1.0f, 1.0f },
                               Case{ ".x", true, 1.0f, 0.5f }, Case{ ".3ds", true, 0.5f, 0.5f } })
    {
        aiScene source;
        source.mNumMaterials = 1;
        source.mMaterials = new aiMaterial *[1];
        source.mMaterials[0] = new aiMaterial();
        aiMaterial &material = *source.mMaterials[0];
        if (entry.colored)
        {
            const aiColor3D gray(0.5f, 0.5f, 0.5f);
            material.AddProperty(&gray, 1, AI_MATKEY_COLOR_DIFFUSE);
        }
        const aiString texture("map.png");
        material.AddProperty(&texture, AI_MATKEY_TEXTURE_DIFFUSE(0));
        if (entry.blend != 1.0f)
        {
            material.AddProperty(&entry.blend, 1, AI_MATKEY_TEXBLEND_DIFFUSE(0));
        }
        source.mNumMeshes = 1;
        source.mMeshes = new aiMesh *[1];
        source.mMeshes[0] = new aiMesh();
        source.mMeshes[0]->mNumVertices = 1;
        source.mMeshes[0]->mTextureCoords[0] = new aiVector3D[1];

        importer::ImportContext ctx;
        scene::Scene out;
        (void)importer::assimp::read_materials(source, entry.extension, false, ctx, out);

        ASSERT_EQ(out.materials.size(), size_t{ 1 });
        const scene::Phong phong = out.materials[0].phong.value_or(scene::Phong{});
        ASSERT_TRUE(phong.diffuse_texture.valid());
        ASSERT_NEAR(phong.diffuse.x, entry.expected, 0.0f);
    }
}

// Templates carry no texture, so a textured material is authored whatever its name.
TEST(assimp_scene, textured_default_material_is_kept)
{
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    const aiString name("DefaultMaterial");
    source.mMaterials[0]->AddProperty(&name, AI_MATKEY_NAME);
    const aiString texture("skin.png");
    source.mMaterials[0]->AddProperty(&texture, AI_MATKEY_TEXTURE_DIFFUSE(0));

    importer::ImportContext ctx;
    scene::Scene out;
    const std::vector<uint32_t> material_map =
        importer::assimp::read_materials(source, ".mdl", false, ctx, out).by_material;

    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    ASSERT_EQ(material_map[0], uint32_t{ 0 });
}

// An aiMesh using material 0 with a UV channel at each entry of `channels`.
namespace
{
    aiMesh *mesh_with_uv_channels(std::initializer_list<unsigned int> channels)
    {
        auto *mesh = new aiMesh();
        mesh->mNumVertices = 1;
        mesh->mVertices = new aiVector3D[1];
        for (const unsigned int channel : channels)
        {
            mesh->mTextureCoords[channel] = new aiVector3D[1];
        }
        return mesh;
    }
} // namespace

// The scene compacts absent Assimp channels out of its UV sets, so a material's channel
// number becomes the count of present channels below it.
TEST(assimp_scene, uv_channel_numbers_translate_into_compacted_sets)
{
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    const aiString texture("rast_assimp_absent.png");
    source.mMaterials[0]->AddProperty(&texture, AI_MATKEY_TEXTURE_DIFFUSE(0));
    const unsigned int channel = 2;
    source.mMaterials[0]->AddProperty(&channel, 1, AI_MATKEY_UVWSRC_DIFFUSE(0));
    source.mNumMeshes = 1;
    source.mMeshes = new aiMesh *[1];
    source.mMeshes[0] = mesh_with_uv_channels({ 0, 2 });

    importer::ImportContext ctx;
    scene::Scene out;
    const std::vector<uint32_t> material_map =
        importer::assimp::read_materials(source, ".x", false, ctx, out).by_material;

    ASSERT_EQ(material_map[0], uint32_t{ 0 });
    const scene::Phong phong = out.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    // Channel 2 is the second present channel.
    ASSERT_EQ(phong.diffuse_texture.uv_set, uint32_t{ 1 });
}

// A mesh with UVs only above channel 1 must still open the texture gate.
TEST(assimp_scene, uv_channels_beyond_one_open_the_texture_gate)
{
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    const aiString texture("rast_assimp_absent.png");
    source.mMaterials[0]->AddProperty(&texture, AI_MATKEY_TEXTURE_DIFFUSE(0));
    const unsigned int channel = 2;
    source.mMaterials[0]->AddProperty(&channel, 1, AI_MATKEY_UVWSRC_DIFFUSE(0));
    source.mNumMeshes = 1;
    source.mMeshes = new aiMesh *[1];
    source.mMeshes[0] = mesh_with_uv_channels({ 2 });

    importer::ImportContext ctx;
    scene::Scene out;
    const std::vector<uint32_t> material_map =
        importer::assimp::read_materials(source, ".x", false, ctx, out).by_material;

    ASSERT_EQ(material_map[0], uint32_t{ 0 });
    const scene::Phong phong = out.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    // Channel 2 is the first present channel.
    ASSERT_EQ(phong.diffuse_texture.uv_set, uint32_t{ 0 });
}

// Meshes sharing a material can order their UV channels differently; the first mesh wins.
TEST(assimp_scene, uv_channel_disagreement_follows_the_first_mesh)
{
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    const aiString name("shared");
    source.mMaterials[0]->AddProperty(&name, AI_MATKEY_NAME);
    const aiString texture("rast_assimp_absent.png");
    source.mMaterials[0]->AddProperty(&texture, AI_MATKEY_TEXTURE_DIFFUSE(0));
    const unsigned int channel = 2;
    source.mMaterials[0]->AddProperty(&channel, 1, AI_MATKEY_UVWSRC_DIFFUSE(0));
    source.mNumMeshes = 2;
    source.mMeshes = new aiMesh *[2];
    source.mMeshes[0] = mesh_with_uv_channels({ 0, 2 });
    source.mMeshes[1] = mesh_with_uv_channels({ 0, 1, 2 });

    importer::ImportContext ctx;
    scene::Scene out;
    const std::vector<uint32_t> material_map =
        importer::assimp::read_materials(source, ".x", false, ctx, out).by_material;

    ASSERT_EQ(material_map[0], uint32_t{ 0 });
    const scene::Phong phong = out.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    // The first mesh maps channel 2 to set 1; the second would say 2.
    ASSERT_EQ(phong.diffuse_texture.uv_set, uint32_t{ 1 });
    const std::vector<std::string> &messages = ctx.diagnostics.messages();
    ASSERT_TRUE(
        std::ranges::find(
            messages, "material 'shared': its meshes disagree on UV channel 2, using the first mesh's set"
        ) != messages.end()
    );
}

// The Collada importer keeps TEXCOORD set numbers as channel numbers, gaps included.
TEST(assimp_scene, collada_uv_sets_compact)
{
    const TempModel image("rasterminal_assimp_uvsets.png", "");
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_uvsets", kColladaGappedUvSets, ".dae");

    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 2 });
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::Phong phong = scene.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    // Channel 2 is the second present channel, so it becomes set 1.
    ASSERT_EQ(phong.diffuse_texture.uv_set, uint32_t{ 1 });
}

TEST(assimp_scene, nff_unlit_and_ambient)
{
    const scene::Scene shaded = import_scene_ok("rasterminal_assimp_nff", kNffScalarAmbient, ".nff");
    ASSERT_EQ(shaded.materials.size(), size_t{ 1 });
    ASSERT_EQ(shaded.materials[0].model, scene::ShadingModel::Phong);
    ASSERT_TRUE(shaded.materials[0].phong.has_value());
    const scene::Phong phong = shaded.materials[0].phong.value_or(scene::Phong{});
    ASSERT_NEAR(phong.ambient.x, 0.2f, 1e-6f);
    ASSERT_NEAR(phong.ambient.y, 0.2f, 1e-6f);
    ASSERT_NEAR(phong.ambient.z, 0.2f, 1e-6f);

    const scene::Scene unlit = import_scene_ok("rasterminal_assimp_nff2", kNff2UnlitTriangle, ".enff");
    ASSERT_EQ(unlit.materials.size(), size_t{ 1 });
    ASSERT_EQ(unlit.materials[0].model, scene::ShadingModel::Unlit);
    ASSERT_TRUE(unlit.materials[0].phong.has_value());
}

TEST(assimp_scene, shared_texture_dedupe)
{
    const TempModel image("rasterminal_assimp_shared.png", "");
    std::vector<ColladaMaterial> materials(2);
    for (size_t i = 0; i < materials.size(); i++)
    {
        materials[i].name = "shared" + std::to_string(i);
        materials[i].image_file = "rasterminal_assimp_shared.png";
        materials[i].body = R"(<diffuse><texture texture="%TEXTURE%" texcoord="UVSET0"/></diffuse>)";
    }

    const scene::Scene scene = import_scene_ok("rasterminal_assimp_shared", collada_with_materials(materials), ".dae");
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    ASSERT_EQ(scene.images.size(), size_t{ 1 });
    ASSERT_EQ(scene.textures.size(), size_t{ 1 });
    ASSERT_EQ(scene.samplers.size(), size_t{ 1 });
    ASSERT_TRUE(scene.images[0].path == image.path());
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    ASSERT_TRUE(scene.materials[1].phong.has_value());
    const scene::Phong first_phong = scene.materials[0].phong.value_or(scene::Phong{});
    const scene::Phong second_phong = scene.materials[1].phong.value_or(scene::Phong{});
    const scene::TextureRef &first = first_phong.diffuse_texture;
    const scene::TextureRef &second = second_phong.diffuse_texture;
    ASSERT_TRUE(first.valid());
    ASSERT_TRUE(second.valid());
    ASSERT_EQ(first.texture, second.texture);
    ASSERT_EQ(first.uv_set, second.uv_set);
    ASSERT_EQ(scene.textures[first.texture].image, uint32_t{ 0 });
}

// No Assimp importer this build reads both a NoShading material and a texture, so the scene is
// built by hand: an unlit material must expose its diffuse map in the core slot renderers read.
TEST(assimp_scene, unlit_diffuse_texture_reaches_the_base_color_slot)
{
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    const int no_shading = aiShadingMode_NoShading;
    source.mMaterials[0]->AddProperty(&no_shading, 1, AI_MATKEY_SHADING_MODEL);
    const aiString texture("unlit.png");
    source.mMaterials[0]->AddProperty(&texture, AI_MATKEY_TEXTURE_DIFFUSE(0));
    source.mNumMeshes = 1;
    source.mMeshes = new aiMesh *[1];
    source.mMeshes[0] = new aiMesh();
    source.mMeshes[0]->mNumVertices = 1;
    source.mMeshes[0]->mVertices = new aiVector3D[1];
    source.mMeshes[0]->mTextureCoords[0] = new aiVector3D[1];

    importer::ImportContext ctx;
    scene::Scene out;
    const std::vector<uint32_t> material_map =
        importer::assimp::read_materials(source, ".nff", false, ctx, out).by_material;

    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    const scene::Material &material = out.materials[0];
    ASSERT_TRUE(material.model == scene::ShadingModel::Unlit);
    ASSERT_TRUE(material.base_color_texture.valid());
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_EQ(material.phong->diffuse_texture.texture, material.base_color_texture.texture);
}

// A weight that is not finite fails the import before the influences are sorted by weight.
// Collada drops weights that are not above 0, NaN among them, so infinity stands in.
TEST(assimp_scene, skin_weight_not_finite)
{
    std::string dae = kSkinCollada;
    const std::string weights = "0.3 0.7 1 1";
    dae.replace(dae.find(weights), weights.size(), "inf 0.7 1 1");
    const TempModel file("rasterminal_assimp_skin_inf.dae", dae);
    const importer::ImportResult result = import_path(file.path());
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "skin 'skinmesh': bone 'boneA' has a weight that is not finite");
}

TEST(assimp_scene, skin)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_skin", kSkinCollada, ".dae");

    ASSERT_EQ(scene.nodes.size(), size_t{ 4 });
    ASSERT_TRUE(scene.nodes[0].name == "scene");
    ASSERT_TRUE(scene.nodes[1].name == "boneA");
    ASSERT_TRUE(scene.nodes[2].name == "boneB");
    ASSERT_TRUE(scene.nodes[3].name == "meshnode");

    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    ASSERT_EQ(scene.skins.size(), size_t{ 1 });
    const scene::Skin &skin = scene.skins[0];
    ASSERT_TRUE(skin.name == "skinmesh");
    ASSERT_EQ(skin.method, scene::SkinningMethod::Linear);
    ASSERT_EQ(skin.joints.size(), size_t{ 2 });
    ASSERT_EQ(skin.joints[0], uint32_t{ 1 });
    ASSERT_EQ(skin.joints[1], uint32_t{ 2 });
    ASSERT_EQ(skin.inverse_bind_matrices.size(), size_t{ 2 });
    for (size_t i = 0; i < 16; ++i)
    {
        ASSERT_NEAR(skin.inverse_bind_matrices[0].m[i], scene::dmat4{}.m[i], 0.0);
    }
    // The second inverse bind matrix translates by one on x, column-major.
    ASSERT_NEAR(skin.inverse_bind_matrices[1].m[0], 1.0, 0.0);
    ASSERT_NEAR(skin.inverse_bind_matrices[1].m[12], 1.0, 1e-6);
    ASSERT_NEAR(skin.inverse_bind_matrices[1].m[15], 1.0, 1e-6);

    const scene::Node &mesh_node = scene.nodes[3];
    ASSERT_EQ(mesh_node.mesh, uint32_t{ 0 });
    ASSERT_EQ(mesh_node.skin, uint32_t{ 0 });
    ASSERT_EQ(scene.nodes[1].skin, scene::NONE);

    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.joints.size(), size_t{ 1 });
    const scene::JointSet &set = primitive.vertices.joints[0];
    ASSERT_EQ(set.joints.size(), size_t{ 3 });
    ASSERT_EQ(set.weights.size(), size_t{ 3 });
    // Vertex 0 lists boneA before boneB; the decreasing-weight sort puts boneB first.
    ASSERT_EQ(set.joints[0][0], uint16_t{ 1 });
    ASSERT_EQ(set.joints[0][1], uint16_t{ 0 });
    ASSERT_NEAR(set.weights[0].x, 0.7f, 1e-6f);
    ASSERT_NEAR(set.weights[0].y, 0.3f, 1e-6f);
    ASSERT_NEAR(set.weights[0].z, 0.0f, 1e-6f);
    ASSERT_EQ(set.joints[1][0], uint16_t{ 0 });
    ASSERT_NEAR(set.weights[1].x, 1.0f, 1e-6f);
    ASSERT_NEAR(set.weights[1].y, 0.0f, 1e-6f);
    ASSERT_EQ(set.joints[2][0], uint16_t{ 1 });
    ASSERT_NEAR(set.weights[2].x, 1.0f, 1e-6f);
    ASSERT_NEAR(set.weights[2].y, 0.0f, 1e-6f);
    ASSERT_EQ(skin.skeleton, scene::NONE);
}

// Assimp drops the <skeleton> a controller instance names; the skin keeps it as its root.
TEST(assimp_scene, collada_skeleton_root_reaches_the_skin)
{
    std::string collada = kSkinCollada;
    const std::string controller = R"(<instance_controller url="#skinctrl"/>)";
    collada.replace(
        collada.find(controller), controller.size(),
        R"(<instance_controller url="#skinctrl"><skeleton>#boneA</skeleton></instance_controller>)"
    );
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_skeleton", collada, ".dae");

    ASSERT_EQ(scene.skins.size(), size_t{ 1 });
    ASSERT_TRUE(scene.nodes[1].name == "boneA");
    ASSERT_EQ(scene.skins[0].skeleton, uint32_t{ 1 });
}

// One skin, two instancing nodes: the second names no root, so the first's boneA does not
// stand for both.
TEST(assimp_scene, collada_skeleton_root_needs_every_instance_to_name_it)
{
    std::string collada = kSkinCollada;
    const std::string node = R"(<node id="meshnode" name="MeshNode">
        <instance_controller url="#skinctrl"/>
      </node>)";
    collada.replace(
        collada.find(node), node.size(),
        R"(<node id="meshnode" name="MeshNode">
        <instance_controller url="#skinctrl"><skeleton>#boneA</skeleton></instance_controller>
      </node>
      <node id="othernode"><instance_controller url="#skinctrl"/></node>)"
    );
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_skeleton_unstated", collada, ".dae");

    ASSERT_EQ(scene.skins.size(), size_t{ 1 });
    size_t instances = 0;
    for (const scene::Node &instance : scene.nodes)
    {
        instances += instance.skin == 0 ? 1U : 0U;
    }
    ASSERT_EQ(instances, size_t{ 2 });
    ASSERT_EQ(scene.skins[0].skeleton, scene::NONE);
}

// The node instances two controllers whose boneB binds differ (x + 1 and x + 2), so boneB
// enters the skin twice; boneA's equal binds share one joint.
TEST(assimp_scene, shared_bone_with_different_binds_is_two_joints)
{
    std::string collada = kSkinCollada;
    const auto insert_before = [&collada](const std::string &marker, const std::string &text)
    {
        const size_t at = collada.find(marker);
        ASSERT_TRUE(at != std::string::npos);
        collada.insert(at, text);
    };
    insert_before("</library_geometries>", R"(<geometry id="skinmesh2" name="SkinMesh2">
      <mesh>
        <source id="pos2">
          <float_array id="pos2-array" count="9">0 0 1 1 0 1 0 1 1</float_array>
          <technique_common>
            <accessor source="#pos2-array" count="3" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="vtx2"><input semantic="POSITION" source="#pos2"/></vertices>
        <triangles count="1">
          <input semantic="VERTEX" source="#vtx2" offset="0"/>
          <p>0 1 2</p>
        </triangles>
      </mesh>
    </geometry>
)");
    insert_before("</library_controllers>", R"(<controller id="skinctrl2">
      <skin source="#skinmesh2">
        <bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</bind_shape_matrix>
        <source id="joints2">
          <Name_array id="joints2-array" count="2">boneA boneB</Name_array>
          <technique_common>
            <accessor source="#joints2-array" count="2"><param name="JOINT" type="Name"/></accessor>
          </technique_common>
        </source>
        <source id="ibm2">
          <float_array id="ibm2-array" count="32">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 1 0 0 2 0 1 0 0 0 0 1 0 0 0 0 1</float_array>
          <technique_common>
            <accessor source="#ibm2-array" count="2" stride="16"><param name="TRANSFORM" type="float4x4"/></accessor>
          </technique_common>
        </source>
        <source id="weights2">
          <float_array id="weights2-array" count="1">1</float_array>
          <technique_common>
            <accessor source="#weights2-array" count="1"><param name="WEIGHT" type="float"/></accessor>
          </technique_common>
        </source>
        <joints>
          <input semantic="JOINT" source="#joints2"/>
          <input semantic="INV_BIND_MATRIX" source="#ibm2"/>
        </joints>
        <vertex_weights count="3">
          <input semantic="JOINT" source="#joints2" offset="0"/>
          <input semantic="WEIGHT" source="#weights2" offset="1"/>
          <vcount>1 1 1</vcount>
          <v>0 0 1 0 0 0</v>
        </vertex_weights>
      </skin>
    </controller>
)");
    const std::string controller = R"(<instance_controller url="#skinctrl"/>)";
    collada.insert(collada.find(controller) + controller.size(), R"(<instance_controller url="#skinctrl2"/>)");
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_shared_bone", collada, ".dae");

    ASSERT_EQ(scene.skins.size(), size_t{ 1 });
    const scene::Skin &skin = scene.skins[0];
    ASSERT_EQ(skin.joints.size(), size_t{ 3 });
    ASSERT_EQ(skin.joints[0], uint32_t{ 1 });
    ASSERT_EQ(skin.joints[1], uint32_t{ 2 });
    ASSERT_EQ(skin.joints[2], uint32_t{ 2 });
    ASSERT_NEAR(skin.inverse_bind_matrices[1].m[12], 1.0, 1e-6);
    ASSERT_NEAR(skin.inverse_bind_matrices[2].m[12], 2.0, 1e-6);

    const scene::Mesh &mesh = scene.meshes[scene.nodes[3].mesh];
    ASSERT_EQ(mesh.primitives.size(), size_t{ 2 });
    // The second primitive's vertex 1 is boneB's alone, through the second bind.
    const scene::Primitive &second = mesh.primitives[1];
    ASSERT_NEAR(second.vertices.positions[0].z, 1.0f, 0.0f);
    size_t on_second_bind = 0;
    for (const std::array<uint16_t, 4> &joints : second.vertices.joints[0].joints)
    {
        on_second_bind += joints[0] == 2 ? size_t{ 1 } : size_t{ 0 };
    }
    ASSERT_EQ(on_second_bind, size_t{ 1 });
    for (const std::array<uint16_t, 4> &joints : mesh.primitives[0].vertices.joints[0].joints)
    {
        ASSERT_TRUE(joints[0] != 2 && joints[1] != 2);
    }
}

// Positions 1 and 3 are equal but bound to different bones, so they stay two vertices; the
// second triangle's corners at positions 0 and 2 repeat the first's and join them.
TEST(assimp_scene, vertices_with_different_weights_stay_apart)
{
    std::string collada = kSkinCollada;
    const auto replace = [&collada](const std::string &from, const std::string &to)
    {
        const size_t at = collada.find(from);
        ASSERT_TRUE(at != std::string::npos);
        collada.replace(at, from.size(), to);
    };
    replace(
        R"(<float_array id="pos-array" count="9">0 0 0 1 0 0 0 1 0</float_array>)",
        R"(<float_array id="pos-array" count="12">0 0 0 1 0 0 0 1 0 1 0 0</float_array>)"
    );
    replace(R"(<accessor source="#pos-array" count="3")", R"(<accessor source="#pos-array" count="4")");
    replace(R"(<triangles count="1">)", R"(<triangles count="2">)");
    replace("<p>0 1 2</p>", "<p>0 1 2 0 3 2</p>");
    replace(R"(<vertex_weights count="3">)", R"(<vertex_weights count="4">)");
    replace("<vcount>2 1 1</vcount>", "<vcount>2 1 1 1</vcount>");
    replace("<v>0 0 1 1 0 2 1 3</v>", "<v>0 0 1 1 0 2 1 3 1 2</v>");
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_weld_weights", collada, ".dae");

    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 4 });
    ASSERT_EQ(primitive.indices.size(), size_t{ 6 });
    ASSERT_EQ(primitive.indices[0], primitive.indices[3]);
    ASSERT_EQ(primitive.indices[2], primitive.indices[5]);
    ASSERT_TRUE(primitive.indices[1] != primitive.indices[4]);
    const scene::JointSet &set = primitive.vertices.joints[0];
    ASSERT_EQ(set.joints[primitive.indices[1]][0], uint16_t{ 0 });
    ASSERT_EQ(set.joints[primitive.indices[4]][0], uint16_t{ 1 });
}

// Vertices 0 and 2 differ only in their morph delta; vertices 1 and 3 are identical in every
// stream; vertex 4 has no index.
TEST(assimp_scene, join_keeps_vertices_with_different_morph_deltas)
{
    scene::Primitive primitive;
    primitive.vertices.positions = { vec3(0, 0, 0), vec3(1, 0, 0), vec3(0, 0, 0), vec3(1, 0, 0), vec3(5, 5, 5) };
    primitive.indices = { 0, 1, 2, 3, 1, 0 };
    scene::MorphShape &shape = primitive.targets.emplace_back().shapes.emplace_back();
    shape.positions = { vec3(0, 1, 0), vec3(0, 0, 0), vec3(0, 2, 0), vec3(0, 0, 0), vec3(0, 0, 0) };

    importer::assimp::join_identical_vertices(primitive);

    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_EQ(shape.positions.size(), size_t{ 3 });
    const std::vector<uint32_t> expected = { 0, 1, 2, 1, 1, 0 };
    ASSERT_TRUE(primitive.indices == expected);
    ASSERT_NEAR(shape.positions[0].y, 1.0f, 0.0f);
    ASSERT_NEAR(shape.positions[2].y, 2.0f, 0.0f);
}

// Vertex 3 belongs to no face, so its zero normal and NaN color are no part of the model.
TEST(assimp_scene, unreferenced_vertices_are_not_checked_and_are_dropped)
{
    aiMesh mesh;
    mesh.mName.Set("leftover");
    mesh.mPrimitiveTypes = aiPrimitiveType_TRIANGLE;
    mesh.mNumVertices = 4;
    mesh.mVertices =
        new aiVector3D[4]{ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 5.0f, 5.0f, 5.0f } };
    mesh.mNormals =
        new aiVector3D[4]{ { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f } };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    mesh.mColors[0] = new aiColor4D[4]{
        { 1.0f, 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f, 1.0f }, { nan, nan, nan, nan }
    };
    mesh.mNumFaces = 1;
    mesh.mFaces = new aiFace[1];
    mesh.mFaces[0].mNumIndices = 3;
    mesh.mFaces[0].mIndices = new unsigned int[3]{ 0, 1, 2 };

    importer::ImportContext ctx;
    scene::Primitive primitive;
    const importer::assimp::GeometryFixes fixes;
    std::unordered_set<std::string> noted;
    ASSERT_TRUE(importer::assimp::read_primitive(mesh, scene::NONE, fixes, noted, ctx, primitive));
    ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 4 });
    importer::assimp::join_identical_vertices(primitive);
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_EQ(primitive.vertices.normals.size(), size_t{ 3 });
    ASSERT_EQ(primitive.vertices.colors[0].values.size(), size_t{ 3 });
    ASSERT_FALSE(primitive.vertices.colors[0].has_alpha);
}

// A node holding a skinned and a plain primitive: the plain one carries no joint sets and so
// keeps the node's transform, where zero weights would collapse it onto the origin.
TEST(assimp_scene, boneless_primitive_of_a_skinned_node_has_no_joints)
{
    std::string collada = kSkinCollada;
    const std::string controller = R"(<instance_controller url="#skinctrl"/>)";
    collada.replace(
        collada.find(controller), controller.size(), controller + R"(<instance_geometry url="#skinmesh"/>)"
    );
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_boneless", collada, ".dae");

    const scene::Node &mesh_node = scene.nodes[3];
    ASSERT_EQ(mesh_node.skin, uint32_t{ 0 });
    const scene::Mesh &mesh = scene.meshes[mesh_node.mesh];
    ASSERT_EQ(mesh.primitives.size(), size_t{ 2 });
    size_t skinned = 0;
    for (const scene::Primitive &primitive : mesh.primitives)
    {
        skinned += primitive.vertices.joints.empty() ? size_t{ 0 } : size_t{ 1 };
    }
    ASSERT_EQ(skinned, size_t{ 1 });
}

// The vendored Collada parser never reads a morph controller's <targets> inputs (its loop
// advances the wrong node), so no importer in this build produces aiAnimMeshes; the pair is
// built by hand, as the unlit material test does.
TEST(assimp_scene, morph_targets)
{
    aiScene source;
    source.mNumMeshes = 1;
    source.mMeshes = new aiMesh *[1];
    auto *mesh = new aiMesh();
    source.mMeshes[0] = mesh;
    mesh->mName.Set("basemesh");
    mesh->mPrimitiveTypes = aiPrimitiveType_TRIANGLE;
    mesh->mNumVertices = 3;
    mesh->mVertices = new aiVector3D[3]{ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } };
    mesh->mNumFaces = 1;
    mesh->mFaces = new aiFace[1];
    mesh->mFaces[0].mNumIndices = 3;
    mesh->mFaces[0].mIndices = new unsigned int[3]{ 0, 1, 2 };
    mesh->mNumAnimMeshes = 1;
    mesh->mAnimMeshes = new aiAnimMesh *[1];
    auto *anim = new aiAnimMesh();
    mesh->mAnimMeshes[0] = anim;
    anim->mName.Set("targetmesh");
    anim->mNumVertices = 3;
    anim->mVertices = new aiVector3D[3]{ { 0.0f, 0.0f, 1.0f }, { 2.0f, 0.0f, 0.0f }, { 0.0f, 3.0f, 0.0f } };
    anim->mWeight = 0.5f;
    mesh->mMethod = aiMorphingMethod_MORPH_NORMALIZED;

    importer::ImportContext ctx;
    scene::Scene out;
    scene::Mesh &converted = out.meshes.emplace_back();
    converted.name = "basemesh";
    const importer::assimp::GeometryFixes fixes;
    std::unordered_set<std::string> noted;
    ASSERT_TRUE(
        importer::assimp::read_primitive(*mesh, scene::NONE, fixes, noted, ctx, converted.primitives.emplace_back())
    );
    importer::assimp::read_morph_targets(source, { { 0 } }, ctx, out);

    ASSERT_TRUE(ctx.diagnostics.empty());
    const scene::Primitive &primitive = out.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.positions.size(), size_t{ 3 });
    ASSERT_EQ(primitive.targets.size(), size_t{ 1 });
    ASSERT_TRUE(primitive.targets[0].name == "targetmesh");
    ASSERT_EQ(primitive.targets[0].shapes.size(), size_t{ 1 });
    const scene::MorphShape &shape = primitive.targets[0].shapes[0];
    ASSERT_NEAR(shape.weight, 1.0f, 0.0f);
    ASSERT_TRUE(shape.vertices.empty());
    ASSERT_TRUE(shape.normals.empty());
    ASSERT_EQ(shape.positions.size(), size_t{ 3 });
    ASSERT_NEAR(shape.positions[0].x, 0.0f, 1e-6f);
    ASSERT_NEAR(shape.positions[0].y, 0.0f, 1e-6f);
    ASSERT_NEAR(shape.positions[0].z, 1.0f, 1e-6f);
    ASSERT_NEAR(shape.positions[1].x, 1.0f, 1e-6f);
    ASSERT_NEAR(shape.positions[2].y, 2.0f, 1e-6f);

    ASSERT_EQ(out.meshes[0].morph_weights.size(), size_t{ 1 });
    ASSERT_NEAR(out.meshes[0].morph_weights[0], 0.5f, 1e-6f);
    ASSERT_TRUE(has_property(out.meshes[0].extras, "assimp_morph_method", "normalized"));
}

TEST(assimp_scene, node_animation)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_animation", kXNodeAnimation, ".x");

    ASSERT_EQ(scene.nodes.size(), size_t{ 2 });
    ASSERT_TRUE(scene.nodes[0].name == "Root");
    ASSERT_TRUE(scene.nodes[1].name == "MovingNode");

    ASSERT_EQ(scene.animations.size(), size_t{ 1 });
    const scene::Animation &animation = scene.animations[0];
    ASSERT_TRUE(animation.name == "Run");
    // Assimp's duration for .x is its last key, which states no range of the file's own.
    ASSERT_TRUE(std::isnan(animation.start));
    ASSERT_TRUE(std::isnan(animation.end));
    ASSERT_EQ(animation.channels.size(), size_t{ 3 });
    ASSERT_EQ(animation.samplers.size(), size_t{ 3 });

    ASSERT_EQ(animation.channels[0].path, scene::AnimationPath::Translation);
    ASSERT_EQ(animation.channels[0].node, uint32_t{ 1 });
    ASSERT_EQ(animation.channels[0].sampler, uint32_t{ 0 });
    const scene::AnimationSampler &translation = animation.samplers[0];
    ASSERT_EQ(translation.components, uint32_t{ 3 });
    ASSERT_EQ(translation.interpolation, scene::Interpolation::Linear);
    ASSERT_EQ(translation.times.size(), size_t{ 2 });
    ASSERT_NEAR(translation.times[0], 0.0, 1e-6);
    ASSERT_NEAR(translation.times[1], 2.0, 1e-6);
    ASSERT_EQ(translation.values.size(), size_t{ 6 });
    ASSERT_NEAR(translation.values[0], 0.0f, 1e-6f);
    ASSERT_NEAR(translation.values[3], 2.0f, 1e-6f);
    ASSERT_NEAR(translation.values[4], 0.0f, 1e-6f);

    ASSERT_EQ(animation.channels[1].path, scene::AnimationPath::Rotation);
    ASSERT_EQ(animation.channels[1].node, uint32_t{ 1 });
    ASSERT_EQ(animation.channels[1].sampler, uint32_t{ 1 });
    const scene::AnimationSampler &rotation = animation.samplers[1];
    ASSERT_EQ(rotation.components, uint32_t{ 4 });
    ASSERT_EQ(rotation.interpolation, scene::Interpolation::Linear);
    ASSERT_EQ(rotation.times.size(), size_t{ 2 });
    ASSERT_EQ(rotation.values.size(), size_t{ 8 });
    ASSERT_NEAR(rotation.values[3], -1.0f, 1e-6f);
    // The X importer inverts w, so the 45 degree Y rotation reads as its conjugate.
    ASSERT_NEAR(rotation.values[5], -0.38268343f, 1e-5f);
    ASSERT_NEAR(rotation.values[7], -0.92387953f, 1e-5f);

    ASSERT_EQ(animation.channels[2].path, scene::AnimationPath::Scale);
    ASSERT_EQ(animation.channels[2].sampler, uint32_t{ 2 });
    const scene::AnimationSampler &scale = animation.samplers[2];
    ASSERT_EQ(scale.times.size(), size_t{ 1 });
    ASSERT_NEAR(scale.times[0], 0.0, 1e-6);
    ASSERT_EQ(scale.values.size(), size_t{ 3 });
    ASSERT_NEAR(scale.values[0], 1.0f, 1e-6f);
}

// Blender 2.80 on exports a light's watts as its Collada color with constant attenuation, which
// Blender's importer ignores: its lights always fall off with the square of distance.
TEST(assimp_scene, blender_collada_lights_are_watts)
{
    const struct
    {
        const char *tool;
        const char *suffix;
        scene::LightUnit unit;
    } cases[] = {
        { "Blender 4.5.18 LTS commit date:2026-12-14, commit time:20:51, hash:4b433dc91dcc", ".dae",
          scene::LightUnit::Watts },
        // Assimp reads Collada by its content, whatever the extension.
        { "Blender 4.5.18 LTS", ".xml", scene::LightUnit::Watts },
        { "Blender 2.79.0 commit date:2017-09-11, commit time:10:43, hash:5bd8ac9", ".dae",
          scene::LightUnit::Relative },
        { "Blender Foundation tools 3.0", ".dae", scene::LightUnit::Relative },
    };
    for (const auto &c : cases)
    {
        std::string document = kCameraLightCollada;
        const std::string tool = "rasterminal test";
        document.replace(document.find(tool), tool.size(), c.tool);
        const scene::Scene scene = import_scene_ok("rasterminal_assimp_blender_light", document, c.suffix);
        ASSERT_EQ(scene.lights.size(), size_t{ 1 });
        if (scene.lights[0].unit != c.unit ||
            scene.lights[0].attenuation.has_value() != (c.unit != scene::LightUnit::Watts))
        {
            ASSERT_FAIL(std::string("wrong light unit or attenuation for ") + c.tool + " in " + c.suffix);
        }
    }
}

// Collada ends a spot light at falloff_angle. Without an FCOLLADA or OpenCOLLADA outer angle,
// Assimp adds acos(0.1) to it for the default falloff_exponent of 0, which would light past 90
// degrees from the axis here.
TEST(assimp_scene, collada_spot_without_outer_cone_ends_at_its_falloff_angle)
{
    std::string document = kCameraLightCollada;
    const std::string extra = "<outer_cone>45</outer_cone>";
    document.replace(document.find(extra), extra.size(), "");
    document.replace(document.find("<falloff_angle>30"), std::string("<falloff_angle>30").size(), "<falloff_angle>120");
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_hard_spot", document, ".dae");
    ASSERT_EQ(scene.lights.size(), size_t{ 1 });
    ASSERT_NEAR(scene.lights[0].inner_cone, to_radians(60.0f), 1e-6f);
    ASSERT_NEAR(scene.lights[0].outer_cone, to_radians(60.0f), 1e-6f);
}

// Assimp guesses an outer cone only when the light states none of the outer angles, and names
// a node by its sid when it has no id. The light library may follow the nodes. Blender writes
// its spot blend as the falloff_exponent, which narrows the inner cone as its FBX export does.
TEST(assimp_scene, collada_hard_spot_cases)
{
    const auto replace = [](std::string &document, const std::string &from, const std::string &to)
    { document.replace(document.find(from), from.size(), to); };
    const std::string outer = "<outer_cone>45</outer_cone>";
    const auto hard_spot = [&](const std::string &tool, const std::string &exponent)
    {
        std::string document = kCameraLightCollada;
        replace(document, outer, "");
        replace(document, "<falloff_angle>30", "<falloff_angle>120");
        replace(document, "<falloff_exponent>0", "<falloff_exponent>" + exponent);
        replace(document, "rasterminal test", tool);
        return document;
    };
    const struct
    {
        const char *what;
        std::string document;
        float inner_degrees;
        bool hard;
    } cases[] = {
        { "penumbra_angle",
          [&]
          {
              std::string d = hard_spot("rasterminal test", "0");
              replace(d, "</spot>", "</spot><penumbra_angle>150</penumbra_angle>");
              return d;
          }(),
          60.0f, false },
        { "falloff",
          [&]
          {
              std::string d = hard_spot("rasterminal test", "0");
              replace(d, "</spot>", "</spot><falloff>150</falloff>");
              return d;
          }(),
          60.0f, false },
        { "decay_falloff",
          [&]
          {
              std::string d = hard_spot("rasterminal test", "0");
              replace(d, "</spot>", "</spot><decay_falloff>150</decay_falloff>");
              return d;
          }(),
          60.0f, false },
        { "sid",
          [&]
          {
              std::string d = hard_spot("rasterminal test", "0");
              replace(d, R"(<node id="lightnode")", R"(<node sid="lightnode")");
              return d;
          }(),
          60.0f, true },
        { "late library",
          [&]
          {
              std::string d = hard_spot("rasterminal test", "0");
              const size_t begin = d.find("  <library_lights>");
              const std::string end_tag = "</library_lights>\n";
              const size_t end = d.find(end_tag) + end_tag.size();
              const std::string library = d.substr(begin, end - begin);
              d.erase(begin, end - begin);
              replace(d, "</COLLADA>", library + "</COLLADA>");
              return d;
          }(),
          60.0f, true },
        { "Blender blend", hard_spot("Blender 4.5.18 LTS", "0.15"), 51.0f, true },
        { "blend of another tool", hard_spot("rasterminal test", "0.15"), 60.0f, true },
    };
    for (const auto &c : cases)
    {
        const scene::Scene scene = import_scene_ok("rasterminal_assimp_hard_spots", c.document, ".dae");
        ASSERT_EQ(scene.lights.size(), size_t{ 1 });
        const scene::Light &light = scene.lights[0];
        const bool hard = std::abs(light.outer_cone - to_radians(60.0f)) < 1e-6f;
        if (std::abs(light.inner_cone - to_radians(c.inner_degrees)) > 1e-5f || hard != c.hard)
        {
            ASSERT_FAIL(std::string("wrong cone for the ") + c.what + " case");
        }
    }
}

TEST(assimp_scene, camera_and_light_helpers)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_camlight", kCameraLightCollada, ".dae");

    ASSERT_EQ(scene.nodes.size(), size_t{ 6 });
    ASSERT_TRUE(scene.nodes[2].name == "camnode");
    ASSERT_TRUE(scene.nodes[3].name == "lightnode");
    ASSERT_EQ(scene.nodes[2].children.size(), size_t{ 1 });
    ASSERT_EQ(scene.nodes[2].children[0], uint32_t{ 4 });
    ASSERT_EQ(scene.nodes[3].children.size(), size_t{ 1 });
    ASSERT_EQ(scene.nodes[3].children[0], uint32_t{ 5 });

    ASSERT_EQ(scene.cameras.size(), size_t{ 1 });
    const scene::Camera &camera = scene.cameras[0];
    ASSERT_TRUE(camera.name == "camnode");
    ASSERT_EQ(camera.projection, scene::Projection::Perspective);
    // 45 degrees is the full horizontal angle; the vertical field scales by the aspect.
    ASSERT_NEAR(camera.yfov, 2.0f * std::atan(std::tan(to_radians(45.0f) / 2.0f) / 1.5f), 1e-6);
    ASSERT_NEAR(camera.aspect_ratio, 1.5, 1e-9);
    ASSERT_NEAR(camera.znear, 0.1, 1e-6);
    ASSERT_NEAR(camera.zfar, 100.0, 1e-6);

    const scene::Node &camera_helper = scene.nodes[4];
    ASSERT_EQ(camera_helper.parent, uint32_t{ 2 });
    ASSERT_EQ(camera_helper.camera, uint32_t{ 0 });
    ASSERT_TRUE(camera_helper.children.empty());
    ASSERT_NEAR(camera_helper.local.trs.translation.x, 0.0, 0.0);
    ASSERT_NEAR(camera_helper.local.trs.translation.y, 0.0, 0.0);
    ASSERT_NEAR(camera_helper.local.trs.translation.z, 0.0, 0.0);
    ASSERT_NEAR(camera_helper.local.trs.rotation.x, 0.0, 1e-9);
    ASSERT_NEAR(camera_helper.local.trs.rotation.y, 0.0, 1e-9);
    ASSERT_NEAR(camera_helper.local.trs.rotation.z, 0.0, 1e-9);
    ASSERT_NEAR(camera_helper.local.trs.rotation.w, 1.0, 1e-9);
    // Collada cameras look down -Z, so the helper's rotation is the identity.
    const vec3 camera_forward = rotated_forward(camera_helper.local.trs.rotation);
    ASSERT_NEAR(camera_forward.x, 0.0f, 1e-6f);
    ASSERT_NEAR(camera_forward.y, 0.0f, 1e-6f);
    ASSERT_NEAR(camera_forward.z, -1.0f, 1e-6f);

    ASSERT_EQ(scene.lights.size(), size_t{ 1 });
    const scene::Light &light = scene.lights[0];
    ASSERT_TRUE(light.name == "lightnode");
    ASSERT_EQ(light.type, scene::LightType::Spot);
    ASSERT_NEAR(light.color.x, 1.0f, 1e-6f);
    ASSERT_NEAR(light.color.y, 0.5f, 1e-6f);
    ASSERT_NEAR(light.color.z, 0.25f, 1e-6f);
    ASSERT_NEAR(light.intensity, 1.0f, 0.0f);
    ASSERT_EQ(light.unit, scene::LightUnit::Relative);
    ASSERT_TRUE(light.attenuation.has_value());
    ASSERT_NEAR(light.attenuation.value_or(vec3{}).x, 1.0f, 1e-6f);
    ASSERT_NEAR(light.attenuation.value_or(vec3{}).y, 0.1f, 1e-6f);
    ASSERT_NEAR(light.attenuation.value_or(vec3{}).z, 0.01f, 1e-6f);
    // Assimp's cone angles span the full cone; the scene measures from the axis.
    ASSERT_NEAR(light.inner_cone, to_radians(30.0f) / 2.0f, 1e-6f);
    ASSERT_NEAR(light.outer_cone, to_radians(45.0f) / 2.0f, 1e-6f);

    const scene::Node &light_helper = scene.nodes[5];
    ASSERT_EQ(light_helper.parent, uint32_t{ 3 });
    ASSERT_EQ(light_helper.light, uint32_t{ 0 });
    ASSERT_TRUE(light_helper.children.empty());
    const vec3 light_forward = rotated_forward(light_helper.local.trs.rotation);
    ASSERT_NEAR(light_forward.x, 0.0f, 1e-6f);
    ASSERT_NEAR(light_forward.y, 0.0f, 1e-6f);
    ASSERT_NEAR(light_forward.z, -1.0f, 1e-6f);

    const scene::Scene nff = import_scene_ok("rasterminal_assimp_nff_camera", kNffCamera, ".nff");
    ASSERT_EQ(nff.nodes.size(), size_t{ 3 });
    ASSERT_TRUE(nff.nodes[1].name == "<NFF_Camera>");
    ASSERT_EQ(nff.cameras.size(), size_t{ 1 });
    const scene::Camera &nff_camera = nff.cameras[0];
    ASSERT_TRUE(nff_camera.name == "<NFF_Camera>");
    ASSERT_EQ(nff_camera.projection, scene::Projection::Perspective);
    ASSERT_NEAR(nff_camera.aspect_ratio, 800.0 / 600.0, 1e-6);
    // The NFF angle is the full horizontal field of view.
    ASSERT_NEAR(nff_camera.yfov, 2.0f * std::atan(std::tan(to_radians(45.0f) / 2.0f) / (800.0f / 600.0f)), 1e-6);

    const scene::Node &nff_helper = nff.nodes[2];
    ASSERT_EQ(nff_helper.parent, uint32_t{ 1 });
    ASSERT_EQ(nff_helper.camera, uint32_t{ 0 });
    ASSERT_NEAR(nff_helper.local.trs.translation.x, 1.0, 1e-9);
    ASSERT_NEAR(nff_helper.local.trs.translation.y, 2.0, 1e-9);
    ASSERT_NEAR(nff_helper.local.trs.translation.z, 3.0, 1e-9);
    // The camera looks from (1, 2, 3) at (2, 2, 2): 45 degrees from -Z towards +X.
    const vec3 nff_forward = rotated_forward(nff_helper.local.trs.rotation);
    ASSERT_NEAR(nff_forward.x, 0.70710678f, 1e-6f);
    ASSERT_NEAR(nff_forward.y, 0.0f, 1e-6f);
    ASSERT_NEAR(nff_forward.z, -0.70710678f, 1e-6f);
}

// The Collada schema states a perspective camera as one angle and an aspect ratio or as both
// angles, and an orthographic one as half extents and an aspect ratio. Assimp drops the
// extents and reads a two-angle aspect from full tangents.
TEST(assimp_scene, collada_camera_optics_are_read_as_authored)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_dae_camera_optics", kColladaCameraOptics, ".dae");

    ASSERT_EQ(scene.cameras.size(), size_t{ 7 });
    const scene::Camera &both_mags = scene.cameras[0];
    ASSERT_TRUE(both_mags.name == "bothmagsnode");
    ASSERT_EQ(both_mags.projection, scene::Projection::Orthographic);
    ASSERT_NEAR(both_mags.xmag, 3.0, 1e-9);
    ASSERT_NEAR(both_mags.ymag, 2.0, 1e-9);
    ASSERT_NEAR(both_mags.znear, 0.25, 1e-9);
    ASSERT_NEAR(both_mags.zfar, 40.0, 1e-9);

    const scene::Camera &xmag_aspect = scene.cameras[1];
    ASSERT_EQ(xmag_aspect.projection, scene::Projection::Orthographic);
    ASSERT_NEAR(xmag_aspect.xmag, 2.0, 1e-9);
    // The vertical half extent follows the authored aspect: xmag / aspect.
    ASSERT_NEAR(xmag_aspect.ymag, 1.0, 1e-9);

    // The authored vertical angle is exact, and the aspect follows from both half angles.
    const scene::Camera &two_angles = scene.cameras[2];
    ASSERT_NEAR(two_angles.yfov, to_radians(40.0), 1e-6);
    ASSERT_NEAR(two_angles.aspect_ratio, std::tan(to_radians(30.0)) / std::tan(to_radians(20.0)), 1e-6);

    // yfov alone leaves the horizontal extent to the viewport, which aspect 0 states.
    const scene::Camera &y_only = scene.cameras[3];
    ASSERT_NEAR(y_only.yfov, to_radians(30.0), 1e-6);
    ASSERT_NEAR(y_only.aspect_ratio, 0.0, 0.0);

    // A horizontal angle alone has no exact scene field, so the square view keeps it exact.
    const scene::Camera &x_only = scene.cameras[4];
    ASSERT_NEAR(x_only.yfov, to_radians(50.0), 1e-6);
    ASSERT_NEAR(x_only.aspect_ratio, 1.0, 1e-9);

    const scene::Camera &xmag_only = scene.cameras[5];
    ASSERT_EQ(xmag_only.projection, scene::Projection::Orthographic);
    ASSERT_NEAR(xmag_only.xmag, 4.0, 1e-9);
    ASSERT_NEAR(xmag_only.ymag, 4.0, 1e-9);

    // Optics the scene cannot use keep Assimp's reading.
    const scene::Camera &unusable = scene.cameras[6];
    ASSERT_EQ(unusable.projection, scene::Projection::Perspective);
    ASSERT_NEAR(unusable.yfov, to_radians(50.0), 1e-6);
}

// NFF states one horizontal angle and, without a resolution line, no aspect to go with it.
// Assimp reports only that angle, and the scene's one angle is vertical, so the horizontal
// angle stands as the vertical one of a square view.
// COLLADA puts no bound on an orthographic near plane; Assimp would turn the camera into a
// perspective one with its default angle.
TEST(assimp_scene, collada_orthographic_near_plane_may_be_zero)
{
    std::string collada = kColladaCameraOptics;
    collada.replace(collada.find("<znear>0.25</znear>"), 19, "<znear>0</znear>");
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_dae_ortho_near", collada, ".dae");
    const scene::Camera &camera = scene.cameras.at(0);
    ASSERT_EQ(camera.projection, scene::Projection::Orthographic);
    ASSERT_NEAR(camera.xmag, 3.0, 1e-9);
    ASSERT_NEAR(camera.znear, 0.0, 0.0);
}

// Irrlicht states a vertical angle, which Assimp multiplies by the aspect when there is one;
// with no aspect the angle stays vertical and the viewport gives the width. Built by hand
// because Assimp's Irrlicht reader leaks its node tree.
TEST(assimp_scene, irrlicht_camera_angle_is_vertical)
{
    aiScene source;
    source.mNumCameras = 2;
    source.mCameras = new aiCamera *[2];
    for (unsigned int c = 0; c < 2; c++)
    {
        auto *camera = new aiCamera();
        source.mCameras[c] = camera;
        camera->mName.Set(c == 0 ? "Wide" : "Unstated");
        camera->mAspect = c == 0 ? 2.0f : 0.0f;
        camera->mHorizontalFOV = c == 0 ? 0.5f * 2.0f : 0.5f;
    }
    scene::Scene out;
    out.nodes.emplace_back().name = "Wide";
    out.nodes.emplace_back().name = "Unstated";
    importer::ImportContext ctx;
    ASSERT_TRUE(importer::assimp::read_cameras_and_lights(
        source, ".irr", false, 1.0, {}, {}, { { "Wide", 0 }, { "Unstated", 1 } }, ctx, out
    ));
    ASSERT_EQ(out.cameras.size(), size_t{ 2 });
    ASSERT_NEAR(out.cameras[0].yfov, 0.5, 1e-6);
    ASSERT_NEAR(out.cameras[0].aspect_ratio, 2.0, 1e-6);
    ASSERT_NEAR(out.cameras[1].yfov, 0.5, 1e-6);
    ASSERT_NEAR(out.cameras[1].aspect_ratio, 0.0, 0.0);
}

TEST(assimp_scene, assimp_one_angle_without_an_aspect_reads_a_square_view)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_nff_one_angle", kNffOneAngle, ".nff");

    ASSERT_EQ(scene.cameras.size(), size_t{ 1 });
    ASSERT_NEAR(scene.cameras[0].yfov, to_radians(45.0), 1e-6);
    ASSERT_NEAR(scene.cameras[0].aspect_ratio, 1.0, 1e-9);
}

// A Collada file's declared up axis reaches SourceInfo, and the root carries the rotation
// onto Y. Units stay as authored: no scale on the root.
TEST(assimp_scene, collada_up_axis_is_recorded_and_rotated)
{
    const scene::Scene zup = import_scene_ok("rasterminal_assimp_dae_zup", collada_up_triangle("Z_UP"), ".dae");
    ASSERT_EQ(zup.source.up, scene::Axis::PosZ);
    ASSERT_NEAR(zup.source.meters_per_unit, 0.01, 1e-12);
    ASSERT_FALSE(zup.nodes[0].local.matrix.has_value());
    ASSERT_NEAR(zup.nodes[0].local.trs.scale.x, 1.0, 1e-12);
    ASSERT_NEAR(zup.nodes[0].local.trs.rotation.x, -0.70710678118654752, 1e-12);
    ASSERT_NEAR(zup.nodes[0].local.trs.rotation.z, 0.0, 1e-12);
    ASSERT_NEAR(zup.nodes[0].local.trs.rotation.w, 0.70710678118654752, 1e-12);

    const scene::Scene yup = import_scene_ok("rasterminal_assimp_dae_yup", collada_up_triangle("Y_UP"), ".dae");
    ASSERT_EQ(yup.source.up, scene::Axis::PosY);
    ASSERT_NEAR(yup.nodes[0].local.trs.rotation.x, 0.0, 1e-12);
    ASSERT_NEAR(yup.nodes[0].local.trs.rotation.w, 1.0, 1e-12);

    const scene::Scene xup = import_scene_ok("rasterminal_assimp_dae_xup", collada_up_triangle("X_UP"), ".dae");
    ASSERT_EQ(xup.source.up, scene::Axis::PosX);
    ASSERT_NEAR(xup.nodes[0].local.trs.rotation.z, 0.70710678118654752, 1e-12);
    ASSERT_NEAR(xup.nodes[0].local.trs.rotation.w, 0.70710678118654752, 1e-12);
}

TEST(assimp_scene, ambient_light_reads_the_ambient_color)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_ambient", kAmbientLightCollada, ".dae");

    ASSERT_EQ(scene.lights.size(), size_t{ 1 });
    const scene::Light &light = scene.lights[0];
    ASSERT_TRUE(light.name == "lightnode");
    ASSERT_EQ(light.type, scene::LightType::Ambient);
    ASSERT_NEAR(light.color.x, 1.0f, 1e-6f);
    ASSERT_NEAR(light.color.y, 0.5f, 1e-6f);
    ASSERT_NEAR(light.color.z, 0.25f, 1e-6f);
    ASSERT_FALSE(light.attenuation.has_value());
}

TEST(assimp_scene, bad_animation_keeps_slot)
{
    const TempModel file("rasterminal_assimp_ghost.x", kXGhostAnimation);
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_EQ(result.scene.animations.size(), size_t{ 1 });
    const scene::Animation &animation = result.scene.animations[0];
    ASSERT_TRUE(animation.name == "Broken");
    ASSERT_TRUE(animation.channels.empty());
    ASSERT_TRUE(animation.samplers.empty());
    ASSERT_TRUE(has_note(result, "node 'GhostNode': no node of that name, skipped"));
}

// A sheared node that an animation moves: the channels replace its translation, rotation and
// scale, so it takes the closest TRS instead of a matrix that would drop them.
TEST(assimp_scene, animated_sheared_node_keeps_its_channels)
{
    std::string x = kXNodeAnimation;
    const std::string moving = "Frame MovingNode {\n    FrameTransformMatrix {\n      1.000000, 0.000000";
    const size_t at = x.find(moving);
    ASSERT_TRUE(at != std::string::npos);
    x.replace(at, moving.size(), "Frame MovingNode {\n    FrameTransformMatrix {\n      1.000000, 0.500000");
    const TempModel file("rasterminal_assimp_sheared_animated.x", x);
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_FALSE(result.scene.nodes[1].local.matrix.has_value());
    ASSERT_EQ(result.scene.animations[0].channels.size(), size_t{ 3 });
    ASSERT_TRUE(has_note(
        result, "node 'MovingNode': animated, so its matrix became the closest translation, rotation and scale"
    ));
}

// An animated node's matrix becomes a TRS, which has no bottom row, so a NaN there must fail
// the file before the conversion drops it.
TEST(assimp_scene, animated_node_with_a_non_finite_bottom_row_fails)
{
    std::string x = kXNodeAnimation;
    const std::string moving =
        "Frame MovingNode {\n    FrameTransformMatrix {\n      1.000000, 0.000000, 0.000000, 0.000000";
    const size_t at = x.find(moving);
    ASSERT_TRUE(at != std::string::npos);
    x.replace(
        at, moving.size(), "Frame MovingNode {\n    FrameTransformMatrix {\n      1.000000, 0.000000, 0.000000, nan"
    );
    const TempModel file("rasterminal_assimp_nan_bottom_row.x", x);
    const importer::ImportResult result = import_path(file.path());
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "invalid scene: nodes[1].local.matrix: not finite");
}

// Without AnimTicksPerSecond the rate is a guess, and the import says so.
TEST(assimp_scene, unstated_frame_rate_is_noted)
{
    std::string x = kXNodeAnimation;
    const std::string rate = "AnimTicksPerSecond {\n  24;\n}\n";
    const size_t at = x.find(rate);
    ASSERT_TRUE(at != std::string::npos);
    x.erase(at, rate.size());
    const TempModel file("rasterminal_assimp_x_rate.x", x);
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_NEAR(result.scene.animations[0].samplers[0].times[1], 48.0 / 25.0, 1e-9);
    ASSERT_TRUE(has_note(result, "animation 'Run': the file states no frame rate, 25 frames per second assumed"));
}

// .assbin stores the rate as a double, so it can be infinite or negative; the note said the
// file states none. Built by hand because the bundled Assimp has no exporter to write one.
TEST(assimp_scene, unusable_frame_rate_is_named)
{
    const struct
    {
        double rate;
        const char *note;
    } cases[] = {
        { std::numeric_limits<double>::infinity(),
          "animation 'Run': the frame rate is not finite, 25 frames per second assumed" },
        { -24.0, "animation 'Run': the frame rate is negative, 25 frames per second assumed" },
    };
    for (const auto &c : cases)
    {
        aiScene source;
        source.mNumAnimations = 1;
        source.mAnimations = new aiAnimation *[1];
        auto *animation = new aiAnimation();
        source.mAnimations[0] = animation;
        animation->mName.Set("Run");
        animation->mTicksPerSecond = c.rate;
        animation->mNumChannels = 1;
        animation->mChannels = new aiNodeAnim *[1];
        auto *channel = new aiNodeAnim();
        animation->mChannels[0] = channel;
        channel->mNodeName.Set("Mover");
        channel->mNumPositionKeys = 2;
        channel->mPositionKeys =
            new aiVectorKey[2]{ { 0.0, aiVector3D(0.0f, 0.0f, 0.0f) }, { 50.0, aiVector3D(1.0f, 0.0f, 0.0f) } };
        scene::Scene out;
        out.nodes.emplace_back().name = "Mover";
        importer::ImportContext ctx;
        importer::assimp::read_animations(source, ".assbin", { { "Mover", 0 } }, ctx, out);

        ASSERT_NEAR(out.animations[0].samplers[0].times[1], 2.0, 1e-12);
        const std::vector<std::string> &messages = ctx.diagnostics.messages();
        ASSERT_TRUE(std::ranges::find(messages, c.note) != messages.end());
    }
}

// Irrlicht's animators key milliseconds and its rotation animator 10 ms steps, and they repeat,
// which the scene cannot hold; a mesh the scene loads keeps its own rate. Built by hand because
// Assimp's Irrlicht reader leaks its node tree, which the sanitizer job would report.
TEST(assimp_scene, irrlicht_animator_keys_are_milliseconds_and_rotation_steps)
{
    aiScene source;
    source.mNumAnimations = 2;
    source.mAnimations = new aiAnimation *[2];
    for (unsigned int a = 0; a < 2; a++)
    {
        auto *animation = new aiAnimation();
        source.mAnimations[a] = animation;
        animation->mName.Set(a == 0 ? "Irr_GlobalAnimChannel" : "AnimationSet0");
        animation->mTicksPerSecond = a == 0 ? 0.0 : 25.0;
        animation->mNumChannels = 1;
        animation->mChannels = new aiNodeAnim *[1];
        auto *channel = new aiNodeAnim();
        animation->mChannels[0] = channel;
        channel->mNodeName.Set("Mover");
        channel->mNumPositionKeys = 2;
        channel->mPositionKeys =
            new aiVectorKey[2]{ { 0.0, aiVector3D(0.0f, 0.0f, 0.0f) }, { 10.0, aiVector3D(1.0f, 0.0f, 0.0f) } };
        channel->mNumRotationKeys = 2;
        channel->mRotationKeys = new aiQuatKey[2]{ { 0.0, aiQuaternion() }, { 10.0, aiQuaternion() } };
        if (a == 0)
        {
            channel->mPreState = aiAnimBehaviour_REPEAT;
            channel->mPostState = aiAnimBehaviour_REPEAT;
        }
    }
    scene::Scene out;
    out.nodes.emplace_back().name = "Mover";
    importer::ImportContext ctx;
    importer::assimp::read_animations(source, ".irr", { { "Mover", 0 } }, ctx, out);

    ASSERT_EQ(out.animations.size(), size_t{ 2 });
    const scene::Animation &animators = out.animations[0];
    ASSERT_EQ(animators.samplers.size(), size_t{ 2 });
    ASSERT_EQ(animators.channels[0].path, scene::AnimationPath::Translation);
    ASSERT_NEAR(animators.samplers[0].times[1], 0.01, 1e-12);
    ASSERT_EQ(animators.channels[1].path, scene::AnimationPath::Rotation);
    ASSERT_NEAR(animators.samplers[1].times[1], 0.1, 1e-12);
    ASSERT_NEAR(out.animations[1].samplers[0].times[1], 0.4, 1e-12);
    const std::vector<std::string> &messages = ctx.diagnostics.messages();
    ASSERT_TRUE(
        std::ranges::find(
            messages,
            "animation 'Irr_GlobalAnimChannel': node 'Mover' repeats or extrapolates beyond its keys, which the "
            "scene cannot hold; it holds the end keys instead"
        ) != messages.end()
    );
}

// "#808080" has no alpha: an opaque material whose sRGB grey becomes its linear value, and
// vertex colors that say they are sRGB.
TEST(assimp_scene, three_mf_colors_without_alpha_are_opaque_srgb)
{
    const TempModel file("rasterminal_assimp_rgb.3mf", three_mf_package("#808080", { "#FF0000", "#00FF00" }));
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_EQ(result.scene.materials.size(), size_t{ 1 });
    const scene::Material &material = result.scene.materials[0];
    ASSERT_NEAR(material.base_color.x, 0.2158605f, 1e-6f);
    ASSERT_NEAR(material.base_color.w, 1.0f, 0.0f);
    const scene::ColorSet &colors = result.scene.meshes[0].primitives[0].vertices.colors[0];
    ASSERT_EQ(colors.space, scene::ColorSpace::SRGB);
    ASSERT_FALSE(colors.has_alpha);
    ASSERT_NEAR(colors.values[0].w, 1.0f, 0.0f);
}

// Every color states alpha, and "#FF000000" states it as zero: a transparent corner.
TEST(assimp_scene, three_mf_authored_zero_alpha_is_transparent)
{
    const TempModel file(
        "rasterminal_assimp_zero_alpha.3mf", three_mf_package("#808080FF", { "#FF000000", "#00FF00FF" })
    );
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    const scene::ColorSet &colors = result.scene.meshes[0].primitives[0].vertices.colors[0];
    ASSERT_TRUE(colors.has_alpha);
    const auto transparent =
        std::count_if(colors.values.begin(), colors.values.end(), [](const vec4 &color) { return color.w == 0.0f; });
    ASSERT_EQ(transparent, std::ptrdiff_t{ 1 });
}

// Packages usually deflate their parts; the colors are read through the compression.
TEST(assimp_scene, three_mf_deflated_package_is_read)
{
    const TempModel file(
        "rasterminal_assimp_deflated.3mf", three_mf_package("#808080FF", { "#FF000000", "#00FF00FF" }, true)
    );
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_TRUE(result.scene.meshes[0].primitives[0].vertices.colors[0].has_alpha);
}

// Both kinds of color in one file: Assimp's alpha 0 cannot tell them apart.
TEST(assimp_scene, three_mf_mixed_alpha_is_noted)
{
    const TempModel file("rasterminal_assimp_mixed_alpha.3mf", three_mf_package("#808080", { "#FF000000", "#00FF00" }));
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_NEAR(result.scene.materials[0].base_color.w, 1.0f, 0.0f);
    ASSERT_TRUE(has_note(
        result, "3MF colors with alpha 00 read as opaque: Assimp gives colors without alpha the same zero alpha"
    ));
}

// Assimp reads colours from elements, so one in a comment does not count and "&#35;" is a '#'.
TEST(assimp_scene, three_mf_alpha_counts_parsed_colors_only)
{
    const std::string mixed_note =
        "3MF colors with alpha 00 read as opaque: Assimp gives colors without alpha the same zero alpha";
    const TempModel commented(
        "rasterminal_assimp_commented_color.3mf",
        three_mf_package("#808080FF", { R"(#FF000000"/><!-- <m:color color="#00FF00"/> --><m:color color="#00FF00FF)" })
    );
    const importer::ImportResult transparent = import_path(commented.path());
    ASSERT_TRUE(transparent.ok);
    ASSERT_FALSE(has_note(transparent, mixed_note));
    ASSERT_TRUE(transparent.scene.meshes[0].primitives[0].vertices.colors[0].has_alpha);

    const TempModel referenced(
        "rasterminal_assimp_referenced_color.3mf", three_mf_package("#808080FF", { "#FF000000", "&#35;00FF00" })
    );
    const importer::ImportResult ambiguous = import_path(referenced.path());
    ASSERT_TRUE(ambiguous.ok);
    ASSERT_TRUE(has_note(ambiguous, mixed_note));
}

namespace
{
    // One triangle textured through an m:texture2dgroup; `attributes` go on the m:texture2d,
    // whose id is `id` as written.
    std::string three_mf_textured(const std::string &attributes, const std::string &id = "4")
    {
        const std::string model = R"(<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
       xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">
  <resources>
    <m:texture2d id=")" + id + R"(" path="/3D/Textures/tile.png" contenttype="image/png" )" +
                                  attributes + R"(/>
    <m:texture2dgroup id="5" texid="4">
      <m:tex2coord u="0" v="0"/><m:tex2coord u="1" v="0"/><m:tex2coord u="0" v="1"/>
    </m:texture2dgroup>
    <object id="2" type="model">
      <mesh>
        <vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices>
        <triangles><triangle v1="0" v2="1" v3="2" pid="5" p1="0" p2="1" p3="2"/></triangles>
      </mesh>
    </object>
  </resources>
  <build><item objectid="2"/></build>
</model>
)";
        return zip_archive(
            {
                { "[Content_Types].xml",
                  R"(<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">)"
                  R"(<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>)"
                  R"(<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>)" },
                { "_rels/.rels",
                  R"(<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">)"
                  R"(<Relationship Target="/3D/3dmodel.model" Id="rel0" )"
                  R"(Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>)" },
                { "3D/3dmodel.model", model },
                { "3D/Textures/tile.png", "" },
            },
            false
        );
    }
} // namespace

// Assimp reads a texture's id as a number and names its material after it, so a padded id
// still finds the material.
TEST(assimp_scene, three_mf_texture_id_is_read_as_a_number)
{
    const TempModel file("rasterminal_assimp_padded_id.3mf", three_mf_textured(R"(filter="nearest")", "004"));
    const importer::assimp::ThreeMfModel model = importer::assimp::three_mf_model(file.path());
    ASSERT_EQ(model.textures.size(), size_t{ 1 });
    ASSERT_TRUE(model.textures.count("4") == 1);
    ASSERT_TRUE(model.textures.at("4").filter == "nearest");
}

// Assimp reads a 3MF texture's tile styles and drops them with its filter, so every texture
// repeated. Its 3MF reader also leaks every m:texture2d it reads, so the sampling is read from
// the package directly and applied to the material Assimp makes for the texture, named by
// its id, built by hand.
TEST(assimp_scene, three_mf_texture_tile_style_and_filter)
{
    const TempModel file(
        "rasterminal_assimp_tiles.3mf", three_mf_textured(R"(tilestyleu="mirror" tilestylev="clamp" filter="nearest")")
    );
    const importer::assimp::ThreeMfModel model = importer::assimp::three_mf_model(file.path());
    ASSERT_EQ(model.textures.size(), size_t{ 1 });

    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    const aiString name("4");
    source.mMaterials[0]->AddProperty(&name, AI_MATKEY_NAME);
    const aiString texture("*/3D/Textures/tile.png");
    source.mMaterials[0]->AddProperty(&texture, AI_MATKEY_TEXTURE_DIFFUSE(0));
    source.mNumMeshes = 1;
    source.mMeshes = new aiMesh *[1];
    source.mMeshes[0] = new aiMesh();
    source.mMeshes[0]->mNumVertices = 1;
    source.mMeshes[0]->mTextureCoords[0] = new aiVector3D[1];

    importer::ImportContext ctx;
    scene::Scene out;
    (void)importer::assimp::read_materials(source, ".3mf", false, ctx, out, false, model.textures);

    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    const scene::Phong phong = out.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    const scene::Sampler &sampler = sampler_of(out, phong.diffuse_texture);
    ASSERT_EQ(sampler.wrap_s, scene::Wrap::MirroredRepeat);
    ASSERT_EQ(sampler.wrap_t, scene::Wrap::ClampToEdge);
    ASSERT_EQ(sampler.mag, scene::Filter::Nearest);
    ASSERT_EQ(sampler.min, scene::Filter::Nearest);
}

TEST(assimp_scene, three_mf_unknown_tile_style_is_rejected)
{
    const TempModel file("rasterminal_assimp_bad_tiles.3mf", three_mf_textured(R"(tilestyleu="repeat")"));
    const importer::ImportResult result = import_path(file.path());
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "3MF texture 4: tile style 'repeat' is not one the 3MF specification defines");
}

// Assimp reads .xml with several importers; the two-part .mesh.xml names Ogre's, and the loader
// sees that extension.
TEST(assimp_scene, ogre_mesh_xml_keeps_its_two_part_extension)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_ogre", R"(<mesh>
  <submeshes>
    <submesh material="Paint" usesharedvertices="false" use32bitindexes="false" operationtype="triangle_list">
      <faces count="1"><face v1="0" v2="1" v3="2"/></faces>
      <geometry vertexcount="3">
        <vertexbuffer positions="true">
          <vertex><position x="0" y="0" z="0"/></vertex>
          <vertex><position x="1" y="0" z="0"/></vertex>
          <vertex><position x="0" y="1" z="0"/></vertex>
        </vertexbuffer>
      </geometry>
    </submesh>
  </submeshes>
</mesh>
)",
        ".mesh.xml"
    );

    ASSERT_TRUE(has_property(scene.extras, "assimp_importer", "Ogre3D Mesh Importer"));
}

// X3D measures spot cones from the axis, and states radius and shadows, which Assimp drops:
// the DEF'd lamp keeps its own under a scale of 2, the unnamed light takes X3D's defaults.
TEST(assimp_scene, x3d_light_cones_range_and_shadows)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_lights", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Transform scale="2 2 2">
      <SpotLight DEF="lamp" beamWidth="0.3" cutOffAngle="0.5" radius="20" shadows="true"/>
    </Transform>
    <PointLight location="0 1 0"/>
    <Shape><Box size="1 1 1"/></Shape>
  </Scene>
</X3D>
)",
        ".x3d"
    );

    ASSERT_EQ(scene.lights.size(), size_t{ 2 });
    const auto lamp =
        std::ranges::find_if(scene.lights, [](const scene::Light &light) { return light.name == "lamp"; });
    ASSERT_TRUE(lamp != scene.lights.end());
    ASSERT_EQ(lamp->type, scene::LightType::Spot);
    ASSERT_NEAR(lamp->inner_cone, 0.3f, 1e-6f);
    ASSERT_NEAR(lamp->outer_cone, 0.5f, 1e-6f);
    ASSERT_NEAR(lamp->range, 40.0f, 1e-4f);
    ASSERT_TRUE(lamp->casts_shadows);
    const scene::Light &other = scene.lights[lamp == scene.lights.begin() ? 1 : 0];
    ASSERT_EQ(other.type, scene::LightType::Point);
    ASSERT_NEAR(other.range, 100.0f, 1e-4f);
    ASSERT_FALSE(other.casts_shadows);
}

// X3D states shininess in 0..1 and raises the specular dot product to shininess * 128 in its
// lighting equation. Its ambient term is ambientIntensity * diffuseColor, so a grey
// ambientIntensity of 0.2 is not a colour. Assimp passes both through in X3D's own units.
TEST(assimp_scene, x3d_shininess_and_ambient_follow_the_lighting_model)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_x3d_lighting", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape>
      <Appearance>
        <Material ambientIntensity="0.5" diffuseColor="0.2 0.4 0.8" shininess="0.5"/>
      </Appearance>
      <Box/>
    </Shape>
    <Shape>
      <Appearance><Material diffuseColor="0.5 0.5 0.5"/></Appearance>
      <Box/>
    </Shape>
  </Scene>
</X3D>
)",
        ".x3d"
    );

    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::Phong first = scene.materials[0].phong.value_or(scene::Phong{});
    ASSERT_NEAR(first.shininess, 64.0f, 1e-5f);
    ASSERT_NEAR(first.ambient.x, 0.1f, 1e-6f);
    ASSERT_NEAR(first.ambient.y, 0.2f, 1e-6f);
    ASSERT_NEAR(first.ambient.z, 0.4f, 1e-6f);

    // The defaults: shininess 0.2 and ambientIntensity 0.2.
    ASSERT_TRUE(scene.materials[1].phong.has_value());
    const scene::Phong second = scene.materials[1].phong.value_or(scene::Phong{});
    ASSERT_NEAR(second.shininess, 25.6f, 1e-5f);
    ASSERT_NEAR(second.ambient.x, 0.1f, 1e-6f);
    ASSERT_NEAR(second.ambient.y, 0.1f, 1e-6f);
    ASSERT_NEAR(second.ambient.z, 0.1f, 1e-6f);
}

// X3D states sidedness on the geometry node, not the material: solid defaults to true for 3D
// geometry and to false for the geometry2D surfaces. Assimp reads the field and writes nothing
// of it, so a textured IndexedFaceSet with solid="false" must still reach the scene material.
TEST(assimp_scene, x3d_solid_reaches_the_material)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_x3d_solid", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape>
      <Appearance><ImageTexture url="rasterminal_assimp_x3d_missing.png"/></Appearance>
      <IndexedFaceSet solid="false" coordIndex="0 1 2 -1" texCoordIndex="0 1 2 -1">
        <Coordinate point="0 0 0 1 0 0 0 1 0"/>
        <TextureCoordinate point="0 0 1 0 0 1"/>
      </IndexedFaceSet>
    </Shape>
    <Shape>
      <Appearance><Material/></Appearance>
      <Box/>
    </Shape>
    <Shape>
      <Appearance><Material/></Appearance>
      <Rectangle2D/>
    </Shape>
  </Scene>
</X3D>
)",
        ".x3d"
    );

    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    const std::vector<scene::Primitive> &primitives = scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 3 });
    for (const scene::Primitive &primitive : primitives)
    {
        ASSERT_TRUE(primitive.material != scene::NONE);
    }
    ASSERT_EQ(scene.materials[primitives[0].material].sidedness, scene::Sidedness::Double);
    ASSERT_EQ(scene.materials[primitives[1].material].sidedness, scene::Sidedness::Single);
    ASSERT_EQ(scene.materials[primitives[2].material].sidedness, scene::Sidedness::Double);
}

// An X3D RGB texture replaces the diffuse color, so the factor beside it is neutral; with the
// image missing, the material draws the file's color instead.
TEST(assimp_scene, x3d_undecoded_texture_keeps_the_diffuse_color)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_x3d_undecoded", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape>
      <Appearance>
        <Material diffuseColor="0.25 0.5 0.75"/>
        <ImageTexture url="rasterminal_assimp_x3d_absent_paint.png"/>
      </Appearance>
      <IndexedFaceSet coordIndex="0 1 2 -1" texCoordIndex="0 1 2 -1">
        <Coordinate point="0 0 0 1 0 0 0 1 0"/>
        <TextureCoordinate point="0 0 1 0 0 1"/>
      </IndexedFaceSet>
    </Shape>
  </Scene>
</X3D>
)",
        ".x3d"
    );

    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    const scene::Material &material = scene.materials[0];
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_TRUE(material.phong->diffuse_texture.valid());
    ASSERT_NEAR(material.phong->diffuse.x, 0.25f, 1e-6f);
    ASSERT_NEAR(material.phong->diffuse.y, 0.5f, 1e-6f);
    ASSERT_NEAR(material.phong->diffuse.z, 0.75f, 1e-6f);
    ASSERT_NEAR(material.base_color.x, 0.25f, 1e-6f);
}

// Two meshes share one material but differ in sidedness, so the second gets a copy of it,
// which must get the file's color back as well when the texture's image does not decode.
TEST(assimp_scene, sidedness_copy_keeps_the_replaced_color)
{
    const TempModel file("rasterminal_assimp_x3d_sided.x3d", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape>
      <Appearance/>
      <IndexedFaceSet solid="false" coordIndex="0 1 2 -1"><Coordinate point="0 0 0 1 0 0 0 1 0"/></IndexedFaceSet>
    </Shape>
    <Shape>
      <Appearance/>
      <IndexedFaceSet coordIndex="0 1 2 -1"><Coordinate point="0 0 0 1 0 0 0 1 0"/></IndexedFaceSet>
    </Shape>
  </Scene>
</X3D>
)");
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    const aiColor3D color(0.25f, 0.5f, 0.75f);
    source.mMaterials[0]->AddProperty(&color, 1, AI_MATKEY_COLOR_DIFFUSE);
    const aiString texture("rasterminal_assimp_sided_absent.png");
    source.mMaterials[0]->AddProperty(&texture, AI_MATKEY_TEXTURE_DIFFUSE(0));
    source.mNumMeshes = 2;
    source.mMeshes = new aiMesh *[2];
    for (unsigned int m = 0; m < 2; m++)
    {
        source.mMeshes[m] = new aiMesh();
        source.mMeshes[m]->mNumVertices = 1;
        source.mMeshes[m]->mTextureCoords[0] = new aiVector3D[1];
    }

    importer::ImportContext ctx;
    ctx.path = file.path();
    scene::Scene out;
    const importer::assimp::MaterialMap map = importer::assimp::read_materials(source, ".x3d", false, ctx, out);
    importer::restore_replaced_factors(out, ctx.replaced_factors);

    ASSERT_EQ(map.by_mesh.size(), size_t{ 2 });
    ASSERT_TRUE(map.by_mesh[0] != map.by_mesh[1]);
    for (const uint32_t index : map.by_mesh)
    {
        const scene::Material &material = out.materials[index];
        ASSERT_TRUE(material.phong.has_value());
        ASSERT_TRUE(material.phong->diffuse_texture.valid());
        ASSERT_NEAR(material.phong->diffuse.x, 0.25f, 1e-6f);
    }
}

// When the geometry nodes cannot be matched to Assimp's meshes but none says solid="false",
// every geometry is solid, the X3D default, and the materials are single-sided all the same.
TEST(assimp_scene, unmatched_x3d_geometry_that_is_all_solid_is_single_sided)
{
    const TempModel file("rasterminal_assimp_x3d_unmatched.x3d", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape>
      <Appearance/>
      <IndexedFaceSet coordIndex="0 1 2 -1"><Coordinate point="0 0 0 1 0 0 0 1 0"/></IndexedFaceSet>
    </Shape>
  </Scene>
</X3D>
)");
    aiScene source;
    source.mNumMaterials = 1;
    source.mMaterials = new aiMaterial *[1];
    source.mMaterials[0] = new aiMaterial();
    source.mNumMeshes = 2;
    source.mMeshes = new aiMesh *[2];
    for (unsigned int m = 0; m < 2; m++)
    {
        source.mMeshes[m] = new aiMesh();
    }

    importer::ImportContext ctx;
    ctx.path = file.path();
    scene::Scene out;
    const importer::assimp::MaterialMap map = importer::assimp::read_materials(source, ".x3d", false, ctx, out);

    ASSERT_EQ(map.by_mesh.size(), size_t{ 2 });
    for (const uint32_t index : map.by_mesh)
    {
        ASSERT_EQ(out.materials[index].sidedness, scene::Sidedness::Single);
    }
}

// The XML parser resolves character references before Assimp reads the field, so "&#116;rue"
// is true and the face single-sided.
TEST(assimp_scene, x3d_solid_resolves_character_references)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_x3d_solid_reference", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape>
      <Appearance><Material/></Appearance>
      <IndexedFaceSet solid="&#116;rue" coordIndex="0 1 2 -1"><Coordinate point="0 0 0 1 0 0 0 1 0"/></IndexedFaceSet>
    </Shape>
  </Scene>
</X3D>
)",
        ".x3d"
    );
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_TRUE(primitive.material != scene::NONE);
    ASSERT_EQ(scene.materials[primitive.material].sidedness, scene::Sidedness::Single);
}

// A Shape without Appearance is drawn unlit in white. Assimp gives its mesh material 0, which
// here is the red Shape's, so its solid="false" must not be lost to the red material's.
TEST(assimp_scene, x3d_shape_without_appearance_is_unlit_white_with_its_own_sides)
{
    const std::string triangle =
        R"(coordIndex="0 1 2 -1"><Coordinate point="0 0 0 1 0 0 0 1 0"/></IndexedFaceSet></Shape>)";
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_x3d_no_appearance",
        R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape><Appearance><Material diffuseColor="1 0 0"/></Appearance><IndexedFaceSet )" +
            triangle + R"(
    <Shape><IndexedFaceSet solid="false" )" +
            triangle + R"(
    <Shape><IndexedFaceSet )" +
            triangle + R"(
  </Scene>
</X3D>
)",
        ".x3d"
    );

    ASSERT_EQ(scene.meshes.size(), size_t{ 1 });
    const std::vector<scene::Primitive> &primitives = scene.meshes[0].primitives;
    ASSERT_EQ(primitives.size(), size_t{ 3 });
    for (const scene::Primitive &primitive : primitives)
    {
        ASSERT_TRUE(primitive.material != scene::NONE);
    }
    const scene::Material &red = scene.materials[primitives[0].material];
    ASSERT_EQ(red.model, scene::ShadingModel::Phong);
    ASSERT_NEAR(red.phong.value_or(scene::Phong{}).diffuse.y, 0.0f, 0.0f);
    ASSERT_EQ(red.sidedness, scene::Sidedness::Single);

    const scene::Material &open = scene.materials[primitives[1].material];
    const scene::Material &closed = scene.materials[primitives[2].material];
    ASSERT_EQ(open.model, scene::ShadingModel::Unlit);
    ASSERT_EQ(closed.model, scene::ShadingModel::Unlit);
    ASSERT_NEAR(open.base_color.y, 1.0f, 0.0f);
    ASSERT_EQ(open.sidedness, scene::Sidedness::Double);
    ASSERT_EQ(closed.sidedness, scene::Sidedness::Single);
}

// X3D transforms texture coordinates as Tc' = -C * S * R * C * T * Tc. Assimp keeps only
// translation - center, so a centered transform would scale about the wrong point: here
// u' = 2 (u + 0.25 + 0.5) - 0.5 and v' = 2 (v + 0.5) - 0.5, which in top-left coordinates is
// scale 2 with offset (1, -1.5).
TEST(assimp_scene, x3d_texture_transform_scales_about_its_center)
{
    const TempModel image("rasterminal_assimp_x3d_center.png", "");
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_x3d_center", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape>
      <Appearance>
        <ImageTexture url="rasterminal_assimp_x3d_center.png"/>
        <TextureTransform center="0.5 0.5" scale="2 2" translation="0.25 0"/>
      </Appearance>
      <IndexedFaceSet coordIndex="0 1 2 -1" texCoordIndex="0 1 2 -1">
        <Coordinate point="0 0 0 1 0 0 0 1 0"/>
        <TextureCoordinate point="0 0 1 0 0 1"/>
      </IndexedFaceSet>
    </Shape>
  </Scene>
</X3D>
)",
        ".x3d"
    );

    ASSERT_EQ(scene.materials.size(), size_t{ 1 });
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::TextureRef &diffuse = scene.materials[0].phong.value_or(scene::Phong{}).diffuse_texture;
    ASSERT_TRUE(diffuse.valid());
    ASSERT_TRUE(diffuse.transform.has_value());
    const scene::UvTransform transform = diffuse.transform.value_or(scene::UvTransform{});
    ASSERT_NEAR(transform.scale.x, 2.0f, 1e-6f);
    ASSERT_NEAR(transform.scale.y, 2.0f, 1e-6f);
    ASSERT_NEAR(transform.rotation, 0.0f, 1e-6f);
    ASSERT_NEAR(transform.offset.x, 1.0f, 1e-6f);
    ASSERT_NEAR(transform.offset.y, -1.5f, 1e-6f);
}

// Assimp's materials do not say which TextureTransform they came from, so two centers cannot
// be told apart.
TEST(assimp_scene, x3d_texture_centers_that_differ_are_noted)
{
    const TempModel image("rasterminal_assimp_x3d_centers.png", "");
    const std::string shape = R"(
    <Shape>
      <Appearance>
        <ImageTexture url="rasterminal_assimp_x3d_centers.png"/>
        <TextureTransform center="CENTER" scale="2 2"/>
      </Appearance>
      <IndexedFaceSet coordIndex="0 1 2 -1" texCoordIndex="0 1 2 -1">
        <Coordinate point="0 0 0 1 0 0 0 1 0"/>
        <TextureCoordinate point="0 0 1 0 0 1"/>
      </IndexedFaceSet>
    </Shape>)";
    std::string first = shape;
    first.replace(first.find("CENTER"), 6, "0.5 0.5");
    std::string second = shape;
    second.replace(second.find("CENTER"), 6, "0 0");
    const TempModel file(
        "rasterminal_assimp_x3d_centers.x3d",
        R"(<?xml version="1.0" encoding="UTF-8"?><X3D profile="Interchange" version="3.3"><Scene>)" + first + second +
            "</Scene></X3D>"
    );
    const importer::ImportResult result = import_path(file.path());
    ASSERT_TRUE(result.ok);

    ASSERT_TRUE(has_note(
        result, "X3D TextureTransform centers differ between nodes, read as Assimp folds them into the translation"
    ));
}

// The OpenGEX spec allows exactly one value, "y" or "z", as the up metric.
TEST(assimp_scene, ogex_up_axis_other_values_are_rejected)
{
    for (const char *metric : { R"("x"}})", R"(""}})", R"("north"}})", R"("y", "x"}})" })
    {
        std::string contents = kOgexTriangle;
        const size_t value = contents.find("\"z\"}}");
        ASSERT_TRUE(value != std::string::npos);
        contents.replace(value, 5, metric);
        const TempModel file("rasterminal_assimp_ogex_up.ogex", contents);
        const importer::ImportResult result = import_path(file.path());
        ASSERT_FALSE(result.ok);
        ASSERT_TRUE(result.error == "OpenGEX up axis must be a single \"y\" or \"z\"");
    }
}

// Assimp keeps AMF, 3MF and OpenGEX coordinates in the file's unit but drops the unit.
TEST(assimp_scene, declared_units_are_recorded)
{
    std::string amf = kAmfTexturedTriangle;
    ASSERT_NEAR(import_scene_ok("rasterminal_assimp_amf_mm", amf, ".amf").source.meters_per_unit, 1e-3, 0.0);
    amf.replace(amf.find("millimeter"), 10, "Inch");
    ASSERT_NEAR(import_scene_ok("rasterminal_assimp_amf_inch", amf, ".amf").source.meters_per_unit, 0.0254, 0.0);

    const auto three_mf_unit = [](const std::string &unit)
    {
        const TempModel file(
            "rasterminal_assimp_unit.3mf", three_mf_package("#808080", { "#FF0000", "#00FF00" }, false, unit)
        );
        const importer::ImportResult result = import_path(file.path());
        ASSERT_TRUE(result.ok);
        return result.scene.source.meters_per_unit;
    };
    ASSERT_NEAR(three_mf_unit("millimeter"), 1e-3, 0.0);
    ASSERT_NEAR(three_mf_unit("foot"), 0.3048, 0.0);
    ASSERT_NEAR(three_mf_unit(""), 0.0, 0.0);

    std::string ogex = kOgexTriangle;
    ogex.insert(0, "Metric (key = \"distance\") {float {1.0}}\nMetric (key = \"distance\") {float {1.5e-2}}\n");
    ASSERT_NEAR(import_scene_ok("rasterminal_assimp_ogex_cm", ogex, ".ogex").source.meters_per_unit, 0.015, 0.0);
}

TEST(assimp_scene, three_mf_unknown_unit_is_rejected)
{
    const TempModel file(
        "rasterminal_assimp_bad_unit.3mf", three_mf_package("#808080", { "#FF0000", "#00FF00" }, false, "yard")
    );
    const importer::ImportResult result = import_path(file.path());
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "3MF unit 'yard' is not one the 3MF specification defines");
}

// The OpenGEX spec gives the distance and angle metrics one positive float each.
TEST(assimp_scene, ogex_unit_metrics_other_values_are_rejected)
{
    for (const char *key : { "distance", "angle" })
    {
        for (const char *value :
             { "{float {0}}", "{float {-1}}", "{float {1, 2}}", R"({string {"1"}})", "{float {inf}}" })
        {
            const std::string contents = std::string("Metric (key = \"") + key + "\") " + value + "\n" + kOgexTriangle;
            const TempModel file("rasterminal_assimp_ogex_metric.ogex", contents);
            const importer::ImportResult result = import_path(file.path());
            ASSERT_FALSE(result.ok);
            ASSERT_TRUE(result.error == std::string("OpenGEX ") + key + " metric must be a single positive number");
        }
    }
}

// Assimp copies OpenGEX's fov as written; the angle metric gives its unit, here degrees. The
// fov is horizontal and no aspect goes with it, so the scene keeps it as a square view's
// vertical angle.
TEST(assimp_scene, ogex_camera_fov_follows_the_angle_metric)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_ogex_degrees", std::string(R"(Metric (key = "angle") {float {0.017453292}}
CameraNode $node2
{
	Name {string {"Camera"}}
	ObjectRef {ref {$camera1}}
}
CameraObject $camera1
{
	Param (attrib = "fov") {float {90}}
}
)") + kOgexTriangle,
        ".ogex"
    );
    ASSERT_EQ(scene.cameras.size(), size_t{ 1 });
    ASSERT_NEAR(scene.cameras[0].yfov, 1.5707963, 1e-6);
    ASSERT_NEAR(scene.cameras[0].aspect_ratio, 1.0, 1e-9);
}

// OpenGEX 2.0 states the vertical angle as "fovy", which Assimp reads as horizontal like every
// attrib starting "fov"; both angles give the aspect. Assimp also gives every object's
// parameters to the camera node it read last, so each camera here would take the other's.
TEST(assimp_scene, ogex_cameras_read_both_angles_from_their_own_objects)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_ogex_fovy", std::string(R"(Metric (key = "angle") {float {0.017453292}}
CameraNode $node2
{
	Name {string {"Wide"}}
	ObjectRef {ref {$wide}}
}
CameraNode $node3
{
	Name {string {"Square"}}
	ObjectRef {ref {$square}}
}
CameraObject $wide
{
	Param (attrib = "fovx") {float {90}}
	Param %vertical (attrib = "fovy") {float {60}}
	Param (attrib = "near") {float {0.5}}
}
CameraObject $square
{
	Param (attrib = "fov") {float {40}}
}
)") + kOgexTriangle,
        ".ogex"
    );
    ASSERT_EQ(scene.cameras.size(), size_t{ 2 });
    const auto camera = [&scene](const char *name)
    { return *std::ranges::find_if(scene.cameras, [name](const scene::Camera &c) { return c.name == name; }); };
    const scene::Camera wide = camera("Wide");
    ASSERT_NEAR(wide.yfov, 1.0471976, 1e-6);
    ASSERT_NEAR(wide.aspect_ratio, 1.7320508, 1e-6);
    ASSERT_NEAR(wide.znear, 0.5, 1e-9);
    const scene::Camera square = camera("Square");
    ASSERT_NEAR(square.yfov, 0.6981317, 1e-6);
    ASSERT_NEAR(square.aspect_ratio, 1.0, 1e-9);
}

// Assimp scales an IFC root to meters for an SI length unit, ignores a conversion-based one,
// and rotates the Z-up frame on the root; the scene keeps the authored units and frame.
TEST(assimp_scene, ifc_units_and_frame_stay_as_authored)
{
    const auto check = [](const char *name, const std::string &units, double meters_per_unit)
    {
        const scene::Scene scene = import_scene_ok(name, ifc_box(units), ".ifc");
        ASSERT_NEAR(scene.source.meters_per_unit, meters_per_unit, 1e-15);
        ASSERT_EQ(scene.source.up, scene::Axis::PosZ);
        const scene::Node &root = scene.nodes[0];
        ASSERT_FALSE(root.local.matrix.has_value());
        ASSERT_NEAR(root.local.trs.scale.x, 1.0, 1e-6);
        ASSERT_NEAR(root.local.trs.scale.z, 1.0, 1e-6);
        ASSERT_NEAR(root.local.trs.rotation.x, -0.70710678, 1e-6);
        ASSERT_NEAR(root.local.trs.rotation.w, 0.70710678, 1e-6);
        float extent = 0.0F;
        for (const auto &position : scene.meshes[0].primitives[0].vertices.positions)
        {
            extent = std::max(extent, position.z);
        }
        ASSERT_NEAR(extent, 1000.0F, 0.0F);
    };
    check("rasterminal_assimp_ifc_mm", "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);", 1e-3);
    check(
        "rasterminal_assimp_ifc_ft", R"(#1=IFCCONVERSIONBASEDUNIT(#30,.LENGTHUNIT.,'FOOT',#31);
#30=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);
#31=IFCMEASUREWITHUNIT(IFCLENGTHMEASURE(0.3048),#32);
#32=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);)",
        0.3048
    );
}

namespace
{
    // An X3D shape with an image texture and no texture coordinates, which Assimp maps by a
    // projection that suits the geometry.
    std::string x3d_textured(const std::string &geometry)
    {
        return R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange" version="3.3">
  <Scene>
    <Shape>
      <Appearance><ImageTexture url="rasterminal_assimp_projected.png"/></Appearance>
      )" + geometry +
               R"(
    </Shape>
  </Scene>
</X3D>
)";
    }

    // A 1 x 1 PNG.
    constexpr std::array<unsigned char, 70> kPixelPngBytes = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00,
        0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xfc, 0xcf, 0xc0, 0x50, 0x0f, 0x00, 0x04, 0x85, 0x01, 0x80,
        0x84, 0xa9, 0x8c, 0x21, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };
    const std::string kPixelPng(kPixelPngBytes.begin(), kPixelPngBytes.end());
} // namespace

// Assimp leaves box projections uninitialized. Each face takes the side of the box its
// normal faces, across the bounds of that side, and its corners get their own vertices. LWO
// and IRR ask for this projection; an X3D Box's mesh is projected again with it here.
TEST(assimp_scene, box_projection_maps_each_face_across_its_side)
{
    const TempModel image("rasterminal_assimp_projected.png", kPixelPng);
    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_box_projection", x3d_textured(R"(<Box size="2 4 6"/>)"), ".x3d");
    ASSERT_TRUE(scene.materials[0].phong.has_value());
    const scene::Phong phong = scene.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    ASSERT_EQ(phong.diffuse_texture.uv_set, uint32_t{ 0 });
    scene::Primitive primitive = scene.meshes[0].primitives[0];
    primitive.vertices.uvs.clear();
    importer::assimp::project_uvs(
        primitive, { importer::assimp::UvProjection{ importer::assimp::ProjectionKind::Box } }
    );
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    const auto &uvs = primitive.vertices.uvs[0].values;
    for (size_t t = 0; t + 2 < primitive.indices.size(); t += 3)
    {
        const auto &p0 = primitive.vertices.positions[primitive.indices[t]];
        const auto &p1 = primitive.vertices.positions[primitive.indices[t + 1]];
        const auto &p2 = primitive.vertices.positions[primitive.indices[t + 2]];
        const float nx = ((p1.y - p0.y) * (p2.z - p0.z)) - ((p1.z - p0.z) * (p2.y - p0.y));
        const float ny = ((p1.z - p0.z) * (p2.x - p0.x)) - ((p1.x - p0.x) * (p2.z - p0.z));
        const float nz = ((p1.x - p0.x) * (p2.y - p0.y)) - ((p1.y - p0.y) * (p2.x - p0.x));
        for (size_t c = 0; c < 3; c++)
        {
            const auto &p = primitive.vertices.positions[primitive.indices[t + c]];
            const auto &uv = uvs[primitive.indices[t + c]];
            const float u = (p.x + 1.0F) / 2.0F;
            const float h = (p.y + 2.0F) / 4.0F;
            const float w = (p.z + 3.0F) / 6.0F;
            // Assimp's plane axes: X reads (z, y), Y (x, z), Z (x, y).
            if (std::fabs(nx) >= std::fabs(ny) && std::fabs(nx) >= std::fabs(nz))
            {
                ASSERT_NEAR(uv.x, w, 1e-6F);
                ASSERT_NEAR(uv.y, h, 1e-6F);
            }
            else if (std::fabs(ny) >= std::fabs(nz))
            {
                ASSERT_NEAR(uv.x, u, 1e-6F);
                ASSERT_NEAR(uv.y, w, 1e-6F);
            }
            else
            {
                ASSERT_NEAR(uv.x, u, 1e-6F);
                ASSERT_NEAR(uv.y, h, 1e-6F);
            }
        }
    }
}

// Faces across the seam continue past u = 1 instead of spanning the texture, and a pole
// corner takes its face's mean longitude; elsewhere u is Assimp's longitude about +Y, which is
// also X3D's default for a Sphere.
TEST(assimp_scene, sphere_projection_seam_and_poles)
{
    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_sphere_projection", x3d_textured(R"(<Sphere radius="1"/>)"), ".x3d");
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    const auto &uvs = primitive.vertices.uvs[0].values;
    for (size_t t = 0; t + 2 < primitive.indices.size(); t += 3)
    {
        float low = 2.0F;
        float high = -1.0F;
        for (size_t c = 0; c < 3; c++)
        {
            const uint32_t v = primitive.indices[t + c];
            const auto &p = primitive.vertices.positions[v];
            low = std::min(low, uvs[v].x);
            high = std::max(high, uvs[v].x);
            if (std::hypot(p.x, p.z) < 1e-4F)
            {
                continue;
            }
            // On the seam one libm's longitude sits just below a whole turn and another's at 0,
            // the same point of the texture, so the distance is taken around the circle.
            const float longitude =
                (std::atan2(p.x, p.z) + std::numbers::pi_v<float>) / (2.0F * std::numbers::pi_v<float>);
            const float apart = std::fabs(uvs[v].x - longitude);
            ASSERT_NEAR(apart - std::round(apart), 0.0F, 1e-4F);
        }
        ASSERT_TRUE(high - low <= 0.5F);
    }
}

// A flat face has no extent along one plane axis, where Assimp divides by zero. The face is
// an X3D one projected again with Assimp's plane about +Y.
TEST(assimp_scene, plane_projection_of_a_flat_face_is_finite)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_flat_projection",
        x3d_textured(
            R"(<IndexedFaceSet coordIndex="0 1 2 3 -1"><Coordinate point="0 0 0 2 0 0 2 1 0 0 1 0"/></IndexedFaceSet>)"
        ),
        ".x3d"
    );
    scene::Primitive primitive = scene.meshes[0].primitives[0];
    primitive.vertices.uvs.clear();
    importer::assimp::project_uvs(primitive, { importer::assimp::UvProjection{} });
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    for (size_t v = 0; v < primitive.vertices.positions.size(); v++)
    {
        ASSERT_NEAR(primitive.vertices.uvs[0].values[v].x, primitive.vertices.positions[v].x / 2.0F, 1e-6F);
        ASSERT_NEAR(primitive.vertices.uvs[0].values[v].y, 0.0F, 0.0F);
    }
}

// X3D's default texture coordinates replace Assimp's plane about +Y for composed geometry: S
// along the longest bounding-box extent, T along the next at the same scale, so the 2 x 1
// quad in the XY plane spans u 0..1 and v 0..0.5.
TEST(assimp_scene, x3d_composed_geometry_maps_across_its_bounds)
{
    const TempModel image("rasterminal_assimp_projected.png", kPixelPng);
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_x3d_bounds",
        x3d_textured(
            R"(<IndexedFaceSet coordIndex="0 1 2 3 -1"><Coordinate point="0 0 0 2 0 0 2 1 0 0 1 0"/></IndexedFaceSet>)"
        ),
        ".x3d"
    );
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    for (size_t v = 0; v < primitive.vertices.positions.size(); v++)
    {
        ASSERT_NEAR(primitive.vertices.uvs[0].values[v].x, primitive.vertices.positions[v].x / 2.0F, 1e-6F);
        ASSERT_NEAR(primitive.vertices.uvs[0].values[v].y, primitive.vertices.positions[v].y / 2.0F, 1e-6F);
    }
}

// An X3D Box shows the whole image on each face, upright from outside with +Y up; the top is
// seen with -Z up and the bottom with +Z up.
TEST(assimp_scene, x3d_box_maps_the_image_onto_each_face)
{
    const TempModel image("rasterminal_assimp_projected.png", kPixelPng);
    const scene::Scene scene =
        import_scene_ok("rasterminal_assimp_x3d_box", x3d_textured(R"(<Box size="2 4 6"/>)"), ".x3d");
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    const auto &uvs = primitive.vertices.uvs[0].values;
    for (size_t t = 0; t + 2 < primitive.indices.size(); t += 3)
    {
        std::array<vec3, 3> corners{};
        for (size_t c = 0; c < 3; c++)
        {
            corners.at(c) = primitive.vertices.positions[primitive.indices[t + c]];
        }
        const vec3 center = (corners[0] + corners[1] + corners[2]) / 3.0F;
        for (size_t c = 0; c < 3; c++)
        {
            const vec3 &p = corners.at(c);
            const vec2 &uv = uvs[primitive.indices[t + c]];
            const float x = (p.x + 1.0F) / 2.0F;
            const float y = (p.y + 2.0F) / 4.0F;
            const float z = (p.z + 3.0F) / 6.0F;
            vec2 expected;
            if (center.x == 1.0F)
            {
                expected = vec2(1.0F - z, y);
            }
            else if (center.x == -1.0F)
            {
                expected = vec2(z, y);
            }
            else if (center.y == 2.0F)
            {
                expected = vec2(x, 1.0F - z);
            }
            else if (center.y == -2.0F)
            {
                expected = vec2(x, z);
            }
            else if (center.z == 3.0F)
            {
                expected = vec2(x, y);
            }
            else
            {
                expected = vec2(1.0F - x, y);
            }
            ASSERT_NEAR(uv.x, expected.x, 1e-6F);
            ASSERT_NEAR(uv.y, expected.y, 1e-6F);
        }
    }
}

// X3D cuts a Cylinder's caps as circles from the unit square, upright when the top (for the
// bottom cap, the bottom) is tilted toward +Z. Assimp's cylinder gives every cap point the
// longitude of its direction instead.
TEST(assimp_scene, x3d_cylinder_caps_cut_a_circle_from_the_image)
{
    const TempModel image("rasterminal_assimp_projected.png", kPixelPng);
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_x3d_cylinder", x3d_textured(R"(<Cylinder radius="1" height="2"/>)"), ".x3d"
    );
    const scene::Primitive &primitive = scene.meshes[0].primitives[0];
    ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
    const auto &uvs = primitive.vertices.uvs[0].values;
    size_t caps = 0;
    for (size_t t = 0; t + 2 < primitive.indices.size(); t += 3)
    {
        std::array<uint32_t, 3> corners = { primitive.indices[t], primitive.indices[t + 1], primitive.indices[t + 2] };
        const float y = primitive.vertices.positions[corners[0]].y;
        if (std::ranges::any_of(
                corners, [&](uint32_t v) { return primitive.vertices.positions[v].y != y || std::fabs(y) != 1.0F; }
            ))
        {
            continue;
        }
        caps++;
        for (const uint32_t v : corners)
        {
            const vec3 &p = primitive.vertices.positions[v];
            ASSERT_NEAR(uvs[v].x, 0.5F + (p.x / 2.0F), 1e-6F);
            ASSERT_NEAR(uvs[v].y, y > 0.0F ? 0.5F - (p.z / 2.0F) : 0.5F + (p.z / 2.0F), 1e-6F);
        }
    }
    ASSERT_TRUE(caps > 0);
}

// A lone cap lies in both planes of its flat bounds. A Cone has no top cap, and a Cylinder
// says whether it has one, so a lone bottom cap keeps the bottom's mapping.
TEST(assimp_scene, x3d_lone_bottom_cap_keeps_the_bottom_mapping)
{
    const TempModel image("rasterminal_assimp_projected.png", kPixelPng);
    for (const char *geometry : { R"(<Cylinder radius="1" height="2" side="false" top="false"/>)",
                                  R"(<Cone bottomRadius="1" height="2" side="false"/>)" })
    {
        const scene::Scene scene = import_scene_ok("rasterminal_assimp_x3d_cap", x3d_textured(geometry), ".x3d");
        const scene::Primitive &primitive = scene.meshes[0].primitives[0];
        ASSERT_EQ(primitive.vertices.uvs.size(), size_t{ 1 });
        const auto &uvs = primitive.vertices.uvs[0].values;
        ASSERT_TRUE(primitive.vertices.count() > 0);
        for (size_t v = 0; v < primitive.vertices.count(); v++)
        {
            const vec3 &p = primitive.vertices.positions[v];
            ASSERT_NEAR(p.y, -1.0F, 0.0F);
            ASSERT_NEAR(uvs[v].x, 0.5F + (p.x / 2.0F), 1e-6F);
            ASSERT_NEAR(uvs[v].y, 0.5F + (p.z / 2.0F), 1e-6F);
        }
    }
}

namespace
{
    // The formats ASSIMP_TABLE leaves out reach Assimp only through the default registry.
    importer::ImportResult import_default(const std::string &path)
    {
        return importer::import_scene(path, importer::ImportOptions{});
    }

    scene::Scene import_default_ok(const std::string &name, const std::string &contents)
    {
        const TempModel file(name, contents);
        importer::ImportResult result = import_default(file.path());
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + name + " failed: " + result.error);
        }
        return std::move(result.scene);
    }

    template <size_t N> std::string file_bytes(const uint8_t (&data)[N])
    {
        return { reinterpret_cast<const char *>(data), N };
    }

    void put_f32_le(std::string &out, float value)
    {
        put_le(out, std::bit_cast<uint32_t>(value), 4);
    }

    scene::dmat4 local_matrix(const scene::Transform &local)
    {
        if (local.matrix.has_value())
        {
            return *local.matrix;
        }
        const scene::Trs &trs = local.trs;
        const double x = trs.rotation.x;
        const double y = trs.rotation.y;
        const double z = trs.rotation.z;
        const double w = trs.rotation.w;
        scene::dmat4 out;
        out.m = { (1.0 - (2.0 * ((y * y) + (z * z)))) * trs.scale.x,
                  (2.0 * ((x * y) + (z * w))) * trs.scale.x,
                  (2.0 * ((x * z) - (y * w))) * trs.scale.x,
                  0.0,
                  (2.0 * ((x * y) - (z * w))) * trs.scale.y,
                  (1.0 - (2.0 * ((x * x) + (z * z)))) * trs.scale.y,
                  (2.0 * ((y * z) + (x * w))) * trs.scale.y,
                  0.0,
                  (2.0 * ((x * z) + (y * w))) * trs.scale.z,
                  (2.0 * ((y * z) - (x * w))) * trs.scale.z,
                  (1.0 - (2.0 * ((x * x) + (y * y)))) * trs.scale.z,
                  0.0,
                  trs.translation.x,
                  trs.translation.y,
                  trs.translation.z,
                  1.0 };
        return out;
    }

    scene::dmat4 multiply(const scene::dmat4 &a, const scene::dmat4 &b)
    {
        scene::dmat4 out;
        for (size_t column = 0; column < 4; column++)
        {
            for (size_t row = 0; row < 4; row++)
            {
                double sum = 0.0;
                for (size_t k = 0; k < 4; k++)
                {
                    sum += a.m[(k * 4) + row] * b.m[(column * 4) + k];
                }
                out.m[(column * 4) + row] = sum;
            }
        }
        return out;
    }

    using WorldTriangle = std::array<scene::dvec3, 3>;

    std::vector<WorldTriangle> world_triangles(const scene::Scene &scene)
    {
        std::vector<WorldTriangle> out;
        for (size_t n = 0; n < scene.nodes.size(); n++)
        {
            const scene::Node &node = scene.nodes[n];
            if (node.mesh == scene::NONE)
            {
                continue;
            }
            scene::dmat4 world = local_matrix(node.local);
            for (uint32_t parent = node.parent; parent != scene::NONE; parent = scene.nodes[parent].parent)
            {
                world = multiply(local_matrix(scene.nodes[parent].local), world);
            }
            const scene::Mesh &mesh = scene.meshes[node.mesh];
            for (const scene::Primitive &primitive : mesh.primitives)
            {
                if (primitive.topology != scene::Topology::Triangles)
                {
                    continue;
                }
                const bool indexed = !primitive.indices.empty();
                const size_t count = indexed ? primitive.indices.size() : primitive.vertices.positions.size();
                for (size_t first = 0; first + 2 < count; first += 3)
                {
                    WorldTriangle triangle;
                    for (size_t corner = 0; corner < 3; corner++)
                    {
                        const size_t v = indexed ? primitive.indices[first + corner] : first + corner;
                        const vec3 &p = primitive.vertices.positions[v];
                        triangle[corner] = transform_point(
                            world, { mesh.origin.x + static_cast<double>(p.x), mesh.origin.y + static_cast<double>(p.y),
                                     mesh.origin.z + static_cast<double>(p.z) }
                        );
                    }
                    out.push_back(triangle);
                }
            }
        }
        return out;
    }

    struct Bounds
    {
        scene::dvec3 lo;
        scene::dvec3 hi;
    };

    Bounds world_bounds(const scene::Scene &scene)
    {
        const std::vector<WorldTriangle> triangles = world_triangles(scene);
        ASSERT_FALSE(triangles.empty());
        Bounds out{ triangles[0][0], triangles[0][0] };
        for (const WorldTriangle &triangle : triangles)
        {
            for (const scene::dvec3 &p : triangle)
            {
                out.lo = { std::min(out.lo.x, p.x), std::min(out.lo.y, p.y), std::min(out.lo.z, p.z) };
                out.hi = { std::max(out.hi.x, p.x), std::max(out.hi.y, p.y), std::max(out.hi.z, p.z) };
            }
        }
        return out;
    }

    const scene::Image &image_of(const scene::Scene &scene, const scene::TextureRef &ref)
    {
        ASSERT_TRUE(ref.valid());
        ASSERT_TRUE(ref.texture < scene.textures.size());
        const scene::Texture &texture = scene.textures[ref.texture];
        ASSERT_TRUE(texture.image < scene.images.size());
        return scene.images[texture.image];
    }

    const scene::ImageLevel &top_level(const scene::Scene &scene, const scene::TextureRef &ref)
    {
        const scene::Image &image = image_of(scene, ref);
        ASSERT_FALSE(image.levels.empty());
        ASSERT_FALSE(image.levels[0].pixels.empty());
        return image.levels[0];
    }

    const scene::Material &only_material(const scene::Scene &scene)
    {
        ASSERT_EQ(scene.materials.size(), size_t{ 1 });
        return scene.materials[0];
    }

    constexpr const char *kTriangleCollada = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>
  <library_geometries>
    <geometry id="triangle" name="triangle"><mesh>
      <source id="positions">
        <float_array id="positions-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
        <technique_common><accessor source="#positions-array" count="3" stride="3">
          <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
        </accessor></technique_common>
      </source>
      <vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
      <triangles count="1"><input semantic="VERTEX" source="#vertices" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>
  </library_geometries>
  <library_visual_scenes><visual_scene id="scene"><node id="node">
    <translate>2 3 4</translate><scale>-2 3 1</scale><instance_geometry url="#triangle"/>
  </node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>)";

    // The material binds CHANNEL1 to TEXCOORD set 1, which the mesh does not have.
    constexpr const char *kUv1FallbackCollada = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <library_images><image id="image"><init_from>rast_assimp_uv0.bmp</init_from></image></library_images>
  <library_effects><effect id="effect"><profile_COMMON>
    <newparam sid="surface"><surface type="2D"><init_from>image</init_from></surface></newparam>
    <newparam sid="sampler"><sampler2D><source>surface</source></sampler2D></newparam>
    <technique sid="common"><lambert><diffuse><texture texture="sampler" texcoord="CHANNEL1"/></diffuse></lambert></technique>
  </profile_COMMON></effect></library_effects>
  <library_materials><material id="material"><instance_effect url="#effect"/></material></library_materials>
  <library_geometries><geometry id="triangle"><mesh>
    <source id="positions"><float_array id="positions-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
      <technique_common><accessor source="#positions-array" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
    </source>
    <source id="uv0"><float_array id="uv0-array" count="6">0 0 1 0 0 1</float_array>
      <technique_common><accessor source="#uv0-array" count="3" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common>
    </source>
    <vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
    <triangles material="material-symbol" count="1"><input semantic="VERTEX" source="#vertices" offset="0"/><input semantic="TEXCOORD" source="#uv0" offset="1" set="0"/><p>0 0 1 1 2 2</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="scene"><node><instance_geometry url="#triangle"><bind_material><technique_common>
    <instance_material symbol="material-symbol" target="#material"><bind_vertex_input semantic="CHANNEL1" input_semantic="TEXCOORD" input_set="1"/></instance_material>
  </technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>)";

    constexpr const char *kBumpCollada = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <library_images><image id="bumpimg"><init_from>rast_assimp_height.bmp</init_from></image></library_images>
  <library_effects><effect id="effect"><profile_COMMON>
    <newparam sid="bumpsurface"><surface type="2D"><init_from>bumpimg</init_from></surface></newparam>
    <newparam sid="bumpsampler"><sampler2D><source>bumpsurface</source></sampler2D></newparam>
    <technique sid="common"><lambert>
      <diffuse><color>1 1 1 1</color></diffuse>
      <bump><texture texture="bumpsampler" texcoord="CHANNEL0"/></bump>
    </lambert></technique>
  </profile_COMMON></effect></library_effects>
  <library_materials><material id="material"><instance_effect url="#effect"/></material></library_materials>
  <library_geometries><geometry id="triangle"><mesh>
    <source id="positions"><float_array id="positions-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
      <technique_common><accessor source="#positions-array" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
    </source>
    <source id="uv0"><float_array id="uv0-array" count="6">0 0 1 0 0 1</float_array>
      <technique_common><accessor source="#uv0-array" count="3" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common>
    </source>
    <vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
    <triangles material="material-symbol" count="1"><input semantic="VERTEX" source="#vertices" offset="0"/><input semantic="TEXCOORD" source="#uv0" offset="1" set="0"/><p>0 0 1 1 2 2</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="scene"><node><instance_geometry url="#triangle"><bind_material><technique_common>
    <instance_material symbol="material-symbol" target="#material"/>
  </technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>)";

    // A 1x1 32-bit TGA, red with alpha 0.
    constexpr uint8_t k1x1_transparent_red_tga[] = {
        0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 32, 0x28, 0, 0, 255, 0,
    };

    std::string textured_x(const char *texture_name, float alpha)
    {
        return R"(xof 0303txt 0032
Frame Root {
  Mesh Triangle {
    3;
    0;0;0;,
    1;0;0;,
    0;1;0;;
    1;
    3;0,1,2;;
    MeshTextureCoords {
      3;
      0;0;,
      1;0;,
      0;1;;
    }
    MeshMaterialList {
      1;
      1;
      0;
      Material {
        0.2;0.4;0.6;)" +
               std::to_string(alpha) + R"(;;
        48.0;
        0.1;0.2;0.3;;
        0.05;0.1;0.15;;
        TextureFilename { ")" +
               texture_name + R"("; }
      }
    }
  }
})";
    }

    // Assimp routes the second texture to its HEIGHT slot by the file name.
    std::string textured_x_with_height(const char *texture_name, const char *height_name)
    {
        return R"(xof 0303txt 0032
Frame Root {
  Mesh Triangle {
    3;
    0;0;0;,
    1;0;0;,
    0;1;0;;
    1;
    3;0,1,2;;
    MeshTextureCoords {
      3;
      0;0;,
      1;0;,
      0;1;;
    }
    MeshMaterialList {
      1;
      1;
      0;
      Material {
        0.2;0.4;0.6;1.0;;
        48.0;
        0.1;0.2;0.3;;
        0.05;0.1;0.15;;
        TextureFilename { ")" +
               std::string(texture_name) + R"("; }
        TextureFilename { ")" +
               std::string(height_name) + R"("; }
      }
    }
  }
})";
    }

    // Assimp reports AMF's tiled="true" through its mapping-mode enum the other way round.
    constexpr const char *kAmfTiledTexture = R"(<?xml version="1.0" encoding="utf-8"?>
<amf unit="millimeter">
  <texture id="rt" width="1" height="1" depth="1" type="grayscale" tiled="true">AA==</texture>
  <texture id="gt" width="1" height="1" depth="1" type="grayscale" tiled="true">AA==</texture>
  <texture id="bt" width="1" height="1" depth="1" type="grayscale" tiled="true">AA==</texture>
  <object id="obj"><mesh>
    <vertices>
      <vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>0</x><y>1</y><z>0</z></coordinates></vertex>
    </vertices>
    <volume>
      <triangle><v1>0</v1><v2>1</v2><v3>2</v3>
        <texmap rtexid="rt" gtexid="gt" btexid="bt">
          <utex1>0</utex1><utex2>1</utex2><utex3>0</utex3>
          <vtex1>0</vtex1><vtex2>0</vtex2><vtex3>1</vtex3>
        </texmap>
      </triangle>
    </volume>
  </mesh></object>
</amf>)";

    constexpr const char *kAmfVertexColor = R"(<?xml version="1.0" encoding="utf-8"?>
<amf unit="millimeter">
  <object id="obj"><mesh>
    <vertices>
      <vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>0</x><y>1</y><z>0</z></coordinates></vertex>
    </vertices>
    <volume>
      <triangle><v1>0</v1><v2>1</v2><v3>2</v3>
        <color><r>1</r><g>0.5</g><b>0</b><a>0.25</a></color>
      </triangle>
    </volume>
  </mesh></object>
</amf>)";

    // Assimp gives a volume without a color source the color {0, 0, 0, 0}.
    constexpr const char *kAmfUncoloredTriangle = R"(<?xml version="1.0" encoding="utf-8"?>
<amf unit="millimeter">
  <object id="obj"><mesh>
    <vertices>
      <vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>0</x><y>1</y><z>0</z></coordinates></vertex>
    </vertices>
    <volume>
      <triangle><v1>0</v1><v2>1</v2><v3>2</v3></triangle>
    </volume>
  </mesh></object>
</amf>)";

    constexpr const char *kZupSmd = R"(version 1
nodes
0 "root" -1
end
skeleton
time 0
0 0 0 0 0 0 0
end
triangles
none
0 0 0 0  0 0 1  0 0
0 1 0 0  0 0 1  1 0
0 0 0 2  0 0 1  0 1
end
)";

    constexpr const char *kBvhMotionOnly = R"(HIERARCHY
ROOT hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  End Site
  {
    OFFSET 0 10 0
  }
}
MOTION
Frames: 1
Frame Time: 0
0 0 0 0 0 0
)";

    // Assimp stores X3D's repeatS="true" in an enum where 1 means clamp.
    constexpr const char *kX3dTexturedBox = R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange">
<Scene>
<Shape>
<Appearance>
<ImageTexture url="rast_assimp_red.bmp" repeatS="true" repeatT="true"/>
<Material diffuseColor="1 0 0"/>
</Appearance>
<Box size="1 1 1"/>
</Shape>
</Scene>
</X3D>)";

    // Color 7 is DXF's default; Assimp gives it a 0.6 gray that repeats 0.6 in alpha.
    constexpr const char *kDxfDefaultColorFace = "0\nSECTION\n2\nENTITIES\n0\n3DFACE\n8\nlayer0\n"
                                                 "10\n0.0\n20\n0.0\n30\n0.0\n"
                                                 "11\n1.0\n21\n0.0\n31\n0.0\n"
                                                 "12\n1.0\n22\n1.0\n32\n0.0\n"
                                                 "13\n0.0\n23\n1.0\n33\n0.0\n"
                                                 "62\n7\n0\nENDSEC\n0\nEOF\n";

    constexpr const char *kMd5MeshTriangle = "MD5Version 10\n"
                                             "commandline \"\"\n\n"
                                             "numJoints 1\n"
                                             "numMeshes 1\n\n"
                                             "joints {\n"
                                             "\t\"origin\"\t-1 ( 0 0 0 ) ( 0 0 0 )\n"
                                             "}\n\n"
                                             "mesh {\n"
                                             "\tshader \"rast_assimp_absent_texture\"\n\n"
                                             "\tnumverts 3\n"
                                             "\tvert 0 ( 0.0 0.0 ) 0 1 0\n"
                                             "\tvert 1 ( 1.0 0.0 ) 1 1 0\n"
                                             "\tvert 2 ( 0.0 1.0 ) 2 1 0\n\n"
                                             "\tnumtris 1\n"
                                             "\ttri 0 0 1 2\n\n"
                                             "\tnumweights 3\n"
                                             "\tweight 0 0 1 ( 0 0 0 )\n"
                                             "\tweight 1 0 1 ( 1 0 0 )\n"
                                             "\tweight 2 0 1 ( 0 1 0 )\n"
                                             "}\n";

    // OpenGEX defaults to Z-up; Assimp drops the up metric and converts nothing.
    constexpr const char *kOgexZupTriangle = R"(Metric (key = "distance") {float {1}}
Metric (key = "angle") {float {1}}
Metric (key = "time") {float {1}}
Metric (key = "up") {string {"z"}}

GeometryNode $node1
{
	Name {string {"Tri"}}
	ObjectRef {ref {$geometry1}}
	MaterialRef {ref {$material1}}

	Transform
	{
		float[16]
		{
			{0x3F800000, 0x00000000, 0x00000000, 0x00000000,
			 0x00000000, 0x3F800000, 0x00000000, 0x00000000,
			 0x00000000, 0x00000000, 0x3F800000, 0x00000000,
			 0xBEF33B00, 0x411804DE, 0x00000000, 0x3F800000}
		}
	}
}

GeometryObject $geometry1
{
	Mesh (primitive = "triangles")
	{
		VertexArray (attrib = "position")
		{
			float[3]
			{
				{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 2.0}
			}
		}

		IndexArray
		{
			unsigned_int32[3]
			{
				{0, 1, 2}
			}
		}
	}
}

Material $material1
{
	Name {string {"mat"}}
	Color (attrib = "diffuse") {float[3] {{1.0, 1.0, 1.0}}}
}
)";

    void append_i16_le(std::string &out, int16_t v)
    {
        put_le(out, static_cast<uint16_t>(v), 2);
    }

    // SCAL removes Assimp's default x30 terrain scale. Chunks are four-byte aligned.
    std::string terragen_flat_grid()
    {
        std::string out = "TERRAGENTERRAIN ";
        out += "SCAL";
        put_f32_le(out, 1.0f);
        put_f32_le(out, 1.0f);
        put_f32_le(out, 1.0f);
        out += "SIZE";
        append_i16_le(out, 3); // the grid is the value plus 1 on each axis
        out.append(2, '\0');
        out += "ALTW";
        append_i16_le(out, 0); // Assimp replaces a height scale of 0 with 1
        append_i16_le(out, 0); // base height
        for (int i = 0; i < 16; i++)
        {
            append_i16_le(out, 100);
        }
        return out;
    }

    // XPTS and YPTS have two-byte bodies, so they test the chunk alignment.
    std::string terragen_declared_grid()
    {
        std::string out = "TERRAGENTERRAIN ";
        out += "XPTS";
        append_i16_le(out, 129);
        out.append(2, '\0');
        out += "YPTS";
        append_i16_le(out, 129);
        out.append(2, '\0');
        out += "ALTW";
        append_i16_le(out, 0);
        append_i16_le(out, 0);
        for (int i = 0; i < 129 * 129; i++)
        {
            append_i16_le(out, 0);
        }
        return out;
    }

    // One triangle with three texture coordinates and one frame, and a skin that names an
    // absent file. Assimp requires every region to end before the end of the file.
    std::string md2_triangle()
    {
        constexpr uint32_t header_size = 17 * 4;
        constexpr uint32_t offset_skins = header_size;
        constexpr uint32_t offset_texcoords = offset_skins + 64;
        constexpr uint32_t offset_triangles = offset_texcoords + (3 * 4);
        constexpr uint32_t offset_frames = offset_triangles + 12;
        constexpr uint32_t frame_size = 40 + (3 * 4);
        constexpr uint32_t offset_end = offset_frames + frame_size;

        std::string out;
        for (const uint32_t field : { 0x32504449u, 8u, 4u, 4u, frame_size, 1u, 3u, 3u, 1u, 0u, 1u, offset_skins,
                                      offset_texcoords, offset_triangles, offset_end, offset_frames, offset_end })
        {
            put_le(out, field, 4);
        }
        std::string skin = "rast_assimp_absent.bmp";
        skin.resize(64, '\0');
        out += skin;
        for (const uint32_t st : { 0u, 0u, 4u, 0u, 0u, 4u })
        {
            put_le(out, st, 2);
        }
        for (const uint32_t index : { 0u, 1u, 2u, 0u, 1u, 2u })
        {
            put_le(out, index, 2);
        }
        for (const float value : { 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f })
        {
            put_f32_le(out, value);
        }
        std::string name = "frame0";
        name.resize(16, '\0');
        out += name;
        for (const uint32_t vertex : { 0u, 10u, 10u << 8u })
        {
            put_le(out, vertex, 4);
        }
        out.append(128, '\0');
        return out;
    }
} // namespace

TEST(assimp_scene, embedded_format_hint_is_bounded_to_the_descriptor)
{
    aiTexture texture;
    std::memcpy(texture.achFormatHint, "rgba8888X", sizeof texture.achFormatHint);
    ASSERT_TRUE(importer::assimp::embedded_format_hint(texture) == "rgba8888");

    std::memset(texture.achFormatHint, 'X', sizeof texture.achFormatHint);
    std::memcpy(texture.achFormatHint, "webp", 5);
    ASSERT_TRUE(importer::assimp::embedded_format_hint(texture) == "webp");
}

// HL1 MDL and AMF use the same hint for opposite byte layouts.
TEST(assimp_scene, embedded_texel_layout_gates_raw_bytes_on_amf_origin)
{
    using importer::assimp::TexelLayout;
    ASSERT_EQ(importer::assimp::embedded_texel_layout("rgba8888", true), TexelLayout::RgbaInterleaved);
    ASSERT_EQ(importer::assimp::embedded_texel_layout("rgba8880", true), TexelLayout::RgbaInterleaved);
    ASSERT_EQ(importer::assimp::embedded_texel_layout("rgba8000", true), TexelLayout::RgbaInterleaved);
    ASSERT_EQ(importer::assimp::embedded_texel_layout("rgba8888", false), TexelLayout::ArgbTexels);
    ASSERT_EQ(importer::assimp::embedded_texel_layout("", true), TexelLayout::ArgbTexels);
    ASSERT_EQ(importer::assimp::embedded_texel_layout("", false), TexelLayout::ArgbTexels);
    ASSERT_EQ(importer::assimp::embedded_texel_layout("png", true), TexelLayout::ArgbTexels);
    // AMF leaves the ninth hint byte uninitialized.
    ASSERT_EQ(
        importer::assimp::embedded_texel_layout(std::string_view("rgba8880B", 9), true), TexelLayout::RgbaInterleaved
    );
    ASSERT_EQ(importer::assimp::embedded_texel_layout("rgba8828", true), TexelLayout::ArgbTexels);
}

// Assimp's prefix lookup can write a longer Blender property through the one int slot.
TEST(assimp_scene, blend_func_ignores_a_longer_key_sharing_its_prefix)
{
    aiMaterial material;
    const aiColor3D diffuse(0.25f, 0.5f, 0.75f);
    material.AddProperty(&diffuse, 1, "$mat.blend.diffuse.color", 0, 0);
    int blend_func = -1;
    ASSERT_FALSE(importer::assimp::get_blend_func(material, blend_func));
    ASSERT_EQ(blend_func, -1);
}

TEST(assimp_scene, blend_func_is_found_behind_a_longer_key_sharing_its_prefix)
{
    aiMaterial material;
    const aiColor3D diffuse(0.25f, 0.5f, 0.75f);
    material.AddProperty(&diffuse, 1, "$mat.blend.diffuse.color", 0, 0);
    const int mode = static_cast<int>(aiBlendMode_Additive);
    material.AddProperty(&mode, 1, AI_MATKEY_BLEND_FUNC);
    int blend_func = -1;
    ASSERT_TRUE(importer::assimp::get_blend_func(material, blend_func));
    ASSERT_EQ(blend_func, static_cast<int>(aiBlendMode_Additive));
}

TEST(assimp_scene, blend_func_is_absent_when_no_material_key_carries_it)
{
    aiMaterial material;
    int blend_func = -1;
    ASSERT_FALSE(importer::assimp::get_blend_func(material, blend_func));
    ASSERT_EQ(blend_func, -1);
}

namespace
{
    // The material Assimp writes for an additive surface: its blend function and, where the
    // format states an amount, OPACITY.
    scene::Material additive_material(const char *extension, std::optional<float> opacity)
    {
        aiScene source;
        source.mNumMaterials = 1;
        source.mMaterials = new aiMaterial *[1];
        source.mMaterials[0] = new aiMaterial();
        const int additive = aiBlendMode_Additive;
        source.mMaterials[0]->AddProperty(&additive, 1, AI_MATKEY_BLEND_FUNC);
        if (opacity)
        {
            source.mMaterials[0]->AddProperty(&*opacity, 1, AI_MATKEY_OPACITY);
        }
        importer::ImportContext ctx;
        scene::Scene out;
        (void)importer::assimp::read_materials(source, extension, false, ctx, out);
        if (out.materials.size() != 1)
        {
            ASSERT_FAIL("expected one material");
        }
        return out.materials[0];
    }
} // namespace

// LightWave's ADTR amount scales the surface color it adds, which is the additive pass's opacity.
TEST(assimp_scene, lwo_additive_surface_keeps_its_amount_as_opacity)
{
    const scene::Material material = additive_material(".lwo", 0.75f);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Additive);
    ASSERT_NEAR(material.phong.value_or(scene::Phong{}).opacity, 0.75f, 0.0f);
}

// Quake 3's `blendFunc add` is GL_ONE GL_ONE: the stage adds its full color.
TEST(assimp_scene, md3_additive_shader_reads_as_additive)
{
    const scene::Material material = additive_material(".md3", std::nullopt);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Additive);
    ASSERT_NEAR(material.phong.value_or(scene::Phong{}).opacity, 1.0f, 0.0f);
}

// Half-Life's STUDIO_NF_ADDITIVE textures add their full color on an opaque entity.
TEST(assimp_scene, mdl_additive_texture_reads_as_additive)
{
    const scene::Material material = additive_material(".mdl", std::nullopt);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Additive);
    ASSERT_NEAR(material.phong.value_or(scene::Phong{}).opacity, 1.0f, 0.0f);
}

// The real malformed 3MF that trips an Assimp assertion leaks under sanitizers, so the
// handler is called directly once an import has installed it.
TEST(assimp_scene, an_assert_violation_reports_instead_of_aborting)
{
    const std::filesystem::path absent = std::filesystem::temp_directory_path() / "rasterminal_assimp_absent.dae";
    std::error_code ec;
    std::filesystem::remove(absent, ec);
    ASSERT_FALSE(import_path(platform::path_utf8(absent)).ok);
#ifdef ASSIMP_BUILD_DEBUG
    Assimp::aiAssertViolation("rasterminal test violation", __FILE__, __LINE__);
#endif
}

TEST(assimp_scene, uppercase_off_quad_is_triangulated)
{
    const scene::Scene scene =
        import_default_ok("rasterminal_assimp_quad.OFF", "OFF\n4 1 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n");
    ASSERT_EQ(world_triangles(scene).size(), size_t{ 2 });
}

TEST(assimp_scene, motion_only_files_are_rejected)
{
    struct Case
    {
        const char *name;
        const char *contents;
        const char *error;
    };
    for (const Case &c : { Case{ "rasterminal_assimp_anim.md5anim", "MD5Version 10\nnumFrames 1\n",
                                 "MD5 animation and camera files hold no model geometry" },
                           Case{ "rasterminal_assimp_motion.bvh", kBvhMotionOnly,
                                 "BVH motion-capture format is unsupported because it provides no model geometry" },
                           Case{ "rasterminal_assimp_motion.csm", "$Filename motion.csm\n",
                                 "CSM motion-capture format is unsupported because it provides no model geometry" } })
    {
        const TempModel file(c.name, c.contents);
        const importer::ImportResult result = import_default(file.path());
        ASSERT_FALSE(result.ok);
        if (result.error != c.error)
        {
            ASSERT_FAIL(std::string(c.name) + ": " + result.error);
        }
    }
}

TEST(assimp_scene, collada_node_transform_places_the_mesh)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_transform", kTriangleCollada, ".dae");
    const Bounds bounds = world_bounds(scene);
    ASSERT_NEAR(bounds.lo.x, 0.0, 1e-5);
    ASSERT_NEAR(bounds.lo.y, 3.0, 1e-5);
    ASSERT_NEAR(bounds.lo.z, 4.0, 1e-5);
    ASSERT_NEAR(bounds.hi.x, 2.0, 1e-5);
    ASSERT_NEAR(bounds.hi.y, 6.0, 1e-5);
    ASSERT_NEAR(bounds.hi.z, 4.0, 1e-5);
}

TEST(assimp_scene, missing_second_uv_set_is_kept)
{
    const TempModel texture("rast_assimp_uv0.bmp", file_bytes(k1x1_red_bmp));
    const scene::Scene scene = import_scene_ok("rast_assimp_uv1_fallback", kUv1FallbackCollada, ".dae");
    const scene::Phong phong = only_material(scene).phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    // The scene keeps the authored set even though the mesh lacks it; the renderer resolves it.
    ASSERT_EQ(phong.diffuse_texture.uv_set, uint32_t{ 1 });
}

TEST(assimp_scene, x_maps_material_texture_and_alpha)
{
    const TempModel texture("rast_assimp_red.bmp", file_bytes(k1x1_red_bmp));
    const scene::Scene scene = import_scene_ok("rast_assimp_material", textured_x("rast_assimp_red.bmp", 0.5f), ".x");
    const scene::Material &material = only_material(scene);
    ASSERT_TRUE(material.phong.has_value());
    const scene::Phong phong = material.phong.value_or(scene::Phong{});
    ASSERT_NEAR(phong.diffuse.x, 0.2f, 1e-5f);
    ASSERT_NEAR(phong.diffuse.y, 0.4f, 1e-5f);
    ASSERT_NEAR(phong.diffuse.z, 0.6f, 1e-5f);
    ASSERT_NEAR(phong.opacity, 0.5f, 1e-5f);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Blend);
    ASSERT_EQ(scene.textures.size(), size_t{ 1 });
    ASSERT_EQ(top_level(scene, phong.diffuse_texture).pixels[0], uint8_t{ 255 });
}

TEST(assimp_scene, x_preserves_fully_transparent_materials)
{
    const TempModel texture("rast_assimp_zero_alpha.bmp", file_bytes(k1x1_red_bmp));
    const scene::Scene scene =
        import_scene_ok("rast_assimp_zero_alpha", textured_x("rast_assimp_zero_alpha.bmp", 0.0f), ".x");
    const scene::Material &material = only_material(scene);
    ASSERT_NEAR(material.phong.value_or(scene::Phong{}).opacity, 0.0f, 0.0f);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Blend);
}

TEST(assimp_scene, diffuse_texture_alpha_does_not_enable_blending)
{
    const TempModel texture("rast_assimp_transparent.tga", file_bytes(k1x1_transparent_red_tga));
    const scene::Scene scene =
        import_scene_ok("rast_assimp_opaque_texture", textured_x("rast_assimp_transparent.tga", 1.0f), ".x");
    const scene::Material &material = only_material(scene);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Unspecified);
    const scene::Phong phong = material.phong.value_or(scene::Phong{});
    ASSERT_EQ(top_level(scene, phong.diffuse_texture).pixels[3], uint8_t{ 0 });
}

TEST(assimp_scene, amf_tiled_texture_maps_to_repeat_wrap)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_tiled", kAmfTiledTexture, ".amf");
    const scene::Phong phong = only_material(scene).phong.value_or(scene::Phong{});
    ASSERT_EQ(sampler_of(scene, phong.diffuse_texture).wrap_s, scene::Wrap::Repeat);
    ASSERT_EQ(sampler_of(scene, phong.diffuse_texture).wrap_t, scene::Wrap::Repeat);
}

TEST(assimp_scene, amf_translucent_vertex_color_keeps_its_alpha)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_vcolor", kAmfVertexColor, ".amf");
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    const scene::ColorSet &colors = primitive.vertices.colors[0];
    ASSERT_TRUE(colors.has_alpha);
    ASSERT_EQ(colors.values.size(), primitive.vertices.positions.size());
    for (const vec4 &color : colors.values)
    {
        ASSERT_NEAR(color.x, 1.0f, 1e-5f);
        ASSERT_NEAR(color.y, 0.5f, 1e-5f);
        ASSERT_NEAR(color.z, 0.0f, 1e-5f);
        ASSERT_NEAR(color.w, 0.25f, 1e-5f);
    }
}

TEST(assimp_scene, amf_uncolored_volume_is_not_read_as_black_transparent)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_uncolored", kAmfUncoloredTriangle, ".amf");
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    const scene::ColorSet &colors = primitive.vertices.colors[0];
    ASSERT_FALSE(colors.has_alpha);
    for (const vec4 &color : colors.values)
    {
        ASSERT_NEAR(color.x, 1.0f, 0.0f);
        ASSERT_NEAR(color.y, 1.0f, 0.0f);
        ASSERT_NEAR(color.z, 1.0f, 0.0f);
        ASSERT_NEAR(color.w, 1.0f, 0.0f);
    }
}

// AMF is Z-up per ISO/ASTM 52915 and Assimp converts nothing.
TEST(assimp_scene, amf_zup_geometry_is_turned_to_yup)
{
    const scene::Scene scene = import_scene_ok(
        "rasterminal_assimp_zup", R"(<?xml version="1.0" encoding="utf-8"?>
<amf unit="millimeter">
  <object id="obj"><mesh>
    <vertices>
      <vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>1</x><y>0</y><z>0</z></coordinates></vertex>
      <vertex><coordinates><x>0</x><y>-1</y><z>2</z></coordinates></vertex>
    </vertices>
    <volume>
      <triangle><v1>0</v1><v2>1</v2><v3>2</v3></triangle>
    </volume>
  </mesh></object>
</amf>)",
        ".amf"
    );
    ASSERT_EQ(scene.source.up, scene::Axis::PosZ);
    ASSERT_NEAR(world_bounds(scene).hi.y, 2.0, 1e-5);
}

TEST(assimp_scene, malformed_native_model_is_not_retried_through_assimp)
{
    const TempModel file("rasterminal_assimp_no_retry.obj", "this is not an obj\n");
    const importer::ImportResult result = import_default(file.path());
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error.find("Assimp") == std::string::npos);
    for (const std::string &message : result.diagnostics.messages())
    {
        ASSERT_TRUE(message.find("Assimp") == std::string::npos);
    }
}

TEST(assimp_scene, smd_zup_geometry_is_turned_to_yup)
{
    const scene::Scene scene = import_default_ok("rasterminal_assimp_zup.smd", kZupSmd);
    const Bounds bounds = world_bounds(scene);
    ASSERT_NEAR(bounds.hi.y, 2.0, 1e-5);
    ASSERT_NEAR(bounds.lo.z, 0.0, 1e-5);
    ASSERT_NEAR(bounds.hi.z, 0.0, 1e-5);
}

TEST(assimp_scene, terragen_grid_is_turned_to_yup_and_faces_the_sky)
{
    const scene::Scene scene = import_default_ok("rasterminal_assimp_terrain.ter", terragen_flat_grid());
    const Bounds bounds = world_bounds(scene);
    ASSERT_NEAR(bounds.lo.y, 100.0, 1e-3);
    ASSERT_NEAR(bounds.hi.y, 100.0, 1e-3);
    ASSERT_NEAR(bounds.lo.z, -3.0, 1e-5);
    ASSERT_NEAR(bounds.hi.z, 0.0, 1e-5);
    // Assimp winds the quads clockwise seen from above.
    for (const WorldTriangle &t : world_triangles(scene))
    {
        const scene::dvec3 ab = { t[1].x - t[0].x, t[1].y - t[0].y, t[1].z - t[0].z };
        const scene::dvec3 ac = { t[2].x - t[0].x, t[2].y - t[0].y, t[2].z - t[0].z };
        ASSERT_TRUE((ab.z * ac.x) - (ab.x * ac.z) > 0.0);
    }
}

TEST(assimp_scene, terragen_declared_grid_loads)
{
    const scene::Scene scene = import_default_ok("rasterminal_assimp_xpts.ter", terragen_declared_grid());
    ASSERT_FALSE(world_triangles(scene).empty());
    // Terragen states no normals, so they come from the turned faces, not from the authored winding.
    for (const scene::Mesh &mesh : scene.meshes)
    {
        for (const scene::Primitive &primitive : mesh.primitives)
        {
            ASSERT_TRUE(primitive.vertices.normals.empty());
        }
    }
}

// DXF's default gray repeats 0.6 in alpha, and its 0.05 ambient and specular are Assimp's.
TEST(assimp_scene, dxf_default_color_states_no_opacity_or_ambient)
{
    const scene::Scene scene = import_default_ok("rasterminal_assimp_face.dxf", kDxfDefaultColorFace);
    const scene::Material &material = only_material(scene);
    ASSERT_EQ(material.alpha_mode, scene::AlphaMode::Unspecified);
    const scene::Phong phong = material.phong.value_or(scene::Phong{});
    ASSERT_NEAR(phong.opacity, 1.0f, 0.0f);
    ASSERT_NEAR(phong.ambient.x, 0.0f, 0.0f);
    ASSERT_NEAR(phong.specular.x, 0.0f, 0.0f);
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    ASSERT_FALSE(primitive.vertices.colors[0].has_alpha);
}

// RAW names a texture but has no texture coordinates.
TEST(assimp_scene, raw_texture_slot_without_uvs_is_dropped)
{
    const TempModel texture("rast_assimp_raw_tex.bmp", file_bytes(k1x1_red_bmp));
    const scene::Scene scene =
        import_default_ok("rasterminal_assimp_lines.raw", "rast_assimp_raw_tex.bmp\n0 0 0 1 0 0 0 1 0\n");
    ASSERT_FALSE(world_triangles(scene).empty());
    ASSERT_TRUE(scene.textures.empty());
    ASSERT_TRUE(scene.images.empty());
}

TEST(assimp_scene, x3d_repeat_bools_map_to_repeat_wrap)
{
    const TempModel texture("rast_assimp_red.bmp", file_bytes(k1x1_red_bmp));
    const scene::Scene scene = import_scene_ok("rast_assimp_box", kX3dTexturedBox, ".x3d");
    const scene::Phong phong = only_material(scene).phong.value_or(scene::Phong{});
    ASSERT_EQ(sampler_of(scene, phong.diffuse_texture).wrap_s, scene::Wrap::Repeat);
    ASSERT_EQ(sampler_of(scene, phong.diffuse_texture).wrap_t, scene::Wrap::Repeat);
}

// Assimp joins X3D's fallback URLs into one string.
TEST(assimp_scene, x3d_multi_url_takes_the_first)
{
    const TempModel texture("rast_assimp_multi.bmp", file_bytes(k1x1_red_bmp));
    const scene::Scene scene = import_scene_ok(
        "rast_assimp_multi", R"(<?xml version="1.0" encoding="UTF-8"?>
<X3D profile="Interchange">
<Scene>
<Shape>
<Appearance>
<ImageTexture url='"rast_assimp_multi.bmp" "rast_assimp_missing.png"'/>
<Material diffuseColor="1 0 0"/>
</Appearance>
<Box size="1 1 1"/>
</Shape>
</Scene>
</X3D>)",
        ".x3d"
    );
    const scene::Phong phong = only_material(scene).phong.value_or(scene::Phong{});
    ASSERT_TRUE(image_of(scene, phong.diffuse_texture).path == texture.path());
    ASSERT_EQ(top_level(scene, phong.diffuse_texture).pixels[0], uint8_t{ 255 });
}

TEST(assimp_scene, collada_shared_diffuse_and_bump_image)
{
    const TempModel image("rast_assimp_height.bmp", file_bytes(k1x1_gray_bmp));
    std::string dae = kBumpCollada;
    const std::string diffuse = "<diffuse><color>1 1 1 1</color></diffuse>";
    const size_t pos = dae.find(diffuse);
    ASSERT_TRUE(pos != std::string::npos);
    dae.replace(pos, diffuse.size(), R"(<diffuse><texture texture="bumpsampler" texcoord="CHANNEL0"/></diffuse>)");
    const scene::Scene scene = import_scene_ok("rast_assimp_shared_roles", dae, ".dae");
    const scene::Material &material = only_material(scene);
    const scene::Phong phong = material.phong.value_or(scene::Phong{});
    ASSERT_EQ(top_level(scene, phong.diffuse_texture).pixels[2], uint8_t{ 128 });
    ASSERT_EQ(top_level(scene, material.bump_texture).pixels[2], uint8_t{ 128 });
    ASSERT_FALSE(material.normal_texture.valid());
}

TEST(assimp_scene, x_height_texture_reaches_the_bump_slot)
{
    const TempModel diffuse("rast_assimp_red.bmp", file_bytes(k1x1_red_bmp));
    const TempModel bump("rast_assimp_height.bmp", file_bytes(k1x1_gray_bmp));
    const scene::Scene scene = import_scene_ok(
        "rast_assimp_height", textured_x_with_height("rast_assimp_red.bmp", "rast_assimp_height.bmp"), ".x"
    );
    const scene::Material &material = only_material(scene);
    ASSERT_FALSE(material.normal_texture.valid());
    ASSERT_TRUE(image_of(scene, material.bump_texture).path == bump.path());
    ASSERT_EQ(top_level(scene, material.bump_texture).pixels[0], uint8_t{ 128 });
}

TEST(assimp_scene, x_missing_height_texture_does_not_decode)
{
    const TempModel diffuse("rast_assimp_red.bmp", file_bytes(k1x1_red_bmp));
    const scene::Scene scene = import_scene_ok(
        "rast_assimp_bump", textured_x_with_height("rast_assimp_red.bmp", "rast_assimp_colored_height.bmp"), ".x"
    );
    const scene::Material &material = only_material(scene);
    ASSERT_FALSE(material.normal_texture.valid());
    ASSERT_TRUE(image_of(scene, material.bump_texture).levels.empty());
}

TEST(assimp_scene, md5mesh_loads_despite_a_corrupt_anim_sidecar)
{
    const TempModel corrupt_anim("rasterminal_assimp_dude.md5anim", "MD5Version 10\ngarbage {\n");
    const scene::Scene scene = import_default_ok("rasterminal_assimp_dude.md5mesh", kMd5MeshTriangle);
    ASSERT_EQ(world_triangles(scene).size(), size_t{ 1 });
}

TEST(assimp_scene, md5mesh_long_commandline_is_accepted)
{
    std::string contents = kMd5MeshTriangle;
    const size_t command = contents.find("commandline \"\"");
    ASSERT_TRUE(command != std::string::npos);
    contents.replace(command, 14, "commandline \"" + std::string(size_t{ 70 } * 1024, 'x') + "\"");
    const scene::Scene scene = import_default_ok("rasterminal_assimp_long_command.md5mesh", contents);
    ASSERT_EQ(world_triangles(scene).size(), size_t{ 1 });
}

// Assimp's MD2 material carries a hardcoded specular color and ambient.
TEST(assimp_scene, md2_synthetic_specular_is_ignored)
{
    const scene::Scene scene = import_default_ok("rasterminal_assimp_tris.md2", md2_triangle());
    ASSERT_EQ(world_triangles(scene).size(), size_t{ 1 });
    const scene::Phong phong = only_material(scene).phong.value_or(scene::Phong{});
    ASSERT_NEAR(phong.diffuse.x, 1.0f, 1e-5f);
    ASSERT_NEAR(phong.specular.x, 0.0f, 0.0f);
    ASSERT_NEAR(phong.specular.y, 0.0f, 0.0f);
    ASSERT_NEAR(phong.ambient.x, 0.0f, 0.0f);
}

// Irrlicht's six-digit colors leave Assimp's alpha at 0.
TEST(assimp_scene, irrmesh_six_digit_hex_colors_stay_opaque)
{
    const scene::Scene scene = import_default_ok("rasterminal_assimp_hex.irrmesh", R"(<?xml version="1.0"?>
<mesh>
  <buffer>
    <material/>
    <vertices vertexCount="3" type="standard">
0 0 0 0 0 1 ff0000 0 0
1 0 0 0 0 1 00ff00 1 0
0 1 0 0 0 1 ff0000 0 1</vertices>
    <indices indexCount="3">0 1 2</indices>
  </buffer>
</mesh>)");
    const scene::Primitive &primitive = only_primitive(scene);
    ASSERT_EQ(primitive.vertices.colors.size(), size_t{ 1 });
    ASSERT_FALSE(primitive.vertices.colors[0].has_alpha);
}

TEST(assimp_scene, ogex_zup_default_is_turned_to_yup)
{
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_zup", kOgexZupTriangle, ".ogex");
    ASSERT_EQ(scene.source.up, scene::Axis::PosZ);
    const Bounds bounds = world_bounds(scene);
    ASSERT_NEAR(bounds.hi.y - bounds.lo.y, 2.0, 1e-5);
    ASSERT_TRUE(bounds.hi.z - bounds.lo.z < 0.5);

    std::string yup = kOgexZupTriangle;
    const size_t value = yup.find("\"z\"}}");
    ASSERT_TRUE(value != std::string::npos);
    yup.replace(value, 5, "\"y\"}}");
    const scene::Scene kept = import_scene_ok("rasterminal_assimp_yup", yup, ".ogex");
    ASSERT_EQ(kept.source.up, scene::Axis::PosY);
    const Bounds kept_bounds = world_bounds(kept);
    ASSERT_NEAR(kept_bounds.hi.z - kept_bounds.lo.z, 2.0, 1e-5);
    ASSERT_TRUE(kept_bounds.hi.y - kept_bounds.lo.y < 0.5);
}

TEST(assimp_scene, amf_ignores_texture_text_in_comments_and_cdata)
{
    std::string contents = kAmfTexturedTriangle;
    const size_t root_start = contents.find("<amf");
    ASSERT_TRUE(root_start != std::string::npos);
    const size_t root = contents.find('>', root_start);
    ASSERT_TRUE(root != std::string::npos);
    contents.insert(
        root + 1, "<!-- <texture width=\"65536\" height=\"65536\" depth=\"2\"> -->\n"
                  "<![CDATA[<texture width=\"65536\" height=\"65536\" depth=\"2\">]]>\n"
    );
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_texture_markup", contents, ".amf");
    ASSERT_EQ(scene.images.size(), size_t{ 1 });
}

TEST(assimp_scene, amf_accepts_a_long_texture_opening_tag)
{
    std::string contents = kAmfTexturedTriangle;
    const size_t width = contents.find("width=\"1\"");
    ASSERT_TRUE(width != std::string::npos);
    contents.insert(width, "note=\"" + std::string(size_t{ 5 } * 1024, 'x') + "\" ");
    const scene::Scene scene = import_scene_ok("rasterminal_assimp_long_texture_tag", contents, ".amf");
    ASSERT_EQ(scene.images.size(), size_t{ 1 });
}
