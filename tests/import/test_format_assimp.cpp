#include "tests/test.h"

#include "src/import/context.h"
#include "src/import/formats/assimp_geometry.h"
#include "src/import/formats/assimp_materials.h"
#include "src/import/formats/assimp_objects.h"
#include "src/import/formats/formats.h"
#include "src/import/images.h"
#include "src/import/import.h"
#include "src/import/registry.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/material.h>
#include <assimp/mesh.h>
#include <assimp/scene.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace
{
    const importer::FormatHandler ASSIMP_TABLE[] = {
        { "Assimp test", { ".dae", ".off", ".ac", ".x", ".amf", ".nff", ".enff", ".ogex" }, importer::load_assimp },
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

    bool has_note(const importer::ImportResult &result, const std::string &message)
    {
        const std::vector<std::string> &messages = result.diagnostics.messages();
        return std::find(messages.begin(), messages.end(), message) != messages.end();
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

TEST(assimp_scene, collada_phong)
{
    const TempModel image("rasterminal_assimp_phong.png", "");
    std::vector<ColladaMaterial> materials(2);
    materials[0].name = "colored";
    // Collada exporters write a template 0.1 ambient, 0.4 specular and shininess 10.
    materials[0].body = R"(<emission><color>0.2 0.3 0.4 1</color></emission>)"
                        R"(<ambient><color>0.1 0.1 0.1 1</color></ambient>)"
                        R"(<diffuse><color>0.2 0.4 0.6 1</color></diffuse>)"
                        R"(<specular><color>0.4 0.4 0.4 1</color></specular>)"
                        R"(<shininess><float>10</float></shininess>)";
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
    // The template values mean absent, so the scene's Phong defaults stay.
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
    importer::decode_images(scene, 1, diagnostics);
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
    const std::vector<uint32_t> invented_map = importer::assimp::read_materials(invented, ".dae", ctx, out);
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
    const std::vector<uint32_t> authored_map = importer::assimp::read_materials(authored, ".x", ctx, kept);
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
    (void)importer::assimp::read_materials(source, ".3ds", ctx, out);

    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    const scene::Phong phong = out.materials[0].phong.value_or(scene::Phong{});
    ASSERT_NEAR(phong.specular.x, 1.0f, 0.0f);
    ASSERT_NEAR(phong.shininess_strength, 2.0f, 0.0f);
    ASSERT_NEAR(phong.transmission_filter.y, 0.5f, 0.0f);
    ASSERT_NEAR(phong.reflective.x, 0.5f, 0.0f);
    ASSERT_NEAR(phong.reflectivity, 0.3f, 0.0f);
    ASSERT_NEAR(phong.optical_density, 1.33f, 0.0f);
    ASSERT_NEAR(out.materials[0].ior, 1.33f, 0.0f);
    ASSERT_TRUE(out.materials[0].bump_texture.valid());
    ASSERT_NEAR(out.materials[0].bump_texture.scale, 4.0f, 0.0f);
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
    const std::vector<uint32_t> material_map = importer::assimp::read_materials(source, ".mdl", ctx, out);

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
    const std::vector<uint32_t> material_map = importer::assimp::read_materials(source, ".x", ctx, out);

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
    const std::vector<uint32_t> material_map = importer::assimp::read_materials(source, ".x", ctx, out);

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
    const std::vector<uint32_t> material_map = importer::assimp::read_materials(source, ".x", ctx, out);

    ASSERT_EQ(material_map[0], uint32_t{ 0 });
    const scene::Phong phong = out.materials[0].phong.value_or(scene::Phong{});
    ASSERT_TRUE(phong.diffuse_texture.valid());
    // The first mesh maps channel 2 to set 1; the second would say 2.
    ASSERT_EQ(phong.diffuse_texture.uv_set, uint32_t{ 1 });
    const std::vector<std::string> &messages = ctx.diagnostics.messages();
    ASSERT_TRUE(
        std::find(
            messages.begin(), messages.end(),
            "material 'shared': its meshes disagree on UV channel 2, using the first mesh's set"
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
    const std::vector<uint32_t> material_map = importer::assimp::read_materials(source, ".nff", ctx, out);

    ASSERT_EQ(out.materials.size(), size_t{ 1 });
    const scene::Material &material = out.materials[0];
    ASSERT_TRUE(material.model == scene::ShadingModel::Unlit);
    ASSERT_TRUE(material.base_color_texture.valid());
    ASSERT_TRUE(material.phong.has_value());
    ASSERT_EQ(material.phong->diffuse_texture.texture, material.base_color_texture.texture);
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
    ASSERT_TRUE(importer::assimp::read_primitive(*mesh, {}, fixes, ctx, converted.primitives.emplace_back()));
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
    ASSERT_NEAR(animation.start, 0.0, 0.0);
    // 48 ticks at the file's rate of 24 per second.
    ASSERT_NEAR(animation.end, 2.0, 1e-9);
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
