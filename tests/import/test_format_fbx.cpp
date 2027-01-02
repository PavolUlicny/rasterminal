#include "tests/image_fixtures.h"
#include "tests/test.h"

#include "src/import/formats/formats.h"
#include "src/import/import.h"
#include "src/import/registry.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/platform/path.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace
{
    const importer::FormatHandler FBX_TABLE[] = {
        { "FBX", { ".fbx" }, importer::load_fbx },
    };

    // The header and settings of every fixture: FBX 7.4, Z up, -Y front, X right (right-handed),
    // 2.54 cm units.
    std::string fbx_document(const std::string &objects, const std::string &connections)
    {
        return "; FBX 7.4.0 project file\n"
               "FBXHeaderExtension:  {\n"
               "\tFBXHeaderVersion: 1003\n"
               "\tFBXVersion: 7400\n"
               "\tCreator: \"rasterminal test\"\n"
               "}\n"
               "GlobalSettings:  {\n"
               "\tVersion: 1000\n"
               "\tProperties70:  {\n"
               "\t\tP: \"UpAxis\", \"int\", \"Integer\", \"\",2\n"
               "\t\tP: \"UpAxisSign\", \"int\", \"Integer\", \"\",1\n"
               "\t\tP: \"FrontAxis\", \"int\", \"Integer\", \"\",1\n"
               "\t\tP: \"FrontAxisSign\", \"int\", \"Integer\", \"\",-1\n"
               "\t\tP: \"CoordAxis\", \"int\", \"Integer\", \"\",0\n"
               "\t\tP: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1\n"
               "\t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",2.54\n"
               "\t}\n"
               "}\n"
               "Objects:  {\n" +
               objects +
               "}\n"
               "Connections:  {\n" +
               connections + "}\n";
    }

    class FbxFile
    {
      public:
        FbxFile(const std::string &name, const std::string &text)
            : path_(platform::path_utf8(std::filesystem::temp_directory_path() / ("rasterminal_format_fbx_" + name)))
        {
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(text.data(), 1, text.size(), out);
            const int closed = std::fclose(out);
            if (written != text.size() || closed != 0)
            {
                std::remove(path_.c_str());
                ASSERT_FAIL("short write while building an FBX fixture");
            }
        }
        ~FbxFile()
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
        FbxFile(const FbxFile &) = delete;
        FbxFile &operator=(const FbxFile &) = delete;
        FbxFile(FbxFile &&) = delete;
        FbxFile &operator=(FbxFile &&) = delete;

        [[nodiscard]] const std::string &path() const noexcept { return path_; }

      private:
        std::string path_;
    };

    importer::ImportResult import_fbx_text(const std::string &name, const std::string &text)
    {
        const FbxFile file(name + ".fbx", text);
        return importer::import_scene(
            file.path(), importer::ImportOptions{}, importer::HandlerTable{ FBX_TABLE, std::size(FBX_TABLE) }
        );
    }

    importer::ImportResult
    import_fbx(const std::string &name, const std::string &objects, const std::string &connections)
    {
        return import_fbx_text(name, fbx_document(objects, connections));
    }

    scene::Scene import_fbx_ok(const std::string &name, const std::string &objects, const std::string &connections)
    {
        importer::ImportResult result = import_fbx(name, objects, connections);
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + name + " failed: " + result.error);
        }
        return std::move(result.scene);
    }

    const std::string *find_property(const scene::Extras &extras, const std::string &name)
    {
        const auto found = std::ranges::find_if(
            extras.properties, [&name](const scene::Property &property) { return property.name == name; }
        );
        return found == extras.properties.end() ? nullptr : &found->value;
    }

    const scene::Mesh &mesh_for(const scene::Scene &model, uint32_t node)
    {
        ASSERT_TRUE(node < model.nodes.size());
        const uint32_t index = model.nodes[node].mesh;
        ASSERT_TRUE(index != scene::NONE);
        ASSERT_TRUE(index < model.meshes.size());
        return model.meshes[index];
    }

    uint32_t node_named(const scene::Scene &model, const char *name)
    {
        const auto found =
            std::ranges::find_if(model.nodes, [&name](const scene::Node &node) { return node.name == name; });
        ASSERT_TRUE(found != model.nodes.end());
        return static_cast<uint32_t>(found - model.nodes.begin());
    }

    // Position values are floats after the double origin subtraction.
    void assert_point(const vec3 &position, const scene::dvec3 &origin, double x, double y, double z, double tolerance)
    {
        ASSERT_NEAR(static_cast<double>(position.x) + origin.x, x, tolerance);
        ASSERT_NEAR(static_cast<double>(position.y) + origin.y, y, tolerance);
        ASSERT_NEAR(static_cast<double>(position.z) + origin.z, z, tolerance);
    }

    void assert_origin(const scene::dvec3 &origin, double x, double y, double z, double tolerance)
    {
        ASSERT_NEAR(origin.x, x, tolerance);
        ASSERT_NEAR(origin.y, y, tolerance);
        ASSERT_NEAR(origin.z, z, tolerance);
    }

    void assert_indices(const std::vector<uint32_t> &indices, std::initializer_list<uint32_t> expected)
    {
        ASSERT_EQ(indices.size(), expected.size());
        ASSERT_TRUE(std::equal(indices.begin(), indices.end(), expected.begin()));
    }

    // ASCII FBX embeds video content as base64, which ufbx decodes while parsing.
    std::string base64(const unsigned char *data, size_t size)
    {
        static constexpr char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((size + 2) / 3) * 4);
        for (size_t i = 0; i < size; i += 3)
        {
            const uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
                                    (i + 1 < size ? static_cast<uint32_t>(data[i + 1]) << 8 : 0) |
                                    (i + 2 < size ? static_cast<uint32_t>(data[i + 2]) : 0);
            out.push_back(kAlphabet[(triple >> 18) & 0x3F]);
            out.push_back(kAlphabet[(triple >> 12) & 0x3F]);
            out.push_back(i + 1 < size ? kAlphabet[(triple >> 6) & 0x3F] : '=');
            out.push_back(i + 2 < size ? kAlphabet[triple & 0x3F] : '=');
        }
        return out;
    }

    bool has_note(const importer::ImportResult &result, const std::string &message)
    {
        const std::vector<std::string> &messages = result.diagnostics.messages();
        return std::ranges::find(messages, message) != messages.end();
    }

    // A file written under the temporary directory the .fbx fixtures live in, removed together
    // with its directory when the test ends.
    class TempFile
    {
      public:
        TempFile(const std::string &relative, const unsigned char *bytes, size_t size)
            : path_(platform::path_utf8(std::filesystem::temp_directory_path() / relative))
        {
            const std::filesystem::path full(path_);
            std::filesystem::create_directories(full.parent_path());
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(bytes, 1, size, out);
            const int closed = std::fclose(out);
            if (written != size || closed != 0)
            {
                std::error_code ec;
                std::filesystem::remove(full, ec);
                ASSERT_FAIL("short write while building a texture fixture");
            }
        }
        ~TempFile()
        {
            std::error_code ec;
            const std::filesystem::path full(path_);
            std::filesystem::remove(full, ec);
            std::filesystem::remove(full.parent_path(), ec);
        }
        TempFile(const TempFile &) = delete;
        TempFile &operator=(const TempFile &) = delete;
        TempFile(TempFile &&) = delete;
        TempFile &operator=(TempFile &&) = delete;

      private:
        std::string path_;
    };

    const std::string kPlainTextureProperties = R"FBX(			P: "UVSet", "KString", "", "", "UVMap"
			P: "Translation", "Vector", "", "A",0.25,0.5,0
			P: "Scaling", "Vector", "", "A",2,4,1
			P: "WrapModeU", "enum", "", "",1
)FBX";

    const std::string kRotatedTextureProperties = R"FBX(			P: "UVSet", "KString", "", "", "UVMap"
			P: "Translation", "Vector", "", "A",0.25,0.5,0
			P: "Scaling", "Vector", "", "A",2,4,1
			P: "Rotation", "Vector", "", "A",0,0,90
			P: "WrapModeU", "enum", "", "",1
)FBX";

    // A triangle on one node with the Classic Phong material, the 3ds Max Physical material
    // and the DiffuseTex texture, whose video carries an embedded PNG. @@PROPERTIES@@ holds the
    // texture's UV transform properties and @@CONTENT@@ the base64 image bytes.
    std::string material_objects(const std::string &texture_properties, const std::string &extra_objects)
    {
        std::string objects = R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::MatNode", "Mesh" {
		Version: 232
	}
	Material: 300, "Material::Classic", "" {
		Version: 102
		ShadingModel: "phong"
		Properties70:  {
			P: "DiffuseColor", "Color", "", "A",1,0,0
			P: "DiffuseFactor", "Number", "", "A",0.5
			P: "AmbientColor", "Color", "", "A",0.1,0.2,0.3
			P: "SpecularColor", "Color", "", "A",0.25,0.25,0.25
			P: "SpecularFactor", "Number", "", "A",2
			P: "Shininess", "Number", "", "A",20
			P: "ShininessExponent", "Number", "", "A",20
			P: "EmissiveColor", "Color", "", "A",0,1,0
			P: "EmissiveFactor", "Number", "", "A",3
			P: "TransparencyFactor", "Number", "", "A",0.25
			P: "ReflectionColor", "Color", "", "A",0.5,0.5,0.5
			P: "ReflectionFactor", "Number", "", "A",0.75
			P: "BumpFactor", "double", "Number", "",0.3
		}
	}
	Material: 301, "Material::Physical", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",1030429932
			P: "3dsMax|ClassIDb", "int", "Integer", "",-559038463
			P: "3dsMax|Parameters|base_weight", "Float", "", "A",0.5
			P: "3dsMax|Parameters|base_color", "ColorAndAlpha", "", "A",0.2,0.4,0.6,1
			P: "3dsMax|Parameters|metalness", "Float", "", "A",0.8
			P: "3dsMax|Parameters|roughness", "Float", "", "A",0.3
			P: "3dsMax|Parameters|coating", "Float", "", "A",0.7
		}
	}
	Texture: 400, "Texture::DiffuseTex", "" {
		Type: "TextureVideoClip"
		Version: 202
		TextureName: "Texture::DiffuseTex"
		Properties70:  {
@@PROPERTIES@@		}
		FileName: "C:\textures\wood.png"
		RelativeFilename: "textures\wood.png"
	}
	Video: 500, "Video::DiffuseTex", "Clip" {
		Type: "Clip"
		FileName: "C:\textures\wood.png"
		RelativeFilename: "textures\wood.png"
		Content: "@@CONTENT@@"
	}
)FBX";
        objects.replace(objects.find("@@PROPERTIES@@"), 14, texture_properties);
        objects.replace(objects.find("@@CONTENT@@"), 11, base64(k_png8_rgb_2x2, k_png8_rgb_2x2_len));
        objects += extra_objects;
        return objects;
    }

    constexpr const char *kMaterialConnections = R"FBX(
	C: "OO",200,0
	C: "OO",100,200
	C: "OO",300,200
	C: "OO",301,200
	C: "OP",400,300, "DiffuseColor"
	C: "OO",500,400
)FBX";

    constexpr const char *kLayeredObjects = R"FBX(	Texture: 401, "Texture::Second", "" {
		Type: "TextureVideoClip"
		Version: 202
		TextureName: "Texture::Second"
		RelativeFilename: "second.png"
	}
	LayeredTexture: 410, "LayeredTexture::Layers", "" {
		LayeredTexture: 101
		BlendModes: 0,0
		Alphas: 1,1
	}
)FBX";

    constexpr const char *kLayeredConnections = R"FBX(
	C: "OO",200,0
	C: "OO",100,200
	C: "OO",300,200
	C: "OO",301,200
	C: "OP",400,300, "DiffuseColor"
	C: "OO",500,400
	C: "OO",400,410
	C: "OO",401,410
	C: "OP",410,301, "3dsMax|Parameters|base_color_map"
)FBX";

    constexpr const char *kExternalObjects = R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::MatNode", "Mesh" {
		Version: 232
	}
	Material: 300, "Material::Textured", "" {
		Version: 102
		ShadingModel: "phong"
	}
	Texture: 400, "Texture::External", "" {
		Type: "TextureVideoClip"
		Version: 202
		TextureName: "Texture::External"
		FileName: "C:\textures\wood.png"
		RelativeFilename: "textures\wood.png"
	}
	Texture: 420, "Texture::Missing", "" {
		Type: "TextureVideoClip"
		Version: 202
		TextureName: "Texture::Missing"
		FileName: "C:\nowhere\gone.png"
		RelativeFilename: "gone.png"
	}
)FBX";

    constexpr const char *kExternalConnections = R"FBX(
	C: "OO",200,0
	C: "OO",100,200
	C: "OO",300,200
	C: "OP",400,300, "DiffuseColor"
	C: "OP",420,300, "AmbientColor"
)FBX";

    // Three textures reaching for the same missing relative file through different absolute
    // paths; the first two share a wrap pair, the third clamps.
    constexpr const char *kSharedFileObjects = R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::MatNode", "Mesh" {
		Version: 232
	}
	Material: 300, "Material::Shared", "" {
		Version: 102
		ShadingModel: "phong"
	}
	Texture: 421, "Texture::Left", "" {
		Type: "TextureVideoClip"
		Version: 202
		TextureName: "Texture::Left"
		FileName: "C:\a\wood.png"
		RelativeFilename: "shared\wood.png"
	}
	Texture: 422, "Texture::Right", "" {
		Type: "TextureVideoClip"
		Version: 202
		TextureName: "Texture::Right"
		FileName: "C:\b\wood.png"
		RelativeFilename: "shared\wood.png"
	}
	Texture: 423, "Texture::Clamped", "" {
		Type: "TextureVideoClip"
		Version: 202
		TextureName: "Texture::Clamped"
		FileName: "C:\c\wood.png"
		RelativeFilename: "shared\wood.png"
		Properties70:  {
			P: "WrapModeU", "enum", "", "",1
		}
	}
)FBX";

    constexpr const char *kSharedFileConnections = R"FBX(
	C: "OO",200,0
	C: "OO",100,200
	C: "OO",300,200
	C: "OP",421,300, "DiffuseColor"
	C: "OP",422,300, "AmbientColor"
	C: "OP",423,300, "SpecularColor"
)FBX";

    constexpr const char *kMainObjects = R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *15 {
			a: 0,0,0,1,0,0,1,1,0,0,1,0,2,0,0
		}
		PolygonVertexIndex: *7 {
			a: 0,1,2,-4,1,4,-3
		}
		GeometryVersion: 124
		LayerElementUV: 0 {
			Version: 101
			Name: "UVMap"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			UV: *10 {
				a: 0,0,1,0,1,1,0,1,0.5,0.5
			}
			UVIndex: *7 {
				a: 0,1,2,3,4,4,4
			}
		}
		LayerElementMaterial: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygon"
			ReferenceInformationType: "IndexToDirect"
			Materials: *2 {
				a: 0,1
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementUV"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementMaterial"
				TypedIndex: 0
			}
		}
	}
	Model: 200, "Model::Quad", "Mesh" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",1,2,3
			P: "GeometricTranslation", "Vector3D", "Vector", "",0,0,5
			P: "Note", "KString", "", "AU", "hello"
		}
	}
	Model: 201, "Model::Copy", "Mesh" {
		Version: 232
		Properties70:  {
			P: "Visibility", "Visibility", "", "A",0
		}
	}
	Material: 300, "Material::Red", "" {
		Version: 102
		ShadingModel: "phong"
	}
	Material: 301, "Material::Blue", "" {
		Version: 102
		ShadingModel: "phong"
	}
)FBX";

    constexpr const char *kMainConnections = R"FBX(
	C: "OO",200,0
	C: "OO",201,200
	C: "OO",100,200
	C: "OO",100,201
	C: "OO",300,200
	C: "OO",301,200
	C: "OO",301,201
	C: "OO",300,201
)FBX";

    constexpr const char *kSeamObjects = R"FBX(
	Geometry: 160, "Geometry::Seam", "Mesh" {
		Vertices: *18 {
			a: 0,0,0,1,0,0,2,0,0,0,1,0,1,1,0,2,1,0
		}
		PolygonVertexIndex: *12 {
			a: 0,1,4,-4,1,2,5,-5,0,1,-5
		}
		GeometryVersion: 124
		LayerElementNormal: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			Normals: *3 {
				a: 0,0,1
			}
			NormalsIndex: *11 {
				a: 0,0,0,0,0,0,0,0,0,0,0
			}
		}
		LayerElementUV: 0 {
			Version: 101
			Name: "UVMap"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			UV: *16 {
				a: 0,0,0.5,0,0.5,1,0,1,0.6,0,1,0,1,1,0.6,1
			}
			UVIndex: *11 {
				a: 0,1,2,3,4,5,6,7,0,1,2
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementNormal"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementUV"
				TypedIndex: 0
			}
		}
	}
	Model: 260, "Model::SeamNode", "Mesh" {
		Version: 232
	}
)FBX";

    constexpr const char *kSeamConnections = R"FBX(
	C: "OO",260,0
	C: "OO",160,260
)FBX";

    // Two meshes so a binormal along -Z and one along +Z give both tangent handedness values.
    constexpr const char *kDataObjects = R"FBX(
	Geometry: 140, "Geometry::Data", "Mesh" {
		Vertices: *12 {
			a: 0,0,0,1,0,0,1,1,0,0,1,0
		}
		PolygonVertexIndex: *4 {
			a: 0,1,2,-4
		}
		GeometryVersion: 124
		LayerElementUV: 0 {
			Version: 101
			Name: "UVMap"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			UV: *8 {
				a: 0,0,1,0,1,1,0,1
			}
			UVIndex: *4 {
				a: 0,1,2,3
			}
		}
		LayerElementNormal: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "Direct"
			Normals: *12 {
				a: 0,0,1,0,0,1,0,0,1,0,0,1
			}
		}
		LayerElementTangent: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "Direct"
			Tangents: *12 {
				a: 1,0,0,1,0,0,1,0,0,1,0,0
			}
		}
		LayerElementBinormal: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "Direct"
			Binormals: *12 {
				a: 0,-1,0,0,-1,0,0,-1,0,0,-1,0
			}
		}
		LayerElementColor: 0 {
			Version: 101
			Name: "Paint"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			Colors: *16 {
				a: 1,0,0,1,0,1,0,1,0,0,1,1,1,1,0,1
			}
			ColorIndex: *4 {
				a: 0,1,2,3
			}
		}
		LayerElementColor: 1 {
			Version: 101
			Name: "Mask"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			Colors: *16 {
				a: 0.5,0.5,0.5,1,0.25,0.25,0.25,0.5,0,0,1,0,0.1,0.2,0.3,0.4
			}
			ColorIndex: *4 {
				a: 0,1,2,3
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementUV"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementNormal"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementTangent"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementBinormal"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementColor"
				TypedIndex: 0
			}
		}
		Layer: 1 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementColor"
				TypedIndex: 1
			}
		}
	}
	Model: 240, "Model::DataNode", "Mesh" {
		Version: 232
	}
	Geometry: 141, "Geometry::Flip", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
		LayerElementUV: 0 {
			Version: 101
			Name: "UVMap"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			UV: *6 {
				a: 0,0,1,0,0,1
			}
			UVIndex: *3 {
				a: 0,1,2
			}
		}
		LayerElementNormal: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "Direct"
			Normals: *9 {
				a: 0,0,1,0,0,1,0,0,1
			}
		}
		LayerElementTangent: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "Direct"
			Tangents: *9 {
				a: 1,0,0,1,0,0,1,0,0
			}
		}
		LayerElementBinormal: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "Direct"
			Binormals: *9 {
				a: 0,1,0,0,1,0,0,1,0
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementUV"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementNormal"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementTangent"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementBinormal"
				TypedIndex: 0
			}
		}
	}
	Model: 241, "Model::FlipNode", "Mesh" {
		Version: 232
	}
)FBX";

    constexpr const char *kDataConnections = R"FBX(
	C: "OO",240,0
	C: "OO",140,240
	C: "OO",241,0
	C: "OO",141,241
)FBX";

    constexpr const char *kMixedObjects = R"FBX(
	Geometry: 150, "Geometry::Mixed", "Mesh" {
		Vertices: *30 {
			a: 0,0,0,1,0,0,0,1,0,2,0,0,3,0,0,4,0,0,0,2,0,1,2,0,0,3,0,1,3,0
		}
		PolygonVertexIndex: *10 {
			a: 6,7,9,-9,0,1,-3,3,-5,-6
		}
		GeometryVersion: 124
		LayerElementHole: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygon"
			ReferenceInformationType: "Direct"
			Hole: *4 {
				a: 1,0,0,0
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementHole"
				TypedIndex: 0
			}
		}
	}
	Model: 250, "Model::MixedNode", "Mesh" {
		Version: 232
	}
)FBX";

    constexpr const char *kMixedConnections = R"FBX(
	C: "OO",250,0
	C: "OO",150,250
)FBX";

    constexpr const char *kCurveObjects = R"FBX(
	Geometry: 110, "Geometry::Poly", "Line" {
		GeometryVersion: 124
		Type: "Line"
		LineVersion: 100
		Points: *12 {
			a: 0,0,0,1,0,0,1,1,0,0,1,0
		}
		PointsIndex: *5 {
			a: 0,1,2,3,-1
		}
	}
	Geometry: 120, "Geometry::Curve", "NurbsCurve" {
		GeometryVersion: 124
		Type: "NurbsCurve"
		NurbsCurveVersion: 100
		Order: 2
		Dimension: 3
		Form: "Open"
		Rational: 0
		Points: *12 {
			a: 0,0,0,1,2,0,0,1,2,2,0,1
		}
		KnotVector: *5 {
			a: 0,0,1,2,2
		}
	}
	Geometry: 130, "Geometry::Patch", "NurbsSurface" {
		GeometryVersion: 124
		Type: "NurbsSurface"
		NurbsSurfaceVersion: 100
		SurfaceDisplay: 4,4,4
		NurbsSurfaceOrder: 2,2
		Dimensions: 2,2
		Step: 1,1
		Form: "Open", "Open"
		Points: *16 {
			a: 0,0,0,1,1,0,0,1,0,0,1,1,1,0,1,1
		}
		KnotVectorU: *4 {
			a: 0,0,1,1
		}
		KnotVectorV: *4 {
			a: 0,0,1,1
		}
	}
	Model: 210, "Model::PolyNode", "Line" {
		Version: 232
	}
	Model: 220, "Model::CurveNode", "NurbsCurve" {
		Version: 232
	}
	Model: 230, "Model::PatchNode", "NurbsSurface" {
		Version: 232
	}
)FBX";

    constexpr const char *kCurveConnections = R"FBX(
	C: "OO",210,0
	C: "OO",110,210
	C: "OO",220,0
	C: "OO",120,220
	C: "OO",230,0
	C: "OO",130,230
)FBX";

    constexpr const char *kSharedObjects = R"FBX(
	Geometry: 180, "Geometry::Shared", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 280, "Model::Left", "Mesh" {
		Version: 232
	}
	Model: 281, "Model::Right", "Mesh" {
		Version: 232
	}
	Material: 310, "Material::Shared", "" {
		Version: 102
		ShadingModel: "phong"
	}
)FBX";

    constexpr const char *kSharedConnections = R"FBX(
	C: "OO",280,0
	C: "OO",281,0
	C: "OO",180,280
	C: "OO",180,281
	C: "OO",310,280
	C: "OO",310,281
)FBX";

    constexpr const char *kPropertyObjects = R"FBX(
	Model: 270, "Model::Styled", "Null" {
		Version: 232
		Properties70:  {
			P: "Title", "KString", "", "AU", "hello"
			P: "Enabled", "bool", "", "AU", 1
			P: "Count", "int", "Integer", "AU", 7
			P: "Scale", "double", "Number", "AU", 1.5
			P: "Offset", "Vector3D", "Vector", "AU", 1,2,3
			P: "Mode", "Enum", "", "AU", 2, "First~Second~Third"
			P: "Tint", "ColorRGBA", "ColorAndAlpha", "AU", 0.25,0.5,0.75,1
			P: "Plain", "double", "Number", "A", 2.5
		}
	}
)FBX";

    constexpr const char *kPropertyConnections = R"FBX(
	C: "OO",270,0
)FBX";

    // A triangle, two bones, a skin with two clusters and one blend channel with an in-between
    // shape whose keyframe shapes are connected in reverse weight order. @@TYPE@@ holds the
    // skin's SkinningType and @@WEIGHTS@@ the channel's FullWeights, so variants flip both.
    std::string deformer_objects(const char *skinning_type, const char *full_weights)
    {
        std::string objects = R"FBX(
	Geometry: 100, "Geometry::Tri", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Geometry: 110, "Geometry::Up", "Shape" {
		Version: 100
		Indexes: *1 {
			a: 2
		}
		Vertices: *3 {
			a: 0,0,1
		}
		Normals: *3 {
			a: 0,0,0
		}
	}
	Geometry: 111, "Geometry::UpHalf", "Shape" {
		Version: 100
		Indexes: *2 {
			a: 1,2
		}
		Vertices: *6 {
			a: 0,0.5,0,0,0,0.5
		}
	}
	Model: 200, "Model::Tri", "Mesh" {
		Version: 232
	}
	Model: 210, "Model::Root", "LimbNode" {
		Version: 232
	}
	Model: 211, "Model::Tip", "LimbNode" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,1,0
		}
	}
	Deformer: 300, "Deformer::Skin", "Skin" {
		Version: 101
		Link_DeformAcuracy: 50
		SkinningType: "@@TYPE@@"
	}
	Deformer: 301, "SubDeformer::RootCluster", "Cluster" {
		Version: 100
		Indexes: *3 {
			a: 0,1,2
		}
		Weights: *3 {
			a: 1,0.75,0.25
		}
		Transform: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
		TransformLink: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
	}
	Deformer: 302, "SubDeformer::TipCluster", "Cluster" {
		Version: 100
		Indexes: *2 {
			a: 1,2
		}
		Weights: *2 {
			a: 0.25,0.75
		}
		Transform: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,-1,0,1
		}
		TransformLink: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,1,0,1
		}
	}
	Deformer: 400, "Deformer::Morph", "BlendShape" {
		Version: 100
	}
	Deformer: 401, "SubDeformer::Lift", "BlendShapeChannel" {
		Version: 100
		DeformPercent: 25
		FullWeights: *2 {
			a: @@WEIGHTS@@
		}
	}
)FBX";
        objects.replace(objects.find("@@TYPE@@"), 8, skinning_type);
        objects.replace(objects.find("@@WEIGHTS@@"), 11, full_weights);
        return objects;
    }

    constexpr const char *kDeformerConnections = R"FBX(
	C: "OO",200,0
	C: "OO",210,0
	C: "OO",211,210
	C: "OO",100,200
	C: "OO",300,100
	C: "OO",301,300
	C: "OO",302,300
	C: "OO",210,301
	C: "OO",211,302
	C: "OO",400,100
	C: "OO",401,400
	C: "OO",111,401
	C: "OO",110,401
)FBX";

    // A one-channel blend shape moving control point 0 only, appended to the two-material
    // quad-and-triangle fixture so both of its primitives carry the target.
    constexpr const char *kNudgeObjects = R"FBX(	Geometry: 190, "Geometry::Nudge", "Shape" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Vertices: *3 {
			a: 1,0,0
		}
	}
	Deformer: 410, "Deformer::NudgeMorph", "BlendShape" {
		Version: 100
	}
	Deformer: 411, "SubDeformer::Nudge", "BlendShapeChannel" {
		Version: 100
		DeformPercent: 50
		FullWeights: *1 {
			a: 100
		}
	}
)FBX";

    constexpr const char *kNudgeConnections = R"FBX(
	C: "OO",410,100
	C: "OO",411,410
	C: "OO",190,411
)FBX";

    // Six clusters all weighing control point 0, so one vertex needs two joint sets. The weights
    // descend in cluster order, which is the order ufbx sorts them to.
    constexpr const char *kManyInfluencesObjects = R"FBX(
	Geometry: 120, "Geometry::Fan", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 220, "Model::Fan", "Mesh" {
		Version: 232
	}
	Model: 250, "Model::Bone0", "LimbNode" {
		Version: 232
	}
	Model: 251, "Model::Bone1", "LimbNode" {
		Version: 232
	}
	Model: 252, "Model::Bone2", "LimbNode" {
		Version: 232
	}
	Model: 253, "Model::Bone3", "LimbNode" {
		Version: 232
	}
	Model: 254, "Model::Bone4", "LimbNode" {
		Version: 232
	}
	Model: 255, "Model::Bone5", "LimbNode" {
		Version: 232
	}
	Deformer: 320, "Deformer::FanSkin", "Skin" {
		Version: 101
		Link_DeformAcuracy: 50
		SkinningType: "Linear"
	}
	Deformer: 321, "SubDeformer::Cluster0", "Cluster" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Weights: *1 {
			a: 0.6
		}
		Transform: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
		TransformLink: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
	}
	Deformer: 322, "SubDeformer::Cluster1", "Cluster" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Weights: *1 {
			a: 0.2
		}
		Transform: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
		TransformLink: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
	}
	Deformer: 323, "SubDeformer::Cluster2", "Cluster" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Weights: *1 {
			a: 0.1
		}
		Transform: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
		TransformLink: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
	}
	Deformer: 324, "SubDeformer::Cluster3", "Cluster" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Weights: *1 {
			a: 0.05
		}
		Transform: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
		TransformLink: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
	}
	Deformer: 325, "SubDeformer::Cluster4", "Cluster" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Weights: *1 {
			a: 0.03
		}
		Transform: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
		TransformLink: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
	}
	Deformer: 326, "SubDeformer::Cluster5", "Cluster" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Weights: *1 {
			a: 0.02
		}
		Transform: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
		TransformLink: *16 {
			a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1
		}
	}
)FBX";

    constexpr const char *kManyInfluencesConnections = R"FBX(
	C: "OO",220,0
	C: "OO",120,220
	C: "OO",320,120
	C: "OO",321,320
	C: "OO",322,320
	C: "OO",323,320
	C: "OO",324,320
	C: "OO",325,320
	C: "OO",326,320
	C: "OO",250,321
	C: "OO",251,322
	C: "OO",252,323
	C: "OO",253,324
	C: "OO",254,325
	C: "OO",255,326
)FBX";

    constexpr const char *kCameraObjects = R"FBX(	NodeAttribute: 400, "NodeAttribute::Cam", "Camera" {
		TypeFlags: "Camera"
		Properties70:  {
			P: "FieldOfView", "Number", "", "A",45
			P: "AspectWidth", "double", "Number", "",1920
			P: "AspectHeight", "double", "Number", "",1080
			P: "NearPlane", "double", "Number", "",0.5
			P: "FarPlane", "double", "Number", "",500
			P: "CameraProjectionType", "enum", "", "",0
			P: "Note", "KString", "", "AU", "lens"
		}
	}
	Model: 200, "Model::Cam", "Camera" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",1,2,3
		}
	}
)FBX";

    constexpr const char *kCameraConnections = R"FBX(
	C: "OO",200,0
	C: "OO",400,200
)FBX";

    // GateFit 1 fits the 2:1 aspect vertically, so the 30-unit extent doubles to 60 wide and
    // stays 60 tall, and OrthoZoom 2 doubles both.
    constexpr const char *kOrthoObjects = R"FBX(	NodeAttribute: 401, "NodeAttribute::Ortho", "Camera" {
		TypeFlags: "Camera"
		Properties70:  {
			P: "CameraProjectionType", "enum", "", "",1
			P: "OrthoZoom", "double", "Number", "",2
			P: "AspectWidth", "double", "Number", "",2
			P: "AspectHeight", "double", "Number", "",1
			P: "GateFit", "enum", "", "",1
			P: "NearPlane", "double", "Number", "",0.1
			P: "FarPlane", "double", "Number", "",100
		}
	}
	Model: 201, "Model::Ortho", "Camera" {
		Version: 232
	}
)FBX";

    constexpr const char *kOrthoConnections = R"FBX(
	C: "OO",201,0
	C: "OO",401,201
)FBX";

    constexpr const char *kLightObjects = R"FBX(	NodeAttribute: 410, "NodeAttribute::LampPoint", "Light" {
		TypeFlags: "Light"
		Properties70:  {
			P: "LightType", "enum", "", "",0
			P: "Color", "Color", "", "A",1,0.5,0.25
			P: "Intensity", "Number", "", "A",50
			P: "DecayType", "enum", "", "",2
			P: "CastShadows", "bool", "", "",1
			P: "Note", "KString", "", "AU", "bulb"
		}
	}
	Model: 210, "Model::LampPoint", "Light" {
		Version: 232
	}
	NodeAttribute: 411, "NodeAttribute::LampSpot", "Light" {
		TypeFlags: "Light"
		Properties70:  {
			P: "LightType", "enum", "", "",2
			P: "InnerAngle", "Number", "", "A",20
			P: "OuterAngle", "Number", "", "A",40
			P: "CastShadows", "bool", "", "",0
			P: "CastLight", "bool", "", "",0
		}
	}
	Model: 211, "Model::LampSpot", "Light" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,10,0
		}
	}
	NodeAttribute: 412, "NodeAttribute::LampVolume", "Light" {
		TypeFlags: "Light"
		Properties70:  {
			P: "LightType", "enum", "", "",4
			P: "CastShadows", "bool", "", "",1
		}
	}
	Model: 212, "Model::LampVolume", "Light" {
		Version: 232
	}
)FBX";

    constexpr const char *kLightConnections = R"FBX(
	C: "OO",210,0
	C: "OO",410,210
	C: "OO",211,0
	C: "OO",411,211
	C: "OO",212,0
	C: "OO",412,212
)FBX";

    // Three level children and the group's own switch-on threshold, which is not a scene
    // threshold, so the scene keeps the distances of levels 2 and 3 only.
    constexpr const char *kLodObjects = R"FBX(	NodeAttribute: 420, "NodeAttribute::Lod", "LodGroup" {
		TypeFlags: "LodGroup"
		Properties70:  {
			P: "Thresholds|Level0", "Distance", "", "",10
			P: "Thresholds|Level1", "Distance", "", "",50
			P: "Thresholds|Level2", "Distance", "", "",90
			P: "DisplayLevels|Level0", "int", "Integer", "",0
			P: "DisplayLevels|Level1", "int", "Integer", "",1
			P: "DisplayLevels|Level2", "int", "Integer", "",2
		}
	}
	Model: 220, "Model::Lod", "LodGroup" {
		Version: 232
	}
	Model: 221, "Model::LodHigh", "Null" {
		Version: 232
	}
	Model: 222, "Model::LodMid", "Null" {
		Version: 232
	}
	Model: 223, "Model::LodLow", "Null" {
		Version: 232
	}
)FBX";

    constexpr const char *kLodConnections = R"FBX(
	C: "OO",220,0
	C: "OO",420,220
	C: "OO",221,220
	C: "OO",222,220
	C: "OO",223,220
)FBX";

    // A group that switches between its two levels at distance 4, hides outside 5 to 80 and
    // measures the distance in world space. With ThresholdsUsedAsPercentage the same values
    // are screen percentages instead.
    constexpr const char *kLodLimitObjects = R"FBX(	NodeAttribute: 430, "NodeAttribute::LodLim", "LodGroup" {
		TypeFlags: "LodGroup"
		Properties70:  {
			P: "Thresholds|Level0", "Distance", "", "",4
			P: "Thresholds|Level1", "Distance", "", "",20
			P: "DisplayLevels|Level0", "int", "Integer", "",0
			P: "DisplayLevels|Level1", "int", "Integer", "",1
			P: "MinMaxDistance", "bool", "", "",1
			P: "MinDistance", "double", "Number", "",5
			P: "MaxDistance", "double", "Number", "",80
			P: "WorldSpace", "bool", "", "",0
		}
	}
	Model: 230, "Model::LodLim", "LodGroup" {
		Version: 232
	}
	Model: 231, "Model::LodNear", "Null" {
		Version: 232
	}
	Model: 232, "Model::LodFar", "Null" {
		Version: 232
	}
)FBX";

    constexpr const char *kLodLimitConnections = R"FBX(
	C: "OO",230,0
	C: "OO",430,230
	C: "OO",231,230
	C: "OO",232,230
)FBX";

    constexpr const char *kLodPercentObjects = R"FBX(	NodeAttribute: 440, "NodeAttribute::LodPct", "LodGroup" {
		TypeFlags: "LodGroup"
		Properties70:  {
			P: "Thresholds|Level0", "Distance", "", "",40
			P: "Thresholds|Level1", "Distance", "", "",20
			P: "DisplayLevels|Level0", "int", "Integer", "",0
			P: "DisplayLevels|Level1", "int", "Integer", "",1
			P: "DisplayLevels|Level2", "int", "Integer", "",2
			P: "ThresholdsUsedAsPercentage", "bool", "", "",1
			P: "MinMaxDistance", "bool", "", "",1
			P: "MinDistance", "double", "Number", "",5
			P: "MaxDistance", "double", "Number", "",80
		}
	}
	Model: 240, "Model::LodPct", "LodGroup" {
		Version: 232
	}
	Model: 241, "Model::PctNear", "Null" {
		Version: 232
	}
	Model: 242, "Model::PctMid", "Null" {
		Version: 232
	}
	Model: 243, "Model::PctFar", "Null" {
		Version: 232
	}
)FBX";

    constexpr const char *kLodPercentConnections = R"FBX(
	C: "OO",240,0
	C: "OO",440,240
	C: "OO",241,240
	C: "OO",242,240
	C: "OO",243,240
)FBX";

    // The stack's Properties70 block: the playback range ufbx bakes start and end from.
    const std::string kStackPlaybackRange = "\t\tProperties70:  {\n"
                                            "\t\t\tP: \"LocalStart\", \"KTime\", \"Time\", \"\",0\n"
                                            "\t\t\tP: \"LocalStop\", \"KTime\", \"Time\", \"\",46186158000\n"
                                            "\t\t}\n";

    // One animation stack over one second whose single curve holds `values` at times 0 and
    // 46186158000 FBX ticks (0 and 1 second). `curve_node` names the AnimationCurveNode the
    // connections wire to the model property the curve drives. `stack_props` is the stack's
    // Properties70 block, or empty when the stack authors no playback range. `key_flags` are the
    // keys' KeyAttrFlags: 1028 linear, 2 constant, 258 constant-next.
    std::string one_second_stack(
        const std::string &stack_name,
        const std::string &curve_node,
        const std::string &values,
        const std::string &stack_props = kStackPlaybackRange,
        const std::string &key_flags = "1028,1028"
    )
    {
        std::string objects = R"FBX(	AnimationStack: 500, "AnimStack::@@STACK@@", "" {
@@STACKPROPS@@	}
	AnimationLayer: 510, "AnimLayer::Base", "" {
	}
	AnimationCurveNode: 520, "AnimCurveNode::@@NODE@@", "" {
		Properties70:  {
			P: "d|X", "Number", "", "A",0
		}
	}
	AnimationCurve: 530, "AnimCurve::", "" {
		Default: 0
		KeyVer: 4009
		KeyTime: *2 {
			a: 0,46186158000
		}
		KeyValueFloat: *2 {
			a: @@VALUES@@
		}
		KeyAttrFlags: *2 {
			a: @@FLAGS@@
		}
		KeyAttrDataFloat: *8 {
			a: 0,0,218434821,0,0,0,218434821,0
		}
		KeyAttrRefCount: *2 {
			a: 1,1
		}
	}
)FBX";
        objects.replace(objects.find("@@STACK@@"), 9, stack_name);
        objects.replace(objects.find("@@STACKPROPS@@"), 14, stack_props);
        objects.replace(objects.find("@@NODE@@"), 8, curve_node);
        objects.replace(objects.find("@@VALUES@@"), 10, values);
        objects.replace(objects.find("@@FLAGS@@"), 9, key_flags);
        return objects;
    }

    constexpr const char *kMoverObjects = R"FBX(	Model: 200, "Model::Mover", "Null" {
		Version: 232
	}
)FBX";

    constexpr const char *kMoverConnections = R"FBX(
	C: "OO",200,0
	C: "OO",510,500
	C: "OO",520,510
	C: "OP",530,520, "d|X"
	C: "OP",520,200, "Lcl Translation"
)FBX";

    constexpr const char *kBlinkerObjects = R"FBX(	Model: 200, "Model::Blinker", "Null" {
		Version: 232
	}
)FBX";

    constexpr const char *kVisibilityConnections = R"FBX(
	C: "OO",200,0
	C: "OO",510,500
	C: "OO",520,510
	C: "OP",530,520, "d|X"
	C: "OP",520,200, "Visibility"
)FBX";

    constexpr const char *kBlendAnimationConnections = R"FBX(
	C: "OO",510,500
	C: "OO",520,510
	C: "OP",530,520, "d|X"
	C: "OP",520,401, "DeformPercent"
)FBX";

    constexpr const char *kEmptyStackObjects = R"FBX(	AnimationStack: 500, "AnimStack::Idle", "" {
		Properties70:  {
			P: "LocalStart", "KTime", "Time", "",0
			P: "LocalStop", "KTime", "Time", "",46186158000
		}
	}
	AnimationLayer: 510, "AnimLayer::Base", "" {
	}
)FBX";

    constexpr const char *kEmptyStackConnections = R"FBX(
	C: "OO",510,500
)FBX";
} // namespace

TEST(fbx_scene, source_info_and_hierarchy)
{
    const scene::Scene model = import_fbx_ok("main", kMainObjects, kMainConnections);

    ASSERT_TRUE(model.source.format == "FBX");
    ASSERT_TRUE(model.source.version == "7400");
    ASSERT_TRUE(model.source.generator == "rasterminal test");
    ASSERT_TRUE(model.source.up == scene::Axis::PosZ);
    ASSERT_TRUE(model.source.front == scene::Axis::NegY);
    ASSERT_TRUE(model.source.handedness == scene::Handedness::Right);
    ASSERT_NEAR(model.source.meters_per_unit, 0.0254, 1e-12);

    std::string unitless = fbx_document(kMainObjects, kMainConnections);
    const std::string unit = "\t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",2.54\n";
    unitless.erase(unitless.find(unit), unit.size());
    const FbxFile file("unitless.fbx", unitless);
    const importer::ImportResult no_unit = importer::import_scene(
        file.path(), importer::ImportOptions{}, importer::HandlerTable{ FBX_TABLE, std::size(FBX_TABLE) }
    );
    ASSERT_TRUE(no_unit.ok);
    ASSERT_TRUE(no_unit.scene.source.meters_per_unit == 0.0);

    ASSERT_FALSE(model.extras.properties.empty());
    ASSERT_TRUE(model.extras.properties.front().name == "ambient_color");
    ASSERT_TRUE(model.extras.properties.front().value == "0 0 0");

    ASSERT_EQ(model.nodes.size(), static_cast<size_t>(4));
    ASSERT_EQ(model.nodes[0].parent, scene::NONE);
    ASSERT_EQ(model.nodes[0].children.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.nodes[0].children[0], 1u);
    ASSERT_NEAR(model.nodes[0].local.trs.rotation.x, -0.7071067811865476, 1e-6);
    ASSERT_NEAR(model.nodes[0].local.trs.rotation.w, 0.7071067811865476, 1e-6);

    ASSERT_TRUE(model.nodes[1].name == "Quad");
    ASSERT_EQ(model.nodes[1].parent, 0u);
    ASSERT_EQ(model.nodes[1].children.size(), static_cast<size_t>(2));
    ASSERT_EQ(model.nodes[1].children[0], 2u);
    ASSERT_EQ(model.nodes[1].children[1], 3u);
    ASSERT_NEAR(model.nodes[1].local.trs.translation.x, 1.0, 1e-12);
    ASSERT_NEAR(model.nodes[1].local.trs.translation.y, 2.0, 1e-12);
    ASSERT_NEAR(model.nodes[1].local.trs.translation.z, 3.0, 1e-12);

    ASSERT_EQ(model.nodes[2].parent, 1u);
    ASSERT_TRUE(model.nodes[2].name.empty());
    ASSERT_NEAR(model.nodes[2].local.trs.translation.z, 5.0, 1e-12);

    ASSERT_TRUE(model.nodes[3].name == "Copy");
    ASSERT_EQ(model.nodes[3].parent, 1u);
    ASSERT_FALSE(model.nodes[3].visible);

    ASSERT_TRUE(model.nodes[1].mesh == scene::NONE);
    ASSERT_TRUE(model.nodes[2].mesh != scene::NONE);
    ASSERT_TRUE(model.nodes[3].mesh != scene::NONE);

    ASSERT_EQ(model.scenes.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.default_scene, 0u);
    ASSERT_EQ(model.scenes[0].nodes.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.scenes[0].nodes[0], 0u);

    const std::string *note = find_property(model.nodes[1].extras, "Note");
    ASSERT_TRUE(note != nullptr);
    ASSERT_TRUE(*note == "hello");
}

TEST(fbx_scene, polygons)
{
    const scene::Scene model = import_fbx_ok("main", kMainObjects, kMainConnections);
    const scene::Mesh &mesh = mesh_for(model, 2);
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(2));

    constexpr double kPoints[5][3] = {
        { 0.0, 0.0, 0.0 }, { 1.0, 0.0, 0.0 }, { 1.0, 1.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 2.0, 0.0, 0.0 },
    };

    const scene::Primitive &quad = mesh.primitives[0];
    ASSERT_TRUE(quad.topology == scene::Topology::Triangles);
    ASSERT_EQ(quad.material, 0u);
    ASSERT_EQ(quad.polygon_sizes.size(), static_cast<size_t>(1));
    ASSERT_EQ(quad.polygon_sizes[0], 4u);
    ASSERT_EQ(quad.vertices.count(), static_cast<size_t>(4));
    ASSERT_EQ(quad.indices.size(), static_cast<size_t>(6));
    // ufbx splits a square along its first diagonal.
    assert_indices(quad.indices, { 0, 1, 2, 2, 3, 0 });
    assert_indices(quad.vertices.source_position, { 0, 1, 2, 3 });
    // One origin for the whole mesh, so the edge both parts share has identical vertices.
    assert_origin(mesh.origin, 1.0, 0.5, 0.0, 1e-6);
    ASSERT_EQ(quad.vertices.normals.size(), quad.vertices.count());
    for (size_t i = 0; i < quad.vertices.count(); i++)
    {
        const uint32_t point = quad.vertices.source_position[i];
        ASSERT_TRUE(point < 5);
        assert_point(
            quad.vertices.positions[i], mesh.origin, kPoints[point][0], kPoints[point][1], kPoints[point][2], 1e-6
        );
        ASSERT_NEAR(quad.vertices.normals[i].z, 1.0, 1e-6);
    }

    const scene::Primitive &triangle = mesh.primitives[1];
    ASSERT_TRUE(triangle.topology == scene::Topology::Triangles);
    ASSERT_EQ(triangle.material, 1u);
    ASSERT_EQ(triangle.polygon_sizes.size(), static_cast<size_t>(1));
    ASSERT_EQ(triangle.polygon_sizes[0], 3u);
    ASSERT_EQ(triangle.vertices.count(), static_cast<size_t>(3));
    assert_indices(triangle.indices, { 0, 1, 2 });
    ASSERT_EQ(triangle.vertices.normals.size(), triangle.vertices.count());
    for (size_t i = 0; i < triangle.vertices.count(); i++)
    {
        const uint32_t point = triangle.vertices.source_position[i];
        ASSERT_TRUE(point < 5);
        assert_point(
            triangle.vertices.positions[i], mesh.origin, kPoints[point][0], kPoints[point][1], kPoints[point][2], 1e-6
        );
    }
    assert_indices(triangle.vertices.source_position, { 1, 4, 2 });
}

// A control point no face uses stays in the file. Bounded with the rest, the one at 1e9 would
// put the origin at 5e8, where float keeps no fraction of the unit triangle.
TEST(fbx_scene, origin_bounds_only_used_points)
{
    const std::string objects = R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *12 {
			a: 0,0,0,1,0,0,0,1,0,1e9,0,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::Far", "Mesh" {
		Version: 232
	}
)FBX";
    const scene::Scene model = import_fbx_ok("unused_point", objects, "\n\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n");
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(1));
    const scene::Mesh &mesh = model.meshes[0];
    assert_origin(mesh.origin, 0.5, 0.5, 0.0, 1e-9);
    const scene::Primitive &triangle = mesh.primitives.at(0);
    constexpr double kPoints[3][3] = { { 0.0, 0.0, 0.0 }, { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 } };
    for (size_t i = 0; i < triangle.vertices.count(); i++)
    {
        const uint32_t point = triangle.vertices.source_position[i];
        ASSERT_TRUE(point < 3);
        assert_point(
            triangle.vertices.positions[i], mesh.origin, kPoints[point][0], kPoints[point][1], kPoints[point][2], 1e-6
        );
    }
}

// A face with all corners in one point draws nothing, so it does not place the origin either.
TEST(fbx_scene, faces_without_size_leave_the_origin)
{
    const std::string objects = R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *18 {
			a: 0,0,0,1,0,0,0,1,0,1e9,0,0,1e9,0,0,1e9,0,0
		}
		PolygonVertexIndex: *6 {
			a: 0,1,-3,3,4,-6
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::Far", "Mesh" {
		Version: 232
	}
)FBX";
    const scene::Scene model = import_fbx_ok("far_face", objects, "\n\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n");
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(1));
    assert_origin(model.meshes[0].origin, 0.5, 0.5, 0.0, 1e-9);
    ASSERT_EQ(model.meshes[0].primitives.at(0).indices.size(), static_cast<size_t>(6));
}

TEST(fbx_scene, unused_line_points_leave_the_origin)
{
    const std::string objects = R"FBX(
	Geometry: 110, "Geometry::Poly", "Line" {
		GeometryVersion: 124
		Type: "Line"
		LineVersion: 100
		Points: *12 {
			a: 0,0,0,1,0,0,1,1,0,1e9,0,0
		}
		PointsIndex: *3 {
			a: 0,1,-3
		}
	}
	Model: 210, "Model::PolyNode", "Line" {
		Version: 232
	}
)FBX";
    const scene::Scene model = import_fbx_ok("far_line_point", objects, "\n\tC: \"OO\",210,0\n\tC: \"OO\",110,210\n");
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(1));
    assert_origin(model.meshes[0].origin, 0.5, 0.5, 0.0, 1e-9);
    ASSERT_EQ(model.meshes[0].primitives.at(0).indices.size(), static_cast<size_t>(4));
}

// A NaN first in the bounds made the origin, and so every position, NaN, and ufbx's
// generated normals carry it into neighbouring vertices; the failure must name the point. A
// geometry without a name is named by the node using it, not by the unnamed helper node a
// geometric transform moves it to.
TEST(fbx_scene, point_not_finite_is_named)
{
    const struct
    {
        const char *geometry;
        const char *model;
        const char *error;
    } cases[] = {
        { "Geometry::Shape", "", "FBX mesh 'Shape' point 0 is not finite" },
        { "Geometry::", "", "FBX mesh on node 'Bad' point 0 is not finite" },
        { "Geometry::",
          "\t\tProperties70:  {\n\t\t\tP: \"GeometricTranslation\", \"Vector3D\", \"Vector\", \"\",0,1,0\n\t\t}\n",
          "FBX mesh on node 'Bad' point 0 is not finite" },
    };
    for (const auto &c : cases)
    {
        const std::string objects = std::string(R"FBX(
	Geometry: 100, ")FBX") + c.geometry +
                                    R"FBX(", "Mesh" {
		Vertices: *9 {
			a: 1.#NAN,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 1,2,-1
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::Bad", "Mesh" {
		Version: 232
)FBX" + c.model + "\t}\n";
        const importer::ImportResult result =
            import_fbx("nan_point", objects, "\n\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n");
        ASSERT_FALSE(result.ok);
        ASSERT_TRUE(result.error == c.error);
    }
}

// ufbx folds pivots into the node transform and moves the geometric transform, and a scale
// that a child ignoring parent scale needs, to helper nodes, so the error must name the
// property rather than a translation of the node or of a helper.
TEST(fbx_scene, transform_property_not_finite_is_named)
{
    const struct
    {
        const char *props;
        bool child_ignores_scale;
        const char *error;
    } cases[] = {
        { "\t\t\tP: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",1.#NAN,0,0\n"
          "\t\t\tP: \"RotationPivot\", \"Vector3D\", \"Vector\", \"\",1,0,0\n",
          false, "FBX node 'Bad' Lcl Rotation is not finite" },
        { "\t\t\tP: \"GeometricTranslation\", \"Vector3D\", \"Vector\", \"\",0,1.#INF,0\n", false,
          "FBX node 'Bad' GeometricTranslation is not finite" },
        { "\t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",1.#NAN,1,1\n", true,
          "FBX node 'Bad' Lcl Scaling is not finite" },
        // The uneven scale a child ignores puts a scale helper between the node and its
        // geometry helper.
        { "\t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",1,2,1\n"
          "\t\t\tP: \"GeometricTranslation\", \"Vector3D\", \"Vector\", \"\",0,1.#INF,0\n",
          true, "FBX node 'Bad' GeometricTranslation is not finite" },
    };
    for (const auto &c : cases)
    {
        std::string objects = std::string(R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::Bad", "Mesh" {
		Version: 232
		Properties70:  {
)FBX") + c.props + "\t\t}\n\t}\n";
        std::string connections = "\n\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n";
        if (c.child_ignores_scale)
        {
            objects += "\tModel: 201, \"Model::Kid\", \"Mesh\" {\n\t\tVersion: 232\n\t\tProperties70:  {\n"
                       "\t\t\tP: \"InheritType\", \"enum\", \"\", \"\",2\n\t\t}\n\t}\n";
            connections += "\tC: \"OO\",201,200\n\tC: \"OO\",100,201\n";
        }
        const importer::ImportResult result = import_fbx("nan_transform", objects, connections);
        ASSERT_FALSE(result.ok);
        ASSERT_TRUE(result.error == c.error);
    }
}

// The inverse bind matrix is derived from Transform, or from TransformLink when Transform is
// all zero, so the error must name the matrix rather than skins[0].inverse_bind_matrices[0].
TEST(fbx_scene, cluster_matrix_not_finite_is_named)
{
    const std::string identity = "a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1";
    const struct
    {
        const char *transform;
        const char *link;
        const char *error;
    } cases[] = {
        { "a: 1,0,0,0,0,1,0,0,0,0,1,0,1.#NAN,0,0,1", "a: 1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1",
          "FBX cluster 'RootCluster' Transform is not finite" },
        { "a: 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0", "a: 1,0,0,0,0,1,0,0,0,0,1,0,1.#NAN,0,0,1",
          "FBX cluster 'RootCluster' TransformLink is not finite" },
        // ufbx derives the all-zero Transform from this link's inverse, 1e100 on x, and the
        // mesh node's 1e250 scale, which overflows with every authored value finite.
        { "a: 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0", "a: 1e-100,0,0,0,0,1e50,0,0,0,0,1e50,0,0,0,0,1",
          "FBX cluster 'RootCluster' bind matrix is not finite" },
    };
    for (const auto &c : cases)
    {
        std::string objects = deformer_objects("Linear", "50,100");
        const size_t cluster = objects.find("SubDeformer::RootCluster");
        ASSERT_TRUE(cluster != std::string::npos);
        const size_t transform = objects.find(identity, cluster);
        ASSERT_TRUE(transform != std::string::npos);
        objects.replace(transform, identity.size(), c.transform);
        const size_t link = objects.find(identity, transform + 1);
        ASSERT_TRUE(link != std::string::npos);
        objects.replace(link, identity.size(), c.link);
        const std::string mesh_node = "Model: 200, \"Model::Tri\", \"Mesh\" {\n\t\tVersion: 232\n";
        const size_t node = objects.find(mesh_node);
        ASSERT_TRUE(node != std::string::npos);
        objects.insert(
            node + mesh_node.size(), "\t\tProperties70:  {\n\t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", "
                                     "\"A\",1e250,1e250,1e250\n\t\t}\n"
        );
        const importer::ImportResult result = import_fbx("nan_cluster", objects, kDeformerConnections);
        ASSERT_FALSE(result.ok);
        ASSERT_TRUE(result.error == c.error);
    }
}

// Each NURBS sample sums the control points of its span, so only the source can name the bad
// point; lines keep their points as they are.
TEST(fbx_scene, curve_and_surface_points_not_finite_are_named)
{
    const struct
    {
        const char *from;
        const char *to;
        const char *error;
    } cases[] = {
        { "a: 0,0,0,1,0,0,1,1,0,0,1,0", "a: 0,0,0,1.#NAN,0,0,1,1,0,0,1,0", "FBX mesh 'Poly' point 1 is not finite" },
        { "a: 0,0,0,1,2,0,0,1,2,2,0,1", "a: 1.#NAN,0,0,1,2,0,0,1,2,2,0,1",
          "FBX curve 'Curve' control point 0 is not finite" },
        { "a: 0,0,0,1,1,0,0,1,0,0,1,1,1,0,1,1", "a: 0,0,0,1,1,0,0,1,0,0,1,1,1,0,1,1.#INF",
          "FBX surface 'Patch' control point 3 is not finite" },
    };
    for (const auto &c : cases)
    {
        std::string objects = kCurveObjects;
        const size_t at = objects.find(c.from);
        ASSERT_TRUE(at != std::string::npos);
        objects.replace(at, std::string(c.from).size(), c.to);
        const importer::ImportResult result = import_fbx("bad_curve", objects, kCurveConnections);
        ASSERT_FALSE(result.ok);
        if (result.error != c.error)
        {
            ASSERT_FAIL("expected '" + std::string(c.error) + "', got '" + result.error + "'");
        }
    }
}

// Infinite knots leave a basis without spans.
TEST(fbx_scene, surfaces_and_curves_without_spans_are_skipped)
{
    std::string objects = kCurveObjects;
    for (const std::string knots : { "a: 0,0,1,2,2", "a: 0,0,1,1", "a: 0,0,1,1" })
    {
        const size_t at = objects.find(knots);
        ASSERT_TRUE(at != std::string::npos);
        const std::string infinite = knots.size() > 10 ? "a: -inf,-inf,-inf,-inf,-inf" : "a: -inf,-inf,-inf,-inf";
        objects.replace(at, knots.size(), infinite);
    }
    const importer::ImportResult result = import_fbx("infinite_knots", objects, kCurveConnections);
    ASSERT_TRUE(result.ok);
    for (const char *node : { "CurveNode", "PatchNode" })
    {
        const std::string prefix = "node '" + std::string(node) + "': NURBS tessellation failed";
        const std::vector<std::string> &messages = result.diagnostics.messages();
        ASSERT_TRUE(std::ranges::any_of(messages, [&](const std::string &m) { return m.starts_with(prefix); }));
    }
}

// ufbx generates smooth normals from every face, holes included, so a point only a hole uses
// can make a kept face's normal NaN; with authored normals the hole's point is dropped unread.
TEST(fbx_scene, hole_point_not_finite_is_named_when_normals_are_generated)
{
    const std::string normals = R"FBX(		LayerElementNormal: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "Direct"
			Normals: *18 {
				a: 0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1
			}
		}
)FBX";
    for (const bool authored : { false, true })
    {
        const std::string objects =
            std::string(R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *12 {
			a: 0,0,0,1,0,0,0,1,0,1.#NAN,1,0
		}
		PolygonVertexIndex: *6 {
			a: 0,1,-3,2,1,-4
		}
		GeometryVersion: 124
)FBX") + (authored ? normals : "") +
            R"FBX(		LayerElementSmoothing: 0 {
			Version: 102
			Name: ""
			MappingInformationType: "ByPolygon"
			ReferenceInformationType: "Direct"
			Smoothing: *2 {
				a: 1,1
			}
		}
		LayerElementHole: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygon"
			ReferenceInformationType: "Direct"
			Hole: *2 {
				a: 0,1
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementHole"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementSmoothing"
				TypedIndex: 0
			}
)FBX" +
            (authored ? "\t\t\tLayerElement:  {\n\t\t\t\tType: \"LayerElementNormal\"\n\t\t\t\tTypedIndex: 0\n\t\t\t}\n"
                      : "") +
            R"FBX(		}
	}
	Model: 200, "Model::Holey", "Mesh" {
		Version: 232
	}
)FBX";
        const importer::ImportResult result =
            import_fbx("hole_point", objects, "\n\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n");
        if (authored)
        {
            ASSERT_TRUE(result.ok);
        }
        else
        {
            ASSERT_FALSE(result.ok);
            ASSERT_TRUE(result.error == "FBX mesh 'Shape' point 3 is not finite");
        }
    }
}

// Centred on a span of 1e39, the unit edge's own offsets overflow a float, so without the
// check the failure named an authored zero.
TEST(fbx_scene, points_past_float_span_fail)
{
    const std::string objects = R"FBX(
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,1e39,0,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::Far", "Mesh" {
		Version: 232
	}
)FBX";
    const importer::ImportResult result =
        import_fbx("far_point", objects, "\n\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n");
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "FBX mesh 'Shape' spans more than float range");
}

TEST(fbx_scene, per_instance_materials)
{
    const scene::Scene model = import_fbx_ok("main", kMainObjects, kMainConnections);
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(2));
    ASSERT_TRUE(model.nodes[2].mesh != model.nodes[3].mesh);

    const scene::Mesh &copy = mesh_for(model, 3);
    ASSERT_EQ(copy.primitives.size(), static_cast<size_t>(2));
    ASSERT_EQ(copy.primitives[0].material, 1u);
    ASSERT_EQ(copy.primitives[1].material, 0u);

    ASSERT_EQ(model.materials.size(), static_cast<size_t>(2));
    ASSERT_TRUE(model.materials[0].name == "Red");
    ASSERT_TRUE(model.materials[1].name == "Blue");
}

// A by-polygon Smoothing layer holds group masks: the quad is in groups 2 and 3, the triangle in none.
TEST(fbx_scene, face_smoothing_groups)
{
    std::string objects = kMainObjects;
    const std::string layer = "\t\tLayer: 0 {\n";
    objects.insert(
        objects.find(layer), "\t\tLayerElementSmoothing: 0 {\n\t\t\tVersion: 102\n\t\t\tName: \"\"\n"
                             "\t\t\tMappingInformationType: \"ByPolygon\"\n\t\t\tReferenceInformationType: \"Direct\"\n"
                             "\t\t\tSmoothing: *2 {\n\t\t\t\ta: 6,0\n\t\t\t}\n\t\t}\n"
    );
    const std::string material_element = "\t\t\tLayerElement:  {\n\t\t\t\tType: \"LayerElementMaterial\"\n";
    objects.insert(
        objects.find(material_element),
        "\t\t\tLayerElement:  {\n\t\t\t\tType: \"LayerElementSmoothing\"\n\t\t\t\tTypedIndex: 0\n\t\t\t}\n"
    );
    const scene::Scene model = import_fbx_ok("smoothing", objects, kMainConnections);
    const scene::Mesh &mesh = mesh_for(model, 2);
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(2));
    ASSERT_TRUE(mesh.primitives[0].faces.smoothing_kind == scene::SmoothingKind::Masks);
    assert_indices(mesh.primitives[0].faces.smoothing_groups, { 6 });
    assert_indices(mesh.primitives[1].faces.smoothing_groups, { 0 });

    // Without the layer the file states no smoothing.
    const scene::Scene plain = import_fbx_ok("main", kMainObjects, kMainConnections);
    ASSERT_TRUE(mesh_for(plain, 2).primitives[0].faces.smoothing_groups.empty());
}

TEST(fbx_scene, uv_seams)
{
    const scene::Scene model = import_fbx_ok("seam", kSeamObjects, kSeamConnections);
    const scene::Mesh &mesh = mesh_for(model, 1);
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(1));

    const scene::Primitive &primitive = mesh.primitives[0];
    ASSERT_EQ(primitive.vertices.count(), static_cast<size_t>(8));
    ASSERT_EQ(primitive.vertices.uvs.size(), static_cast<size_t>(1));
    ASSERT_TRUE(primitive.vertices.uvs[0].name == "UVMap");
    ASSERT_EQ(primitive.indices.size(), static_cast<size_t>(15));
    ASSERT_EQ(primitive.polygon_sizes.size(), static_cast<size_t>(3));
    ASSERT_EQ(primitive.polygon_sizes[0], 4u);
    ASSERT_EQ(primitive.polygon_sizes[1], 4u);
    ASSERT_EQ(primitive.polygon_sizes[2], 3u);

    assert_indices(primitive.vertices.source_position, { 0, 1, 4, 3, 1, 2, 5, 4 });
    ASSERT_NEAR(primitive.vertices.uvs[0].values[1].x, 0.5, 1e-6);
    ASSERT_NEAR(primitive.vertices.uvs[0].values[1].y, 0.0, 1e-6);
    ASSERT_NEAR(primitive.vertices.uvs[0].values[4].x, 0.6, 1e-6);
    ASSERT_NEAR(primitive.vertices.uvs[0].values[4].y, 0.0, 1e-6);
    ASSERT_NEAR(primitive.vertices.positions[1].x, primitive.vertices.positions[4].x, 1e-6);
    ASSERT_NEAR(primitive.vertices.positions[1].y, primitive.vertices.positions[4].y, 1e-6);

    // The triangle repeats the quad's UV and normal indices, so it adds no vertices.
    ASSERT_EQ(primitive.indices[12], 0u);
    ASSERT_EQ(primitive.indices[13], 1u);
    ASSERT_EQ(primitive.indices[14], 2u);
}

// 200 triangles on three positions, every corner on its own UV, all listed twice: the second
// listing must find the 600 vertices of the first after the hash table has grown.
TEST(fbx_scene, corners_with_unique_uvs_dedup_through_a_hash)
{
    constexpr uint32_t kTriangles = 200;
    std::string corners;
    std::string uvs;
    std::string uv_indices;
    uint32_t uv_index = 0;
    for (uint32_t i = 0; i < kTriangles; i++)
    {
        corners += "0,1,-3,";
        for (int corner = 0; corner < 3; corner++)
        {
            uvs += std::to_string(uv_index) + ",0,";
            uv_indices += std::to_string(uv_index) + ",";
            uv_index++;
        }
    }
    corners += corners;
    uv_indices += uv_indices;
    corners.pop_back();
    uvs.pop_back();
    uv_indices.pop_back();

    const std::string objects = "\tGeometry: 100, \"Geometry::Fan\", \"Mesh\" {\n"
                                "\t\tVertices: *9 {\n"
                                "\t\t\ta: 0,0,0,1,0,0,0,1,0\n"
                                "\t\t}\n"
                                "\t\tPolygonVertexIndex: *" +
                                std::to_string(kTriangles * 3 * 2) + " {\n\t\t\ta: " + corners +
                                "\n\t\t}\n"
                                "\t\tGeometryVersion: 124\n"
                                // Without a normal of its own the mesh gets generated ones, which
                                // give nearly every corner a separate normal index.
                                "\t\tLayerElementNormal: 0 {\n"
                                "\t\t\tVersion: 101\n"
                                "\t\t\tName: \"\"\n"
                                "\t\t\tMappingInformationType: \"AllSame\"\n"
                                "\t\t\tReferenceInformationType: \"Direct\"\n"
                                "\t\t\tNormals: *3 {\n\t\t\t\ta: 0,0,1\n\t\t\t}\n"
                                "\t\t}\n"
                                "\t\tLayerElementUV: 0 {\n"
                                "\t\t\tVersion: 101\n"
                                "\t\t\tName: \"UVMap\"\n"
                                "\t\t\tMappingInformationType: \"ByPolygonVertex\"\n"
                                "\t\t\tReferenceInformationType: \"IndexToDirect\"\n"
                                "\t\t\tUV: *" +
                                std::to_string(kTriangles * 3 * 2) + " {\n\t\t\t\ta: " + uvs +
                                "\n\t\t\t}\n"
                                "\t\t\tUVIndex: *" +
                                std::to_string(kTriangles * 3 * 2) + " {\n\t\t\t\ta: " + uv_indices +
                                "\n\t\t\t}\n"
                                "\t\t}\n"
                                "\t\tLayer: 0 {\n"
                                "\t\t\tVersion: 100\n"
                                "\t\t\tLayerElement:  {\n"
                                "\t\t\t\tType: \"LayerElementNormal\"\n"
                                "\t\t\t\tTypedIndex: 0\n"
                                "\t\t\t}\n"
                                "\t\t\tLayerElement:  {\n"
                                "\t\t\t\tType: \"LayerElementUV\"\n"
                                "\t\t\t\tTypedIndex: 0\n"
                                "\t\t\t}\n"
                                "\t\t}\n"
                                "\t}\n"
                                "\tModel: 200, \"Model::FanNode\", \"Mesh\" {\n\t\tVersion: 232\n\t}\n";
    const scene::Scene model = import_fbx_ok("fan", objects, "\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n");
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(1));
    const scene::Mesh &mesh = model.meshes[0];
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(1));
    const scene::Primitive &primitive = mesh.primitives[0];
    ASSERT_EQ(primitive.vertices.count(), static_cast<size_t>(kTriangles * 3));
    ASSERT_EQ(primitive.vertices.uvs.size(), static_cast<size_t>(1));
    ASSERT_EQ(primitive.vertices.uvs[0].values.size(), static_cast<size_t>(kTriangles * 3));
    ASSERT_EQ(primitive.indices.size(), static_cast<size_t>(kTriangles * 3 * 2));
    const auto second = primitive.indices.begin() + std::ptrdiff_t{ kTriangles } * 3;
    ASSERT_TRUE(std::equal(primitive.indices.begin(), second, second, primitive.indices.end()));
}

TEST(fbx_scene, tangents_and_colors)
{
    const scene::Scene model = import_fbx_ok("data", kDataObjects, kDataConnections);
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(2));

    const scene::Mesh &data = mesh_for(model, 1);
    ASSERT_EQ(data.primitives.size(), static_cast<size_t>(1));
    const scene::Primitive &quad = data.primitives[0];
    ASSERT_EQ(quad.vertices.count(), static_cast<size_t>(4));
    ASSERT_EQ(quad.vertices.tangents.size(), static_cast<size_t>(4));
    for (size_t i = 0; i < 4; i++)
    {
        ASSERT_NEAR(quad.vertices.tangents[i].x, 1.0, 1e-6);
        ASSERT_NEAR(quad.vertices.tangents[i].w, -1.0, 1e-6);
        ASSERT_NEAR(quad.vertices.normals[i].z, 1.0, 1e-6);
    }

    ASSERT_EQ(quad.vertices.colors.size(), static_cast<size_t>(2));
    ASSERT_TRUE(quad.vertices.colors[0].name == "Paint");
    ASSERT_TRUE(quad.vertices.colors[0].has_alpha);
    ASSERT_TRUE(quad.vertices.colors[1].name == "Mask");
    ASSERT_TRUE(quad.vertices.colors[1].has_alpha);
    ASSERT_EQ(quad.vertices.colors[1].values.size(), static_cast<size_t>(4));
    ASSERT_NEAR(quad.vertices.colors[0].values[0].x, 1.0, 1e-6);
    ASSERT_NEAR(quad.vertices.colors[0].values[1].y, 1.0, 1e-6);
    ASSERT_NEAR(quad.vertices.colors[0].values[2].z, 1.0, 1e-6);
    ASSERT_NEAR(quad.vertices.colors[1].values[1].w, 0.5, 1e-6);
    ASSERT_NEAR(quad.vertices.colors[1].values[3].x, 0.1, 1e-6);
    ASSERT_NEAR(quad.vertices.colors[1].values[3].w, 0.4, 1e-6);

    const scene::Mesh &flip = mesh_for(model, 2);
    ASSERT_EQ(flip.primitives.size(), static_cast<size_t>(1));
    const scene::Primitive &triangle = flip.primitives[0];
    ASSERT_EQ(triangle.vertices.count(), static_cast<size_t>(3));
    ASSERT_EQ(triangle.vertices.tangents.size(), static_cast<size_t>(3));
    for (size_t i = 0; i < 3; i++)
    {
        ASSERT_NEAR(triangle.vertices.tangents[i].w, 1.0, 1e-6);
    }
}

// Without bitangents a tangent's handedness is unknown, so the tangents go with a note instead
// of a guessed sign.
TEST(fbx_scene, tangents_without_bitangents_are_dropped)
{
    std::string objects = kDataObjects;
    const size_t begin = objects.rfind("\t\tLayerElementBinormal: 0 {");
    const size_t end = objects.find("\n\t\t}\n", begin) + 5;
    objects.erase(begin, end - begin);
    const importer::ImportResult result = import_fbx("no_bitangents", objects, kDataConnections);
    ASSERT_TRUE(result.ok);
    const scene::Mesh &flip = mesh_for(result.scene, 2);
    ASSERT_TRUE(flip.primitives[0].vertices.tangents.empty());
    ASSERT_TRUE(has_note(result, "mesh '" + flip.name + "': tangents without bitangents have no handedness, dropped"));
}

TEST(fbx_scene, lines_and_points)
{
    const scene::Scene model = import_fbx_ok("mixed", kMixedObjects, kMixedConnections);
    const scene::Mesh &mesh = mesh_for(model, 1);
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(3));

    const scene::Primitive &triangles = mesh.primitives[0];
    ASSERT_TRUE(triangles.topology == scene::Topology::Triangles);
    ASSERT_EQ(triangles.vertices.count(), static_cast<size_t>(3));
    ASSERT_EQ(triangles.indices.size(), static_cast<size_t>(3));
    ASSERT_EQ(triangles.polygon_sizes.size(), static_cast<size_t>(1));
    ASSERT_EQ(triangles.polygon_sizes[0], 3u);
    // The hole's points (y 2 and 3) draw nothing, so they leave the origin alone.
    assert_origin(mesh.origin, 2.0, 0.5, 0.0, 1e-6);

    const scene::Primitive &lines = mesh.primitives[1];
    ASSERT_TRUE(lines.topology == scene::Topology::Lines);
    ASSERT_EQ(lines.vertices.count(), static_cast<size_t>(2));
    assert_indices(lines.indices, { 0, 1 });
    ASSERT_NEAR(lines.vertices.positions[0].x, 0.0, 1e-6);
    ASSERT_NEAR(lines.vertices.positions[1].x, 1.0, 1e-6);

    const scene::Primitive &points = mesh.primitives[2];
    ASSERT_TRUE(points.topology == scene::Topology::Points);
    ASSERT_EQ(points.vertices.count(), static_cast<size_t>(1));
    assert_indices(points.indices, { 0 });
}

TEST(fbx_scene, curves)
{
    const scene::Scene model = import_fbx_ok("curves", kCurveObjects, kCurveConnections);
    ASSERT_EQ(model.nodes.size(), static_cast<size_t>(4));

    const scene::Mesh &line = mesh_for(model, 1);
    ASSERT_TRUE(line.name == "Poly");
    ASSERT_EQ(line.primitives.size(), static_cast<size_t>(1));
    ASSERT_TRUE(line.primitives[0].topology == scene::Topology::Lines);
    ASSERT_EQ(line.primitives[0].vertices.count(), static_cast<size_t>(4));
    assert_indices(line.primitives[0].indices, { 0, 1, 1, 2, 2, 3, 3, 0 });
    assert_origin(line.origin, 0.5, 0.5, 0.0, 1e-6);
    const std::vector<vec3> &corners = line.primitives[0].vertices.positions;
    assert_point(corners[0], line.origin, 0.0, 0.0, 0.0, 1e-6);
    assert_point(corners[1], line.origin, 1.0, 0.0, 0.0, 1e-6);
    assert_point(corners[2], line.origin, 1.0, 1.0, 0.0, 1e-6);
    assert_point(corners[3], line.origin, 0.0, 1.0, 0.0, 1e-6);

    // Tessellations keep the name of the curve or surface they were made from.
    const scene::Mesh &curve = mesh_for(model, 2);
    ASSERT_TRUE(curve.name == "Curve");
    ASSERT_EQ(curve.primitives.size(), static_cast<size_t>(1));
    ASSERT_TRUE(curve.primitives[0].topology == scene::Topology::Lines);
    ASSERT_EQ(curve.primitives[0].vertices.count(), static_cast<size_t>(9));
    ASSERT_EQ(curve.primitives[0].indices.size(), static_cast<size_t>(16));
    assert_point(curve.primitives[0].vertices.positions.front(), curve.origin, 0.0, 0.0, 0.0, 1e-6);
    assert_point(curve.primitives[0].vertices.positions.back(), curve.origin, 2.0, 2.0, 0.0, 1e-6);

    const scene::Mesh &patch = mesh_for(model, 3);
    ASSERT_TRUE(patch.name == "Patch");
    ASSERT_EQ(patch.primitives.size(), static_cast<size_t>(1));
    const scene::Primitive &surface = patch.primitives[0];
    ASSERT_TRUE(surface.topology == scene::Topology::Triangles);
    ASSERT_EQ(surface.indices.size(), static_cast<size_t>(96));
    ASSERT_EQ(surface.polygon_sizes.size(), static_cast<size_t>(16));
    ASSERT_EQ(surface.vertices.normals.size(), surface.vertices.count());
    ASSERT_FALSE(surface.vertices.normals.empty());
    assert_origin(patch.origin, 0.5, 0.0, 0.5, 1e-6);
}

TEST(fbx_scene, shared_geometry_shares_mesh)
{
    const scene::Scene model = import_fbx_ok("shared", kSharedObjects, kSharedConnections);
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(1));
    ASSERT_TRUE(model.nodes[1].name == "Left");
    ASSERT_TRUE(model.nodes[2].name == "Right");
    ASSERT_TRUE(model.nodes[1].mesh != scene::NONE);
    ASSERT_EQ(model.nodes[1].mesh, model.nodes[2].mesh);
}

TEST(fbx_scene, bad_index_rejected)
{
    // ufbx 0.23.1's PolygonVertexIndex range check reports no description without
    // UFBX_ENABLE_ERROR_STACK, which this build cannot define, so only the prefix is checked.
    const char *objects = R"FBX(
	Geometry: 170, "Geometry::Bad", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-10
		}
		GeometryVersion: 124
	}
	Model: 271, "Model::BadNode", "Mesh" {
		Version: 232
	}
)FBX";
    const char *connections = R"FBX(
	C: "OO",271,0
	C: "OO",170,271
)FBX";
    const importer::ImportResult result = import_fbx("bad_index", objects, connections);
    ASSERT_FALSE(result.ok);
    ASSERT_EQ(result.error.rfind("ufbx: ", 0), 0u);

    // A UV index out of range passes through ufbx's index fixup, which supplies the info text.
    const char *uv_objects = R"FBX(
	Geometry: 171, "Geometry::BadUv", "Mesh" {
		Vertices: *12 {
			a: 0,0,0,1,0,0,1,1,0,0,1,0
		}
		PolygonVertexIndex: *4 {
			a: 0,1,2,-4
		}
		GeometryVersion: 124
		LayerElementUV: 0 {
			Version: 101
			Name: "UVMap"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			UV: *10 {
				a: 0,0,1,0,1,1,0,1,0.5,0.5
			}
			UVIndex: *4 {
				a: 0,1,2,9
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementUV"
				TypedIndex: 0
			}
		}
	}
	Model: 272, "Model::BadUvNode", "Mesh" {
		Version: 232
	}
)FBX";
    const char *uv_connections = R"FBX(
	C: "OO",272,0
	C: "OO",171,272
)FBX";
    const importer::ImportResult uv_result = import_fbx("bad_uv_index", uv_objects, uv_connections);
    ASSERT_FALSE(uv_result.ok);
    ASSERT_TRUE(uv_result.error == "ufbx: Bad index: 9 (max 4)");
}

TEST(fbx_scene, garbage_rejected)
{
    const FbxFile file("garbage.fbx", "not an fbx file");
    const importer::ImportResult result = importer::import_scene(
        file.path(), importer::ImportOptions{}, importer::HandlerTable{ FBX_TABLE, std::size(FBX_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_EQ(result.error.rfind("ufbx: ", 0), 0u);
}

TEST(fbx_scene, property_text)
{
    const scene::Scene model = import_fbx_ok("properties", kPropertyObjects, kPropertyConnections);
    ASSERT_EQ(model.nodes.size(), static_cast<size_t>(2));
    const scene::Extras &extras = model.nodes[1].extras;

    ASSERT_EQ(extras.properties.size(), static_cast<size_t>(7));
    const char *names[] = { "Count", "Enabled", "Mode", "Offset", "Scale", "Tint", "Title" };
    for (size_t i = 0; i < std::size(names); i++)
    {
        ASSERT_TRUE(extras.properties[i].name == names[i]);
    }

    const auto value = [&extras](const char *name) -> std::string
    {
        const std::string *found = find_property(extras, name);
        if (found == nullptr)
        {
            ASSERT_FAIL(std::string("missing property ") + name);
        }
        return *found;
    };
    ASSERT_TRUE(value("Count") == "7");
    ASSERT_TRUE(value("Enabled") == "true");
    ASSERT_TRUE(value("Mode") == "2");
    ASSERT_TRUE(value("Offset") == "1 2 3");
    ASSERT_TRUE(value("Scale") == "1.5");
    ASSERT_TRUE(value("Tint") == "0.25 0.5 0.75 1");
    ASSERT_TRUE(value("Title") == "hello");
    ASSERT_TRUE(find_property(extras, "Plain") == nullptr);
}

TEST(fbx_scene, classic_material)
{
    const scene::Scene model =
        import_fbx_ok("classic", material_objects(kPlainTextureProperties, ""), kMaterialConnections);
    ASSERT_EQ(model.materials.size(), static_cast<size_t>(2));
    const scene::Material &classic = model.materials[0];
    ASSERT_TRUE(classic.name == "Classic");
    ASSERT_TRUE(classic.model == scene::ShadingModel::Phong);
    ASSERT_TRUE(classic.phong.has_value());

    // The diffuse map replaces the red DiffuseColor; DiffuseFactor still scales it.
    const scene::Phong &phong = *classic.phong;
    ASSERT_NEAR(phong.diffuse.x, 0.5, 1e-6);
    ASSERT_NEAR(phong.diffuse.y, 0.5, 1e-6);
    ASSERT_NEAR(phong.diffuse.z, 0.5, 1e-6);
    ASSERT_NEAR(phong.ambient.x, 0.1, 1e-6);
    ASSERT_NEAR(phong.ambient.y, 0.2, 1e-6);
    ASSERT_NEAR(phong.ambient.z, 0.3, 1e-6);
    ASSERT_NEAR(phong.specular.x, 0.5, 1e-6);
    ASSERT_NEAR(phong.specular.y, 0.5, 1e-6);
    ASSERT_NEAR(phong.specular.z, 0.5, 1e-6);
    ASSERT_NEAR(phong.shininess, 20.0, 1e-6);
    ASSERT_NEAR(phong.opacity, 0.75, 1e-6);
    ASSERT_NEAR(phong.reflective.x, 0.5, 1e-6);
    ASSERT_NEAR(phong.reflective.y, 0.5, 1e-6);
    ASSERT_NEAR(phong.reflective.z, 0.5, 1e-6);
    ASSERT_NEAR(phong.reflectivity, 0.75, 1e-6);

    ASSERT_NEAR(classic.emissive.x, 0.0, 1e-6);
    ASSERT_NEAR(classic.emissive.y, 1.0, 1e-6);
    ASSERT_NEAR(classic.emissive.z, 0.0, 1e-6);
    ASSERT_NEAR(classic.emissive_strength, 3.0, 1e-6);
    ASSERT_NEAR(classic.base_color.x, 0.5, 1e-6);
    ASSERT_NEAR(classic.base_color.y, 0.5, 1e-6);
    ASSERT_NEAR(classic.base_color.z, 0.5, 1e-6);
    ASSERT_NEAR(classic.base_color.w, 0.75, 1e-6);
    ASSERT_NEAR(classic.roughness, 0.552786, 1e-5);
    ASSERT_NEAR(classic.metallic, 0.0, 1e-6);
    ASSERT_TRUE(classic.alpha_mode == scene::AlphaMode::Unspecified);

    ASSERT_EQ(phong.diffuse_texture.texture, 0u);
    ASSERT_EQ(classic.base_color_texture.texture, 0u);
    ASSERT_EQ(model.textures.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.textures[0].image, 0u);
    ASSERT_EQ(model.images.size(), static_cast<size_t>(1));
    ASSERT_TRUE(model.images[0].uri == "textures\\wood.png");
    ASSERT_EQ(model.images[0].levels.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.images[0].levels[0].width, 2u);
    ASSERT_EQ(model.images[0].levels[0].height, 2u);
    ASSERT_EQ(model.images[0].levels[0].pixels.size(), static_cast<size_t>(16));
}

TEST(fbx_scene, texture_transform_and_wrap)
{
    const scene::Scene model =
        import_fbx_ok("transform", material_objects(kPlainTextureProperties, ""), kMaterialConnections);
    const scene::Material &classic = model.materials[0];
    ASSERT_TRUE(classic.phong.has_value());
    const scene::Phong &phong = *classic.phong;
    const scene::TextureRef &reference = phong.diffuse_texture;
    ASSERT_TRUE(reference.transform.has_value());
    ASSERT_NEAR(reference.transform->offset.x, -0.125, 1e-6);
    ASSERT_NEAR(reference.transform->offset.y, 0.875, 1e-6);
    ASSERT_NEAR(reference.transform->rotation, 0.0, 1e-6);
    ASSERT_NEAR(reference.transform->scale.x, 0.5, 1e-6);
    ASSERT_NEAR(reference.transform->scale.y, 0.25, 1e-6);
    ASSERT_TRUE(reference.uv_set_name == "UVMap");
    ASSERT_EQ(reference.uv_set, 0u);

    ASSERT_EQ(model.samplers.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.textures[0].sampler, 0u);
    ASSERT_TRUE(model.samplers[0].wrap_s == scene::Wrap::ClampToEdge);
    ASSERT_TRUE(model.samplers[0].wrap_t == scene::Wrap::Repeat);

    const scene::Scene rotated =
        import_fbx_ok("rotated", material_objects(kRotatedTextureProperties, ""), kMaterialConnections);
    const scene::Material &rotated_classic = rotated.materials[0];
    ASSERT_TRUE(rotated_classic.phong.has_value());
    const scene::TextureRef &turned = rotated_classic.phong->diffuse_texture;
    ASSERT_TRUE(turned.transform.has_value());
    ASSERT_NEAR(turned.transform->offset.x, 0.25, 1e-6);
    ASSERT_NEAR(turned.transform->offset.y, 0.9375, 1e-6);
    ASSERT_NEAR(turned.transform->rotation, -1.5707963267948966, 1e-6);
    ASSERT_NEAR(turned.transform->scale.x, 0.25, 1e-6);
    ASSERT_NEAR(turned.transform->scale.y, 0.5, 1e-6);
}

// Scaling 1e999 parses as infinity, which decomposes into non-finite offset, rotation and
// scale: the transform is dropped with a note naming Scaling, and the texture itself stays.
TEST(fbx_scene, non_finite_texture_transform_is_dropped)
{
    const std::string properties = R"FBX(			P: "UVSet", "KString", "", "", "UVMap"
			P: "Translation", "Vector", "", "A",0.25,0.5,0
			P: "Scaling", "Vector", "", "A",1e999,1,1
)FBX";
    const importer::ImportResult result =
        import_fbx("nonfinite", material_objects(properties, ""), kMaterialConnections);
    ASSERT_TRUE(result.ok);
    const scene::Material &classic = result.scene.materials[0];
    ASSERT_TRUE(classic.phong.has_value());
    const scene::TextureRef &diffuse = classic.phong->diffuse_texture;
    ASSERT_TRUE(diffuse.valid());
    ASSERT_FALSE(diffuse.transform.has_value());
    ASSERT_TRUE(has_note(result, "texture 'DiffuseTex': Scaling is not finite, UV transform dropped"));
}

TEST(fbx_scene, physical_material)
{
    const scene::Scene model =
        import_fbx_ok("physical", material_objects(kPlainTextureProperties, ""), kMaterialConnections);
    const scene::Material &physical = model.materials[1];
    ASSERT_TRUE(physical.name == "Physical");
    ASSERT_TRUE(physical.model == scene::ShadingModel::MetallicRoughness);
    ASSERT_NEAR(physical.base_color.x, 0.1, 1e-6);
    ASSERT_NEAR(physical.base_color.y, 0.2, 1e-6);
    ASSERT_NEAR(physical.base_color.z, 0.3, 1e-6);
    ASSERT_NEAR(physical.base_color.w, 1.0, 1e-6);
    ASSERT_NEAR(physical.metallic, 0.8, 1e-6);
    ASSERT_NEAR(physical.roughness, 0.3, 1e-6);
    ASSERT_TRUE(physical.clearcoat.has_value());
    ASSERT_NEAR(physical.clearcoat->factor, 0.7, 1e-6);
    // ufbx has the sheen feature on for every Physical material, which has no such parameter.
    ASSERT_FALSE(physical.sheen.has_value());
    ASSERT_FALSE(physical.phong.has_value());
}

namespace
{
    // A 3ds Max PBR Spec/Gloss material in glossiness mode, and a Physical material whose
    // roughness and coat roughness hold glossiness (roughness_inv, coat_roughness_inv).
    constexpr const char *kGlossyObjects = R"FBX(	Material: 302, "Material::SpecGloss", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",-804315648
			P: "3dsMax|ClassIDb", "int", "Integer", "",31173939
			P: "3dsMax|main|baseColor", "ColorAndAlpha", "", "A",0.1,0.2,0.3,1
			P: "3dsMax|main|Specular", "ColorAndAlpha", "", "A",0.05,0.06,0.07,1
			P: "3dsMax|main|glossiness", "Float", "", "A",0.7
			P: "3dsMax|main|useGlossiness", "Integer", "", "A",1
		}
	}
	Material: 303, "Material::Inverted", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",1030429932
			P: "3dsMax|ClassIDb", "int", "Integer", "",-559038463
			P: "3dsMax|Parameters|roughness", "Float", "", "A",0.7
			P: "3dsMax|Parameters|roughness_inv", "Bool", "", "A",1
			P: "3dsMax|Parameters|coating", "Float", "", "A",1
			P: "3dsMax|Parameters|coat_roughness", "Float", "", "A",0.6
			P: "3dsMax|Parameters|coat_roughness_inv", "Bool", "", "A",1
		}
	}
)FBX";
} // namespace

TEST(fbx_scene, glossiness_materials)
{
    const std::string connections = std::string(kMaterialConnections) + "\tC: \"OO\",302,200\n\tC: \"OO\",303,200\n";
    const scene::Scene model =
        import_fbx_ok("glossy", material_objects(kPlainTextureProperties, kGlossyObjects), connections);

    const scene::Material &spec_gloss = model.materials[2];
    ASSERT_TRUE(spec_gloss.name == "SpecGloss");
    ASSERT_TRUE(spec_gloss.model == scene::ShadingModel::SpecularGlossiness);
    ASSERT_TRUE(spec_gloss.specular_glossiness.has_value());
    ASSERT_NEAR(spec_gloss.specular_glossiness->diffuse.x, 0.1, 1e-6);
    ASSERT_NEAR(spec_gloss.specular_glossiness->diffuse.z, 0.3, 1e-6);
    ASSERT_NEAR(spec_gloss.specular_glossiness->specular.x, 0.05, 1e-6);
    ASSERT_NEAR(spec_gloss.specular_glossiness->specular.z, 0.07, 1e-6);
    ASSERT_NEAR(spec_gloss.specular_glossiness->glossiness, 0.7, 1e-6);
    ASSERT_NEAR(spec_gloss.roughness, 0.3, 1e-6);
    ASSERT_FALSE(spec_gloss.specular.has_value());

    const scene::Material &inverted = model.materials[3];
    ASSERT_TRUE(inverted.model == scene::ShadingModel::MetallicRoughness);
    ASSERT_NEAR(inverted.roughness, 0.3, 1e-6);
    ASSERT_TRUE(inverted.clearcoat.has_value());
    ASSERT_NEAR(inverted.clearcoat->roughness, 0.4, 1e-6);
}

namespace
{
    // 3ds Max glTF materials (ClassIDa 0x38420192, ClassIDb 0x45fe4e1b), the only FBX material
    // ufbx reads a sidedness flag from: one double-sided, one single-sided, one leaving it out.
    constexpr const char *kSidedObjects = R"FBX(	Material: 302, "Material::Double", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",943849874
			P: "3dsMax|ClassIDb", "int", "Integer", "",1174294043
			P: "3dsMax|main|DoubleSided", "Bool", "", "A",1
		}
	}
	Material: 303, "Material::Single", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",943849874
			P: "3dsMax|ClassIDb", "int", "Integer", "",1174294043
			P: "3dsMax|main|DoubleSided", "Bool", "", "A",0
		}
	}
	Material: 304, "Material::Unflagged", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",943849874
			P: "3dsMax|ClassIDb", "int", "Integer", "",1174294043
		}
	}
)FBX";
} // namespace

TEST(fbx_scene, sidedness_is_stated_only_by_the_flag)
{
    const std::string connections =
        std::string(kMaterialConnections) + "\tC: \"OO\",302,200\n\tC: \"OO\",303,200\n\tC: \"OO\",304,200\n";
    const scene::Scene model =
        import_fbx_ok("sidedness", material_objects(kPlainTextureProperties, kSidedObjects), connections);
    ASSERT_EQ(model.materials.size(), static_cast<size_t>(5));
    ASSERT_EQ(model.materials[0].sidedness, scene::Sidedness::Unstated);
    ASSERT_EQ(model.materials[1].sidedness, scene::Sidedness::Unstated);
    ASSERT_TRUE(model.materials[2].name == "Double");
    ASSERT_EQ(model.materials[2].sidedness, scene::Sidedness::Double);
    ASSERT_TRUE(model.materials[3].name == "Single");
    ASSERT_EQ(model.materials[3].sidedness, scene::Sidedness::Single);
    ASSERT_TRUE(model.materials[4].name == "Unflagged");
    ASSERT_EQ(model.materials[4].sidedness, scene::Sidedness::Unstated);
}

namespace
{
    // Physical materials with an unset (zero) and a real IOR, on the coat too; the second is glass
    // with a transmission depth, which FBX has instead of a thickness.
    constexpr const char *kIorObjects = R"FBX(	Material: 302, "Material::ZeroIor", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",1030429932
			P: "3dsMax|ClassIDb", "int", "Integer", "",-559038463
			P: "3dsMax|Parameters|trans_ior", "Float", "", "A",0
			P: "3dsMax|Parameters|coating", "Float", "", "A",1
			P: "3dsMax|Parameters|coat_ior", "Float", "", "A",0
		}
	}
	Material: 303, "Material::Glass", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",1030429932
			P: "3dsMax|ClassIDb", "int", "Integer", "",-559038463
			P: "3dsMax|Parameters|trans_ior", "Float", "", "A",1.33
			P: "3dsMax|Parameters|coating", "Float", "", "A",0.5
			P: "3dsMax|Parameters|coat_color", "ColorAndAlpha", "", "A",0.9,0.8,0.7,1
			P: "3dsMax|Parameters|coat_ior", "Float", "", "A",1.7
			P: "3dsMax|Parameters|transparency", "Float", "", "A",0.8
			P: "3dsMax|Parameters|trans_color", "ColorAndAlpha", "", "A",0.5,0.6,0.7,1
			P: "3dsMax|Parameters|trans_depth", "Float", "", "A",2
		}
	}
)FBX";
} // namespace

// Only glTF can author ior 0; an FBX zero means unset.
TEST(fbx_scene, zero_ior_is_unset)
{
    const std::string connections = std::string(kMaterialConnections) + "\tC: \"OO\",302,200\n\tC: \"OO\",303,200\n";
    const scene::Scene model =
        import_fbx_ok("ior", material_objects(kPlainTextureProperties, kIorObjects), connections);
    ASSERT_EQ(model.materials.size(), static_cast<size_t>(4));
    ASSERT_TRUE(model.materials[2].name == "ZeroIor");
    ASSERT_NEAR(model.materials[2].ior, 1.5, 0.0);
    const std::optional<scene::Clearcoat> &zero = model.materials[2].clearcoat;
    ASSERT_TRUE(zero.has_value());
    ASSERT_NEAR(zero->ior, 1.5, 0.0);
    ASSERT_NEAR(zero->color.y, 1.0, 0.0);
    ASSERT_TRUE(model.materials[3].name == "Glass");
    ASSERT_NEAR(model.materials[3].ior, 1.33, 1e-6);
    const std::optional<scene::Clearcoat> &real = model.materials[3].clearcoat;
    ASSERT_TRUE(real.has_value());
    ASSERT_NEAR(real->ior, 1.7, 1e-6);
    ASSERT_NEAR(real->color.y, 0.8, 1e-6);
}

// Transmission depth is an attenuation distance with no thickness, so the volume stays thin.
TEST(fbx_scene, transmission_depth_is_an_attenuation_distance)
{
    const std::string connections = std::string(kMaterialConnections) + "\tC: \"OO\",302,200\n\tC: \"OO\",303,200\n";
    const scene::Scene model =
        import_fbx_ok("glass", material_objects(kPlainTextureProperties, kIorObjects), connections);
    const scene::Material &glass = model.materials[3];
    ASSERT_TRUE(glass.transmission.has_value());
    ASSERT_NEAR(glass.transmission->factor, 0.8, 1e-6);
    ASSERT_TRUE(glass.volume.has_value());
    ASSERT_NEAR(glass.volume->thickness, 0.0, 0.0);
    ASSERT_NEAR(glass.volume->attenuation_distance, 2.0, 1e-6);
    ASSERT_NEAR(glass.volume->attenuation_color.y, 0.6, 1e-6);
    ASSERT_FALSE(model.materials[2].transmission.has_value());
}

// A map on a specular property the material leaves out still makes the block: the material
// states no value, but the map replaces it anyway.
TEST(fbx_scene, specular_map_without_values)
{
    const std::string connections =
        std::string(kMaterialConnections) + "\tC: \"OP\",400,301, \"3dsMax|Parameters|refl_color_map\"\n";
    const scene::Scene model =
        import_fbx_ok("specular_map", material_objects(kPlainTextureProperties, ""), connections);
    const scene::Material &physical = model.materials[1];
    ASSERT_TRUE(physical.specular.has_value());
    ASSERT_TRUE(physical.specular->color_texture.valid());
    ASSERT_NEAR(physical.specular->color.x, 1.0, 1e-6);
    ASSERT_NEAR(physical.specular->factor, 1.0, 1e-6);
}

// Max's spec/gloss specular map is color only, but the one slot that takes it reads glossiness
// from its alpha, and Max's glossiness map has no slot at all.
TEST(fbx_scene, spec_gloss_maps_are_noted)
{
    const std::string connections = std::string(kMaterialConnections) +
                                    "\tC: \"OO\",302,200\n"
                                    "\tC: \"OP\",400,302, \"3dsMax|main|Specular_map\"\n"
                                    "\tC: \"OP\",400,302, \"3dsMax|main|glossiness_map\"\n";
    const importer::ImportResult result =
        import_fbx("spec_gloss_maps", material_objects(kPlainTextureProperties, kGlossyObjects), connections);
    ASSERT_TRUE(result.ok);
    const scene::Material &spec_gloss = result.scene.materials[2];
    ASSERT_TRUE(spec_gloss.specular_glossiness.has_value());
    ASSERT_TRUE(spec_gloss.specular_glossiness->specular_glossiness_texture.valid());
    ASSERT_NEAR(spec_gloss.specular_glossiness->glossiness, 0.7, 1e-6);
    ASSERT_TRUE(has_note(result, "material 'SpecGloss': specular texture alpha, if any, is read as glossiness"));
    const std::vector<std::string> &notes = result.diagnostics.messages();
    ASSERT_EQ(
        std::count(notes.begin(), notes.end(), "material 'SpecGloss': glossiness texture is not supported, dropped"), 1
    );
}

// The 3ds Max glTF material switches sheen on with enableSheen and has no sheen weight, as
// glTF has none; the block must not wait for a weight that never comes. The second material
// leaves sheen off, so its sheen color means nothing.
TEST(fbx_scene, max_gltf_material_sheen)
{
    const std::string gltf_materials = R"FBX(	Material: 304, "Material::GltfSheen", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",943849874
			P: "3dsMax|ClassIDb", "int", "Integer", "",1174294043
			P: "3dsMax|extension|enableSheen", "Bool", "", "A",1
			P: "3dsMax|extension|sheenColor", "ColorAndAlpha", "", "A",0.25,0.5,0.75,1
			P: "3dsMax|extension|sheenRoughness", "Float", "", "A",0.2
		}
	}
	Material: 305, "Material::GltfNoSheen", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",943849874
			P: "3dsMax|ClassIDb", "int", "Integer", "",1174294043
			P: "3dsMax|extension|enableSheen", "Bool", "", "A",0
			P: "3dsMax|extension|sheenColor", "ColorAndAlpha", "", "A",0.25,0.5,0.75,1
		}
	}
)FBX";
    const std::string connections = std::string(kMaterialConnections) + "\tC: \"OO\",304,200\n\tC: \"OO\",305,200\n";
    const scene::Scene model =
        import_fbx_ok("max_gltf_sheen", material_objects(kPlainTextureProperties, gltf_materials), connections);
    const scene::Material &sheen = model.materials[2];
    ASSERT_TRUE(sheen.name == "GltfSheen");
    ASSERT_TRUE(sheen.sheen.has_value());
    ASSERT_NEAR(sheen.sheen->color.x, 0.25, 1e-6);
    ASSERT_NEAR(sheen.sheen->color.z, 0.75, 1e-6);
    ASSERT_NEAR(sheen.sheen->roughness, 0.2, 1e-6);
    ASSERT_FALSE(model.materials[3].sheen.has_value());
}

// Max writes the specular values whether or not enableSpecular is on.
TEST(fbx_scene, max_gltf_material_specular)
{
    const auto material = [](const std::string &id, const std::string &name, const std::string &enabled)
    {
        return "\tMaterial: " + id + ", \"Material::" + name + R"FBX(", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",943849874
			P: "3dsMax|ClassIDb", "int", "Integer", "",1174294043
			P: "3dsMax|extension|enableSpecular", "Bool", "", "A",)FBX" +
               enabled + R"FBX(
			P: "3dsMax|extension|Specular", "Float", "", "A",0.25
			P: "3dsMax|extension|specularcolor", "ColorAndAlpha", "", "A",1,0.5,0,1
		}
	}
)FBX";
    };
    const std::string connections = std::string(kMaterialConnections) + "\tC: \"OO\",304,200\n\tC: \"OO\",305,200\n";
    const scene::Scene model = import_fbx_ok(
        "max_gltf_specular",
        material_objects(kPlainTextureProperties, material("304", "On", "1") + material("305", "Off", "0")), connections
    );
    const std::optional<scene::Specular> &on = model.materials[2].specular;
    ASSERT_TRUE(on.has_value());
    ASSERT_NEAR(on->factor, 0.25, 1e-6);
    ASSERT_NEAR(on->color.y, 0.5, 1e-6);
    ASSERT_FALSE(model.materials[3].specular.has_value());
}

// A Physical material's Standard mode, 0, hides the reflection weight and color.
TEST(fbx_scene, physical_material_specular)
{
    const auto material = [](const std::string &id, const std::string &name, const std::string &mode)
    {
        return "\tMaterial: " + id + ", \"Material::" + name + R"FBX(", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",1030429932
			P: "3dsMax|ClassIDb", "int", "Integer", "",-559038463
			P: "3dsMax|Parameters|material_mode", "Integer", "", "A",)FBX" +
               mode + R"FBX(
			P: "3dsMax|Parameters|reflectivity", "Float", "", "A",0.25
			P: "3dsMax|Parameters|refl_color", "ColorAndAlpha", "", "A",1,0.5,0,1
		}
	}
)FBX";
    };
    const std::string connections = std::string(kMaterialConnections) + "\tC: \"OO\",304,200\n\tC: \"OO\",305,200\n";
    const scene::Scene model = import_fbx_ok(
        "physical_specular",
        material_objects(kPlainTextureProperties, material("304", "Advanced", "1") + material("305", "Standard", "0")),
        connections
    );
    const std::optional<scene::Specular> &advanced = model.materials[2].specular;
    ASSERT_TRUE(advanced.has_value());
    ASSERT_NEAR(advanced->factor, 0.25, 1e-6);
    ASSERT_NEAR(advanced->color.y, 0.5, 1e-6);
    ASSERT_FALSE(model.materials[3].specular.has_value());
}

// A grayscale map on a scalar Physical parameter: the slot reads the map's intensity instead of its
// packed channel.
TEST(fbx_scene, scalar_maps_read_luminance)
{
    const std::string connections =
        std::string(kMaterialConnections) + "\tC: \"OP\",400,301, \"3dsMax|Parameters|coat_roughness_map\"\n";
    const scene::Scene model = import_fbx_ok("scalar_maps", material_objects(kPlainTextureProperties, ""), connections);
    const scene::Material &physical = model.materials[1];
    ASSERT_TRUE(physical.clearcoat.has_value());
    ASSERT_TRUE(physical.clearcoat->roughness_texture.valid());
    ASSERT_TRUE(physical.clearcoat->roughness_texture.channel == scene::Channel::Luminance);
    ASSERT_NEAR(physical.clearcoat->roughness, 1.0, 1e-6);
}

namespace
{
    constexpr float kTurn = 6.2831853f;

    // A material with Float properties `values`, one "name", value pair per line. `kind` holds the class ID
    // properties of a 3ds Max material, or nothing for one that `shader` describes.
    std::string float_material(
        const std::string &id, const std::string &kind, const std::vector<std::pair<std::string, std::string>> &values
    )
    {
        std::ostringstream out;
        out << "\tMaterial: " << id << R"(, "Material::M)" << id << R"(", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
)" << kind;
        for (const auto &[name, value] : values)
        {
            out << "\t\t\tP: \"" << name << R"(", "Float", "", "A",)" << value << '\n';
        }
        out << "\t\t}\n\t}\n";
        return out.str();
    }

    constexpr const char *kPhysicalClass = "\t\t\tP: \"3dsMax|ClassIDa\", \"int\", \"Integer\", \"\",1030429932\n"
                                           "\t\t\tP: \"3dsMax|ClassIDb\", \"int\", \"Integer\", \"\",-559038463\n";
    // 0xf1551e33 and 0x37fb1337.
    constexpr const char *kOpenPbrClass = "\t\t\tP: \"3dsMax|ClassIDa\", \"int\", \"Integer\", \"\",-246079949\n"
                                          "\t\t\tP: \"3dsMax|ClassIDb\", \"int\", \"Integer\", \"\",939201335\n";

    // The shader that makes the materials connected to it Standard Surface.
    std::string standard_surface_shader(const std::string &id, const std::string &api)
    {
        return "\tImplementation: " + id +
               ", \"Implementation::Shader\", \"\" {\n\t\tVersion: 100\n\t\tProperties70:  {\n"
               "\t\t\tP: \"RenderAPI\", \"KString\", \"\", \"\", \"" +
               api + "\"\n\t\t}\n\t}\n";
    }
} // namespace

// 3ds Max states the ratio of the roughness along U to the one along V, so 1 means none, and a material
// that leaves it at the default has no anisotropy.
TEST(fbx_scene, physical_material_anisotropy_is_a_roughness_ratio)
{
    const std::string anisotropy = "3dsMax|Parameters|anisotropy";
    const std::string angle = "3dsMax|Parameters|anisoangle";
    const std::string objects = float_material("304", kPhysicalClass, { { anisotropy, "1" }, { angle, "0.3" } }) +
                                float_material("305", kPhysicalClass, { { anisotropy, "0" }, { angle, "0.5" } }) +
                                float_material("306", kPhysicalClass, { { anisotropy, "0.5" } }) +
                                float_material("307", kPhysicalClass, { { anisotropy, "2" }, { angle, "0.125" } });
    const std::string connections = std::string(kMaterialConnections) +
                                    "\tC: \"OO\",304,200\n\tC: \"OO\",305,200\n\tC: \"OO\",306,200\n"
                                    "\tC: \"OO\",307,200\n"
                                    "\tC: \"OP\",400,304, \"3dsMax|Parameters|anisotropy_map\"\n";
    const importer::ImportResult result =
        import_fbx("physical_anisotropy", material_objects(kPlainTextureProperties, objects), connections);
    ASSERT_TRUE(result.ok);
    const std::vector<scene::Material> &materials = result.scene.materials;
    ASSERT_FALSE(materials[2].anisotropy.has_value());
    ASSERT_TRUE(has_note(result, "material 'M304': anisotropy texture is not supported, dropped"));

    const std::pair<float, float> expected[] = { { 1.0f, 0.75f }, { 0.5f, 0.25f }, { 0.5f, 0.125f } };
    for (size_t i = 0; i < std::size(expected); i++)
    {
        const std::optional<scene::Anisotropy> &block = materials[3 + i].anisotropy;
        ASSERT_TRUE(block.has_value());
        ASSERT_NEAR(block->strength, expected[i].first, 1e-6);
        ASSERT_NEAR(block->rotation, expected[i].second * kTurn, 1e-5);
        ASSERT_TRUE(block->rule == scene::AnisotropyRule::StandardSurface);
        ASSERT_FALSE(block->texture.valid());
    }
}

TEST(fbx_scene, openpbr_units)
{
    const std::string prefix = "3dsMax|Parameters|";
    const std::string objects = float_material(
                                    "304", kOpenPbrClass,
                                    { { prefix + "thin_film_weight", "0.75" },
                                      { prefix + "thin_film_thickness", "0.4" },
                                      { prefix + "thin_film_ior", "1.6" },
                                      { prefix + "specular_roughness_anisotropy", "0.6" },
                                      { prefix + "fuzz_weight", "0.5" },
                                      { prefix + "fuzz_roughness", "0.36" } }
                                ) +
                                float_material("305", kOpenPbrClass, { { prefix + "thin_film_weight", "1" } });
    const std::string plain = std::string(kMaterialConnections) + "\tC: \"OO\",304,200\n\tC: \"OO\",305,200\n";
    const std::string maps = "\tC: \"OP\",400,304, \"" + prefix + "thin_film_thickness_map\"\n\tC: \"OP\",400,304, \"" +
                             prefix + "specular_roughness_anisotropy_map\"\n\tC: \"OP\",400,304, \"" + prefix +
                             "fuzz_roughness_map\"\n";
    {
        const importer::ImportResult result =
            import_fbx("openpbr", material_objects(kPlainTextureProperties, objects), plain);
        ASSERT_TRUE(result.ok);
        const scene::Material &m = result.scene.materials[2];
        ASSERT_TRUE(m.iridescence.has_value() && m.anisotropy.has_value() && m.sheen.has_value());
        ASSERT_NEAR(m.iridescence->factor, 0.75, 1e-6);
        ASSERT_NEAR(m.iridescence->ior, 1.6, 1e-6);
        ASSERT_NEAR(m.iridescence->thickness_min, 400.0, 1e-3);
        ASSERT_NEAR(m.iridescence->thickness_max, 400.0, 1e-3);
        ASSERT_NEAR(m.anisotropy->strength, 0.6, 1e-6);
        ASSERT_NEAR(m.anisotropy->rotation, 0.0, 0.0);
        ASSERT_TRUE(m.anisotropy->rule == scene::AnisotropyRule::OpenPbr);
        ASSERT_NEAR(m.sheen->roughness, 0.6, 1e-6);
        const std::optional<scene::Iridescence> &unset = result.scene.materials[3].iridescence;
        ASSERT_TRUE(unset.has_value());
        ASSERT_NEAR(unset->ior, 1.4, 1e-6);
        ASSERT_NEAR(unset->thickness_max, 500.0, 1e-3);
        ASSERT_FALSE(result.scene.materials[3].sheen.has_value());
    }
    {
        const importer::ImportResult result =
            import_fbx("openpbr_maps", material_objects(kPlainTextureProperties, objects), plain + maps);
        ASSERT_TRUE(result.ok);
        const scene::Material &m = result.scene.materials[2];
        ASSERT_TRUE(m.iridescence.has_value() && m.anisotropy.has_value() && m.sheen.has_value());
        ASSERT_TRUE(m.iridescence->thickness_texture.valid());
        ASSERT_NEAR(m.iridescence->thickness_min, 0.0, 0.0);
        ASSERT_NEAR(m.iridescence->thickness_max, 1000.0, 1e-3);
        ASSERT_TRUE(m.anisotropy->texture.channel == scene::Channel::Luminance);
        ASSERT_NEAR(m.anisotropy->strength, 1.0, 1e-6);
        // The map holds the lobe's alpha, whose square root no slot can state.
        ASSERT_FALSE(m.sheen->roughness_texture.valid());
        ASSERT_NEAR(m.sheen->roughness, 0.6, 1e-6);
        ASSERT_TRUE(has_note(result, "material 'M304': sheen roughness texture is not supported, dropped"));
    }
    {
        // The image is missing, so the authored values come back, in the scene's units.
        std::string missing = material_objects(kPlainTextureProperties, objects);
        const size_t content = missing.find("\t\tContent: ");
        ASSERT_TRUE(content != std::string::npos);
        missing.erase(content, missing.find('\n', content) + 1 - content);
        const importer::ImportResult result = import_fbx("openpbr_missing_map", missing, plain + maps);
        ASSERT_TRUE(result.ok);
        const scene::Material &m = result.scene.materials[2];
        ASSERT_TRUE(m.iridescence.has_value() && m.anisotropy.has_value());
        ASSERT_NEAR(m.iridescence->thickness_min, 400.0, 1e-3);
        ASSERT_NEAR(m.iridescence->thickness_max, 400.0, 1e-3);
        ASSERT_NEAR(m.anisotropy->strength, 0.6, 1e-6);
    }
}

// Each shader names it in its own way. A map takes the factor's place, unless its image is missing.
TEST(fbx_scene, diffuse_roughness)
{
    const std::string prefix = "3dsMax|Parameters|";
    const std::string objects = float_material("304", kPhysicalClass, { { prefix + "diff_roughness", "0.4" } }) +
                                float_material("305", kOpenPbrClass, { { prefix + "base_diffuse_roughness", "0.5" } }) +
                                float_material("306", "", { { "diffuseRoughness", "0.6" } }) +
                                standard_surface_shader("600", "ARNOLD_SHADER_ID");
    const std::string plain = std::string(kMaterialConnections) +
                              "\tC: \"OO\",304,200\n\tC: \"OO\",305,200\n\tC: \"OO\",306,200\n"
                              "\tC: \"OO\",306,600\n";
    const std::string maps = "\tC: \"OP\",400,304, \"" + prefix + "diff_rough_map\"\n\tC: \"OP\",400,305, \"" + prefix +
                             "base_diffuse_roughness_map\"\n\tC: \"OP\",400,306, \"diffuseRoughness\"\n";
    const std::string whole = material_objects(kPlainTextureProperties, objects);
    std::string missing = whole;
    const size_t content = missing.find("\t\tContent: ");
    ASSERT_TRUE(content != std::string::npos);
    missing.erase(content, missing.find('\n', content) + 1 - content);
    const auto expect = [](const importer::ImportResult &result, bool mapped)
    {
        ASSERT_TRUE(result.ok);
        for (size_t i = 0; i < 3; ++i)
        {
            const scene::Material &m = result.scene.materials[2 + i];
            ASSERT_TRUE(!mapped || m.diffuse_roughness_texture.valid());
            ASSERT_NEAR(m.diffuse_roughness, mapped ? 1.0 : 0.4 + (0.1 * static_cast<double>(i)), 1e-6);
        }
    };
    expect(import_fbx("diffuse_roughness", whole, plain), false);
    expect(import_fbx("diffuse_roughness_maps", whole, plain + maps), true);
    expect(import_fbx("diffuse_roughness_missing_map", missing, plain + maps), false);
}

// Standard Surface has no film weight, so a thickness alone switches the film on, in nanometers. A map of
// it holds at most 1 nm.
TEST(fbx_scene, standard_surface_units)
{
    const std::string objects =
        float_material(
            "304", "",
            { { "thinFilmThickness", "550" },
              { "specularAnisotropy", "0.4" },
              { "specularRotation", "0.25" },
              { "sheen", "0.5" },
              { "sheenRoughness", "0.25" } }
        ) +
        float_material("305", "", { { "thin_film_thickness", "300" }, { "thin_film_IOR", "1.8" }, { "sheen", "1" } }) +
        float_material("306", "", { { "thinFilmThickness", "0" }, { "specularAnisotropy", "0" }, { "sheen", "0" } }) +
        float_material("307", "", { { "sheenRoughness", "0.25" } }) +
        float_material("308", "", { { "sheen", "0.5" }, { "sheenRoughness", "-0.5" } }) +
        standard_surface_shader("600", "ARNOLD_SHADER_ID") + standard_surface_shader("601", "OSL");
    const std::string connections = std::string(kMaterialConnections) +
                                    "\tC: \"OO\",304,200\n\tC: \"OO\",305,200\n\tC: \"OO\",306,200\n"
                                    "\tC: \"OO\",304,600\n\tC: \"OO\",305,601\n\tC: \"OO\",306,600\n"
                                    "\tC: \"OO\",307,200\n\tC: \"OO\",308,200\n"
                                    "\tC: \"OO\",307,600\n\tC: \"OO\",308,600\n"
                                    "\tC: \"OP\",400,304, \"sheen\"\n"
                                    "\tC: \"OP\",400,304, \"thinFilmThickness\"\n"
                                    "\tC: \"OP\",400,304, \"specularRotation\"\n";
    const importer::ImportResult result =
        import_fbx("standard_surface", material_objects(kPlainTextureProperties, objects), connections);
    ASSERT_TRUE(result.ok);
    const scene::Material &arnold = result.scene.materials[2];
    ASSERT_TRUE(arnold.iridescence.has_value() && arnold.anisotropy.has_value() && arnold.sheen.has_value());
    ASSERT_NEAR(arnold.iridescence->factor, 1.0, 0.0);
    ASSERT_NEAR(arnold.iridescence->ior, 1.5, 0.0);
    ASSERT_NEAR(arnold.iridescence->thickness_min, 550.0, 0.0);
    ASSERT_NEAR(arnold.iridescence->thickness_max, 550.0, 0.0);
    ASSERT_FALSE(arnold.iridescence->thickness_texture.valid());
    ASSERT_NEAR(arnold.anisotropy->strength, 0.4, 1e-6);
    ASSERT_NEAR(arnold.anisotropy->rotation, 0.25f * kTurn, 1e-5);
    ASSERT_TRUE(arnold.anisotropy->rule == scene::AnisotropyRule::StandardSurface);
    ASSERT_NEAR(arnold.sheen->color.x, 0.5, 1e-6);
    ASSERT_NEAR(arnold.sheen->roughness, 0.5, 1e-6);
    ASSERT_TRUE(has_note(result, "material 'M304': sheen weight texture is not supported, dropped"));
    ASSERT_TRUE(has_note(result, "material 'M304': thin film thickness texture is not supported, dropped"));
    ASSERT_TRUE(has_note(result, "material 'M304': anisotropy rotation texture is not supported, dropped"));

    const scene::Material &osl = result.scene.materials[3];
    ASSERT_TRUE(osl.iridescence.has_value() && osl.sheen.has_value());
    ASSERT_NEAR(osl.iridescence->thickness_max, 300.0, 0.0);
    ASSERT_NEAR(osl.iridescence->ior, 1.8, 1e-6);
    ASSERT_NEAR(osl.sheen->roughness, std::sqrt(0.3f), 1e-6);

    const scene::Material &off = result.scene.materials[4];
    ASSERT_FALSE(off.iridescence.has_value());
    ASSERT_FALSE(off.anisotropy.has_value());
    ASSERT_FALSE(off.sheen.has_value());

    ASSERT_FALSE(result.scene.materials[5].sheen.has_value());
    // Preparation clamps it with a note.
    const std::optional<scene::Sheen> &negative = result.scene.materials[6].sheen;
    ASSERT_TRUE(negative.has_value());
    ASSERT_NEAR(negative->roughness, -0.5, 1e-6);
}

// The numbers follow what each program writes for an opaque or half transparent material. The last
// one is the ASCII exporter of Blender 2.79 for an alpha of 0.96.
TEST(fbx_scene, transparency_of_each_exporter)
{
    struct Case
    {
        const char *name;
        const char *creator;
        const char *color;
        const char *factor;
        const char *opacity;
        double expected;
    };
    constexpr const char *maya = "FBX SDK/FBX Plugins version 2020.3";
    const std::array<Case, 4> cases = { {
        { "maya_opaque", maya, "0,0,0", "1", "1", 1.0 },
        { "maya_half", maya, "0.5,0.5,0.5", "1", "0.5", 0.5 },
        { "blender", "Blender (stable FBX IO) - 2.79 (sub 0) - 3.7.17", "1,0,0", "0.25", "0.75", 0.75 },
        { "blender_ascii", "Blender version 2.79 (sub 0)", "1,1,1", "0.04", "1.0", 0.96 },
    } };
    const std::string authored = R"(P: "TransparencyFactor", "Number", "", "A",0.25)";
    for (const Case &c : cases)
    {
        std::string objects = material_objects(kPlainTextureProperties, "");
        const std::string stated = std::string(R"(P: "TransparentColor", "Color", "", "A",)") + c.color +
                                   "\n\t\t\tP: \"TransparencyFactor\", \"Number\", \"\", \"A\"," + c.factor +
                                   "\n\t\t\tP: \"Opacity\", \"double\", \"Number\", \"\"," + c.opacity;
        objects.replace(objects.find(authored), authored.size(), stated);
        std::string text = fbx_document(objects, kMaterialConnections);
        const std::string creator = "rasterminal test";
        text.replace(text.find(creator), creator.size(), c.creator);
        const importer::ImportResult result = import_fbx_text(c.name, text);
        ASSERT_TRUE(result.ok);
        const scene::Material &classic = result.scene.materials[0];
        ASSERT_TRUE(classic.phong.has_value());
        ASSERT_NEAR(classic.phong->opacity, c.expected, 1e-6);
        ASSERT_NEAR(classic.base_color.w, c.expected, 1e-6);
    }
}

// The template's Opacity belongs to the template's TransparencyFactor, not to the material's 0.25.
TEST(fbx_scene, template_opacity_does_not_hide_transparency)
{
    std::string text = fbx_document(material_objects(kPlainTextureProperties, ""), kMaterialConnections);
    text.insert(text.find("Objects:  {"), R"FBX(Definitions:  {
	ObjectType: "Material" {
		PropertyTemplate: "FbxSurfacePhong" {
			Properties70:  {
				P: "ShininessExponent", "Number", "", "A",20
				P: "TransparencyFactor", "Number", "", "A",0
				P: "Opacity", "double", "Number", "",1
			}
		}
	}
}
)FBX");
    const importer::ImportResult result = import_fbx_text("template_opacity", text);
    ASSERT_TRUE(result.ok);
    const scene::Material &classic = result.scene.materials[0];
    ASSERT_TRUE(classic.phong.has_value());
    ASSERT_NEAR(classic.phong->opacity, 0.75, 1e-6);
}

// Opacity maps on both models land in the one opacity slot. The classic map sits on
// TransparencyFactor, where exporters write opacity, and replaces the 0.25 factor.
TEST(fbx_scene, opacity_maps_on_every_model)
{
    const std::string connections = std::string(kMaterialConnections) +
                                    "\tC: \"OP\",400,301, \"3dsMax|Parameters|cutout_map\"\n"
                                    "\tC: \"OP\",400,300, \"TransparencyFactor\"\n";
    const importer::ImportResult result =
        import_fbx("opacity_maps", material_objects(kPlainTextureProperties, ""), connections);
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.diagnostics.messages().empty());
    const scene::Material &classic = result.scene.materials[0];
    ASSERT_TRUE(classic.opacity_texture.valid());
    ASSERT_TRUE(classic.opacity_texture.channel == scene::Channel::Luminance);
    ASSERT_TRUE(classic.phong.has_value());
    ASSERT_NEAR(classic.phong->opacity, 1.0, 1e-6);
    const scene::Material &physical = result.scene.materials[1];
    ASSERT_TRUE(physical.opacity_texture.valid());
    ASSERT_NEAR(physical.base_color.w, 1.0, 1e-6);
}

TEST(fbx_scene, external_textures)
{
    const TempFile wood("textures/wood.png", k_png8_rgb_2x2, k_png8_rgb_2x2_len);
    const scene::Scene model = import_fbx_ok("external", kExternalObjects, kExternalConnections);
    ASSERT_EQ(model.images.size(), static_cast<size_t>(2));

    ASSERT_EQ(model.textures[0].image, 0u);
    ASSERT_FALSE(model.images[0].path.empty());
    ASSERT_EQ(model.images[0].levels.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.images[0].levels[0].width, 2u);
    ASSERT_EQ(model.images[0].levels[0].height, 2u);

    ASSERT_EQ(model.textures[1].image, 1u);
    ASSERT_TRUE(model.images[1].path.empty());
    ASSERT_TRUE(model.images[1].levels.empty());
    ASSERT_TRUE(model.images[1].uri == "gone.png");
}

TEST(fbx_scene, layered_texture)
{
    const importer::ImportResult result =
        import_fbx("layered", material_objects(kPlainTextureProperties, kLayeredObjects), kLayeredConnections);
    ASSERT_TRUE(result.ok);
    const scene::Scene &model = result.scene;
    const scene::Material &physical = model.materials[1];
    // ufbx lists DiffuseTex (texture 400) first among the layered texture's file textures.
    ASSERT_EQ(physical.base_color_texture.texture, 0u);
    ASSERT_TRUE(has_note(result, "texture 'Layers': layered texture, using its first file texture 'DiffuseTex'"));
}

// A layered texture with no file texture under it binds nothing, so the authored base color
// (0.2 at weight 0.5) must stay instead of going to the neutral factor a bound map gets.
TEST(fbx_scene, unbound_map_keeps_the_factor)
{
    const std::string empty_layers = R"FBX(	LayeredTexture: 411, "LayeredTexture::Empty", "" {
		LayeredTexture: 101
	}
)FBX";
    const std::string connections =
        std::string(kMaterialConnections) + "\tC: \"OP\",411,301, \"3dsMax|Parameters|base_color_map\"\n";
    const importer::ImportResult result =
        import_fbx("unbound", material_objects(kPlainTextureProperties, empty_layers), connections);
    ASSERT_TRUE(result.ok);
    const scene::Material &physical = result.scene.materials[1];
    ASSERT_FALSE(physical.base_color_texture.valid());
    ASSERT_NEAR(physical.base_color.x, 0.1, 1e-6);
    ASSERT_TRUE(has_note(result, "texture 'Empty': layered texture without a file texture, skipped"));
}

TEST(fbx_scene, shared_texture_file)
{
    const scene::Scene model = import_fbx_ok("shared_file", kSharedFileObjects, kSharedFileConnections);
    ASSERT_EQ(model.images.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.textures[0].image, 0u);
    ASSERT_EQ(model.textures[1].image, 0u);
    ASSERT_EQ(model.textures[2].image, 0u);

    ASSERT_EQ(model.samplers.size(), static_cast<size_t>(2));
    ASSERT_EQ(model.textures[0].sampler, model.textures[1].sampler);
    ASSERT_TRUE(model.textures[0].sampler != model.textures[2].sampler);
    ASSERT_TRUE(model.samplers[model.textures[0].sampler].wrap_s == scene::Wrap::Repeat);
    ASSERT_TRUE(model.samplers[model.textures[2].sampler].wrap_s == scene::Wrap::ClampToEdge);
}

// The diffuse map's image is neither embedded nor on disk, so the material draws the file's
// DiffuseColor times DiffuseFactor rather than the neutral factor the map would multiply.
TEST(fbx_scene, undecoded_map_keeps_the_color_it_replaces)
{
    std::string objects = material_objects(kPlainTextureProperties, "");
    const size_t content = objects.find("\t\tContent: ");
    ASSERT_TRUE(content != std::string::npos);
    objects.erase(content, objects.find('\n', content) + 1 - content);
    const scene::Scene model = import_fbx_ok("undecoded", objects, kMaterialConnections);
    ASSERT_TRUE(model.images[0].levels.empty());
    const scene::Material &classic = model.materials[0];
    ASSERT_TRUE(classic.phong.has_value());
    ASSERT_TRUE(classic.phong->diffuse_texture.valid());
    ASSERT_NEAR(classic.phong->diffuse.x, 0.5, 1e-6);
    ASSERT_NEAR(classic.phong->diffuse.y, 0.0, 1e-6);
    ASSERT_NEAR(classic.phong->diffuse.z, 0.0, 1e-6);
    ASSERT_TRUE(classic.base_color_texture.valid());
    ASSERT_NEAR(classic.base_color.x, 0.5, 1e-6);
    ASSERT_NEAR(classic.base_color.y, 0.0, 1e-6);
    ASSERT_NEAR(classic.base_color.z, 0.0, 1e-6);
    ASSERT_NEAR(classic.base_color.w, 0.75, 1e-6);
}

// One missing image drives TransparencyFactor, EmissiveColor and EmissiveFactor. The material
// takes the file's opacity and emission back, and blends as it would without the map.
TEST(fbx_scene, undecoded_map_keeps_opacity_and_emission)
{
    std::string objects = material_objects(kPlainTextureProperties, "");
    const size_t content = objects.find("\t\tContent: ");
    ASSERT_TRUE(content != std::string::npos);
    objects.erase(content, objects.find('\n', content) + 1 - content);
    const std::string connections = std::string(kMaterialConnections) + "\tC: \"OP\",400,300, \"TransparencyFactor\"\n"
                                                                        "\tC: \"OP\",400,300, \"EmissiveColor\"\n"
                                                                        "\tC: \"OP\",400,300, \"EmissiveFactor\"\n";
    const scene::Scene model = import_fbx_ok("undecoded_opacity", objects, connections);
    const scene::Material &classic = model.materials[0];
    ASSERT_TRUE(classic.opacity_texture.valid());
    ASSERT_TRUE(classic.emissive_texture.valid());
    ASSERT_TRUE(classic.phong.has_value());
    ASSERT_NEAR(classic.phong->opacity, 0.75, 1e-6);
    ASSERT_NEAR(classic.base_color.w, 0.75, 1e-6);
    ASSERT_TRUE(classic.alpha_mode == scene::AlphaMode::Blend);
    ASSERT_NEAR(classic.emissive.x, 0.0, 1e-6);
    ASSERT_NEAR(classic.emissive.y, 1.0, 1e-6);
    ASSERT_NEAR(classic.emissive_strength, 3.0, 1e-6);
}

// A texture connected to an FBX color replaces the color, so a black or zero emission value
// next to an emission map must not switch the map off.
TEST(fbx_scene, connected_emission_texture_replaces_its_color)
{
    const std::string connections = std::string(kMaterialConnections) + "\tC: \"OP\",400,300, \"EmissiveColor\"\n";
    const scene::Scene model = import_fbx_ok("emission", material_objects(kPlainTextureProperties, ""), connections);
    const scene::Material &classic = model.materials[0];
    ASSERT_TRUE(classic.emissive_texture.valid());
    ASSERT_NEAR(classic.emissive.x, 1.0, 1e-6);
    ASSERT_NEAR(classic.emissive.y, 1.0, 1e-6);
    ASSERT_NEAR(classic.emissive.z, 1.0, 1e-6);
    ASSERT_NEAR(classic.emissive_strength, 3.0, 1e-6);
}

// A concave crown of 4203 corners: faces of more than four corners run through the shared
// triangulator, whose exact clipping keeps the polygon's area (bottom 1 high, teeth half of
// 1 x 1).
TEST(fbx_scene, large_concave_polygon_keeps_its_area)
{
    constexpr int kTeeth = 2100;
    std::vector<std::pair<double, double>> points = { { 0.0, 0.0 }, { kTeeth, 0.0 }, { kTeeth, 2.0 } };
    for (int i = kTeeth; i > 0; i--)
    {
        points.emplace_back(i - 0.5, 1.0);
        points.emplace_back(i - 1, 2.0);
    }
    std::string vertices;
    std::string corners;
    for (size_t i = 0; i < points.size(); i++)
    {
        vertices +=
            (i == 0 ? "" : ",") + std::to_string(points[i].first) + "," + std::to_string(points[i].second) + ",0";
        const long long corner = i + 1 == points.size() ? -static_cast<long long>(i) - 1 : static_cast<long long>(i);
        corners += (i == 0 ? "" : ",") + std::to_string(corner);
    }
    const std::string objects = "\tGeometry: 100, \"Geometry::Crown\", \"Mesh\" {\n\t\tVertices: *" +
                                std::to_string(points.size() * 3) + " {\n\t\t\ta: " + vertices +
                                "\n\t\t}\n\t\tPolygonVertexIndex: *" + std::to_string(points.size()) +
                                " {\n\t\t\ta: " + corners +
                                "\n\t\t}\n\t\tGeometryVersion: 124\n\t}\n"
                                "\tModel: 200, \"Model::Crown\", \"Mesh\" {\n\t\tVersion: 232\n\t}\n";
    const scene::Scene model = import_fbx_ok("crown", objects, "\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n");
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(1));
    const scene::Primitive &primitive = model.meshes[0].primitives.at(0);
    ASSERT_EQ(primitive.indices.size(), (points.size() - 2) * 3);
    double area = 0.0;
    for (size_t i = 0; i + 2 < primitive.indices.size(); i += 3)
    {
        const vec3 &a = primitive.vertices.positions[primitive.indices[i]];
        const vec3 &b = primitive.vertices.positions[primitive.indices[i + 1]];
        const vec3 &c = primitive.vertices.positions[primitive.indices[i + 2]];
        area += 0.5 * static_cast<double>(cross(b - a, c - a).length());
    }
    ASSERT_NEAR(area, 1.5 * kTeeth, 1e-2);
}

// A non-planar quad, which ufbx triangulates: it splits along the diagonal whose two triangle
// normals agree more, here the longer corner 1 to corner 3 one rather than the shorter
// corner 0 to corner 2 diagonal.
TEST(fbx_scene, non_planar_quad_splits_along_ufbx_diagonal)
{
    constexpr const char *kObjects = R"FBX(	Geometry: 100, "Geometry::Fold", "Mesh" {
		Vertices: *12 {
			a: 0,0,0,1,0,0,1,1,0,0,-1,1
		}
		PolygonVertexIndex: *4 {
			a: 0,1,2,-4
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::FoldNode", "Mesh" {
		Version: 232
	}
)FBX";
    constexpr const char *kConnections = R"FBX(
	C: "OO",200,0
	C: "OO",100,200
)FBX";

    const scene::Scene model = import_fbx_ok("fold", kObjects, kConnections);
    ASSERT_EQ(model.meshes.size(), static_cast<size_t>(1));
    const scene::Primitive &primitive = model.meshes[0].primitives.at(0);
    ASSERT_EQ(primitive.polygon_sizes.size(), static_cast<size_t>(1));
    ASSERT_EQ(primitive.polygon_sizes[0], 4u);
    ASSERT_EQ(primitive.vertices.count(), static_cast<size_t>(4));
    assert_indices(primitive.indices, { 1, 2, 3, 3, 0, 1 });
}

TEST(fbx_scene, skin)
{
    const scene::Scene model = import_fbx_ok("skin", deformer_objects("Blend", "50,100"), kDeformerConnections);
    const uint32_t tri = node_named(model, "Tri");
    const uint32_t root = node_named(model, "Root");
    const uint32_t tip = node_named(model, "Tip");

    ASSERT_EQ(model.skins.size(), static_cast<size_t>(1));
    const scene::Skin &skin = model.skins[0];
    ASSERT_TRUE(skin.name == "Skin");
    ASSERT_TRUE(skin.method == scene::SkinningMethod::Blended);
    ASSERT_EQ(skin.skeleton, scene::NONE);
    ASSERT_EQ(skin.joints.size(), static_cast<size_t>(2));
    ASSERT_EQ(skin.joints[0], root);
    ASSERT_EQ(skin.joints[1], tip);

    ASSERT_EQ(skin.inverse_bind_matrices.size(), static_cast<size_t>(2));
    ASSERT_TRUE(skin.inverse_bind_matrices[0].m == scene::dmat4{}.m);
    scene::dmat4 tip_bind{};
    tip_bind.m[13] = -1.0;
    ASSERT_TRUE(skin.inverse_bind_matrices[1].m == tip_bind.m);

    ASSERT_EQ(model.nodes[tri].skin, 0u);

    const scene::Mesh &mesh = mesh_for(model, tri);
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(1));
    const scene::Primitive &primitive = mesh.primitives[0];
    ASSERT_EQ(primitive.vertices.joints.size(), static_cast<size_t>(1));
    const scene::JointSet &joints = primitive.vertices.joints[0];
    ASSERT_EQ(joints.joints.size(), static_cast<size_t>(3));
    ASSERT_EQ(joints.weights.size(), static_cast<size_t>(3));

    // The influences of each control point as ufbx sorted them: (cluster, weight) pairs.
    const uint16_t expected_joints[3][4] = {
        { 0, 0, 0, 0 },
        { 0, 1, 0, 0 },
        { 1, 0, 0, 0 },
    };
    const float expected_weights[3][4] = {
        { 1.0f, 0.0f, 0.0f, 0.0f },
        { 0.75f, 0.25f, 0.0f, 0.0f },
        { 0.75f, 0.25f, 0.0f, 0.0f },
    };
    for (size_t v = 0; v < joints.joints.size(); v++)
    {
        const uint32_t point = primitive.vertices.source_position[v];
        ASSERT_TRUE(point < 3);
        const vec4 &weights = joints.weights[v];
        const float slots[4] = { weights.x, weights.y, weights.z, weights.w };
        for (size_t slot = 0; slot < 4; slot++)
        {
            ASSERT_EQ(joints.joints[v][slot], expected_joints[point][slot]);
            ASSERT_NEAR(slots[slot], expected_weights[point][slot], 1e-6);
        }
    }

    ASSERT_EQ(primitive.vertices.custom.size(), static_cast<size_t>(1));
    const scene::CustomAttribute &dq = primitive.vertices.custom[0];
    ASSERT_TRUE(dq.name == "skin:dq_weight");
    ASSERT_EQ(dq.components, 1u);
    ASSERT_EQ(dq.values.size(), static_cast<size_t>(3));
    for (const float value : dq.values)
    {
        ASSERT_NEAR(value, 0.0, 1e-6);
    }
}

TEST(fbx_scene, blend_shapes)
{
    const scene::Scene model = import_fbx_ok("blend", deformer_objects("Blend", "50,100"), kDeformerConnections);
    const scene::Mesh &mesh = mesh_for(model, node_named(model, "Tri"));
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(1));
    const scene::Primitive &primitive = mesh.primitives[0];

    ASSERT_EQ(mesh.morph_weights.size(), static_cast<size_t>(1));
    ASSERT_NEAR(mesh.morph_weights[0], 0.25, 1e-6);

    ASSERT_EQ(primitive.targets.size(), static_cast<size_t>(1));
    const scene::MorphTarget &target = primitive.targets[0];
    ASSERT_TRUE(target.name == "Lift");
    ASSERT_EQ(target.shapes.size(), static_cast<size_t>(2));

    // The vertex of a control point, so the assertions do not depend on vertex order.
    const auto vertex_of = [&primitive](uint32_t point) -> uint32_t
    {
        const std::vector<uint32_t> &sources = primitive.vertices.source_position;
        const auto found = std::ranges::find(sources, point);
        ASSERT_TRUE(found != sources.end());
        return static_cast<uint32_t>(found - sources.begin());
    };
    const uint32_t v1 = vertex_of(1);
    const uint32_t v2 = vertex_of(2);

    const scene::MorphShape &half = target.shapes[0];
    ASSERT_NEAR(half.weight, 0.5, 1e-6);
    assert_indices(half.vertices, { v1, v2 });
    ASSERT_EQ(half.positions.size(), static_cast<size_t>(2));
    ASSERT_NEAR(half.positions[0].x, 0.0, 1e-6);
    ASSERT_NEAR(half.positions[0].y, 0.5, 1e-6);
    ASSERT_NEAR(half.positions[0].z, 0.0, 1e-6);
    ASSERT_NEAR(half.positions[1].x, 0.0, 1e-6);
    ASSERT_NEAR(half.positions[1].y, 0.0, 1e-6);
    ASSERT_NEAR(half.positions[1].z, 0.5, 1e-6);
    ASSERT_TRUE(half.normals.empty());

    const scene::MorphShape &full = target.shapes[1];
    ASSERT_NEAR(full.weight, 1.0, 1e-6);
    assert_indices(full.vertices, { v2 });
    ASSERT_EQ(full.positions.size(), static_cast<size_t>(1));
    ASSERT_NEAR(full.positions[0].x, 0.0, 1e-6);
    ASSERT_NEAR(full.positions[0].y, 0.0, 1e-6);
    ASSERT_NEAR(full.positions[0].z, 1.0, 1e-6);
    ASSERT_EQ(full.normals.size(), static_cast<size_t>(1));
    ASSERT_NEAR(full.normals[0].x, 0.0, 1e-6);
    ASSERT_NEAR(full.normals[0].y, 0.0, 1e-6);
    ASSERT_NEAR(full.normals[0].z, 0.0, 1e-6);
}

TEST(fbx_scene, blend_shape_all_primitives)
{
    const scene::Scene model = import_fbx_ok(
        "all_primitives", std::string(kMainObjects) + kNudgeObjects, std::string(kMainConnections) + kNudgeConnections
    );
    const scene::Mesh &mesh = mesh_for(model, 2);
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(2));
    ASSERT_EQ(mesh.morph_weights.size(), static_cast<size_t>(1));
    ASSERT_NEAR(mesh.morph_weights[0], 0.5, 1e-6);

    const scene::Primitive &quad = mesh.primitives[0];
    ASSERT_EQ(quad.targets.size(), static_cast<size_t>(1));
    ASSERT_TRUE(quad.targets[0].name == "Nudge");
    ASSERT_EQ(quad.targets[0].shapes.size(), static_cast<size_t>(1));
    const scene::MorphShape &moved = quad.targets[0].shapes[0];
    ASSERT_NEAR(moved.weight, 1.0, 1e-6);
    assert_indices(moved.vertices, { 0 });
    ASSERT_EQ(moved.positions.size(), static_cast<size_t>(1));
    ASSERT_NEAR(moved.positions[0].x, 1.0, 1e-6);
    ASSERT_NEAR(moved.positions[0].y, 0.0, 1e-6);
    ASSERT_NEAR(moved.positions[0].z, 0.0, 1e-6);

    // The triangle's vertices come from control points 1, 4 and 2, which the shape does not
    // move, so its copy of the target keeps empty arrays.
    const scene::Primitive &triangle = mesh.primitives[1];
    assert_indices(triangle.vertices.source_position, { 1, 4, 2 });
    ASSERT_EQ(triangle.targets.size(), static_cast<size_t>(1));
    const scene::MorphShape &still = triangle.targets[0].shapes[0];
    ASSERT_TRUE(still.vertices.empty());
    ASSERT_TRUE(still.positions.empty());
    ASSERT_TRUE(still.normals.empty());
}

// 200k control points and 1000 in-between shapes moving one vertex each: a table with one
// entry per control point per keyframe would hold 200 million of them, so the loader reads
// the offsets from the shape's own sparse list.
TEST(fbx_scene, blend_shape_keyframes_stay_sparse)
{
    constexpr uint32_t kPoints = 200000;
    constexpr uint32_t kShapes = 1000;
    std::string vertices;
    vertices.reserve(static_cast<size_t>(kPoints) * 6);
    for (uint32_t i = 0; i < kPoints; i++)
    {
        vertices += "0,0,0,";
    }
    vertices.pop_back();

    std::string shapes;
    std::string shape_connections;
    std::string weights;
    for (uint32_t s = 0; s < kShapes; s++)
    {
        shapes += "\tGeometry: " + std::to_string(1000 + s) + ", \"Geometry::Lift" + std::to_string(s) +
                  "\", \"Shape\" {\n"
                  "\t\tVersion: 100\n"
                  "\t\tIndexes: *1 {\n"
                  "\t\t\ta: 0\n"
                  "\t\t}\n"
                  "\t\tVertices: *3 {\n"
                  "\t\t\ta: 1,0,0\n"
                  "\t\t}\n"
                  "\t}\n";
        shape_connections += "\tC: \"OO\"," + std::to_string(1000 + s) + ",401\n";
        weights += std::to_string(static_cast<double>(s + 1) * 0.1) + ",";
    }
    weights.pop_back();

    const std::string objects = "\tGeometry: 100, \"Geometry::Tri\", \"Mesh\" {\n"
                                "\t\tVertices: *" +
                                std::to_string(kPoints * 3) + " {\n\t\t\ta: " + vertices +
                                "\n\t\t}\n"
                                "\t\tPolygonVertexIndex: *3 {\n"
                                "\t\t\ta: 0,1,-3\n"
                                "\t\t}\n"
                                "\t\tGeometryVersion: 124\n"
                                "\t}\n"
                                "\tModel: 200, \"Model::Tri\", \"Mesh\" {\n\t\tVersion: 232\n\t}\n"
                                "\tDeformer: 400, \"Deformer::Morph\", \"BlendShape\" {\n\t\tVersion: 100\n\t}\n"
                                "\tDeformer: 401, \"SubDeformer::Lift\", \"BlendShapeChannel\" {\n"
                                "\t\tVersion: 100\n"
                                "\t\tDeformPercent: 25\n"
                                "\t\tFullWeights: *" +
                                std::to_string(kShapes) + " {\n\t\t\ta: " + weights +
                                "\n\t\t}\n"
                                "\t}\n" +
                                shapes;
    const std::string connections = "\tC: \"OO\",200,0\n"
                                    "\tC: \"OO\",100,200\n"
                                    "\tC: \"OO\",400,100\n"
                                    "\tC: \"OO\",401,400\n" +
                                    shape_connections;

    const scene::Scene model = import_fbx_ok("sparse_blend", objects, connections);
    const scene::Mesh &mesh = mesh_for(model, node_named(model, "Tri"));
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(1));
    ASSERT_NEAR(mesh.morph_weights[0], 0.25, 1e-6);

    const scene::Primitive &primitive = mesh.primitives[0];
    ASSERT_EQ(primitive.vertices.count(), static_cast<size_t>(3));
    ASSERT_EQ(primitive.targets.size(), static_cast<size_t>(1));
    const scene::MorphTarget &target = primitive.targets[0];
    ASSERT_EQ(target.shapes.size(), static_cast<size_t>(kShapes));
    for (const scene::MorphShape &shape : target.shapes)
    {
        assert_indices(shape.vertices, { 0 });
        ASSERT_EQ(shape.positions.size(), static_cast<size_t>(1));
        ASSERT_NEAR(shape.positions[0].x, 1.0, 1e-6);
        ASSERT_NEAR(shape.positions[0].y, 0.0, 1e-6);
        ASSERT_NEAR(shape.positions[0].z, 0.0, 1e-6);
        ASSERT_TRUE(shape.normals.empty());
    }
    ASSERT_NEAR(target.shapes.front().weight, 0.001, 1e-9);
    ASSERT_NEAR(target.shapes.back().weight, 1.0, 1e-9);
}

TEST(fbx_scene, many_influences)
{
    const scene::Scene model = import_fbx_ok("many_influences", kManyInfluencesObjects, kManyInfluencesConnections);
    const scene::Mesh &mesh = mesh_for(model, node_named(model, "Fan"));
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(1));
    const scene::Primitive &primitive = mesh.primitives[0];
    ASSERT_EQ(primitive.vertices.count(), static_cast<size_t>(3));

    const std::vector<uint32_t> &sources = primitive.vertices.source_position;
    const auto found = std::ranges::find(sources, 0u);
    ASSERT_TRUE(found != sources.end());
    const size_t moved = static_cast<size_t>(found - sources.begin());

    ASSERT_EQ(primitive.vertices.joints.size(), static_cast<size_t>(2));

    const scene::JointSet &first = primitive.vertices.joints[0];
    const uint16_t expected_first[4] = { 0, 1, 2, 3 };
    for (size_t slot = 0; slot < 4; slot++)
    {
        ASSERT_EQ(first.joints[moved][slot], expected_first[slot]);
    }
    ASSERT_NEAR(first.weights[moved].x, 0.6, 1e-6);
    ASSERT_NEAR(first.weights[moved].y, 0.2, 1e-6);
    ASSERT_NEAR(first.weights[moved].z, 0.1, 1e-6);
    ASSERT_NEAR(first.weights[moved].w, 0.05, 1e-6);

    const scene::JointSet &second = primitive.vertices.joints[1];
    const uint16_t expected_second[4] = { 4, 5, 0, 0 };
    for (size_t slot = 0; slot < 4; slot++)
    {
        ASSERT_EQ(second.joints[moved][slot], expected_second[slot]);
    }
    ASSERT_NEAR(second.weights[moved].x, 0.03, 1e-6);
    ASSERT_NEAR(second.weights[moved].y, 0.02, 1e-6);
    ASSERT_NEAR(second.weights[moved].z, 0.0, 1e-6);
    ASSERT_NEAR(second.weights[moved].w, 0.0, 1e-6);
}

TEST(fbx_scene, duplicate_shape_weight_rejected)
{
    const importer::ImportResult result =
        import_fbx("duplicate_shape", deformer_objects("Blend", "100,100"), kDeformerConnections);
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "FBX blend channel 'Lift' has two shapes at weight 1");
}

TEST(fbx_scene, shape_at_weight_zero_rejected)
{
    const importer::ImportResult result =
        import_fbx("zero_shape", deformer_objects("Blend", "0,100"), kDeformerConnections);
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "FBX blend channel 'Lift' has a shape at weight 0, where the base shape sits");
}

TEST(fbx_scene, linear_skin)
{
    const scene::Scene model = import_fbx_ok("linear_skin", deformer_objects("Linear", "50,100"), kDeformerConnections);
    ASSERT_EQ(model.skins.size(), static_cast<size_t>(1));
    ASSERT_TRUE(model.skins[0].method == scene::SkinningMethod::Linear);

    const scene::Mesh &mesh = mesh_for(model, node_named(model, "Tri"));
    ASSERT_EQ(mesh.primitives.size(), static_cast<size_t>(1));
    ASSERT_TRUE(mesh.primitives[0].vertices.custom.empty());
}

TEST(fbx_scene, perspective_camera)
{
    const scene::Scene model = import_fbx_ok("camera", kCameraObjects, kCameraConnections);
    ASSERT_EQ(model.cameras.size(), static_cast<size_t>(1));
    const scene::Camera &camera = model.cameras[0];
    ASSERT_TRUE(camera.name == "Cam");
    ASSERT_TRUE(camera.projection == scene::Projection::Perspective);
    // ufbx reports tan(FieldOfView / 2) vertically: 45 degrees becomes pi / 4 radians.
    ASSERT_NEAR(camera.yfov, 0.7853981633974483, 1e-9);
    ASSERT_NEAR(camera.aspect_ratio, 16.0 / 9.0, 1e-9);
    ASSERT_NEAR(camera.znear, 0.5, 1e-12);
    ASSERT_NEAR(camera.zfar, 500.0, 1e-12);
    const std::string *note = find_property(camera.extras, "Note");
    ASSERT_TRUE(note != nullptr);
    ASSERT_TRUE(*note == "lens");

    const uint32_t cam = node_named(model, "Cam");
    ASSERT_EQ(model.nodes.size(), static_cast<size_t>(3));
    const uint32_t helper = model.nodes[cam].children.back();
    ASSERT_EQ(helper, 2u);
    ASSERT_TRUE(model.nodes[helper].name.empty());
    ASSERT_EQ(model.nodes[helper].parent, cam);
    ASSERT_EQ(model.nodes[helper].camera, 0u);
    ASSERT_EQ(model.nodes[helper].light, scene::NONE);
    // -90 degrees about Y takes the camera's -Z axis onto FBX's +X.
    ASSERT_NEAR(model.nodes[helper].local.trs.rotation.x, 0.0, 1e-12);
    ASSERT_NEAR(model.nodes[helper].local.trs.rotation.y, -0.7071067811865476, 1e-12);
    ASSERT_NEAR(model.nodes[helper].local.trs.rotation.z, 0.0, 1e-12);
    ASSERT_NEAR(model.nodes[helper].local.trs.rotation.w, 0.7071067811865476, 1e-12);
    ASSERT_NEAR(model.nodes[helper].local.trs.translation.x, 0.0, 1e-12);
    ASSERT_NEAR(model.nodes[helper].local.trs.scale.y, 1.0, 1e-12);
}

// ApertureMode 0 states both angles, so the frustum is tan(45) / tan(22.5) wide per unit of
// height whatever the 16:9 resolution says.
TEST(fbx_scene, camera_with_both_angles_keeps_their_aspect)
{
    std::string objects = kCameraObjects;
    const std::string fov = R"(P: "FieldOfView", "Number", "", "A",45)";
    objects.replace(
        objects.find(fov), fov.size(),
        "P: \"ApertureMode\", \"enum\", \"\", \"\",0\n\t\t\tP: \"FieldOfViewX\", \"Number\", \"\", "
        "\"A\",90\n\t\t\tP: \"FieldOfViewY\", \"Number\", \"\", \"A\",45"
    );
    const scene::Scene model = import_fbx_ok("camera_xy", objects, kCameraConnections);
    ASSERT_EQ(model.cameras.size(), static_cast<size_t>(1));
    const scene::Camera &camera = model.cameras[0];
    ASSERT_NEAR(camera.yfov, 0.7853981633974483, 1e-6);
    ASSERT_NEAR(camera.aspect_ratio, 1.0 / std::tan(0.39269908169872414), 1e-6);
}

TEST(fbx_scene, orthographic_camera)
{
    const scene::Scene model = import_fbx_ok("ortho", kOrthoObjects, kOrthoConnections);
    ASSERT_EQ(model.cameras.size(), static_cast<size_t>(1));
    const scene::Camera &camera = model.cameras[0];
    ASSERT_TRUE(camera.projection == scene::Projection::Orthographic);
    ASSERT_NEAR(camera.xmag, 60.0, 1e-9);
    ASSERT_NEAR(camera.ymag, 30.0, 1e-9);
    ASSERT_NEAR(camera.znear, 0.1, 1e-12);
    ASSERT_NEAR(camera.zfar, 100.0, 1e-12);

    const uint32_t ortho = node_named(model, "Ortho");
    ASSERT_EQ(model.nodes[ortho].children.size(), static_cast<size_t>(1));
    ASSERT_EQ(model.nodes[ortho].children.back(), 2u);
    ASSERT_EQ(model.nodes[2].camera, 0u);
}

// ufbx scales the extent by OrthoZoom, so a zoom of 0 or below gives no usable extent and the
// scene keeps its default. A far plane before the near plane is dropped the same way.
TEST(fbx_scene, orthographic_camera_without_extent_keeps_scene_defaults)
{
    for (const char *zoom : { "0", "-2" })
    {
        std::string objects = kOrthoObjects;
        const std::string from = R"("OrthoZoom", "double", "Number", "",2)";
        objects.replace(objects.find(from), from.size(), std::string(R"("OrthoZoom", "double", "Number", "",)") + zoom);
        const std::string far = R"("FarPlane", "double", "Number", "",100)";
        objects.replace(objects.find(far), far.size(), R"("FarPlane", "double", "Number", "",0.05)");
        const scene::Scene model = import_fbx_ok("ortho_zoom", objects, kOrthoConnections);
        ASSERT_EQ(model.cameras.size(), static_cast<size_t>(1));
        const scene::Camera &camera = model.cameras[0];
        ASSERT_TRUE(camera.projection == scene::Projection::Orthographic);
        ASSERT_NEAR(camera.xmag, 1.0, 0.0);
        ASSERT_NEAR(camera.ymag, 1.0, 0.0);
        ASSERT_NEAR(camera.znear, 0.1, 1e-12);
        ASSERT_TRUE(std::isinf(camera.zfar));
    }
}

// A camera that authors no near or far plane and no field of view: ufbx reports 0 for all
// three, which are degenerate frustum values, so the scene keeps its own defaults.
TEST(fbx_scene, camera_without_authored_frustum_keeps_scene_defaults)
{
    constexpr const char *kObjects = R"FBX(	NodeAttribute: 402, "NodeAttribute::Bare", "Camera" {
		TypeFlags: "Camera"
		Properties70:  {
			P: "CameraProjectionType", "enum", "", "",0
		}
	}
	Model: 202, "Model::BareCam", "Camera" {
		Version: 232
	}
)FBX";
    constexpr const char *kConnections = R"FBX(
	C: "OO",202,0
	C: "OO",402,202
)FBX";

    const scene::Scene model = import_fbx_ok("bare_cam", kObjects, kConnections);
    ASSERT_EQ(model.cameras.size(), static_cast<size_t>(1));
    const scene::Camera &camera = model.cameras[0];
    ASSERT_TRUE(camera.projection == scene::Projection::Perspective);
    ASSERT_NEAR(camera.yfov, 0.8, 1e-9);
    ASSERT_NEAR(camera.znear, 0.01, 1e-12);
    ASSERT_TRUE(std::isinf(camera.zfar));

    // ApertureMode 3 (focal length) without a focal length makes ufbx divide by zero.
    std::string focal = kObjects;
    const std::string projection = R"(P: "CameraProjectionType", "enum", "", "",0)";
    focal.insert(focal.find(projection), "P: \"ApertureMode\", \"enum\", \"\", \"\",3\n\t\t\t");
    const scene::Scene focal_model = import_fbx_ok("focal_cam", focal, kConnections);
    ASSERT_NEAR(focal_model.cameras[0].yfov, 0.8, 1e-9);
}

TEST(fbx_scene, lights)
{
    const importer::ImportResult result = import_fbx("lights", kLightObjects, kLightConnections);
    ASSERT_TRUE(result.ok);
    const scene::Scene &model = result.scene;
    ASSERT_EQ(model.lights.size(), static_cast<size_t>(3));

    const scene::Light &point = model.lights[0];
    ASSERT_TRUE(point.name == "LampPoint");
    ASSERT_TRUE(point.type == scene::LightType::Point);
    ASSERT_NEAR(point.color.x, 1.0, 1e-6);
    ASSERT_NEAR(point.color.y, 0.5, 1e-6);
    ASSERT_NEAR(point.color.z, 0.25, 1e-6);
    // ufbx divides FBX's percent intensity by 100.
    ASSERT_NEAR(point.intensity, 0.5, 1e-6);
    ASSERT_TRUE(point.unit == scene::LightUnit::Relative);
    ASSERT_TRUE(point.decay == scene::LightDecay::Quadratic);
    ASSERT_TRUE(point.casts_shadows);
    ASSERT_TRUE(std::isinf(point.range));
    const std::string *note = find_property(point.extras, "Note");
    ASSERT_TRUE(note != nullptr);
    ASSERT_TRUE(*note == "bulb");

    const scene::Light &spot = model.lights[1];
    ASSERT_TRUE(spot.type == scene::LightType::Spot);
    // FBX states full cone angles in degrees: 20 and 40 become 10 and 20 degrees from the axis.
    ASSERT_NEAR(spot.inner_cone, 0.17453292519943295, 1e-6);
    ASSERT_NEAR(spot.outer_cone, 0.3490658503988659, 1e-6);
    ASSERT_FALSE(spot.casts_shadows);
    const std::string *cast_light = find_property(spot.extras, "cast_light");
    ASSERT_TRUE(cast_light != nullptr);
    ASSERT_TRUE(*cast_light == "false");

    const scene::Light &volume = model.lights[2];
    ASSERT_TRUE(volume.name == "LampVolume");
    ASSERT_TRUE(volume.type == scene::LightType::Point);
    ASSERT_TRUE(has_note(result, "light 'LampVolume': volume light loaded as a point light"));

    const uint32_t lamp = node_named(model, "LampSpot");
    ASSERT_EQ(model.nodes[lamp].children.size(), static_cast<size_t>(1));
    const uint32_t helper = model.nodes[lamp].children.back();
    ASSERT_EQ(model.nodes[helper].light, 1u);
    // -90 degrees about X takes the light's -Z axis onto FBX's -Y.
    ASSERT_NEAR(model.nodes[helper].local.trs.rotation.x, -0.7071067811865476, 1e-12);
    ASSERT_NEAR(model.nodes[helper].local.trs.rotation.y, 0.0, 1e-12);
    ASSERT_NEAR(model.nodes[helper].local.trs.rotation.z, 0.0, 1e-12);
    ASSERT_NEAR(model.nodes[helper].local.trs.rotation.w, 0.7071067811865476, 1e-12);
}

// Blender's light energy is watts from 2.80 on, and its binary exporter names Blender's version
// before its own. The ASCII exporter is older than 2.80.
TEST(fbx_scene, blender_lights_are_watts)
{
    const struct
    {
        const char *creator;
        scene::LightUnit unit;
    } cases[] = {
        { "Blender (stable FBX IO) - 4.5.18 LTS - 5.13.1", scene::LightUnit::Watts },
        { "Blender (stable FBX IO) - 2.80 (sub 75) - 4.14.15", scene::LightUnit::Watts },
        { "Blender (stable FBX IO) - 3.0.0 - 4.36.3", scene::LightUnit::Watts },
        { "Blender (stable FBX IO) - 2.79 (sub 0) - 3.7.13", scene::LightUnit::Relative },
        { "Blender version 2.62 (sub 0)", scene::LightUnit::Relative },
        { "FBX SDK/FBX Plugins version 2020.3", scene::LightUnit::Relative },
    };
    for (const auto &c : cases)
    {
        std::string document = fbx_document(kLightObjects, kLightConnections);
        const std::string creator = "\"rasterminal test\"";
        document.replace(document.find(creator), creator.size(), std::string("\"") + c.creator + "\"");
        const FbxFile file("blender_lights.fbx", document);
        const importer::ImportResult result = importer::import_scene(
            file.path(), importer::ImportOptions{}, importer::HandlerTable{ FBX_TABLE, std::size(FBX_TABLE) }
        );
        ASSERT_TRUE(result.ok);
        if (result.scene.lights[0].unit != c.unit)
        {
            ASSERT_FAIL(std::string("wrong light unit for creator ") + c.creator);
        }
    }
}

TEST(fbx_scene, light_attenuation)
{
    std::string objects = kLightObjects;
    const std::string anchor = "\t\t\tP: \"Note\", \"KString\", \"\", \"AU\", \"bulb\"\n";
    objects.insert(
        objects.find(anchor), "\t\t\tP: \"EnableFarAttenuation\", \"bool\", \"\", \"\",1\n"
                              "\t\t\tP: \"FarAttenuationStart\", \"double\", \"Number\", \"\",5\n"
                              "\t\t\tP: \"FarAttenuationEnd\", \"double\", \"Number\", \"\",12\n"
                              "\t\t\tP: \"EnableNearAttenuation\", \"bool\", \"\", \"\",1\n"
    );
    const importer::ImportResult result = import_fbx("light_attenuation", objects, kLightConnections);
    ASSERT_TRUE(result.ok);
    ASSERT_NEAR(result.scene.lights[0].range, 12.0, 1e-6);
    ASSERT_TRUE(std::isinf(result.scene.lights[1].range));
    ASSERT_TRUE(has_note(result, "light 'LampPoint': near attenuation is not supported, dropped"));
    // The range is a cutoff, so the fade-out that starts at 5 is lost.
    ASSERT_TRUE(has_note(result, "light 'LampPoint': far attenuation start is not supported, dropped"));
}

TEST(fbx_scene, lod_group)
{
    const scene::Scene model = import_fbx_ok("lod", kLodObjects, kLodConnections);
    const uint32_t lod = node_named(model, "Lod");
    ASSERT_TRUE(model.nodes[lod].lod.has_value());
    const scene::LodGroup group = model.nodes[lod].lod.value_or(scene::LodGroup{});
    ASSERT_EQ(group.levels.size(), static_cast<size_t>(3));
    ASSERT_EQ(group.levels[0], node_named(model, "LodHigh"));
    ASSERT_EQ(group.levels[1], node_named(model, "LodMid"));
    ASSERT_EQ(group.levels[2], node_named(model, "LodLow"));
    ASSERT_EQ(group.thresholds.size(), static_cast<size_t>(2));
    ASSERT_NEAR(group.thresholds[0], 10.0, 1e-12);
    ASSERT_NEAR(group.thresholds[1], 50.0, 1e-12);
    ASSERT_TRUE(group.metric == scene::LodMetric::Distance);
    // The group states no distance limit, so nothing is culled.
    ASSERT_TRUE(std::isnan(group.cull));

    // Distances that fall from level to level switch nothing.
    std::string falling = kLodObjects;
    const std::string level1 = R"("Thresholds|Level1", "Distance", "", "",50)";
    falling.replace(falling.find(level1), level1.size(), R"("Thresholds|Level1", "Distance", "", "",5)");
    const importer::ImportResult result = import_fbx("lod_falling", falling, kLodConnections);
    ASSERT_TRUE(result.ok);
    const std::optional<scene::LodGroup> &falling_lod = result.scene.nodes[node_named(result.scene, "Lod")].lod;
    ASSERT_TRUE(falling_lod.has_value());
    ASSERT_TRUE(falling_lod->thresholds.empty());
    ASSERT_TRUE(has_note(result, "LOD group 'Lod': Thresholds|Level1 is out of order, thresholds are empty"));

    // 1e310 overflows to infinity, which rises past any distance but switches nothing.
    std::string infinite = kLodObjects;
    infinite.replace(infinite.find(level1), level1.size(), R"("Thresholds|Level1", "Distance", "", "",1e310)");
    const importer::ImportResult far = import_fbx("lod_infinite", infinite, kLodConnections);
    ASSERT_TRUE(far.ok);
    const std::optional<scene::LodGroup> &far_lod = far.scene.nodes[node_named(far.scene, "Lod")].lod;
    ASSERT_TRUE(far_lod.has_value());
    ASSERT_TRUE(far_lod->thresholds.empty());
    ASSERT_TRUE(has_note(far, "LOD group 'Lod': Thresholds|Level1 is not finite, thresholds are empty"));

    std::string negative = kLodObjects;
    const std::string level0 = R"("Thresholds|Level0", "Distance", "", "",10)";
    ASSERT_TRUE(negative.find(level0) != std::string::npos);
    negative.replace(negative.find(level0), level0.size(), R"("Thresholds|Level0", "Distance", "", "",-10)");
    const importer::ImportResult below = import_fbx("lod_negative", negative, kLodConnections);
    ASSERT_TRUE(below.ok);
    ASSERT_TRUE(has_note(below, "LOD group 'Lod': Thresholds|Level0 is negative, thresholds are empty"));

    // ufbx counts the third child as a level and reads the absent switch to it as 0, which
    // must not be reported as out of order.
    std::string missing = kLodObjects;
    const size_t line = missing.find(level1);
    ASSERT_TRUE(line != std::string::npos);
    missing.erase(missing.rfind('\n', line) + 1, missing.find('\n', line) - missing.rfind('\n', line));
    const importer::ImportResult absent = import_fbx("lod_missing", missing, kLodConnections);
    ASSERT_TRUE(absent.ok);
    ASSERT_TRUE(has_note(absent, "LOD group 'Lod': Thresholds|Level1 is missing, thresholds are empty"));
}

// The distance limits and the world-space flag. The limits are camera distances, so they cull
// only a distance group; a percentage group keeps them as properties, as relative LOD groups
// with no level 0 distance of their own show. FBX's Thresholds|LevelN is the switch to the
// level after N, which ufbx carries as that level's distance, so the scene thresholds are
// the authored thresholds except the last, which names a level the group does not have.
TEST(fbx_scene, lod_group_distance_limits)
{
    const scene::Scene absolute = import_fbx_ok("lod_limits", kLodLimitObjects, kLodLimitConnections);
    const uint32_t lod = node_named(absolute, "LodLim");
    ASSERT_TRUE(absolute.nodes[lod].lod.has_value());
    const scene::LodGroup group = absolute.nodes[lod].lod.value_or(scene::LodGroup{});
    ASSERT_EQ(group.levels.size(), static_cast<size_t>(2));
    ASSERT_EQ(group.thresholds.size(), static_cast<size_t>(1));
    ASSERT_NEAR(group.thresholds[0], 4.0, 1e-12);
    ASSERT_TRUE(group.metric == scene::LodMetric::Distance);
    ASSERT_NEAR(group.cull, 80.0, 1e-12);
    const std::string *min = find_property(absolute.nodes[lod].extras, "lod_distance_min");
    ASSERT_TRUE(min != nullptr);
    ASSERT_TRUE(*min == "5");
    const std::string *world = find_property(absolute.nodes[lod].extras, "lod_world_space");
    ASSERT_TRUE(world != nullptr);
    ASSERT_TRUE(*world == "true");

    const scene::Scene relative = import_fbx_ok("lod_percent", kLodPercentObjects, kLodPercentConnections);
    const uint32_t percent = node_named(relative, "LodPct");
    ASSERT_TRUE(relative.nodes[percent].lod.has_value());
    const scene::LodGroup percent_group = relative.nodes[percent].lod.value_or(scene::LodGroup{});
    ASSERT_TRUE(percent_group.metric == scene::LodMetric::ScreenCoverage);
    // Percentages shrink from level to level.
    ASSERT_EQ(percent_group.thresholds.size(), static_cast<size_t>(2));
    ASSERT_NEAR(percent_group.thresholds[0], 0.4, 1e-12);
    ASSERT_NEAR(percent_group.thresholds[1], 0.2, 1e-12);
    ASSERT_TRUE(std::isnan(percent_group.cull));
    ASSERT_NEAR(std::stod(*find_property(relative.nodes[percent].extras, "lod_distance_min")), 5.0, 1e-12);
    ASSERT_NEAR(std::stod(*find_property(relative.nodes[percent].extras, "lod_distance_max")), 80.0, 1e-12);
    ASSERT_TRUE(find_property(relative.nodes[percent].extras, "lod_level0_distance") == nullptr);
    ASSERT_TRUE(find_property(relative.nodes[percent].extras, "lod_world_space") == nullptr);

    // A maximum distance that overflows to infinity culls nothing.
    std::string unbounded = kLodLimitObjects;
    const std::string max = R"("MaxDistance", "double", "Number", "",80)";
    unbounded.replace(unbounded.find(max), max.size(), R"("MaxDistance", "double", "Number", "",1e310)");
    const importer::ImportResult far = import_fbx("lod_unbounded", unbounded, kLodLimitConnections);
    ASSERT_TRUE(far.ok);
    const std::optional<scene::LodGroup> &far_lod = far.scene.nodes[node_named(far.scene, "LodLim")].lod;
    ASSERT_TRUE(far_lod.has_value());
    ASSERT_TRUE(std::isnan(far_lod->cull));
    ASSERT_TRUE(has_note(far, "LOD group 'LodLim': maximum distance is not finite, nothing is culled"));
}

TEST(fbx_scene, translation_animation)
{
    const scene::Scene model = import_fbx_ok(
        "translation_anim", std::string(kMoverObjects) + one_second_stack("Slide", "T", "0,10"), kMoverConnections
    );
    ASSERT_EQ(model.animations.size(), static_cast<size_t>(1));
    const scene::Animation &animation = model.animations[0];
    ASSERT_TRUE(animation.name == "Slide");
    ASSERT_NEAR(animation.start, 0.0, 1e-9);
    ASSERT_NEAR(animation.end, 1.0, 1e-9);

    const uint32_t node = node_named(model, "Mover");
    const scene::AnimationChannel *translation = nullptr;
    for (const scene::AnimationChannel &channel : animation.channels)
    {
        if (channel.path == scene::AnimationPath::Translation && channel.node == node)
        {
            translation = &channel;
        }
    }
    ASSERT_TRUE(translation != nullptr);
    const scene::AnimationSampler &sampler = animation.samplers[translation->sampler];
    ASSERT_TRUE(sampler.interpolation == scene::Interpolation::Linear);
    ASSERT_EQ(sampler.components, 3u);
    ASSERT_EQ(sampler.times.size(), static_cast<size_t>(2));
    ASSERT_TRUE(sampler.times[0] == 0.0);
    ASSERT_TRUE(sampler.times[1] == 1.0);
    ASSERT_EQ(sampler.values.size(), static_cast<size_t>(6));
    ASSERT_NEAR(sampler.values[0], 0.0, 1e-6);
    ASSERT_NEAR(sampler.values[1], 0.0, 1e-6);
    ASSERT_NEAR(sampler.values[2], 0.0, 1e-6);
    ASSERT_NEAR(sampler.values[3], 10.0, 1e-6);
    ASSERT_NEAR(sampler.values[4], 0.0, 1e-6);
    ASSERT_NEAR(sampler.values[5], 0.0, 1e-6);
}

namespace
{
    const scene::AnimationSampler *translation_sampler(const scene::Scene &model)
    {
        const scene::Animation &animation = model.animations.at(0);
        const uint32_t node = node_named(model, "Mover");
        for (const scene::AnimationChannel &channel : animation.channels)
        {
            if (channel.path == scene::AnimationPath::Translation && channel.node == node)
            {
                return &animation.samplers.at(channel.sampler);
            }
        }
        return nullptr;
    }
} // namespace

// Constant keys hold their value until the next key, with no ramp before it.
TEST(fbx_scene, step_keys_stay_steps)
{
    const scene::Scene model = import_fbx_ok(
        "step_anim", std::string(kMoverObjects) + one_second_stack("Hop", "T", "0,10", kStackPlaybackRange, "2,2"),
        kMoverConnections
    );
    const scene::AnimationSampler *found = translation_sampler(model);
    ASSERT_TRUE(found != nullptr);
    const scene::AnimationSampler &sampler = *found;
    ASSERT_TRUE(sampler.interpolation == scene::Interpolation::Step);
    ASSERT_EQ(sampler.times.size(), static_cast<size_t>(2));
    ASSERT_TRUE(sampler.times[0] == 0.0);
    ASSERT_TRUE(sampler.times[1] == 1.0);
    ASSERT_EQ(sampler.values.size(), static_cast<size_t>(6));
    ASSERT_NEAR(sampler.values[0], 0.0, 1e-6);
    ASSERT_NEAR(sampler.values[3], 10.0, 1e-6);
}

// A constant-next key takes the next key's value right after its own time, which Step cannot
// hold, so the keys stay Linear with the jump one double wide. At time 0 that double is
// subnormal, which a flushing consumer reads as 0, so there the jump ends at the smallest
// normal double instead.
TEST(fbx_scene, constant_next_keys_jump_within_one_double)
{
    std::string later = one_second_stack("Hop", "T", "0,10", kStackPlaybackRange, "258,258");
    later.replace(later.find("a: 0,46186158000"), 16, "a: 46186158000,92372316000");
    const scene::Scene model = import_fbx_ok("step_next_anim", std::string(kMoverObjects) + later, kMoverConnections);
    const scene::AnimationSampler *found = translation_sampler(model);
    ASSERT_TRUE(found != nullptr);
    const scene::AnimationSampler &sampler = *found;
    ASSERT_TRUE(sampler.interpolation == scene::Interpolation::Linear);
    ASSERT_TRUE(sampler.times.size() >= static_cast<size_t>(2));
    ASSERT_TRUE(sampler.times[0] == 1.0);
    ASSERT_TRUE(sampler.times[1] == std::nextafter(1.0, 2.0));
    ASSERT_NEAR(sampler.values[0], 0.0, 1e-6);
    ASSERT_NEAR(sampler.values[3], 10.0, 1e-6);

    const scene::Scene at_zero = import_fbx_ok(
        "step_next_zero_anim",
        std::string(kMoverObjects) + one_second_stack("Hop", "T", "0,10", kStackPlaybackRange, "258,258"),
        kMoverConnections
    );
    const scene::AnimationSampler *zero = translation_sampler(at_zero);
    ASSERT_TRUE(zero != nullptr);
    ASSERT_TRUE(zero->interpolation == scene::Interpolation::Linear);
    ASSERT_TRUE(zero->times.size() >= static_cast<size_t>(2));
    ASSERT_TRUE(zero->times[0] == 0.0);
    ASSERT_TRUE(zero->times[1] == std::numeric_limits<double>::min());
    ASSERT_NEAR(zero->values[0], 0.0, 1e-6);
    ASSERT_NEAR(zero->values[3], 10.0, 1e-6);
}

// A constant key before time 0 holds until the key at 0. Its edge one double before 0 is
// subnormal; dropped, the hold would become a ramp (5 at -0.25 s), so it sits at -DBL_MIN.
TEST(fbx_scene, step_into_time_zero_stays_a_step)
{
    std::string before = one_second_stack("Hop", "T", "0,10", "", "2,2");
    before.replace(before.find("a: 0,46186158000"), 16, "a: -23093079000,0");
    const scene::Scene model =
        import_fbx_ok("step_into_zero_anim", std::string(kMoverObjects) + before, kMoverConnections);
    const scene::AnimationSampler *found = translation_sampler(model);
    ASSERT_TRUE(found != nullptr);
    const scene::AnimationSampler &sampler = *found;
    ASSERT_TRUE(sampler.interpolation == scene::Interpolation::Step);
    ASSERT_EQ(sampler.times.size(), static_cast<size_t>(2));
    ASSERT_TRUE(sampler.times[0] == -0.5);
    ASSERT_TRUE(sampler.times[1] == 0.0);
    ASSERT_NEAR(sampler.values[0], 0.0, 1e-6);
    ASSERT_NEAR(sampler.values[3], 10.0, 1e-6);
}

// A stack that authors no playback range still animates: its channels play over their own
// key range, and the scene bounds stay NaN.
TEST(fbx_scene, animation_without_playback_range_keeps_nan_bounds)
{
    const scene::Scene model = import_fbx_ok(
        "rangeless_anim", std::string(kMoverObjects) + one_second_stack("Slide", "T", "0,10", ""), kMoverConnections
    );
    ASSERT_EQ(model.animations.size(), static_cast<size_t>(1));
    const scene::Animation &animation = model.animations[0];
    ASSERT_TRUE(std::isnan(animation.start));
    ASSERT_TRUE(std::isnan(animation.end));
    ASSERT_FALSE(animation.channels.empty());
    const scene::AnimationSampler &sampler = animation.samplers[animation.channels[0].sampler];
    ASSERT_EQ(sampler.times.size(), static_cast<size_t>(2));
    ASSERT_TRUE(sampler.times[0] == 0.0);
    ASSERT_TRUE(sampler.times[1] == 1.0);

    // A range in the FbxAnimStack template of Definitions is not this stack's, so the bounds
    // stay NaN although ufbx reports the template's 2 to 3 seconds.
    std::string text =
        fbx_document(std::string(kMoverObjects) + one_second_stack("Slide", "T", "0,10", ""), kMoverConnections);
    const std::string definitions = "Definitions:  {\n\tVersion: 100\n\tCount: 1\n"
                                    "\tObjectType: \"AnimationStack\" {\n\t\tCount: 1\n"
                                    "\t\tPropertyTemplate: \"FbxAnimStack\" {\n\t\t\tProperties70:  {\n"
                                    "\t\t\t\tP: \"LocalStart\", \"KTime\", \"Time\", \"\",92372316000\n"
                                    "\t\t\t\tP: \"LocalStop\", \"KTime\", \"Time\", \"\",138558474000\n"
                                    "\t\t\t}\n\t\t}\n\t}\n}\n";
    text.insert(text.find("Objects:  {"), definitions);
    const FbxFile file("templated_range.fbx", text);
    const importer::ImportResult templated = importer::import_scene(
        file.path(), importer::ImportOptions{}, importer::HandlerTable{ FBX_TABLE, std::size(FBX_TABLE) }
    );
    ASSERT_TRUE(templated.ok);
    ASSERT_EQ(templated.scene.animations.size(), static_cast<size_t>(1));
    ASSERT_TRUE(std::isnan(templated.scene.animations[0].start));
    ASSERT_TRUE(std::isnan(templated.scene.animations[0].end));
}

TEST(fbx_scene, blend_weight_animation)
{
    const std::string connections = std::string(kDeformerConnections) + kBlendAnimationConnections;
    const scene::Scene model = import_fbx_ok(
        "blend_anim", deformer_objects("Blend", "50,100") + one_second_stack("Morph", "DeformPercent", "0,100"),
        connections
    );
    ASSERT_EQ(model.animations.size(), static_cast<size_t>(1));
    const scene::Animation &animation = model.animations[0];
    const uint32_t node = node_named(model, "Tri");

    const scene::AnimationChannel *weights = nullptr;
    for (const scene::AnimationChannel &channel : animation.channels)
    {
        if (channel.path == scene::AnimationPath::Weights && channel.node == node)
        {
            weights = &channel;
        }
    }
    ASSERT_TRUE(weights != nullptr);
    const scene::AnimationSampler &sampler = animation.samplers[weights->sampler];
    ASSERT_TRUE(sampler.interpolation == scene::Interpolation::Linear);
    // The fixture's one blend channel is the mesh's only morph target.
    ASSERT_EQ(sampler.components, 1u);
    ASSERT_EQ(sampler.times.size(), static_cast<size_t>(2));
    ASSERT_TRUE(sampler.times[0] == 0.0);
    ASSERT_TRUE(sampler.times[1] == 1.0);
    ASSERT_EQ(sampler.values.size(), static_cast<size_t>(2));
    ASSERT_NEAR(sampler.values[0], 0.0, 1e-6);
    ASSERT_NEAR(sampler.values[1], 1.0, 1e-6);
}

// The node's weights are one sampler over all its blend channels, so one bad channel drops
// them all, the animated channel 'Side' beside it included; the note names the bad one.
TEST(fbx_scene, blend_weight_keys_not_finite_name_the_channel)
{
    // A second channel with its own shape and its own valid curve, ids clear of the fixture's.
    std::string side = one_second_stack("Morph", "DeformPercent", "0,100");
    side = side.substr(side.find("\tAnimationCurveNode: 520"));
    side.replace(side.find("520,"), 4, "521,");
    side.replace(side.find("530,"), 4, "531,");
    side += R"FBX(	Geometry: 112, "Geometry::Side", "Shape" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Vertices: *3 {
			a: 1,0,0
		}
	}
	Deformer: 402, "SubDeformer::Side", "BlendShapeChannel" {
		Version: 100
		DeformPercent: 0
		FullWeights: *1 {
			a: 100
		}
	}
)FBX";
    const std::string connections = std::string(kDeformerConnections) + kBlendAnimationConnections +
                                    "\tC: \"OO\",402,400\n\tC: \"OO\",112,402\n\tC: \"OO\",521,510\n"
                                    "\tC: \"OP\",531,521, \"d|X\"\n\tC: \"OP\",521,402, \"DeformPercent\"\n";
    const importer::ImportResult result = import_fbx(
        "blend_anim_nan",
        deformer_objects("Blend", "50,100") + one_second_stack("Morph", "DeformPercent", "0,1.#NAN") + side, connections
    );
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(has_note(
        result, "animation 'Morph': node 'Tri' blend channel 'Lift' keys are not finite, the node's weights are dropped"
    ));
    const uint32_t node = node_named(result.scene, "Tri");
    ASSERT_EQ(result.scene.meshes[result.scene.nodes[node].mesh].primitives[0].targets.size(), size_t{ 2 });
    for (const scene::Animation &animation : result.scene.animations)
    {
        for (const scene::AnimationChannel &channel : animation.channels)
        {
            ASSERT_FALSE(channel.path == scene::AnimationPath::Weights && channel.node == node);
        }
    }
}

TEST(fbx_scene, visibility_animation)
{
    const scene::Scene model = import_fbx_ok(
        "visibility_anim", std::string(kBlinkerObjects) + one_second_stack("Blink", "Visibility", "1,0"),
        kVisibilityConnections
    );
    ASSERT_EQ(model.animations.size(), static_cast<size_t>(1));
    const scene::Animation &animation = model.animations[0];
    const uint32_t node = node_named(model, "Blinker");

    const scene::AnimationChannel *visibility = nullptr;
    for (const scene::AnimationChannel &channel : animation.channels)
    {
        if (channel.path == scene::AnimationPath::Pointer)
        {
            visibility = &channel;
        }
    }
    ASSERT_TRUE(visibility != nullptr);
    ASSERT_EQ(visibility->node, node);
    ASSERT_TRUE(visibility->pointer == "/nodes/" + std::to_string(node) + "/extensions/KHR_node_visibility/visible");
    const scene::AnimationSampler &sampler = animation.samplers[visibility->sampler];
    ASSERT_TRUE(sampler.interpolation == scene::Interpolation::Step);
    ASSERT_EQ(sampler.components, 1u);
    ASSERT_EQ(sampler.times.size(), static_cast<size_t>(2));
    ASSERT_TRUE(sampler.times[0] == 0.0);
    ASSERT_TRUE(sampler.times[1] == 1.0);
    ASSERT_EQ(sampler.values.size(), static_cast<size_t>(2));
    ASSERT_NEAR(sampler.values[0], 1.0, 1e-6);
    ASSERT_NEAR(sampler.values[1], 0.0, 1e-6);

    // A fractional key is a partial fade and shows the node.
    const scene::Scene faded = import_fbx_ok(
        "visibility_fade", std::string(kBlinkerObjects) + one_second_stack("Blink", "Visibility", "0.5,0"),
        kVisibilityConnections
    );
    const scene::Animation &fade = faded.animations.at(0);
    ASSERT_FALSE(fade.channels.empty());
    const scene::AnimationSampler &fade_sampler = fade.samplers[fade.channels.back().sampler];
    ASSERT_NEAR(fade_sampler.values.front(), 1.0, 1e-6);
    ASSERT_NEAR(fade_sampler.values.back(), 0.0, 1e-6);
}

// Maya's animation layers connect a curve node to the property without a curve. ufbx bakes it as 0,
// which would hide the node.
TEST(fbx_scene, visibility_without_a_curve_is_not_animated)
{
    std::string connections = kVisibilityConnections;
    const std::string curve = "\tC: \"OP\",530,520, \"d|X\"\n";
    connections.erase(connections.find(curve), curve.size());
    const scene::Scene model = import_fbx_ok(
        "visibility_without_curve", std::string(kBlinkerObjects) + one_second_stack("Blink", "Visibility", "1,0"),
        connections
    );
    ASSERT_EQ(model.animations.size(), size_t{ 1 });
    for (const scene::AnimationChannel &channel : model.animations[0].channels)
    {
        ASSERT_FALSE(channel.path == scene::AnimationPath::Pointer);
    }
}

// Visibility 0.5 is a partial fade, not hidden. The child does not inherit its parent's
// visibility, which the scene cannot express, so it stays hidden with the parent and a note says so.
TEST(fbx_scene, fractional_visibility_and_inheritance)
{
    constexpr const char *kObjects = R"FBX(	Model: 200, "Model::Parent", "Null" {
		Version: 232
		Properties70:  {
			P: "Visibility", "Visibility", "", "A",0
		}
	}
	Model: 201, "Model::Faded", "Null" {
		Version: 232
		Properties70:  {
			P: "Visibility", "Visibility", "", "A",0.5
			P: "VisibilityInheritance", "Visibility Inheritance", "", "",0
		}
	}
)FBX";
    constexpr const char *kConnections = R"FBX(
	C: "OO",200,0
	C: "OO",201,200
)FBX";
    const importer::ImportResult result = import_fbx("visibility", kObjects, kConnections);
    ASSERT_TRUE(result.ok);
    ASSERT_FALSE(result.scene.nodes[node_named(result.scene, "Parent")].visible);
    ASSERT_TRUE(result.scene.nodes[node_named(result.scene, "Faded")].visible);
    ASSERT_TRUE(
        has_note(result, "node 'Faded': does not inherit its parent's visibility, hidden with its hidden ancestor")
    );
}

// An ancestor that an animation hides takes a non-inheriting grandchild down with it just as a
// statically hidden one does; the child between them inherits, so only the grandchild is noted.
TEST(fbx_scene, animated_hidden_ancestor_notes_non_inheriting_descendant)
{
    const std::string objects = std::string(kBlinkerObjects) + R"FBX(	Model: 201, "Model::Middle", "Null" {
		Version: 232
	}
	Model: 202, "Model::Lamp", "Null" {
		Version: 232
		Properties70:  {
			P: "VisibilityInheritance", "Visibility Inheritance", "", "",0
		}
	}
)FBX";
    const std::string connections = std::string(kVisibilityConnections) + "\tC: \"OO\",201,200\n\tC: \"OO\",202,201\n";
    const importer::ImportResult result =
        import_fbx("visibility_anim_inherit", objects + one_second_stack("Blink", "Visibility", "1,0"), connections);
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(has_note(
        result,
        "animation 'Blink': node 'Lamp' does not inherit its parent's visibility, hidden while 'Blinker' is hidden"
    ));
    for (const std::string &note : result.diagnostics.messages())
    {
        ASSERT_TRUE(note.find("'Middle'") == std::string::npos);
    }
}

// Light intensity and camera field of view become pointer channels in the scene's units; a
// material factor the scene cannot animate is noted.
TEST(fbx_scene, light_camera_and_material_property_animation)
{
    const std::string light_connections = std::string(kLightConnections) + R"FBX(
	C: "OO",510,500
	C: "OO",520,510
	C: "OP",530,520, "d|X"
	C: "OP",520,410, "Intensity"
)FBX";
    const importer::ImportResult lit = import_fbx(
        "light_anim", std::string(kLightObjects) + one_second_stack("Dim", "Intensity", "100,50"), light_connections
    );
    ASSERT_TRUE(lit.ok);
    const scene::Animation &dim = lit.scene.animations.at(0);
    ASSERT_EQ(dim.channels.size(), static_cast<size_t>(1));
    ASSERT_TRUE(dim.channels[0].path == scene::AnimationPath::Pointer);
    ASSERT_TRUE(dim.channels[0].pointer == "/extensions/KHR_lights_punctual/lights/0/intensity");
    const scene::AnimationSampler &intensity = dim.samplers[dim.channels[0].sampler];
    ASSERT_NEAR(intensity.values.front(), 1.0, 1e-6);
    ASSERT_NEAR(intensity.values.back(), 0.5, 1e-6);

    const std::string camera_connections = std::string(kCameraConnections) + R"FBX(
	C: "OO",510,500
	C: "OO",520,510
	C: "OP",530,520, "d|X"
	C: "OP",520,400, "FieldOfView"
)FBX";
    const scene::Scene zoom = import_fbx_ok(
        "camera_anim", std::string(kCameraObjects) + one_second_stack("Zoom", "FieldOfView", "45,90"),
        camera_connections
    );
    const scene::Animation &zoom_animation = zoom.animations.at(0);
    ASSERT_EQ(zoom_animation.channels.size(), static_cast<size_t>(1));
    ASSERT_TRUE(zoom_animation.channels[0].pointer == "/cameras/0/perspective/yfov");
    const scene::AnimationSampler &yfov = zoom_animation.samplers[zoom_animation.channels[0].sampler];
    ASSERT_NEAR(yfov.values.front(), 0.7853981633974483, 1e-6);
    ASSERT_NEAR(yfov.values.back(), 1.5707963267948966, 1e-6);

    // The material fixture's Video is object 500, so the stack moves to 550.
    std::string fade_stack = one_second_stack("Fade", "DiffuseFactor", "0.5,1");
    fade_stack.replace(fade_stack.find("AnimationStack: 500"), 19, "AnimationStack: 550");
    const std::string material_connections = std::string(kMaterialConnections) + R"FBX(
	C: "OO",510,550
	C: "OO",520,510
	C: "OP",530,520, "d|X"
	C: "OP",520,300, "DiffuseFactor"
)FBX";
    const importer::ImportResult fade =
        import_fbx("material_anim", material_objects(kPlainTextureProperties, fade_stack), material_connections);
    ASSERT_TRUE(fade.ok);
    ASSERT_TRUE(fade.scene.animations.at(0).channels.empty());
    ASSERT_TRUE(has_note(
        fade, "animation 'Fade': material 'Classic' animates DiffuseFactor, which the scene does not hold, dropped"
    ));
}

// ApertureMode 0 states both angles, so a FieldOfViewY animation under a fixed FieldOfViewX of 90
// degrees must narrow the aspect too, or the horizontal angle would move with the vertical one.
TEST(fbx_scene, camera_with_both_angles_animates_its_aspect)
{
    std::string objects = kCameraObjects;
    const std::string fov = R"(P: "FieldOfView", "Number", "", "A",45)";
    objects.replace(
        objects.find(fov), fov.size(),
        "P: \"ApertureMode\", \"enum\", \"\", \"\",0\n\t\t\tP: \"FieldOfViewX\", \"Number\", \"\", "
        "\"A\",90\n\t\t\tP: \"FieldOfViewY\", \"Number\", \"\", \"A\",45"
    );
    const std::string connections = std::string(kCameraConnections) + R"FBX(
	C: "OO",510,500
	C: "OO",520,510
	C: "OP",530,520, "d|X"
	C: "OP",520,400, "FieldOfViewY"
)FBX";
    const scene::Scene model =
        import_fbx_ok("camera_xy_anim", objects + one_second_stack("Zoom", "FieldOfViewY", "45,90"), connections);
    const scene::Animation &zoom = model.animations.at(0);
    ASSERT_EQ(zoom.channels.size(), static_cast<size_t>(2));
    const scene::AnimationSampler *aspect = nullptr;
    for (const scene::AnimationChannel &channel : zoom.channels)
    {
        if (channel.pointer == "/cameras/0/perspective/aspectRatio")
        {
            aspect = &zoom.samplers[channel.sampler];
        }
    }
    ASSERT_TRUE(aspect != nullptr);
    ASSERT_NEAR(aspect->values.front(), 1.0 / std::tan(0.39269908169872414), 1e-5);
    ASSERT_NEAR(aspect->values.back(), 1.0, 1e-5);
}

TEST(fbx_scene, static_scene_has_no_channels)
{
    const scene::Scene plain = import_fbx_ok("main", kMainObjects, kMainConnections);
    ASSERT_TRUE(plain.animations.empty());

    // A stack without curves keeps its slot and its name, with nothing to play.
    const scene::Scene idle = import_fbx_ok("idle", kEmptyStackObjects, kEmptyStackConnections);
    ASSERT_EQ(idle.animations.size(), static_cast<size_t>(1));
    ASSERT_TRUE(idle.animations[0].name == "Idle");
    ASSERT_TRUE(idle.animations[0].channels.empty());
    ASSERT_TRUE(idle.animations[0].samplers.empty());
}

TEST(fbx_scene, vertex_cache_deformer_is_noted)
{
    const std::string cache = R"FBX(	Deformer: 600, "Deformer::Cache", "VertexCacheDeformer" {
		Version: 100
		Properties70:  {
			P: "ChannelName", "KString", "", "", "TriShape"
		}
	}
)FBX";
    const std::string connections = std::string(kDeformerConnections) + "\tC: \"OO\",600,100\n";
    const importer::ImportResult result =
        import_fbx("vertex_cache", deformer_objects("Blend", "50,100") + cache, connections);
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(has_note(result, "mesh 'Tri': vertex cache deformer is not supported, its animation is dropped"));
}

// A skin whose only cluster lost its bone binds nothing, so the mesh binds the next skin.
TEST(fbx_scene, skin_without_bones_does_not_hide_the_next_skin)
{
    const std::string empty_skin = R"FBX(	Deformer: 298, "Deformer::Empty", "Skin" {
		Version: 101
	}
	Deformer: 299, "SubDeformer::Orphan", "Cluster" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Weights: *1 {
			a: 1
		}
	}
)FBX";
    std::string connections = kDeformerConnections;
    const std::string bound = "\tC: \"OO\",300,100\n";
    connections.insert(connections.find(bound), "\tC: \"OO\",298,100\n\tC: \"OO\",299,298\n");
    const scene::Scene model =
        import_fbx_ok("empty_first_skin", deformer_objects("Blend", "50,100") + empty_skin, connections);
    const scene::Node &node = model.nodes[node_named(model, "Tri")];
    ASSERT_TRUE(node.skin != scene::NONE);
    ASSERT_TRUE(model.skins[node.skin].name == "Skin");
    ASSERT_EQ(model.skins[node.skin].joints.size(), static_cast<size_t>(2));
    ASSERT_FALSE(model.meshes[node.mesh].primitives[0].vertices.joints.empty());
}

// A skin whose cluster has a bone but no weights moves nothing: the mesh binds the next skin,
// and the multiple-skin note does not count the empty one.
TEST(fbx_scene, skin_without_weights_does_not_hide_the_next_skin)
{
    const std::string empty_skin = R"FBX(	Deformer: 298, "Deformer::Weightless", "Skin" {
		Version: 101
	}
	Deformer: 299, "SubDeformer::Unweighted", "Cluster" {
		Version: 100
		Indexes: *1 {
			a: 0
		}
		Weights: *1 {
			a: 0
		}
	}
)FBX";
    std::string connections = kDeformerConnections;
    const std::string bound = "\tC: \"OO\",300,100\n";
    connections.insert(connections.find(bound), "\tC: \"OO\",298,100\n\tC: \"OO\",299,298\n\tC: \"OO\",210,299\n");
    const importer::ImportResult result =
        import_fbx("weightless_first_skin", deformer_objects("Blend", "50,100") + empty_skin, connections);
    ASSERT_TRUE(result.ok);
    const scene::Scene &model = result.scene;
    const scene::Node &node = model.nodes[node_named(model, "Tri")];
    ASSERT_TRUE(node.skin != scene::NONE);
    ASSERT_TRUE(model.skins[node.skin].name == "Skin");
    for (const std::string &note : result.diagnostics.messages())
    {
        ASSERT_TRUE(note.find("skin deformers bind joints") == std::string::npos);
    }
}

// Clusters whose bone is not connected are dropped by ufbx, which leaves a skin with no joints:
// it must bind nothing rather than give the mesh joint sets the validator rejects.
TEST(fbx_scene, skin_without_bones_binds_nothing)
{
    std::string connections = kDeformerConnections;
    for (const char *bone_link : { "\tC: \"OO\",210,301\n", "\tC: \"OO\",211,302\n" })
    {
        const size_t at = connections.find(bone_link);
        ASSERT_TRUE(at != std::string::npos);
        connections.erase(at, std::char_traits<char>::length(bone_link));
    }
    const scene::Scene model = import_fbx_ok("boneless", deformer_objects("Blend", "50,100"), connections);
    for (const scene::Node &node : model.nodes)
    {
        ASSERT_EQ(node.skin, scene::NONE);
    }
    for (const scene::Mesh &mesh : model.meshes)
    {
        for (const scene::Primitive &primitive : mesh.primitives)
        {
            ASSERT_TRUE(primitive.vertices.joints.empty());
        }
    }
}

TEST(fbx_scene, unauthored_ambient_stays_zero)
{
    const std::string objects = R"FBX(	Geometry: 1, "Geometry::Triangle", "Mesh" {
		Vertices: *9 { a: 0,0,0,1,0,0,0,1,0 }
		PolygonVertexIndex: *3 { a: 0,1,-3 }
		LayerElementMaterial: 0 {
			Version: 101
			MappingInformationType: "AllSame"
			ReferenceInformationType: "IndexToDirect"
			Materials: *1 { a: 0 }
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementMaterial"
				TypedIndex: 0
			}
		}
	}
	Model: 2, "Model::Triangle", "Mesh" {
		Version: 232
	}
	Material: 3, "Material::mat", "" {
		Version: 102
		ShadingModel: "phong"
		Properties70:  {
			P: "DiffuseColor", "Color", "", "A",0.5,0.5,0.5
			P: "SpecularColor", "Color", "", "A",0.8,0.8,0.8
			P: "SpecularFactor", "Number", "", "A",0.5
			P: "ShininessExponent", "Number", "", "A",30
		}
	}
)FBX";
    const scene::Scene model =
        import_fbx_ok("unauthored_ambient", objects, "\tC: \"OO\",1,2\n\tC: \"OO\",2,0\n\tC: \"OO\",3,2\n");
    ASSERT_EQ(model.materials.size(), size_t{ 1 });
    const std::optional<scene::Phong> &maybe_phong = model.materials[0].phong;
    ASSERT_TRUE(maybe_phong.has_value());
    const scene::Phong &phong = *maybe_phong;
    // An unauthored ambient stays zero; substituting the diffuse color is the consumer's choice.
    ASSERT_EQ(phong.ambient.x, 0.0f);
    ASSERT_EQ(phong.ambient.y, 0.0f);
    ASSERT_EQ(phong.ambient.z, 0.0f);
    ASSERT_NEAR(phong.specular.x, 0.4f, 1e-6f);
    ASSERT_NEAR(phong.shininess, 30.0f, 1e-6f);
}
