#include "tests/image_fixtures.h"
#include "tests/test.h"

#include "src/import/formats/formats.h"
#include "src/import/import.h"
#include "src/import/registry.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <iterator>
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
            : path_((std::filesystem::temp_directory_path() / ("rasterminal_format_fbx_" + name)).u8string())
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

    importer::ImportResult
    import_fbx(const std::string &name, const std::string &objects, const std::string &connections)
    {
        const FbxFile file(name + ".fbx", fbx_document(objects, connections));
        return importer::import_scene(
            file.path(), importer::ImportOptions{}, importer::HandlerTable{ FBX_TABLE, std::size(FBX_TABLE) }
        );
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
        const auto found = std::find_if(
            extras.properties.begin(), extras.properties.end(),
            [&name](const scene::Property &property) { return property.name == name; }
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
        return std::find(messages.begin(), messages.end(), message) != messages.end();
    }

    // A file written under the temporary directory the .fbx fixtures live in, removed together
    // with its directory when the test ends.
    class TempFile
    {
      public:
        TempFile(const std::string &relative, const unsigned char *bytes, size_t size)
            : path_((std::filesystem::temp_directory_path() / relative).u8string())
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
    assert_origin(quad.origin, 0.5, 0.5, 0.0, 1e-6);
    ASSERT_EQ(quad.vertices.normals.size(), quad.vertices.count());
    for (size_t i = 0; i < quad.vertices.count(); i++)
    {
        const uint32_t point = quad.vertices.source_position[i];
        ASSERT_TRUE(point < 5);
        assert_point(
            quad.vertices.positions[i], quad.origin, kPoints[point][0], kPoints[point][1], kPoints[point][2], 1e-6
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
    assert_origin(triangle.origin, 1.5, 0.5, 0.0, 1e-6);
    ASSERT_EQ(triangle.vertices.normals.size(), triangle.vertices.count());
    for (size_t i = 0; i < triangle.vertices.count(); i++)
    {
        const uint32_t point = triangle.vertices.source_position[i];
        ASSERT_TRUE(point < 5);
        assert_point(
            triangle.vertices.positions[i], triangle.origin, kPoints[point][0], kPoints[point][1], kPoints[point][2],
            1e-6
        );
    }
    assert_indices(triangle.vertices.source_position, { 1, 4, 2 });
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
    assert_origin(triangles.origin, 0.5, 0.5, 0.0, 1e-6);

    const scene::Primitive &lines = mesh.primitives[1];
    ASSERT_TRUE(lines.topology == scene::Topology::Lines);
    ASSERT_EQ(lines.vertices.count(), static_cast<size_t>(2));
    assert_indices(lines.indices, { 0, 1 });
    assert_origin(lines.origin, 2.5, 0.0, 0.0, 1e-6);
    ASSERT_NEAR(lines.vertices.positions[0].x, -0.5, 1e-6);
    ASSERT_NEAR(lines.vertices.positions[1].x, 0.5, 1e-6);

    const scene::Primitive &points = mesh.primitives[2];
    ASSERT_TRUE(points.topology == scene::Topology::Points);
    ASSERT_EQ(points.vertices.count(), static_cast<size_t>(1));
    assert_indices(points.indices, { 0 });
    assert_origin(points.origin, 4.0, 0.0, 0.0, 1e-6);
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
    assert_origin(line.primitives[0].origin, 0.5, 0.5, 0.0, 1e-6);

    const scene::Mesh &curve = mesh_for(model, 2);
    ASSERT_EQ(curve.primitives.size(), static_cast<size_t>(1));
    ASSERT_TRUE(curve.primitives[0].topology == scene::Topology::Lines);
    ASSERT_EQ(curve.primitives[0].vertices.count(), static_cast<size_t>(9));
    ASSERT_EQ(curve.primitives[0].indices.size(), static_cast<size_t>(16));

    const scene::Mesh &patch = mesh_for(model, 3);
    ASSERT_EQ(patch.primitives.size(), static_cast<size_t>(1));
    const scene::Primitive &surface = patch.primitives[0];
    ASSERT_TRUE(surface.topology == scene::Topology::Triangles);
    ASSERT_EQ(surface.indices.size(), static_cast<size_t>(96));
    ASSERT_EQ(surface.polygon_sizes.size(), static_cast<size_t>(16));
    ASSERT_EQ(surface.vertices.normals.size(), surface.vertices.count());
    ASSERT_FALSE(surface.vertices.normals.empty());
    assert_origin(surface.origin, 0.5, 0.0, 0.5, 1e-6);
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

    const scene::Phong &phong = *classic.phong;
    ASSERT_NEAR(phong.diffuse.x, 0.5, 1e-6);
    ASSERT_NEAR(phong.diffuse.y, 0.0, 1e-6);
    ASSERT_NEAR(phong.diffuse.z, 0.0, 1e-6);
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
    ASSERT_NEAR(classic.base_color.y, 0.0, 1e-6);
    ASSERT_NEAR(classic.base_color.z, 0.0, 1e-6);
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
    ASSERT_FALSE(physical.phong.has_value());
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

// A concave crown past the 4096 corners where the shared polygon triangulator falls back to a
// fan: ufbx's triangulation covers exactly the polygon (bottom 1 high, teeth half of 1 x 1).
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
