#include "tests/test.h"
#include "tests/loader_util.h"

#include <string>

// FBX files through the viewer path: ufbx, the scene and the legacy bake.
namespace
{
    constexpr const char *kTriangleFbx = R"(; FBX 7.3.0 project file
FBXHeaderExtension:  {
  FBXHeaderVersion: 1003
  FBXVersion: 7300
  Creator: "rasterminal test"
}
GlobalSettings:  {
  Version: 1000
  Properties70:  {
    P: "UpAxis", "int", "Integer", "",1
    P: "UpAxisSign", "int", "Integer", "",1
    P: "FrontAxis", "int", "Integer", "",2
    P: "FrontAxisSign", "int", "Integer", "",-1
    P: "CoordAxis", "int", "Integer", "",0
    P: "CoordAxisSign", "int", "Integer", "",1
    P: "UnitScaleFactor", "double", "Number", "",100
  }
}
Definitions:  {
  Version: 100
  Count: 2
  ObjectType: "Geometry" { Count: 1 }
  ObjectType: "Model" { Count: 1 }
}
Objects:  {
  Geometry: 1, "Geometry::Triangle", "Mesh" {
    Vertices: *9 { a: 0,0,0,1,0,0,0,1,0 }
    PolygonVertexIndex: *3 { a: 0,1,-3 }
  }
  Model: 2, "Model::Triangle", "Mesh" {
    Version: 232
    Properties70:  {
      P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0
      P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,0
      P: "Lcl Scaling", "Lcl Scaling", "", "A",1,1,1
    }
  }
}
Connections:  {
  C: "OO",1,2
  C: "OO",2,0
}
)";

    // ufbx derives a roughness from the authored shininess; the Phong material keeps both.
    constexpr const char *kFbxPhongShininess = R"(; FBX 7.3.0 project file
FBXHeaderExtension:  {
  FBXHeaderVersion: 1003
  FBXVersion: 7300
}
GlobalSettings:  {
  Version: 1000
  Properties70:  {
    P: "UpAxis", "int", "Integer", "",1
    P: "UpAxisSign", "int", "Integer", "",1
  }
}
Definitions:  {
  Version: 100
  Count: 2
  ObjectType: "Geometry" { Count: 1 }
  ObjectType: "Model" { Count: 1 }
  ObjectType: "Material" { Count: 1 }
}
Objects:  {
  Geometry: 1, "Geometry::Triangle", "Mesh" {
    Vertices: *9 { a: 0,0,0,1,0,0,0,1,0 }
    PolygonVertexIndex: *3 { a: 0,1,-3 }
    LayerElementMaterial: 0 {
      Version: 101
      Name: ""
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
    Properties70:  {
      P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0
      P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,0
      P: "Lcl Scaling", "Lcl Scaling", "", "A",1,1,1
    }
  }
  Material: 3, "Material::mat", "" {
    Version: 102
    ShadingModel: "phong"
    MultiLayer: 0
    Properties70:  {
      P: "DiffuseColor", "Color", "", "A",0.5,0.5,0.5
      P: "SpecularColor", "Color", "", "A",0.8,0.8,0.8
      P: "SpecularFactor", "Number", "", "A",0.5
      P: "ShininessExponent", "Number", "", "A",30
    }
  }
}
Connections:  {
  C: "OO",1,2
  C: "OO",2,0
  C: "OO",3,2
}
)";

    constexpr const char *kFbxAuthoredAmbient = R"(; FBX 7.3.0 project file
FBXHeaderExtension:  {
  FBXHeaderVersion: 1003
  FBXVersion: 7300
}
GlobalSettings:  {
  Version: 1000
  Properties70:  {
    P: "UpAxis", "int", "Integer", "",1
    P: "UpAxisSign", "int", "Integer", "",1
  }
}
Definitions:  {
  Version: 100
  Count: 2
  ObjectType: "Geometry" { Count: 1 }
  ObjectType: "Model" { Count: 1 }
  ObjectType: "Material" { Count: 1 }
}
Objects:  {
  Geometry: 1, "Geometry::Triangle", "Mesh" {
    Vertices: *9 { a: 0,0,0,1,0,0,0,1,0 }
    PolygonVertexIndex: *3 { a: 0,1,-3 }
    LayerElementMaterial: 0 {
      Version: 101
      Name: ""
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
    Properties70:  {
      P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0
      P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,0
      P: "Lcl Scaling", "Lcl Scaling", "", "A",1,1,1
    }
  }
  Material: 3, "Material::mat", "" {
    Version: 102
    ShadingModel: "phong"
    MultiLayer: 0
    Properties70:  {
      P: "DiffuseColor", "Color", "", "A",0.5,0.5,0.5
      P: "AmbientColor", "Color", "", "A",0.1,0.2,0.3
    }
  }
}
Connections:  {
  C: "OO",1,2
  C: "OO",2,0
  C: "OO",3,2
}
)";

} // namespace

TEST(fbx, ascii_sanity)
{
    TmpFile file(tmp_path("rast_fbx_triangle.fbx"), kTriangleFbx);
    const Mesh mesh = load_ok(file.path);
    ASSERT_EQ(mesh.triangles.size(), size_t{ 1 });
}

// A classic material renders with its authored exponent, not one rebuilt from the roughness.
TEST(fbx, authored_shininess_survives_derived_roughness)
{
    TmpFile file(tmp_path("rast_fbx_phong.fbx"), kFbxPhongShininess);
    const Mesh mesh = load_ok(file.path);
    const Material &material = mesh.mat_at(mesh.triangles.front().material_idx);
    ASSERT_NEAR(material.shininess, 30.0f, 1e-4f);
}

// SpecularFactor multiplies the specular color.
TEST(fbx, specular_factor_scales_specular_color)
{
    TmpFile file(tmp_path("rast_fbx_phong.fbx"), kFbxPhongShininess);
    const Mesh mesh = load_ok(file.path);
    const Material &material = mesh.mat_at(mesh.triangles.front().material_idx);
    ASSERT_NEAR(material.specular.x, 0.4f, 1e-4f);
    ASSERT_NEAR(material.specular.y, 0.4f, 1e-4f);
    ASSERT_NEAR(material.specular.z, 0.4f, 1e-4f);
}

// FBX's zero ambient default must fall back to diffuse.
TEST(fbx, zero_ambient_falls_back_to_diffuse)
{
    TmpFile file(tmp_path("rast_fbx_ambient.fbx"), kFbxPhongShininess);
    const Mesh mesh = load_ok(file.path);
    const Material &material = mesh.mat_at(mesh.triangles.front().material_idx);
    ASSERT_NEAR(material.ambient.x, 0.5f, 1e-4f);
    ASSERT_NEAR(material.ambient.y, 0.5f, 1e-4f);
    ASSERT_NEAR(material.ambient.z, 0.5f, 1e-4f);
}

// Keep authored FBX ambient.
TEST(fbx, authored_ambient_is_kept)
{
    TmpFile file(tmp_path("rast_fbx_ambient2.fbx"), kFbxAuthoredAmbient);
    const Mesh mesh = load_ok(file.path);
    const Material &material = mesh.mat_at(mesh.triangles.front().material_idx);
    ASSERT_NEAR(material.ambient.x, 0.1f, 1e-4f);
    ASSERT_NEAR(material.ambient.y, 0.2f, 1e-4f);
    ASSERT_NEAR(material.ambient.z, 0.3f, 1e-4f);
}
