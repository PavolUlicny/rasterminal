#include "tests/test.h"

#include "src/import/formats/assimp_ac3d_scan.h"
#include "src/import/formats/assimp_collada_scan.h"
#include "src/import/formats/assimp_ifc_scan.h"
#include "src/import/formats/assimp_ogex_scan.h"
#include "src/import/formats/assimp_x3d_scan.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    std::string tmp_path(const char *name)
    {
        return (std::filesystem::temp_directory_path() / name).string();
    }

    struct TmpFile
    {
        std::string path;
        TmpFile(std::string p, const std::string &contents) : path(std::move(p))
        {
            FILE *f = std::fopen(path.c_str(), "wb");
            ASSERT_TRUE(f != nullptr);
            const size_t written = std::fwrite(contents.data(), 1, contents.size(), f);
            // fclose flushes, so a deferred write failure surfaces there, not in the fwrite count.
            const int closed = std::fclose(f);
            ASSERT_EQ(written, contents.size());
            ASSERT_EQ(closed, 0);
        }
        ~TmpFile() { std::remove(path.c_str()); }
        TmpFile(const TmpFile &) = delete;
        TmpFile &operator=(const TmpFile &) = delete;
        TmpFile(TmpFile &&) = delete;
        TmpFile &operator=(TmpFile &&) = delete;
    };

    // OpenGEX's up metric. Z is the default.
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
} // namespace

TEST(assimp_scan, ogex_declared_yup_stays_put)
{
    std::string yup = kOgexZupTriangle;
    const size_t value = yup.find("\"z\"}}");
    ASSERT_TRUE(value != std::string::npos);
    yup.replace(value, 5, "\"y\"}}");
    TmpFile file(tmp_path("rast_scan_yup.ogex"), yup);
    ASSERT_TRUE(importer::assimp::ogex_declared_metrics(file.path).at("up") == std::vector<std::string>{ R"("y")" });
}

TEST(assimp_scan, ogex_finds_up_axis_after_a_long_comment)
{
    std::string yup = "/*" + std::string(size_t{ 70 } * 1024, 'x') + "*/\n" + kOgexZupTriangle;
    const size_t value = yup.find("\"z\"}}");
    ASSERT_TRUE(value != std::string::npos);
    yup.replace(value, 5, "\"y\"}}");
    TmpFile file(tmp_path("rast_scan_yup_long_comment.ogex"), yup);
    ASSERT_TRUE(importer::assimp::ogex_declared_metrics(file.path).at("up") == std::vector<std::string>{ R"("y")" });
}

TEST(assimp_scan, ogex_ignores_metrics_inside_comments)
{
    std::string yup = kOgexZupTriangle;
    const size_t value = yup.find("\"z\"}}");
    ASSERT_TRUE(value != std::string::npos);
    yup.replace(value, 5, "\"y\"}}");
    yup = "/* Metric (key = \"up\") {string {\"z\"}} */\n" + yup;
    const size_t metric = yup.find("Metric (key", yup.find("*/"));
    ASSERT_TRUE(metric != std::string::npos);
    yup.insert(metric + 6, "/*" + std::string(size_t{ 2 } * 1024, 'x') + "*/");
    TmpFile file(tmp_path("rast_scan_yup_commented_metric.ogex"), yup);
    ASSERT_TRUE(importer::assimp::ogex_declared_metrics(file.path).at("up") == std::vector<std::string>{ R"("y")" });
}

TEST(assimp_scan, ogex_metrics_keep_numeric_literals_whole)
{
    TmpFile file(
        tmp_path("rast_scan_metrics.ogex"),
        "Metric (key = \"distance\") {float {-1.5e-3}}\nMetric (key = \"angle\") {float {0x3F80_0000}}\n"
    );
    const auto metrics = importer::assimp::ogex_declared_metrics(file.path);
    ASSERT_TRUE(metrics.at("distance") == std::vector<std::string>{ "-1.5e-3" });
    ASSERT_TRUE(metrics.at("angle") == std::vector<std::string>{ "0x3F80_0000" });
}

// OpenDDL float literals: decimal, or a 32-bit float's bits in hex, octal or binary, with
// underscores as separators.
TEST(assimp_scan, ogex_float_literals)
{
    using importer::assimp::ogex_float;
    ASSERT_NEAR(ogex_float("-1.5e-3").value_or(0.0), -1.5e-3, 0.0);
    ASSERT_NEAR(ogex_float(".25").value_or(0.0), 0.25, 0.0);
    ASSERT_NEAR(ogex_float("0e5").value_or(1.0), 0.0, 0.0);
    ASSERT_NEAR(ogex_float("1_000.5").value_or(0.0), 1000.5, 0.0);
    ASSERT_NEAR(ogex_float("0x3F800000").value_or(0.0), 1.0, 0.0);
    ASSERT_NEAR(ogex_float("0b0011_1111_0000_0000_0000_0000_0000_0000").value_or(0.0), 0.5, 0.0);
    ASSERT_NEAR(ogex_float("0o7740000000").value_or(0.0), 1.0, 0.0);
    for (const char *invalid : { "", "1x", "0x1p3", "0x1_0000_0000", "--1", "e5", "0z1", "1e" })
    {
        ASSERT_FALSE(ogex_float(invalid).has_value());
    }
}

// The project's units: one length unit, by SI prefix or through a conversion, resolved
// across instances in any order.
TEST(assimp_scan, ifc_length_unit)
{
    const std::string head = "ISO-10303-21;\nHEADER;\nFILE_NAME('a;b');\nENDSEC;\nDATA;\n"
                             "#6= IFCPROJECT('id',#24,'P',$,$,$,$,(#5),#2);\n";
    TmpFile kilometers(
        tmp_path("rast_scan_km.ifc"),
        head + "#2=IFCUNITASSIGNMENT((#9,#1));\n#1=IFCSIUNIT(*,.LENGTHUNIT.,.KILO.,.METRE.);\n"
               "#9=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);\nENDSEC;\n"
    );
    ASSERT_NEAR(importer::assimp::ifc_meters_per_unit(kilometers.path), 1e3, 0.0);
    TmpFile inches(
        tmp_path("rast_scan_in.ifc"),
        head + "#2 = IFCUNITASSIGNMENT ( ( #1 ) ) ;\n#1=IFCCONVERSIONBASEDUNIT(#3,.LENGTHUNIT.,'INCH',#4);\n"
               "#4=IFCMEASUREWITHUNIT(IFCLENGTHMEASURE(2.54),#5);\n#5=IFCSIUNIT(*,.LENGTHUNIT.,.CENTI.,.METRE.);\n"
    );
    ASSERT_NEAR(importer::assimp::ifc_meters_per_unit(inches.path), 0.0254, 1e-17);
    TmpFile two(
        tmp_path("rast_scan_two.ifc"), head +
                                           "#2=IFCUNITASSIGNMENT((#1,#3));\n#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
                                           "#3=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);\n"
    );
    ASSERT_NEAR(importer::assimp::ifc_meters_per_unit(two.path), 0.0, 0.0);
    // Entity names are numbers, so "#0002" is the "#2" the project names.
    TmpFile padded(
        tmp_path("rast_scan_padded.ifc"),
        head + "#0002=IFCUNITASSIGNMENT((#01));\n#001=IFCSIUNIT(*,.LENGTHUNIT.,.KILO.,.METRE.);\n"
    );
    ASSERT_NEAR(importer::assimp::ifc_meters_per_unit(padded.path), 1e3, 0.0);
}

// Assimp's AC3D reader ends a line at CR as well as LF, so a file from a classic Mac editor
// still places its objects.
TEST(assimp_scan, ac3d_lines_end_at_cr_lf_or_both)
{
    TmpFile file(
        tmp_path("rast_scan_ac3d_cr.ac"),
        "AC3Db\rOBJECT world\rkids 1\r\nOBJECT poly\nloc 5 0 0\rnumvert 3\r0 0 0\r1 0 0\r0 1 0\r"
        "numsurf 1\rSURF 0x10\rmat 0\rrefs 3\r0 0 0\r1 0 0\r2 0 0\rkids 0\r"
    );
    const std::vector<importer::assimp::Ac3dObject> objects = importer::assimp::ac3d_objects(file.path);
    ASSERT_EQ(objects.size(), size_t{ 2 });
    ASSERT_FALSE(objects[0].references);
    ASSERT_TRUE(objects[1].references);
    ASSERT_NEAR(objects[1].loc[0], 5.0, 0.0);
}

// Assimp reads loc as float, so a loc past float range is as unusable as NaN, and past double
// range it parses as too large rather than as a number. Assimp's name stops at the closing
// quote.
TEST(assimp_scan, ac3d_loc_past_float_range_is_classified)
{
    TmpFile file(
        tmp_path("rast_scan_ac3d_big_loc.ac"),
        "AC3Db\nOBJECT world\nkids 3\nOBJECT poly\nname \"two words\" trailing\nloc 1e39 0 0\nkids 0\n"
        "OBJECT poly\nloc 0 1e400 0\nkids 0\nOBJECT poly\nloc 1e39 nan 0\nkids 0\n"
    );
    const std::vector<importer::assimp::Ac3dObject> objects = importer::assimp::ac3d_objects(file.path);
    ASSERT_EQ(objects.size(), size_t{ 4 });
    ASSERT_TRUE(objects[0].loc_range == importer::assimp::Ac3dLoc::Fits);
    ASSERT_TRUE(objects[1].loc_range == importer::assimp::Ac3dLoc::PastFloatRange);
    ASSERT_TRUE(objects[1].name == "two words");
    ASSERT_TRUE(objects[2].loc_range == importer::assimp::Ac3dLoc::PastFloatRange);
    ASSERT_TRUE(objects[3].loc_range == importer::assimp::Ac3dLoc::NotFinite);
}

// Assimp has no data keyword and reads a payload line that starts with loc as a loc, which a
// later loc replaces; the flag must follow the last one either way.
TEST(assimp_scan, ac3d_last_loc_decides_finite)
{
    TmpFile file(
        tmp_path("rast_scan_ac3d_last_loc.ac"),
        "AC3Db\nOBJECT world\nkids 2\nOBJECT poly\ndata 11\nloc nan 0 0\nloc 1 2 3\nkids 0\n"
        "OBJECT poly\nloc 1 2 3\ndata 11\nloc nan 0 0\nkids 0\n"
    );
    const std::vector<importer::assimp::Ac3dObject> objects = importer::assimp::ac3d_objects(file.path);
    ASSERT_EQ(objects.size(), size_t{ 3 });
    ASSERT_TRUE(objects[1].loc_range == importer::assimp::Ac3dLoc::Fits);
    ASSERT_NEAR(objects[1].loc[2], 3.0, 0.0);
    ASSERT_TRUE(objects[2].loc_range == importer::assimp::Ac3dLoc::NotFinite);
}

// Only whether every center is the same matters, so the scan keeps the first and stops at the
// first that differs; a later center, even an unreadable one, is not read.
TEST(assimp_scan, x3d_texture_centers_stop_at_the_second_distinct_one)
{
    TmpFile file(
        tmp_path("rast_scan_x3d_centers.x3d"),
        R"(<?xml version="1.0"?><X3D version="3.3"><Scene>)"
        R"(<TextureTransform center="0.5 0.5"/><TextureTransform center="0.5 0.5"/>)"
        R"(<TextureTransform/><TextureTransform center="1 1"/><TextureTransform center="x"/></Scene></X3D>)"
    );
    const std::optional<std::vector<std::array<double, 2>>> centers = importer::assimp::x3d_texture_centers(file.path);
    ASSERT_TRUE(centers.has_value());
    ASSERT_EQ(centers->size(), size_t{ 2 });
    ASSERT_NEAR(centers->at(0)[0], 0.5, 0.0);
    ASSERT_NEAR(centers->at(1)[0], 0.0, 0.0);
}

// Sidedness follows Assimp's mesh order: a Shape or geometry USE repeats the DEF'd one, a
// composed geometry without Coordinate builds nothing, and a comment holds no nodes. A USE'd
// grouping node and an LOD change Assimp's order in ways a document scan cannot follow, and
// here they would cancel in the count, so the scan gives up instead.
TEST(assimp_scan, x3d_geometries_follow_the_mesh_order)
{
    const auto scan = [](const char *name, const std::string &scene)
    {
        TmpFile file(
            tmp_path(name), R"(<?xml version="1.0"?><X3D version="3.3"><Scene><!-- <Shape><Box/></Shape> -->)" + scene +
                                "</Scene></X3D>"
        );
        return importer::assimp::x3d_geometries(file.path);
    };
    const importer::assimp::X3dGeometries order = scan(
        "rast_scan_x3d_solid.x3d",
        R"(<Shape DEF="s"><IndexedFaceSet DEF="g" solid="false"><Coordinate point="0 0 0"/></IndexedFaceSet></Shape>)"
        R"(<Shape><IndexedFaceSet/></Shape><Shape USE="s"/><Shape><Box/></Shape>)"
        R"(<Shape><IndexedFaceSet USE="g"/></Shape><Shape><Disk2D/></Shape>)"
    );
    ASSERT_TRUE(order.scanned);
    ASSERT_TRUE(order.non_solid_authored);
    std::vector<bool> solid;
    std::vector<std::string> types;
    for (const importer::assimp::X3dMesh &mesh : order.meshes)
    {
        solid.push_back(mesh.solid);
        types.push_back(mesh.geometry);
    }
    ASSERT_TRUE(solid == std::vector<bool>({ false, false, true, false, false }));
    ASSERT_TRUE(
        types == std::vector<std::string>({ "IndexedFaceSet", "IndexedFaceSet", "Box", "IndexedFaceSet", "Disk2D" })
    );

    const importer::assimp::X3dGeometries grouped = scan(
        "rast_scan_x3d_solid_grouped.x3d",
        R"(<Group DEF="shared"><Shape><IndexedFaceSet solid="false"><Coordinate point="0 0 0"/></IndexedFaceSet></Shape></Group>)"
        R"(<Transform USE="shared"/><LOD><Shape><Box/></Shape></LOD>)"
    );
    ASSERT_TRUE(grouped.meshes.empty());
    ASSERT_TRUE(grouped.non_solid_authored);
}

// A self-closing <unit/> has no attribute after its name; the scan must still move on.
TEST(assimp_scan, collada_asset_reads_unit_and_up_axis)
{
    const TmpFile bare(
        tmp_path("rasterminal_collada_bare_unit.dae"),
        "<COLLADA><asset><unit/><up_axis>Z_UP</up_axis></asset><library_geometries/></COLLADA>"
    );
    const importer::assimp::ColladaAsset bare_asset = importer::assimp::collada_declared_asset(bare.path);
    ASSERT_EQ(bare_asset.meters_per_unit, 0.0);
    ASSERT_EQ(bare_asset.up, 'z');

    const TmpFile stated(
        tmp_path("rasterminal_collada_stated_unit.dae"),
        R"(<COLLADA><asset><unit name="centimeter" meter="0.01"/><up_axis>X_UP</up_axis></asset></COLLADA>)"
    );
    const importer::assimp::ColladaAsset stated_asset = importer::assimp::collada_declared_asset(stated.path);
    ASSERT_TRUE(stated_asset.read);
    ASSERT_EQ(stated_asset.meters_per_unit, 0.01);
    ASSERT_EQ(stated_asset.up, 'x');

    // A long number, a character reference and CDATA all read as the XML they are.
    const TmpFile escaped(
        tmp_path("rasterminal_collada_escaped_unit.dae"),
        R"(<COLLADA><asset><unit meter="0.0100000000000000000"/><!-- [ -->)"
        R"(<up_axis><![CDATA[Z_UP]]></up_axis></asset></COLLADA>)"
    );
    const importer::assimp::ColladaAsset escaped_asset = importer::assimp::collada_declared_asset(escaped.path);
    ASSERT_TRUE(escaped_asset.read);
    ASSERT_EQ(escaped_asset.meters_per_unit, 0.01);
    ASSERT_EQ(escaped_asset.up, 'z');

    // Without a readable <asset>, Assimp keeps converting the file itself.
    const TmpFile other(tmp_path("rasterminal_collada_not.dae"), "<X3D><Scene/></X3D>");
    ASSERT_FALSE(importer::assimp::collada_declared_asset(other.path).read);
}

// Assimp reads only the <asset> children of a <COLLADA> document element; markup in a comment,
// under another root or deeper in the tree states nothing about the file.
TEST(assimp_scan, collada_asset_comes_from_the_document_element)
{
    const TmpFile commented(
        tmp_path("rasterminal_collada_commented_root.dae"),
        "<!-- <COLLADA><asset><up_axis>Z_UP</up_axis></asset></COLLADA> -->"
        "<COLLADA><asset><up_axis>X_UP</up_axis></asset></COLLADA>"
    );
    const importer::assimp::ColladaAsset commented_asset = importer::assimp::collada_declared_asset(commented.path);
    ASSERT_TRUE(commented_asset.read);
    ASSERT_EQ(commented_asset.up, 'x');

    const TmpFile wrapped(
        tmp_path("rasterminal_collada_wrapped_root.dae"),
        "<X3D><COLLADA><asset><up_axis>Z_UP</up_axis></asset></COLLADA></X3D>"
    );
    ASSERT_FALSE(importer::assimp::collada_declared_asset(wrapped.path).read);

    const TmpFile nested(
        tmp_path("rasterminal_collada_nested_asset.dae"),
        "<COLLADA><library_geometries><geometry><asset><up_axis>Z_UP</up_axis></asset></geometry>"
        "</library_geometries></COLLADA>"
    );
    ASSERT_FALSE(importer::assimp::collada_declared_asset(nested.path).read);
}

// Assimp names each aiCamera after the node that instances the camera, using the node's id in
// place of its name, so the reader keys the optics that way too. A node that instances two
// cameras, or one whose optics hold a <param>, cannot be matched or read as one projection.
TEST(assimp_scan, collada_cameras_follow_the_instancing_node)
{
    const TmpFile file(
        tmp_path("rasterminal_collada_cameras.dae"),
        R"(<COLLADA>
  <library_cameras>
    <camera id="persp" name="Persp"><optics><technique_common><perspective>
      <xfov>60</xfov><yfov>40</yfov><znear>0.5</znear><zfar>20</zfar>
    </perspective></technique_common></optics></camera>
    <camera id="ortho"><optics><technique_common><orthographic>
      <xmag>3</xmag><aspect_ratio>2</aspect_ratio><znear>1</znear><zfar>9</zfar>
    </orthographic></technique_common></optics></camera>
    <camera id="animated"><optics><technique_common><perspective>
      <xfov><param ref="fov"/></xfov><znear>1</znear><zfar>9</zfar>
    </perspective></technique_common></optics></camera>
  </library_cameras>
  <library_visual_scenes>
    <visual_scene id="scene">
      <node id="perspnode" name="PerspNode"><instance_camera url="#persp"/></node>
      <node sid="orthosid"><instance_camera url="#ortho"/></node>
      <node id="twocams"><instance_camera url="#persp"/><instance_camera url="#ortho"/></node>
      <node id="animatednode"><instance_camera url="#animated"/></node>
      <node><instance_camera url="#persp"/></node>
    </visual_scene>
  </library_visual_scenes>
  <library_nodes>
    <node id="libnode"><instance_camera url="#ortho"/></node>
  </library_nodes>
</COLLADA>)"
    );

    const std::map<std::string, importer::assimp::ColladaCamera> cameras =
        importer::assimp::collada_nodes(file.path).cameras;
    ASSERT_EQ(cameras.size(), size_t{ 4 });
    ASSERT_EQ(cameras.count("twocams"), size_t{ 0 });

    const auto persp = cameras.find("perspnode");
    ASSERT_TRUE(persp != cameras.end());
    ASSERT_FALSE(persp->second.orthographic);
    ASSERT_EQ(persp->second.xfov.value_or(0.0), 60.0);
    ASSERT_EQ(persp->second.yfov.value_or(0.0), 40.0);
    ASSERT_EQ(persp->second.znear.value_or(0.0), 0.5);
    ASSERT_EQ(persp->second.zfar.value_or(0.0), 20.0);

    const auto ortho = cameras.find("orthosid");
    ASSERT_TRUE(ortho != cameras.end());
    ASSERT_TRUE(ortho->second.orthographic);
    ASSERT_EQ(ortho->second.xmag.value_or(0.0), 3.0);
    ASSERT_EQ(ortho->second.aspect_ratio.value_or(0.0), 2.0);
    ASSERT_FALSE(ortho->second.ymag.has_value());

    ASSERT_TRUE(cameras.count("libnode") == 1);
    const auto animated = cameras.find("animatednode");
    ASSERT_TRUE(animated != cameras.end());
    ASSERT_FALSE(animated->second.xfov.has_value());
}

// A controller instance names its skeleton root by URL. Two controllers on one node that name
// different roots leave the node without one, and so does an instance that names none; both
// are kept, so that another node's root cannot stand for them.
TEST(assimp_scan, collada_skeleton_roots_follow_the_instancing_node)
{
    const TmpFile file(
        tmp_path("rasterminal_collada_skeletons.dae"),
        R"(<COLLADA>
  <library_visual_scenes>
    <visual_scene id="scene">
      <node id="hips"/>
      <node id="body"><instance_controller url="#skin"><skeleton> #hips </skeleton></instance_controller></node>
      <node id="pair">
        <instance_controller url="#skin"><skeleton>#hips</skeleton></instance_controller>
        <instance_controller url="#other"><skeleton>#body</skeleton></instance_controller>
      </node>
      <node id="bare"><instance_controller url="#skin"/></node>
    </visual_scene>
  </library_visual_scenes>
</COLLADA>)"
    );

    const std::map<std::string, std::optional<std::string>> skeletons =
        importer::assimp::collada_nodes(file.path).skeletons;
    ASSERT_EQ(skeletons.size(), size_t{ 3 });
    ASSERT_TRUE(skeletons.at("body") == std::optional<std::string>("hips"));
    ASSERT_FALSE(skeletons.at("pair").has_value());
    ASSERT_FALSE(skeletons.at("bare").has_value());
}
