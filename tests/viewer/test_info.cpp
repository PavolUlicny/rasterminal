#include "tests/test.h"
#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/import.h"
#include "src/scene/scene.h"
#include "src/viewer/info.h"
#include "src/viewer/settings.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace
{
    // ASSERT_EQ prints through std::to_string, which takes no strings.
    void expect_text(const std::string &actual, const std::string &expected)
    {
        if (actual != expected)
        {
            ASSERT_FAIL("got:\n" + actual + "\nexpected:\n" + expected);
        }
    }

    using File = std::unique_ptr<std::FILE, int (*)(std::FILE *)>;

    File temporary()
    {
        File file(std::tmpfile(), std::fclose);
        ASSERT_TRUE(file != nullptr);
        return file;
    }

    std::string contents(std::FILE *file)
    {
        ASSERT_EQ(std::fseek(file, 0, SEEK_SET), 0);
        std::string out;
        for (int c = std::fgetc(file); c != EOF; c = std::fgetc(file))
        {
            out += static_cast<char>(c);
        }
        return out;
    }

    constexpr const char *IBL_REPORT = R"(Source: glTF 2.0
Generator: tests/fixtures/make_fixtures.py
Scenes: 1
  #0 (unnamed): 3 root nodes
Nodes: 3
Meshes: 3 (3 primitives, 2880 triangles, 1683 vertices)
  #0 sphere0: 1 primitive, 960 triangles, 561 vertices
  #1 sphere1: 1 primitive, 960 triangles, 561 vertices
  #2 sphere2: 1 primitive, 960 triangles, 561 vertices
Materials: 3
  #0 mirror
  #1 brushed
  #2 plastic
Textures: 0
Images: 24
  #0 (unnamed): 8x8 RGBA8
  #1 (unnamed): 8x8 RGBA8
  #2 (unnamed): 8x8 RGBA8
  #3 (unnamed): 8x8 RGBA8
  #4 (unnamed): 8x8 RGBA8
  #5 (unnamed): 8x8 RGBA8
  #6 (unnamed): 4x4 RGBA8
  #7 (unnamed): 4x4 RGBA8
  #8 (unnamed): 4x4 RGBA8
  #9 (unnamed): 4x4 RGBA8
  #10 (unnamed): 4x4 RGBA8
  #11 (unnamed): 4x4 RGBA8
  #12 (unnamed): 2x2 RGBA8
  #13 (unnamed): 2x2 RGBA8
  #14 (unnamed): 2x2 RGBA8
  #15 (unnamed): 2x2 RGBA8
  #16 (unnamed): 2x2 RGBA8
  #17 (unnamed): 2x2 RGBA8
  #18 (unnamed): 1x1 RGBA8
  #19 (unnamed): 1x1 RGBA8
  ... and 4 more
Cameras: 0
Lights: 0
Image-based lights: 1
  #0 sky
Animations: 0
Skins: 0
Variants: 0
Notes: 0
)";
} // namespace

// ibl.gltf has more images than a list shows, an image-based light and named items of most kinds.
TEST(viewer_info, report_on_ibl_fixture)
{
    const importer::ImportResult result = importer::import_scene("tests/fixtures/ibl.gltf", importer::ImportOptions{});
    ASSERT_TRUE(result.ok);
    expect_text(viewer::scene_report(result.scene, result.diagnostics), std::string(IBL_REPORT));
}

TEST(viewer_info, a_failed_file_does_not_stop_the_next)
{
    const File out = temporary();
    const File err = temporary();
    const std::vector<std::string> files = { "tests/fixtures/missing.gltf", "tests/fixtures/ibl.gltf" };
    viewer::Settings settings;
    settings.threads = 2;
    ASSERT_EQ(viewer::print_info(files, settings, out.get(), err.get()), 1);
    const std::string errors = contents(err.get());
    ASSERT_TRUE(errors.starts_with("rasterminal: tests/fixtures/missing.gltf: "));
    expect_text(contents(out.get()), "== tests/fixtures/ibl.gltf\n" + std::string(IBL_REPORT));
}

TEST(viewer_info, reports_are_separated_by_a_blank_line)
{
    const File out = temporary();
    const File err = temporary();
    const std::vector<std::string> files = { "tests/fixtures/ibl.gltf", "tests/fixtures/ibl.gltf" };
    ASSERT_EQ(viewer::print_info(files, viewer::Settings{}, out.get(), err.get()), 0);
    const std::string report = "== tests/fixtures/ibl.gltf\n" + std::string(IBL_REPORT);
    expect_text(contents(out.get()), report + "\n" + report);
    expect_text(contents(err.get()), std::string());
}

TEST(viewer_info, a_single_file_has_no_header)
{
    const File out = temporary();
    const File err = temporary();
    const std::vector<std::string> files = { "tests/fixtures/ibl.gltf" };
    ASSERT_EQ(viewer::print_info(files, viewer::Settings{}, out.get(), err.get()), 0);
    expect_text(contents(out.get()), std::string(IBL_REPORT));
}

// The kinds of item ibl.gltf lacks, each line's format pinned.
TEST(viewer_info, report_lines_for_each_kind)
{
    scene::Scene s;
    s.source.format = "FBX";
    s.scenes = { { .name = "a", .nodes = { 0 } }, { .name = "b", .nodes = {} } };
    s.default_scene = 1;
    s.nodes.resize(1);
    scene::Mesh mesh;
    // A newline, a C1 CSI and a bidi override, each byte printed as ?. The override is the point.
    // NOLINTNEXTLINE(misc-misleading-bidirectional)
    mesh.name = "wire\n\xc2\x9b\xe2\x80\xae"
                "frame";
    scene::Primitive lines;
    lines.topology = scene::Topology::Lines;
    lines.vertices.positions.resize(4);
    scene::Primitive points;
    points.topology = scene::Topology::Points;
    points.vertices.positions.resize(1);
    mesh.primitives = { lines, points };
    s.meshes = { mesh };
    s.cameras.resize(2);
    s.cameras[1].name = "top";
    s.cameras[1].projection = scene::Projection::Orthographic;
    s.lights.resize(1);
    s.lights[0].type = scene::LightType::Directional;
    s.lights[0].name = "sun";
    scene::Animation walk;
    walk.name = "walk";
    walk.samplers.resize(2);
    walk.samplers[0].times = { -0.5, 1.0 };
    walk.samplers[1].times = { 0.25, 2.25 };
    walk.channels.resize(3);
    scene::Animation stack;
    stack.name = "stack";
    stack.start = 1.0;
    stack.end = 1.0 + (2.0 / 3.0);
    s.animations = { walk, stack };
    s.skins.resize(1);
    s.skins[0].joints = { 0 };
    s.variants = { "Gold" };
    importer::Diagnostics notes;
    for (int i = 0; i < 70; ++i)
    {
        notes.note("note " + std::to_string(i));
    }
    const std::string report = viewer::scene_report(s, notes);
    std::string notes_text = "Notes: 70\n";
    for (int i = 0; i < 20; ++i)
    {
        notes_text += "  note " + std::to_string(i) + "\n";
    }
    notes_text += "  ... and 50 more\n";
    expect_text(report, R"(Source: FBX
Scenes: 2
  #0 a: 1 root node
  #1 b: 0 root nodes (default)
Nodes: 1
Meshes: 1 (2 primitives, 0 triangles, 2 lines, 1 point, 5 vertices)
  #0 wire??????frame: 2 primitives, 0 triangles, 2 lines, 1 point, 5 vertices
Materials: 0
Textures: 0
Images: 0
Cameras: 2
  #0 (unnamed): perspective
  #1 top: orthographic
Lights: 1
  #0 sun: directional
Image-based lights: 0
Animations: 2
  #0 walk: 2.75 s, 3 channels
  #1 stack: 0.667 s, 0 channels
Skins: 1
  #0 (unnamed): 1 joint
Variants: 1
  #0 Gold
)" + notes_text);
}
