#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/render/backend.h"
#include "tests/render/gpu_test.h"
#include "tests/render/mixed_scene.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace
{
    struct Case
    {
        const char *name;
        std::function<void(frame::FrameDesc &)> change;
        uint32_t supersample = 1;
    };

    void add_shadows(frame::FrameDesc &f)
    {
        f.look.shadows = true;
        f.derived_light = true;
        frame::ShadowMap map{ .size = 64 };
        map.view_projection.fill(mat4::identity());
        f.shadow_maps = { map };
    }

    void add_ground(frame::FrameDesc &f)
    {
        f.look.ground = true;
        f.ground = { .on = true, .center = { 0.0f, -2.0f, -5.0f }, .half_extent = 10.0f };
    }

    // Each brings pipelines the ones before it did not.
    std::vector<Case> cases()
    {
        return {
            { "plain", [](frame::FrameDesc &) {} },
            { "shadows", add_shadows },
            { "lifted shadows",
              [](frame::FrameDesc &f)
              {
                  add_shadows(f);
                  for (frame::Draw &draw : f.draws)
                  {
                      draw.casters = frame::CasterFaces::Backs;
                  }
              } },
            { "ground", add_ground },
            { "ambient occlusion",
              [](frame::FrameDesc &f)
              {
                  f.look.ao = true;
                  f.ao_radius = 0.5f;
              } },
            { "flat ambient occlusion",
              [](frame::FrameDesc &f)
              {
                  f.look.ao = true;
                  f.look.flat_shading = true;
                  f.ao_radius = 0.5f;
              } },
            { "matcap",
              [](frame::FrameDesc &f)
              {
                  f.look.style = frame::Style::Solid;
                  f.look.solid_lighting = frame::SolidLighting::Matcap;
              } },
            { "random colors",
              [](frame::FrameDesc &f)
              {
                  f.look.style = frame::Style::Solid;
                  f.look.solid_color = frame::SolidColor::Random;
              } },
            { "unlit without textures",
              [](frame::FrameDesc &f)
              {
                  f.look.style = frame::Style::Unlit;
                  f.look.textures = false;
              } },
            { "wireframe", [](frame::FrameDesc &f) { f.look.style = frame::Style::Wireframe; } },
            { "wireframe of triangles",
              [](frame::FrameDesc &f)
              {
                  add_ground(f);
                  f.look.style = frame::Style::Wireframe;
                  std::erase_if(
                      f.draws,
                      [](const frame::Draw &draw) {
                          return draw.draw_class == frame::DrawClass::Points ||
                                 draw.draw_class == frame::DrawClass::Lines;
                      }
                  );
              } },
            { "normals view", [](frame::FrameDesc &f) { f.look.inspect = frame::Inspect::Normals; } },
            { "edges and the highlight",
              [](frame::FrameDesc &f)
              {
                  f.look.edges = true;
                  f.look.back_faces = frame::BackFaces::Highlighted;
              } },
            { "spheres",
              [](frame::FrameDesc &f)
              {
                  for (frame::Draw &draw : f.draws)
                  {
                      draw.point_shape = frame::PointShape::Sphere;
                  }
              } },
            { "back-face culling and mirrored draws",
              [](frame::FrameDesc &f)
              {
                  for (size_t i = 0; i < f.draws.size(); ++i)
                  {
                      f.draws[i].cull_back = i % 3 != 0;
                      f.draws[i].flip_winding = i % 2 != 0;
                  }
              } },
            { "fxaa", [](frame::FrameDesc &f) { f.look.fxaa = true; } },
            { "supersampled", [](frame::FrameDesc &) {}, 2 },
        };
    }
} // namespace

// A pipeline render() has to add would freeze the viewer, which asks ready() before it shows a
// look. The image is right either way, so only this notices the two choosing differently.
TEST(gpu_ready, ready_asks_for_every_pipeline_a_frame_needs)
{
    platform::ThreadPool pool(4);
    const mixed_scene::Scene mixed = mixed_scene::build(pool);
    const gpu_test::GpuBackend gpu;
    platform::Progress progress;
    gpu->upload(mixed.prepared, progress);
    {
        // Without ready() the frame adds them itself, so the zeros below mean something.
        const gpu_test::GpuBackend unasked;
        unasked->upload(mixed.prepared, progress);
        static_cast<void>(unasked->render(mixed_scene::frame_of(mixed, frame::Look{}, 48, 32, 1)));
        ASSERT_TRUE(unasked->stats().new_pipelines > 0);
    }
    for (const Case &c : cases())
    {
        frame::FrameDesc f = mixed_scene::frame_of(mixed, frame::Look{}, 48, 32, c.supersample);
        c.change(f);
        ASSERT_TRUE(gpu->ready(f, std::chrono::minutes(2)));
        ASSERT_FALSE(gpu->compiling());
        static_cast<void>(gpu->render(f));
        if (gpu->stats().new_pipelines != 0)
        {
            ASSERT_FAIL(std::string(c.name) + ": render added " + std::to_string(gpu->stats().new_pipelines));
        }
    }
}
