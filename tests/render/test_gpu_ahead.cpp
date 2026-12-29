#include "tests/material_fixtures.h"
#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/prep/prepare.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

// The viewer asks for the pipelines of Runtime::ahead before it lets an animation run. One that a frame needs
// and nobody asked for stops the program, and the image is right either way.
namespace
{
    const std::string TRANSMISSION = "/materials/0/extensions/KHR_materials_transmission/transmissionFactor";
    const std::string THICKNESS = "/materials/0/extensions/KHR_materials_volume/thicknessFactor";
    const std::string DIFFUSE = "/materials/0/extensions/KHR_materials_diffuse_transmission/diffuseTransmissionFactor";
    const std::string VISIBLE = "/extensions/KHR_node_visibility/visible";

    enum class Shape : uint8_t
    {
        Pyramid, // closed
        Points,
    };

    struct Case
    {
        const char *name;
        std::vector<Shape> nodes; // node i has material i
        scene::Material first;
        std::vector<std::pair<std::string, std::vector<float>>>
            moves;          // a key each second; the last one is never reached
        bool light = false; // on the last node
    };

    scene::Material opaque()
    {
        scene::Material m;
        m.alpha_mode = scene::AlphaMode::Opaque;
        return m;
    }

    scene::Material glass(scene::Sidedness sidedness)
    {
        scene::Material m = opaque();
        m.sidedness = sidedness;
        m.transmission.emplace();
        m.volume.emplace();
        return m;
    }

    std::vector<Case> cases()
    {
        scene::Material thin = opaque();
        thin.diffuse_transmission.emplace();
        const std::vector<Shape> pair = { Shape::Pyramid, Shape::Pyramid };
        return {
            { "glass that comes", pair, glass(scene::Sidedness::Single), { { TRANSMISSION, { 0, 0, 1 } } } },
            { "glass that goes", pair, glass(scene::Sidedness::Single), { { TRANSMISSION, { 1, 0, 0 } } } },
            { "double-sided glass that thickens",
              pair,
              glass(scene::Sidedness::Double),
              { { TRANSMISSION, { 0, 1, 1, 1 } }, { THICKNESS, { 0, 0, 0, 1 } } } },
            { "diffuse transmission", pair, thin, { { DIFFUSE, { 0, 0, 1 } } }, true },
            { "a lone object that turns to glass",
              { Shape::Pyramid },
              glass(scene::Sidedness::Single),
              { { TRANSMISSION, { 0, 0, 1 } } } },
            { "a lone object that hides", { Shape::Pyramid }, opaque(), { { "/nodes/0" + VISIBLE, { 1, 0, 0 } } } },
            { "points that come",
              { Shape::Pyramid, Shape::Points },
              opaque(),
              { { "/nodes/1" + VISIBLE, { 0, 1, 1 } } } },
            { "a light that comes", pair, opaque(), { { "/nodes/2" + VISIBLE, { 0, 1, 1 } } }, true },
            { "a light that goes over glass that comes",
              pair,
              glass(scene::Sidedness::Single),
              { { "/nodes/2" + VISIBLE, { 1, 1, 0 } }, { TRANSMISSION, { 0, 0, 0, 1 } } },
              true },
        };
    }

    scene::Mesh mesh_of(Shape shape, uint32_t material)
    {
        scene::Primitive p;
        const float x = static_cast<float>(material) * 2.5f;
        p.vertices.positions = { { x, 1, 0 }, { x - 1, -1, -1 }, { x + 1, -1, -1 }, { x, -1, 1 } };
        if (shape == Shape::Points)
        {
            p.topology = scene::Topology::Points;
        }
        else
        {
            p.indices = { 0, 2, 1, 0, 3, 2, 0, 1, 3, 1, 2, 3 };
        }
        p.material = material;
        scene::Mesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    prep::PreparedScene scene_of(const Case &c)
    {
        scene::Scene s;
        s.source.format = "glTF";
        s.scenes.emplace_back();
        s.default_scene = 0;
        s.materials.assign(c.nodes.size(), opaque());
        s.materials[0] = c.first;
        for (size_t i = 0; i < c.nodes.size(); ++i)
        {
            s.meshes.push_back(mesh_of(c.nodes[i], static_cast<uint32_t>(i)));
            s.nodes.emplace_back().mesh = static_cast<uint32_t>(i);
        }
        if (c.light)
        {
            scene::Light light;
            light.type = scene::LightType::Directional;
            light.casts_shadows = true;
            s.lights.push_back(light);
            s.nodes.emplace_back().light = 0;
        }
        for (uint32_t i = 0; i < s.nodes.size(); ++i)
        {
            s.scenes[0].nodes.push_back(i);
        }
        scene::Animation &a = s.animations.emplace_back();
        for (const auto &[path, values] : c.moves)
        {
            scene::AnimationSampler sampler;
            sampler.times.resize(values.size());
            std::iota(sampler.times.begin(), sampler.times.end(), 0.0);
            sampler.values = values;
            sampler.components = 1;
            sampler.interpolation = path.ends_with(VISIBLE) ? scene::Interpolation::Step : scene::Interpolation::Linear;
            a.channels.push_back(fixtures::pointer_channel(path, static_cast<uint32_t>(a.samplers.size())));
            a.samplers.push_back(std::move(sampler));
        }
        platform::Expected<prep::PreparedScene, std::string> made =
            prep::prepare_scene(std::move(s), {}, nullptr, nullptr);
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        return std::move(*made);
    }

    struct NamedLook
    {
        const char *name;
        frame::Look look;
    };

    std::vector<NamedLook> looks()
    {
        std::vector<NamedLook> out;
        frame::Look all;
        all.shadows = true;
        all.ao = true;
        out.push_back({ "shadows and occlusion", all });
        all.ground = true;
        out.push_back({ "ground", all });
        out.push_back({ "plain", {} });
        out.push_back({ "solid", { .style = frame::Style::Solid } });
        out.push_back({ "wireframe", { .style = frame::Style::Wireframe } });
        out.push_back({ "normals view", { .inspect = frame::Inspect::Normals } });
        return out;
    }

    frame::FrameInput input_of(const frame::Look &look, double time)
    {
        frame::FrameInput input;
        input.camera.position = { 1.0, 1.0, 9.0 };
        input.camera.yfov = 1.0;
        input.output_width = 48;
        input.output_height = 32;
        input.animation = 0;
        input.time = time;
        input.headlight = true;
        input.look = look;
        return input;
    }

    // The pipelines that the frames after the first add, on a backend of their own: an earlier look would hide
    // what a later one lacks.
    size_t added_while_playing(const prep::PreparedScene &scene, const Case &c, const NamedLook &look, bool ask)
    {
        const gpu_test::GpuBackend gpu;
        render_test::upload(*gpu, scene);
        frame::Runtime runtime(scene);
        frame::FrameDesc frame;
        runtime.update(input_of(look.look, 0.0), frame);
        static_cast<void>(gpu->render(frame));
        if (ask)
        {
            std::vector<frame::FrameDesc> ahead;
            runtime.ahead(frame, ahead);
            ASSERT_TRUE(!ahead.empty());
            for (const frame::FrameDesc &next : ahead)
            {
                ASSERT_TRUE(gpu->ready(next, std::chrono::minutes(2)));
            }
        }
        size_t total = 0;
        for (int step = 1; step < 16; ++step)
        {
            runtime.update(input_of(look.look, step * 0.25), frame);
            static_cast<void>(gpu->render(frame));
            const size_t added = gpu->stats().new_pipelines;
            if (ask && added != 0)
            {
                ASSERT_FAIL(
                    std::string(c.name) + ", " + look.name + ", step " + std::to_string(step) + ": render added " +
                    std::to_string(added)
                );
            }
            total += added;
        }
        return total;
    }
} // namespace

TEST(gpu_ahead, no_frame_of_an_animation_adds_a_pipeline)
{
    for (const Case &c : cases())
    {
        const prep::PreparedScene scene = scene_of(c);
        size_t unasked = 0;
        for (const NamedLook &look : looks())
        {
            unasked += added_while_playing(scene, c, look, false);
            static_cast<void>(added_while_playing(scene, c, look, true));
        }
        if (unasked == 0)
        {
            ASSERT_FAIL(std::string(c.name) + " needs nothing new");
        }
    }
}
