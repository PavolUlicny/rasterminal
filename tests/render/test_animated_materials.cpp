#include "tests/material_fixtures.h"
#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepare.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/scene/animation_target.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

// Both backends with an animated scene, against the same scene stated for one moment.
namespace
{
    using render_test::bytes_of;
    using render_test::upload;

    constexpr uint32_t SIZE = 96;

    struct Move
    {
        uint32_t material;
        std::string path;
        std::vector<float> from; // at 0 s
        std::vector<float> to;   // at 1 s
    };

    // Colors and an alpha that crosses every cutoff, in blocks large enough to stay magnified.
    scene::Image blocks()
    {
        constexpr uint32_t side = 4;
        scene::Image image;
        image.source_channels = scene::SourceChannels::RGBA;
        scene::ImageLevel level;
        level.width = side;
        level.height = side;
        for (uint32_t i = 0; i < side * side; ++i)
        {
            const auto shade = static_cast<uint8_t>(i * 16);
            level.pixels.insert(
                level.pixels.end(), { shade, static_cast<uint8_t>(255 - shade), 128, static_cast<uint8_t>(i * 17) }
            );
        }
        image.levels.push_back(std::move(level));
        return image;
    }

    scene::TextureRef texture(uint32_t index = 0)
    {
        scene::TextureRef ref;
        ref.texture = index;
        return ref;
    }

    // One square per material in a row before a wall, which the glass shows and which gets their shadows.
    scene::Scene squares(std::vector<scene::Material> materials)
    {
        scene::Scene s;
        s.source.format = "glTF";
        s.images.push_back(blocks());
        s.textures.push_back({ .image = 0 });
        s.scenes.emplace_back();
        s.default_scene = 0;
        const auto square = [&](float x, float z, float half, uint32_t material)
        {
            scene::Primitive p;
            p.vertices.positions = {
                { x - half, -half, z }, { x + half, -half, z }, { x + half, half, z }, { x - half, half, z }
            };
            p.vertices.uvs.push_back({ .values = { { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 } } });
            p.indices = { 0, 1, 2, 0, 2, 3 };
            p.material = material;
            scene::Mesh mesh;
            mesh.primitives.push_back(std::move(p));
            scene::Node node;
            node.mesh = static_cast<uint32_t>(s.meshes.size());
            s.meshes.push_back(std::move(mesh));
            s.scenes[0].nodes.push_back(static_cast<uint32_t>(s.nodes.size()));
            s.nodes.push_back(std::move(node));
        };
        const auto count = static_cast<uint32_t>(materials.size());
        for (uint32_t i = 0; i < count; ++i)
        {
            square(2.2f * (static_cast<float>(i) - (0.5f * static_cast<float>(count - 1))), 0.0f, 1.0f, i);
        }
        square(0.0f, -1.5f, 1.2f * static_cast<float>(count), count);
        materials.emplace_back().base_color_texture = texture();
        s.materials = std::move(materials);
        scene::Light light;
        light.type = scene::LightType::Directional;
        light.casts_shadows = true;
        light.intensity = 3.0f;
        s.lights.push_back(light);
        scene::Node lamp;
        lamp.light = 0;
        lamp.local.trs.rotation = { -0.25881904510252074, 0.0, 0.0, 0.9659258262890683 }; // 30 degrees down
        s.scenes[0].nodes.push_back(static_cast<uint32_t>(s.nodes.size()));
        s.nodes.push_back(std::move(lamp));
        return s;
    }

    // Between them the moves change a value alone, a texture transform, a cutoff, a layer and a class.
    scene::Scene test_scene()
    {
        scene::Material glass;
        glass.alpha_mode = scene::AlphaMode::Opaque;
        glass.base_color = { 0.5f, 0.8f, 1.0f, 1.0f };
        glass.roughness = 0.1f;
        glass.transmission.emplace();
        glass.volume.emplace().attenuation_color = { 0.9f, 0.4f, 0.4f };
        glass.volume->attenuation_distance = 0.5f;
        scene::Material coated;
        coated.alpha_mode = scene::AlphaMode::Opaque;
        coated.clearcoat.emplace().texture = texture();
        coated.clearcoat->normal_texture = texture();
        scene::Material cutout;
        cutout.alpha_mode = scene::AlphaMode::Mask;
        cutout.sidedness = scene::Sidedness::Double;
        cutout.base_color_texture = texture();
        // Two maps with one transform at 0 s, which the CPU backend then reads with one footprint, and two after.
        scene::Material sliding;
        sliding.alpha_mode = scene::AlphaMode::Opaque;
        sliding.base_color_texture = texture();
        sliding.emissive_texture = texture();
        sliding.emissive = { 0.5f, 0.5f, 0.5f };
        // What `sliding` is at 0 s, for good.
        const scene::Material still = sliding;
        // Transmits over a base that blends.
        scene::Material veil;
        veil.alpha_mode = scene::AlphaMode::Blend;
        veil.base_color = { 1.0f, 0.6f, 0.3f, 0.5f };
        veil.transmission.emplace();
        scene::Scene s = squares({ glass, coated, cutout, sliding, still, veil });
        // Nothing shows these. The GPU backend compiles its shaders for the layers a scene has, and lavapipe
        // rounds a color differently in a shader without the coat.
        glass.transmission->factor = 1.0f;
        glass.volume->thickness = 0.5f;
        coated.clearcoat->factor = 1.0f;
        s.materials.push_back(glass);
        s.materials.push_back(coated);
        return s;
    }

    std::vector<Move> moves()
    {
        const std::string ext = "extensions/KHR_materials_";
        return {
            { 0, ext + "transmission/transmissionFactor", { -0.5f }, { 1.5f } },
            { 0, ext + "volume/thicknessFactor", { -0.5f }, { 0.5f } },
            { 1, ext + "clearcoat/clearcoatFactor", { 1.0f }, { -1.0f } },
            { 1, "pbrMetallicRoughness/roughnessFactor", { 0.9f }, { 0.2f } },
            { 2, "alphaCutoff", { 0.1f }, { 0.9f } },
            { 2, "pbrMetallicRoughness/baseColorFactor", { 1, 1, 1, 1 }, { 1, 1, 1, 0.6f } },
            { 3,
              "pbrMetallicRoughness/baseColorTexture/extensions/KHR_texture_transform/offset",
              { 0, 0 },
              { 0.5f, 1 } },
            { 5, ext + "transmission/transmissionFactor", { -0.5f }, { 1.0f } },
            { 3, "emissiveFactor", { 0.5f, 0.5f, 0.5f }, { 1.0f, 0.0f, 0.0f } },
        };
    }

    prep::PreparedScene prepared(scene::Scene scene)
    {
        platform::Expected<prep::PreparedScene, std::string> made =
            prep::prepare_scene(std::move(scene), {}, nullptr, nullptr);
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        return std::move(*made);
    }

    // A KHR_texture_transform pointer needs the material to have one.
    scene::Scene with_transform(scene::Scene s)
    {
        s.materials[3].base_color_texture.transform.emplace();
        return s;
    }

    prep::PreparedScene animated_scene()
    {
        scene::Scene s = with_transform(test_scene());
        scene::Animation a;
        for (const Move &move : moves())
        {
            scene::AnimationSampler sampler;
            sampler.components = static_cast<uint32_t>(move.from.size());
            sampler.times = { 0.0, 1.0, 2.0 };
            for (const std::vector<float> &key : { move.from, move.to, move.to })
            {
                sampler.values.insert(sampler.values.end(), key.begin(), key.end());
            }
            a.channels.push_back(fixtures::pointer_channel(
                "/materials/" + std::to_string(move.material) + "/" + move.path,
                static_cast<uint32_t>(a.samplers.size())
            ));
            a.samplers.push_back(std::move(sampler));
        }
        s.animations.push_back(std::move(a));
        return prepared(std::move(s));
    }

    // The file that states the values of `time`.
    prep::PreparedScene static_scene(double time)
    {
        scene::Scene s = with_transform(test_scene());
        for (const Move &move : moves())
        {
            const scene::TargetLookup found = scene::animation_target(
                s, fixtures::pointer_channel("/materials/" + std::to_string(move.material) + "/" + move.path)
            );
            ASSERT_TRUE(found.target.has_value());
            std::array<double, 4> value{};
            for (size_t i = 0; i < move.from.size(); ++i)
            {
                const auto from = static_cast<double>(move.from[i]);
                value.at(i) = from + ((static_cast<double>(move.to[i]) - from) * time);
            }
            scene::set_animated_value(
                s.materials[move.material], found.target->field, std::span(value).first(move.from.size())
            );
        }
        return prepared(std::move(s));
    }

    frame::FrameInput input_of(uint32_t animation, double time, bool textures)
    {
        frame::FrameInput input;
        input.camera.position = { 1.0, 1.0, 9.0 };
        input.camera.yfov = 1.0;
        input.output_width = SIZE * 2;
        input.output_height = SIZE;
        input.animation = animation;
        input.time = time;
        input.headlight = true;
        input.look.shadows = true;
        input.look.textures = textures;
        return input;
    }

    std::vector<uint8_t> static_image(render::Backend &backend, double time, bool textures)
    {
        const prep::PreparedScene scene = static_scene(time);
        upload(backend, scene);
        frame::Runtime runtime(scene);
        frame::FrameDesc frame;
        runtime.update(input_of(scene::NONE, 0.0, textures), frame);
        return bytes_of(backend.render(frame));
    }

    void frames_match_static_files(render::Backend &backend)
    {
        struct Step
        {
            double time;
            bool textures;
        };
        // Textures go off while the scene has moved since the upload, and the values go on moving then. The glass
        // comes and goes.
        const std::vector<Step> steps = { { 0.0, true },   { 0.375, true }, { 0.75, true },   { 0.75, false },
                                          { 0.25, false }, { 0.25, true },  { 0.875, false }, { 0.0, true } };
        std::vector<std::vector<uint8_t>> expected;
        expected.reserve(steps.size());
        for (const Step &step : steps)
        {
            expected.push_back(static_image(backend, step.time, step.textures));
        }
        // They would all match without anything playing.
        ASSERT_TRUE(expected[0] != expected[1] && expected[1] != expected[2] && expected[3] != expected[4]);

        const prep::PreparedScene scene = animated_scene();
        for (int uploads = 0; uploads < 2; ++uploads)
        {
            upload(backend, scene);
            frame::Runtime runtime(scene);
            frame::FrameDesc frame;
            for (size_t i = 0; i < steps.size(); ++i)
            {
                runtime.update(input_of(0, steps[i].time, steps[i].textures), frame);
                if (bytes_of(backend.render(frame)) != expected[i])
                {
                    ASSERT_FAIL("upload " + std::to_string(uploads) + ", step " + std::to_string(i));
                }
            }
            // The runtime marks nothing changed, but the backend starts from the widest form again.
            upload(backend, scene);
            runtime.update(input_of(0, steps.back().time, steps.back().textures), frame);
            ASSERT_FALSE(frame.materials.at(0).changed);
            ASSERT_TRUE(bytes_of(backend.render(frame)) == expected.back());
        }
    }

    // A frame of an empty window draws nothing, but the next one does not mark its values changed again.
    void values_of_an_empty_window_arrive(render::Backend &backend)
    {
        const std::vector<uint8_t> expected = static_image(backend, 0.75, true);
        const prep::PreparedScene scene = animated_scene();
        upload(backend, scene);
        frame::Runtime runtime(scene);
        frame::FrameDesc frame;
        // Its shadow maps are of the wrong moment afterwards.
        runtime.update(input_of(0, 0.0, true), frame);
        backend.render(frame);
        for (const double time : { 0.25, 0.5, 0.75 })
        {
            frame::FrameInput input = input_of(0, time, true);
            input.output_width = 0;
            input.output_height = 0;
            runtime.update(input, frame);
            backend.render(frame);
        }
        runtime.update(input_of(0, 0.75, true), frame);
        ASSERT_FALSE(frame.materials.at(0).changed);
        ASSERT_TRUE(bytes_of(backend.render(frame)) == expected);
    }
} // namespace

TEST(cpu_animated_materials, frames_match_static_files)
{
    platform::ThreadPool pool(2);
    const std::unique_ptr<render::Backend> backend = render_test::cpu_backend(pool);
    frames_match_static_files(*backend);
}

TEST(gpu_animated_materials, frames_match_static_files)
{
    const gpu_test::GpuBackend backend;
    frames_match_static_files(*backend);
}

TEST(cpu_animated_materials, values_of_an_empty_window_arrive)
{
    platform::ThreadPool pool(2);
    const std::unique_ptr<render::Backend> backend = render_test::cpu_backend(pool);
    values_of_an_empty_window_arrive(*backend);
}

TEST(gpu_animated_materials, values_of_an_empty_window_arrive)
{
    const gpu_test::GpuBackend backend;
    values_of_an_empty_window_arrive(*backend);
}
