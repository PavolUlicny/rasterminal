#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/limits.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/environment.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/cpu/cpu_backend.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/image.h"
#include "tests/parity/image_diff.h"
#include "tests/render/gpu_test.h"

#include "rasterminal_render_assets.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The expected pixels repeat the backend's float arithmetic and need IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace
{
    using render::cpu::SharedFn;

    constexpr float YFOV = 1.0f;
    constexpr const char *ISA_VAR = "RASTERMINAL_CPU_ISA";
    constexpr const char *LOSE_VAR = "RASTERMINAL_GPU_LOSE_AFTER";

    // The test binary is single-threaded here, so environment mutation is safe.
    void set_env(const char *name, const char *value)
    {
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 1); // NOLINT(concurrency-mt-unsafe)
#endif
    }

    void unset_env(const char *name)
    {
#ifdef _WIN32
        _putenv_s(name, "");
#else
        unsetenv(name); // NOLINT(concurrency-mt-unsafe)
#endif
    }

    // Restores the variable even after a failed assertion.
    class ScopedEnv
    {
      public:
        explicit ScopedEnv(const char *name) : m_name(name)
        {
            const char *v = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
            m_was_set = v != nullptr;
            m_saved = m_was_set ? v : "";
        }
        ~ScopedEnv()
        {
            if (m_was_set)
            {
                set_env(m_name, m_saved.c_str());
            }
            else
            {
                unset_env(m_name);
            }
        }
        ScopedEnv(const ScopedEnv &) = delete;
        ScopedEnv &operator=(const ScopedEnv &) = delete;
        ScopedEnv(ScopedEnv &&) = delete;
        ScopedEnv &operator=(ScopedEnv &&) = delete;

      private:
        const char *m_name;
        std::string m_saved;
        bool m_was_set = false;
    };

    // Turns +X toward -Z by `radians` about +Y; column-major.
    mat4 rotation_y(float radians)
    {
        mat4 m = mat4::identity();
        m.m[0][0] = std::cos(radians);
        m.m[0][2] = -std::sin(radians);
        m.m[2][0] = std::sin(radians);
        m.m[2][2] = std::cos(radians);
        return m;
    }

    vec3 rotate(const mat4 &m, const vec3 &v)
    {
        return { (m.m[0][0] * v.x) + (m.m[1][0] * v.y) + (m.m[2][0] * v.z),
                 (m.m[0][1] * v.x) + (m.m[1][1] * v.y) + (m.m[2][1] * v.z),
                 (m.m[0][2] * v.x) + (m.m[1][2] * v.y) + (m.m[2][2] * v.z) };
    }

    vec3 rotate_back(const mat4 &m, const vec3 &v)
    {
        return { (m.m[0][0] * v.x) + (m.m[0][1] * v.y) + (m.m[0][2] * v.z),
                 (m.m[1][0] * v.x) + (m.m[1][1] * v.y) + (m.m[1][2] * v.z),
                 (m.m[2][0] * v.x) + (m.m[2][1] * v.y) + (m.m[2][2] * v.z) };
    }

    // A perspective camera turned by `yaw`, with the environment turned by `turn`.
    frame::FrameDesc
    frame_of(uint32_t width, uint32_t height, const frame::Look &look, float yaw = 0.0f, float turn = 0.0f)
    {
        frame::FrameDesc f;
        f.look = look;
        frame::View &v = f.view;
        v.projection = perspective_reverse_z(YFOV, static_cast<float>(width) / static_cast<float>(height), 0.01f);
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.inverse_view = rotation_y(yaw);
        v.view = rotation_y(-yaw);
        v.render_width = width;
        v.render_height = height;
        v.output_width = width;
        v.output_height = height;
        f.environment_rotation = rotation_y(turn);
        return f;
    }

    frame::Look look_of(frame::Background background)
    {
        frame::Look look;
        look.background = background;
        look.background_colors = { vec3{ 0.2f, 0.4f, 0.8f }, vec3{ 0.9f, 0.55f, 0.05f } };
        return look;
    }

    // A smooth radiance over directions, so bilinear reads of it differ little between backends.
    vec3 sky(const vec3 &d)
    {
        return { 1.2f + d.x, 0.8f + (0.6f * d.y), 0.9f + (0.7f * d.z) };
    }

    void put_half(std::vector<uint8_t> &texels, size_t texel, const vec3 &c)
    {
        const std::array<uint16_t, 4> half = { prep::float_to_half(c.x), prep::float_to_half(c.y),
                                               prep::float_to_half(c.z), prep::float_to_half(1.0f) };
        std::memcpy(texels.data() + (texel * 8), half.data(), sizeof(half));
    }

    vec3 get_half(const std::vector<uint8_t> &texels, size_t texel)
    {
        std::array<uint16_t, 4> half{};
        std::memcpy(half.data(), texels.data() + (texel * 8), sizeof(half));
        return { prep::half_to_float(half[0]), prep::half_to_float(half[1]), prep::half_to_float(half[2]) };
    }

    // The equirect texel center's direction, the inverse of prep::equirect_uv.
    vec3 equirect_direction(uint32_t width, uint32_t height, uint32_t x, uint32_t y)
    {
        constexpr float pi = std::numbers::pi_v<float>;
        const float theta = pi * (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        const float phi = 2.0f * pi * (((static_cast<float>(x) + 0.5f) / static_cast<float>(width)) - 0.5f);
        return { std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi) };
    }

    prep::Environment equirect_environment(float intensity)
    {
        constexpr uint32_t width = 64;
        constexpr uint32_t height = 32;
        prep::Environment env;
        env.intensity = intensity;
        env.background.format = prep::TexelFormat::RGBA16F;
        env.background.linear = true;
        env.background.levels.push_back({ width, height, 0 });
        env.background.texels.resize(size_t{ width } * height * 8);
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                put_half(
                    env.background.texels, (size_t{ y } * width) + x, sky(equirect_direction(width, height, x, y))
                );
            }
        }
        return env;
    }

    // An EXT_lights_image_based environment: specular level 0 only, no background.
    prep::Environment cube_environment(float intensity)
    {
        constexpr uint32_t size = 16;
        prep::Environment env;
        env.intensity = intensity;
        env.specular.format = prep::TexelFormat::RGBA16F;
        env.specular.layers = 6;
        env.specular.linear = true;
        env.specular.levels.push_back({ size, size, 0 });
        env.specular.texels.resize(size_t{ size } * size * 6 * 8);
        for (uint32_t face = 0; face < 6; ++face)
        {
            for (uint32_t y = 0; y < size; ++y)
            {
                for (uint32_t x = 0; x < size; ++x)
                {
                    put_half(
                        env.specular.texels, (((size_t{ face } * size) + y) * size) + x,
                        sky(prep::cube_texel_direction(size, face, x, y))
                    );
                }
            }
        }
        return env;
    }

    prep::PreparedScene environments_scene()
    {
        prep::PreparedScene scene;
        scene.environments.push_back(equirect_environment(0.5f));
        scene.environments.push_back(cube_environment(2.0f));
        return scene;
    }

    // Rows packed tightly, whatever the image's stride.
    std::vector<uint8_t> bytes_of(const render::Image &image)
    {
        std::vector<uint8_t> out(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            std::memcpy(out.data() + (size_t{ y } * image.width * 4), image.row(y), size_t{ image.width } * 4);
        }
        return out;
    }

    std::unique_ptr<render::Backend> cpu_backend(platform::ThreadPool &pool)
    {
        platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::create_cpu_backend(pool, render::CpuOptions{});
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        return std::move(*made);
    }

    void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        backend.upload(scene, progress);
        const platform::Progress::Snapshot s = progress.snapshot();
        ASSERT_TRUE(std::string_view(s.stage) == "upload");
        ASSERT_EQ(s.done, uint64_t{ 1 });
        ASSERT_EQ(s.total, uint64_t{ 1 });
    }

    // The shared math of the level the CPU backend runs.
    class SharedMath
    {
      public:
        SharedMath() : m_kernels(*render::cpu::select_kernels(render::CpuIsa::Best)) {}

        [[nodiscard]] float one(SharedFn fn, float x) const
        {
            float out = 0.0f;
            render::cpu::SharedArrays a;
            a.in[0] = &x;
            a.out[0] = &out;
            a.count = 1;
            m_kernels->shared_scalar(fn, a);
            return out;
        }

        [[nodiscard]] vec3 three(SharedFn fn, const vec3 &c) const
        {
            vec3 out;
            render::cpu::SharedArrays a;
            a.in = { &c.x, &c.y, &c.z };
            a.out = { &out.x, &out.y, &out.z };
            a.count = 1;
            m_kernels->shared_scalar(fn, a);
            return out;
        }

        // encode_unorm8 of shared/background.slang.
        [[nodiscard]] uint8_t code(float display) const
        {
            const float saturated = std::min(std::max(display, 0.0f), 1.0f);
            return static_cast<uint8_t>(std::floor((one(SharedFn::SrgbEncode, saturated) * 255.0f) + 0.5f));
        }

        // encode_unorm8_dithered of shared/background.slang with an 8-bit noise texel.
        [[nodiscard]] uint8_t dithered(float display, uint8_t texel) const
        {
            const float noise = texel;
            float out = 0.0f;
            render::cpu::SharedArrays a;
            a.in[0] = &display;
            a.in[1] = &noise;
            a.out[0] = &out;
            a.count = 1;
            m_kernels->shared_scalar(SharedFn::EncodeUnorm8Dithered, a);
            return static_cast<uint8_t>(out);
        }

        [[nodiscard]] std::array<uint8_t, 4> opaque(const vec3 &display) const
        {
            return { code(display.x), code(display.y), code(display.z), 255 };
        }

        [[nodiscard]] vec3 decode(const vec3 &srgb) const
        {
            return { one(SharedFn::SrgbDecode, srgb.x), one(SharedFn::SrgbDecode, srgb.y),
                     one(SharedFn::SrgbDecode, srgb.z) };
        }

      private:
        const render::cpu::Kernels *m_kernels;
    };

    std::array<uint8_t, 4> pixel(const render::Image &image, uint32_t x, uint32_t y)
    {
        const uint8_t *p = image.row(y) + (size_t{ x } * 4);
        return { p[0], p[1], p[2], p[3] };
    }

    constexpr uint32_t NOISE_SIZE = 64;

    // Channel c of the blue-noise texel the output pixel (x, y) takes.
    uint8_t noise_at(uint32_t x, uint32_t y, size_t c)
    {
        const size_t texel = (size_t{ y % NOISE_SIZE } * NOISE_SIZE) + (x % NOISE_SIZE);
        return assets::blue_noise_rgba[(texel * 4) + c];
    }

    SharedFn shared_tonemap(frame::ToneMapper mapper)
    {
        switch (mapper)
        {
        case frame::ToneMapper::KhronosNeutral:
            return SharedFn::TonemapKhronosNeutral;
        case frame::ToneMapper::Agx:
            return SharedFn::TonemapAgx;
        case frame::ToneMapper::Aces:
            return SharedFn::TonemapAces;
        case frame::ToneMapper::None:
            break;
        }
        return SharedFn::TonemapNone;
    }

    // Every background the two backends must agree on, with whether the bytes must be identical.
    struct Case
    {
        const char *name;
        frame::Look look;
        bool exact;
    };

    std::vector<Case> cases()
    {
        std::vector<Case> out;
        out.push_back({ "color", look_of(frame::Background::Color), true });
        out.push_back({ "gradient", look_of(frame::Background::Gradient), true });
        frame::Look transparent = look_of(frame::Background::Environment);
        transparent.transparent_background = true;
        out.push_back({ "transparent", transparent, true });
        frame::Look missing = look_of(frame::Background::Environment);
        missing.environment = 7;
        out.push_back({ "missing environment", missing, true });
        // Dithered codes sit on boundaries that the backends' sRGB encodes may round apart.
        frame::Look dithered = look_of(frame::Background::Gradient);
        dithered.dither = true;
        out.push_back({ "dithered gradient", dithered, false });
        // AgX lifts black, so empty pixels get an alpha between 0 and 255 to keep.
        frame::Look lifted = look_of(frame::Background::Environment);
        lifted.transparent_background = true;
        lifted.tone_mapper = frame::ToneMapper::Agx;
        lifted.dither = true;
        out.push_back({ "dithered transparent", lifted, false });
        for (const frame::ToneMapper mapper : { frame::ToneMapper::KhronosNeutral, frame::ToneMapper::Agx,
                                                frame::ToneMapper::Aces, frame::ToneMapper::None })
        {
            for (const uint32_t environment : { 0u, 1u })
            {
                frame::Look look = look_of(frame::Background::Environment);
                look.environment = environment;
                look.tone_mapper = mapper;
                look.exposure = 0.5f;
                look.environment_intensity = 1.5f;
                out.push_back({ environment == 0 ? "equirect" : "cube", look, false });
            }
        }
        return out;
    }
} // namespace

TEST(backends, cpu_background_modes)
{
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> backend = cpu_backend(pool);
    const prep::PreparedScene scene = environments_scene();
    upload(*backend, scene);
    const SharedMath shared;
    constexpr uint32_t width = 37;
    constexpr uint32_t height = 23;

    const frame::Look color = look_of(frame::Background::Color);
    const render::Image &solid = backend->render(frame_of(width, height, color));
    ASSERT_EQ(solid.width, width);
    ASSERT_EQ(solid.height, height);
    ASSERT_FALSE(solid.has_alpha);
    const std::array<uint8_t, 4> expected_solid = shared.opaque(shared.decode(color.background_colors[0]));
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            ASSERT_TRUE(pixel(solid, x, y) == expected_solid);
        }
    }

    // Mixed in sRGB at each row's center, then decoded: the shared gradient's arithmetic.
    const frame::Look gradient = look_of(frame::Background::Gradient);
    const render::Image &ramp = backend->render(frame_of(width, height, gradient));
    const vec3 &top = gradient.background_colors[0];
    const vec3 &bottom = gradient.background_colors[1];
    for (uint32_t y = 0; y < height; ++y)
    {
        const float t = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        const vec3 mixed = { top.x + ((bottom.x - top.x) * t), top.y + ((bottom.y - top.y) * t),
                             top.z + ((bottom.z - top.z) * t) };
        const std::array<uint8_t, 4> expected = shared.opaque(shared.decode(mixed));
        for (uint32_t x = 0; x < width; ++x)
        {
            ASSERT_TRUE(pixel(ramp, x, y) == expected);
        }
    }
    ASSERT_FALSE(pixel(ramp, 0, 0) == pixel(ramp, 0, height - 1));

    frame::Look transparent = look_of(frame::Background::Environment);
    transparent.transparent_background = true;
    const render::Image &clear = backend->render(frame_of(width, height, transparent));
    ASSERT_TRUE(clear.has_alpha);
    for (uint32_t y = 0; y < height; ++y)
    {
        for (uint32_t x = 0; x < width; ++x)
        {
            ASSERT_TRUE((pixel(clear, x, y) == std::array<uint8_t, 4>{ 0, 0, 0, 0 }));
        }
    }

    // The environment against a direct sample of the same texels along a ray derived here from
    // the camera, both rotations and the pixel center. Both intensities and the exposure scale
    // the radiance. One step of difference allows for the backend's own ray arithmetic.
    const float yaw = 0.4f;
    const float turn = -1.1f;
    for (const uint32_t index : { 0u, 1u })
    {
        const prep::Environment &env = scene.environments[index];
        prep::Equirect equirect;
        prep::FloatCube cube;
        if (index == 0)
        {
            equirect.width = env.background.levels[0].width;
            equirect.height = env.background.levels[0].height;
            for (size_t i = 0; i < size_t{ equirect.width } * equirect.height; ++i)
            {
                equirect.texels.push_back(get_half(env.background.texels, i));
            }
        }
        else
        {
            cube.size = env.specular.levels[0].width;
            cube.levels.emplace_back();
            for (size_t i = 0; i < size_t{ cube.size } * cube.size * 6; ++i)
            {
                cube.levels[0].push_back(get_half(env.specular.texels, i));
            }
        }
        for (const frame::ToneMapper mapper : { frame::ToneMapper::KhronosNeutral, frame::ToneMapper::None })
        {
            frame::Look look = look_of(frame::Background::Environment);
            look.environment = index;
            look.tone_mapper = mapper;
            look.exposure = 1.0f;
            look.environment_intensity = 1.5f;
            const frame::FrameDesc frame = frame_of(width, height, look, yaw, turn);
            const render::Image &image = backend->render(frame);
            ASSERT_FALSE(image.has_alpha);
            const float scale = 2.0f * 1.5f * env.intensity;
            const float f = 1.0f / std::tan(YFOV * 0.5f);
            const float aspect = static_cast<float>(width) / static_cast<float>(height);
            for (uint32_t y = 0; y < height; y += 3)
            {
                for (uint32_t x = 0; x < width; x += 4)
                {
                    const float nx = ((2.0f * (static_cast<float>(x) + 0.5f)) / static_cast<float>(width)) - 1.0f;
                    const float ny = 1.0f - ((2.0f * (static_cast<float>(y) + 0.5f)) / static_cast<float>(height));
                    const vec3 camera = { nx * aspect / f, ny / f, -1.0f };
                    const vec3 d =
                        normalize(rotate_back(frame.environment_rotation, rotate(frame.view.inverse_view, camera)));
                    const vec3 radiance = index == 0 ? prep::sample_equirect(equirect, prep::equirect_uv(d))
                                                     : prep::sample_cube(cube, 0, d);
                    const vec3 mapped = shared.three(shared_tonemap(mapper), radiance * scale);
                    const std::array<uint8_t, 4> expected = shared.opaque(mapped);
                    const std::array<uint8_t, 4> got = pixel(image, x, y);
                    for (size_t c = 0; c < 3; ++c)
                    {
                        ASSERT_NEAR(got[c], expected[c], 1);
                    }
                    ASSERT_EQ(got[3], uint8_t{ 255 });
                }
            }
        }
    }

    // Without a scene, or with an index past the scene's environments, the radiance is zero.
    frame::Look missing = look_of(frame::Background::Environment);
    missing.environment = 9;
    missing.tone_mapper = frame::ToneMapper::None;
    const render::Image &black = backend->render(frame_of(width, height, missing));
    ASSERT_TRUE((pixel(black, 5, 5) == std::array<uint8_t, 4>{ 0, 0, 0, 255 }));

    frame::FrameDesc supersampled = frame_of(width, height, color);
    supersampled.view.supersample = 2;
    bool rejected = false;
    try
    {
        (void)backend->render(supersampled);
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    ASSERT_TRUE(rejected);
}

namespace
{
    // A triangle with every stream preparation fills, deformed by a morph target, a joint set,
    // both or neither.
    prep::PreparedPrimitive full_primitive(bool morphed, bool skinned)
    {
        prep::PreparedPrimitive p;
        p.positions = { { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 } };
        p.vertex_count = 3;
        p.normals.assign(3, { 0, 0, 1 });
        p.tangents.assign(3, { 1, 0, 0, 1 });
        p.uvs = { { { 0, 0 }, { 1, 0 }, { 0, 1 } } };
        p.colors.assign(3, {});
        p.indices = { 0, 1, 2 };
        p.edge_masks = { 0x3F };
        p.bounds.radius = 1.0f;
        p.material = 1;
        p.variant_materials = { 0 };
        p.source_primitive = 2;
        if (morphed)
        {
            p.targets.emplace_back();
            p.targets[0].shapes.emplace_back();
            p.targets[0].shapes[0].positions.assign(3, { 0, 0, 1 });
        }
        if (skinned)
        {
            p.joints.emplace_back();
            p.joints[0].joints.assign(3, { 0, 0, 0, 0 });
            p.joints[0].weights.assign(3, { 1, 0, 0, 0 });
        }
        return p;
    }

    // Every array an upload may copy, filled.
    prep::PreparedScene uploaded_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.emplace_back();
        scene.meshes[0].primitives = { full_primitive(false, false), full_primitive(true, false),
                                       full_primitive(false, true), full_primitive(true, true) };
        scene.meshes[0].morph_weights = { 0.5f };
        scene.materials.resize(2);
        scene.layer_table = { 1, 2, 3 };
        scene.images.resize(1);
        scene.images[0].texels.assign(64, 1);
        scene.samplers.resize(1);
        scene.textures.resize(1);
        scene.environments.resize(1);
        scene.environments[0].specular.levels.push_back({ 1, 1, 0 });
        scene.environments[0].specular.texels.assign(48, 1);
        scene.environments[0].background.levels.push_back({ 2, 1, 0 });
        scene.environments[0].background.texels.assign(16, 1);
        scene.environments[0].intensity = 2.0f;
        scene.brdf_table = prep::brdf_table(nullptr);
        scene.metadata.nodes.resize(1);
        scene.notes = { "note" };
        return scene;
    }

    // A released scene has lost what an upload reads, so a backend must refuse it.
    bool upload_refused(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        try
        {
            backend.upload(scene, progress);
        }
        catch (const std::logic_error &)
        {
            return true;
        }
        return false;
    }
} // namespace

// The GPU backend copies everything it renders from, so the scene keeps only what frame reads
// every frame. Capacity, not size: a cleared vector that keeps its buffer frees nothing.
TEST(backends, gpu_release_keeps_what_frame_reads)
{
    const gpu_test::GpuBackend gpu;
    prep::PreparedScene scene = uploaded_scene();

    gpu->release_uploaded(scene);

    const std::vector<prep::PreparedPrimitive> &primitives = scene.meshes[0].primitives;
    for (size_t i = 0; i < primitives.size(); ++i)
    {
        const prep::PreparedPrimitive &p = primitives[i];
        // Frame deforms the positions, normals and tangents of primitives with targets or joints.
        const size_t deformed = i == 0 ? 0 : 3;
        ASSERT_EQ(p.vertex_count, size_t{ 3 });
        ASSERT_EQ(p.positions.capacity(), deformed);
        ASSERT_EQ(p.normals.capacity(), deformed);
        ASSERT_EQ(p.tangents.capacity(), deformed);
        ASSERT_EQ(p.uvs.capacity(), size_t{ 0 });
        ASSERT_EQ(p.colors.capacity(), size_t{ 0 });
        ASSERT_EQ(p.indices.capacity(), size_t{ 0 });
        ASSERT_EQ(p.edge_masks.capacity(), size_t{ 0 });
        ASSERT_EQ(p.targets.size(), i % 2 == 1 ? size_t{ 1 } : size_t{ 0 });
        ASSERT_EQ(p.joints.size(), i >= 2 ? size_t{ 1 } : size_t{ 0 });
        ASSERT_NEAR(p.bounds.radius, 1.0, 0.0);
        ASSERT_EQ(p.material, 1u);
        ASSERT_EQ(p.variant_materials.size(), size_t{ 1 });
        ASSERT_EQ(p.source_primitive, 2u);
    }
    ASSERT_EQ(scene.meshes[0].morph_weights.size(), size_t{ 1 });
    ASSERT_EQ(scene.materials.size(), size_t{ 2 });
    ASSERT_EQ(scene.layer_table.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.images.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.samplers.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.textures.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.environments.size(), size_t{ 1 });
    ASSERT_EQ(scene.environments[0].specular.texels.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.environments[0].background.texels.capacity(), size_t{ 0 });
    // Which environment has a background, and its intensity, stay for frame and the background.
    ASSERT_EQ(scene.environments[0].background.levels.size(), size_t{ 1 });
    ASSERT_NEAR(scene.environments[0].intensity, 2.0, 0.0);
    ASSERT_TRUE(scene.brdf_table == nullptr);
    ASSERT_EQ(scene.metadata.nodes.size(), size_t{ 1 });
    ASSERT_EQ(scene.notes.size(), size_t{ 1 });
    ASSERT_TRUE(upload_refused(*gpu, scene));
}

// The CPU backend renders from the scene in place, so only the specular cubes it converted at
// upload go.
TEST(backends, cpu_release_keeps_what_the_cpu_backend_renders_from)
{
    platform::ThreadPool pool(2);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    prep::PreparedScene scene = uploaded_scene();
    const prep::PreparedScene before = uploaded_scene();

    cpu->release_uploaded(scene);

    const std::vector<prep::PreparedPrimitive> &primitives = scene.meshes[0].primitives;
    for (size_t i = 0; i < primitives.size(); ++i)
    {
        const prep::PreparedPrimitive &p = primitives[i];
        const prep::PreparedPrimitive &q = before.meshes[0].primitives[i];
        ASSERT_EQ(p.positions.size(), q.positions.size());
        ASSERT_EQ(p.normals.size(), q.normals.size());
        ASSERT_EQ(p.tangents.size(), q.tangents.size());
        ASSERT_EQ(p.uvs.size(), q.uvs.size());
        ASSERT_EQ(p.colors.size(), q.colors.size());
        ASSERT_EQ(p.indices.size(), q.indices.size());
    }
    ASSERT_EQ(scene.layer_table.size(), before.layer_table.size());
    ASSERT_EQ(scene.images[0].texels.size(), before.images[0].texels.size());
    ASSERT_EQ(scene.samplers.size(), size_t{ 1 });
    ASSERT_EQ(scene.textures.size(), size_t{ 1 });
    ASSERT_EQ(scene.environments[0].specular.texels.capacity(), size_t{ 0 });
    ASSERT_EQ(scene.environments[0].specular.levels.size(), size_t{ 1 });
    ASSERT_EQ(scene.environments[0].background.texels.size(), size_t{ 16 });
    ASSERT_TRUE(scene.brdf_table != nullptr);
    ASSERT_TRUE(upload_refused(*cpu, scene));
}

namespace
{
    // Each code is the shared dithered encode of the flat color with the texel under the pixel,
    // so the codes repeat every 64 pixels and stay within a step of the undithered code, and over
    // one period they average to the unrounded 255 encoded. The color's fractions (1/4, 3/4 and
    // 1/2 of a step) put every texel half a noise step from a code boundary, which the backends'
    // sRGB encodes cannot cross.
    void expect_flat_dither(render::Backend &backend)
    {
        // The CPU backend renders from the scene in place.
        const prep::PreparedScene scene = environments_scene();
        upload(backend, scene);
        const SharedMath shared;
        // Past two periods each way, with a partial run at the right edge.
        constexpr uint32_t width = 150;
        constexpr uint32_t height = 140;
        frame::Look look = look_of(frame::Background::Color);
        look.background_colors[0] = vec3{ 100.25f, 37.75f, 200.5f } / 255.0f;
        look.dither = true;
        const render::Image &image = backend.render(frame_of(width, height, look));
        ASSERT_FALSE(image.has_alpha);
        const vec3 display = shared.decode(look.background_colors[0]);
        const std::array<float, 3> channels = { display.x, display.y, display.z };
        const std::array<uint8_t, 4> plain = shared.opaque(display);
        std::array<double, 3> sums{};
        for (uint32_t y = 0; y < height; ++y)
        {
            for (uint32_t x = 0; x < width; ++x)
            {
                const std::array<uint8_t, 4> got = pixel(image, x, y);
                ASSERT_EQ(static_cast<int>(got[3]), 255);
                for (size_t c = 0; c < 3; ++c)
                {
                    ASSERT_EQ(
                        static_cast<int>(got[c]), static_cast<int>(shared.dithered(channels[c], noise_at(x, y, c)))
                    );
                    ASSERT_TRUE(std::abs(static_cast<int>(got[c]) - static_cast<int>(plain[c])) <= 1);
                    if (x < NOISE_SIZE && y < NOISE_SIZE)
                    {
                        sums[c] += got[c];
                    }
                }
                if (x >= NOISE_SIZE)
                {
                    ASSERT_TRUE(got == pixel(image, x - NOISE_SIZE, y));
                }
                if (y >= NOISE_SIZE)
                {
                    ASSERT_TRUE(got == pixel(image, x, y - NOISE_SIZE));
                }
            }
        }
        // Each channel holds every byte 16 times, so the mean misses by at most 1/512.
        for (size_t c = 0; c < 3; ++c)
        {
            const double mean = sums[c] / double{ NOISE_SIZE * NOISE_SIZE };
            const double unrounded = 255.0 * static_cast<double>(shared.one(SharedFn::SrgbEncode, channels[c]));
            ASSERT_NEAR(mean, unrounded, 1.0 / 256.0);
        }
    }

    // `dithered` against `plain`: every alpha equal, every color code within one step. Returns
    // whether any code moved.
    bool expect_dither_of(const std::vector<uint8_t> &plain, const std::vector<uint8_t> &dithered, const char *what)
    {
        ASSERT_EQ(plain.size(), dithered.size());
        bool moved = false;
        for (size_t i = 0; i < plain.size(); ++i)
        {
            const int difference = static_cast<int>(dithered[i]) - static_cast<int>(plain[i]);
            if (i % 4 == 3 ? difference != 0 : std::abs(difference) > 1)
            {
                ASSERT_FAIL(
                    std::string(what) + ": byte " + std::to_string(i) + " moved by " + std::to_string(difference)
                );
            }
            moved = moved || difference != 0;
        }
        return moved;
    }

    // Turning dithering off again gives the undithered bytes, alpha never moves, and the gradient,
    // whose values fall between codes, does move. The solid color's sRGB values are whole codes,
    // which noise below one step leaves exact.
    void expect_dither_toggles(render::Backend &backend)
    {
        // The CPU backend renders from the scene in place.
        const prep::PreparedScene scene = environments_scene();
        upload(backend, scene);
        for (const Case &c : cases())
        {
            frame::Look look = c.look;
            look.dither = false;
            const frame::FrameDesc plain_frame = frame_of(203, 117, look, 0.3f, 0.2f);
            const std::vector<uint8_t> plain = bytes_of(backend.render(plain_frame));
            look.dither = true;
            const std::vector<uint8_t> dithered = bytes_of(backend.render(frame_of(203, 117, look, 0.3f, 0.2f)));
            const bool moved = expect_dither_of(plain, dithered, c.name);
            if (look.background == frame::Background::Gradient && !moved)
            {
                ASSERT_FAIL(std::string(c.name) + ": dithering changed nothing");
            }
            ASSERT_TRUE(bytes_of(backend.render(plain_frame)) == plain);
        }
    }
} // namespace

// The asset is the 64 by 64 RGBA texels of Peters' LDR_RGBA_0, whose every channel holds each
// byte value exactly 16 times; a truncated or reordered copy breaks one of the counts.
TEST(backends, blue_noise_asset)
{
    ASSERT_EQ(std::size(assets::blue_noise_rgba), size_t{ NOISE_SIZE } * NOISE_SIZE * 4);
    for (size_t c = 0; c < 4; ++c)
    {
        std::array<int, 256> counts{};
        for (uint32_t y = 0; y < NOISE_SIZE; ++y)
        {
            for (uint32_t x = 0; x < NOISE_SIZE; ++x)
            {
                ++counts[noise_at(x, y, c)];
            }
        }
        ASSERT_TRUE(std::ranges::all_of(counts, [](int n) { return n == 16; }));
    }
    // The PNG's first texel, in its channel order.
    ASSERT_TRUE(
        (std::array<uint8_t, 4>{ noise_at(0, 0, 0), noise_at(0, 0, 1), noise_at(0, 0, 2), noise_at(0, 0, 3) } ==
         std::array<uint8_t, 4>{ 94, 219, 134, 96 })
    );
}

TEST(backends, cpu_dither_flat_color)
{
    platform::ThreadPool pool(4);
    expect_flat_dither(*cpu_backend(pool));
}

TEST(backends, cpu_dither_toggles)
{
    platform::ThreadPool pool(4);
    expect_dither_toggles(*cpu_backend(pool));
}

TEST(backends, gpu_dither_flat_color)
{
    const gpu_test::GpuBackend gpu;
    expect_flat_dither(*gpu);
}

TEST(backends, gpu_dither_toggles)
{
    const gpu_test::GpuBackend gpu;
    expect_dither_toggles(*gpu);
}

TEST(backends, cpu_threads_identical)
{
    const prep::PreparedScene scene = environments_scene();
    std::vector<std::vector<std::vector<uint8_t>>> runs;
    for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> backend = cpu_backend(pool);
        upload(*backend, scene);
        std::vector<std::vector<uint8_t>> images;
        for (const Case &c : cases())
        {
            // Tall enough that 16 workers each take several ranges.
            images.push_back(bytes_of(backend->render(frame_of(301, 197, c.look, 0.3f, 0.2f))));
        }
        runs.push_back(std::move(images));
    }
    ASSERT_TRUE(runs[0] == runs[1]);
    ASSERT_TRUE(runs[0] == runs[2]);
}

TEST(backends, gpu_matches_cpu)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const prep::PreparedScene scene = environments_scene();
    upload(*gpu, scene);
    upload(*cpu, scene);
    // Odd sizes leave partial 8 by 8 groups on the GPU and partial 8-pixel runs on the CPU; the
    // height gives the gradient many distinct rows.
    constexpr uint32_t width = 203;
    constexpr uint32_t height = 517;
    for (const Case &c : cases())
    {
        const frame::FrameDesc frame = frame_of(width, height, c.look, 0.7f, 2.0f);
        const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(frame));
        const render::Image &gpu_image = gpu->render(frame);
        ASSERT_EQ(gpu_image.width, width);
        ASSERT_EQ(gpu_image.height, height);
        ASSERT_EQ(gpu_image.has_alpha, c.look.transparent_background);
        const std::vector<uint8_t> on_gpu = bytes_of(gpu_image);
        if (c.exact)
        {
            if (on_cpu != on_gpu)
            {
                ASSERT_FAIL(std::string(c.name) + ": GPU bytes differ from the CPU's");
            }
            continue;
        }
        const parity::DiffStats stats =
            parity::compare({ width, height, on_cpu.data() }, { width, height, on_gpu.data() }, nullptr);
        if (!parity::within(stats, parity::PARITY_LIMITS))
        {
            ASSERT_FAIL(
                std::string(c.name) + ": mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) +
                ", share " + std::to_string(stats.share)
            );
        }
    }
}

TEST(backends, gpu_grows_its_targets)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const frame::Look gradient = look_of(frame::Background::Gradient);
    for (const std::array<uint32_t, 2> size : { std::array<uint32_t, 2>{ 16, 9 }, std::array<uint32_t, 2>{ 300, 211 },
                                                std::array<uint32_t, 2>{ 16, 9 }, std::array<uint32_t, 2>{ 40, 300 } })
    {
        const frame::FrameDesc frame = frame_of(size[0], size[1], gradient);
        const std::vector<uint8_t> expected = bytes_of(cpu->render(frame));
        const render::Image &image = gpu->render(frame);
        ASSERT_EQ(image.width, size[0]);
        ASSERT_EQ(image.height, size[1]);
        ASSERT_TRUE(image.stride >= size_t{ size[0] } * 4);
        ASSERT_TRUE(bytes_of(image) == expected);
    }
}

TEST(backends, release_targets_returns_the_memory)
{
    const gpu_test::GpuBackend gpu;
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const frame::Look gradient = look_of(frame::Background::Gradient);
    const uint64_t budget = gpu->limits().target_budget;
    (void)gpu->render(frame_of(512, 256, gradient));
    (void)cpu->render(frame_of(512, 256, gradient));
    ASSERT_TRUE(gpu->limits().target_budget < budget);
    gpu->release_targets();
    cpu->release_targets();
    ASSERT_EQ(gpu->limits().target_budget, budget);
    const frame::FrameDesc frame = frame_of(40, 30, gradient);
    const std::vector<uint8_t> expected = bytes_of(cpu->render(frame));
    ASSERT_TRUE(bytes_of(gpu->render(frame)) == expected);
    ASSERT_EQ(budget - gpu->limits().target_budget, uint64_t{ 40 } * 30 * 28);
}

TEST(backends, cpu_isa_env_rejected)
{
    const ScopedEnv restore(ISA_VAR);
    set_env(ISA_VAR, "bogus");
    platform::ThreadPool pool(1);
    const platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
        render::create_cpu_backend(pool, render::CpuOptions{});
    ASSERT_FALSE(made.has_value());
    ASSERT_TRUE(made.error().find("RASTERMINAL_CPU_ISA=bogus") != std::string::npos);
}

TEST(backends, gpu_lose_after_env_rejected)
{
    const ScopedEnv restore(LOSE_VAR);
    for (const char *value : { "x", "-1", "2x", " 2", "99999999999999999999999" })
    {
        set_env(LOSE_VAR, value);
        const auto made = render::create_gpu_backend(render::GpuOptions{});
        ASSERT_FALSE(made.has_value());
        // A build without the GPU backend has nothing to lose, so it does not read the hook.
        if (made.error().message.starts_with("this build has no GPU backend"))
        {
            gpu_test::no_gpu(made.error().message);
        }
        ASSERT_TRUE(made.error().message == std::string(LOSE_VAR) + "=" + value + " is not a whole number");
    }
}

TEST(backends, gpu_device_hooks_rejected)
{
    const std::pair<const char *, const char *> bad[] = {
        { "RASTERMINAL_GPU_HIDE_METAL", "2" },
        { "RASTERMINAL_GPU_METAL_RESIDENCY", "yes" },
        { "RASTERMINAL_GPU_VULKAN_RENDER_PASSES", "yes" },
    };
    for (const auto &[name, value] : bad)
    {
        const ScopedEnv restore(name);
        set_env(name, value);
        const auto made = render::create_gpu_backend(render::GpuOptions{});
        ASSERT_FALSE(made.has_value());
        // A build without the GPU backend lists no device, so it does not read the hooks.
        if (made.error().message.starts_with("this build has no GPU backend"))
        {
            gpu_test::no_gpu(made.error().message);
        }
        ASSERT_TRUE(made.error().message.starts_with(std::string(name) + "=" + value + " is not "));
    }
}

// A loss is final: the backend throws it from every later call that would touch the device, and
// still tears down cleanly (gpu_test::GpuBackend fails on validation messages from teardown).
TEST(backends, gpu_lost_by_the_hook)
{
    const ScopedEnv restore(LOSE_VAR);
    set_env(LOSE_VAR, "2");
    const gpu_test::GpuBackend gpu;
    const prep::PreparedScene scene;
    platform::Progress progress;
    gpu->upload(scene, progress);
    const frame::FrameDesc frame = frame_of(8, 8, look_of(frame::Background::Gradient));
    (void)gpu->render(frame);
    (void)gpu->render(frame);
    const auto lost = [](const auto &call)
    {
        try
        {
            call();
        }
        catch (const render::DeviceLost &)
        {
            return true;
        }
        return false;
    };
    ASSERT_TRUE(lost([&] { (void)gpu->render(frame); }));
    ASSERT_TRUE(lost([&] { (void)gpu->render(frame); }));
    ASSERT_TRUE(lost([&] { gpu->upload(scene, progress); }));
    ASSERT_TRUE(lost([&] { (void)gpu->id_at(1, 1); }));
    ASSERT_TRUE(lost([&] { (void)gpu->depth_at(1, 1); }));
    ASSERT_TRUE(gpu->info().kind == render::BackendKind::Gpu);
}

// Half the physical memory, but no more than a 32-bit process can hold beside its code and stacks.
TEST(backends, cpu_memory_budget)
{
    constexpr uint64_t gib = uint64_t{ 1 } << 30U;
    ASSERT_EQ(render::cpu::memory_budget(16 * gib, 8), 8 * gib);
    ASSERT_EQ(render::cpu::memory_budget(16 * gib, 4), gib);
    ASSERT_EQ(render::cpu::memory_budget(gib, 4), gib / 2);
    // Unreported memory counts as 8 GiB.
    ASSERT_EQ(render::cpu::memory_budget(0, 8), 4 * gib);
    ASSERT_EQ(render::cpu::memory_budget(0, 4), gib);
}

TEST(backends, limits_and_info)
{
    platform::ThreadPool pool(3);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    const render::Limits cpu_limits = cpu->limits();
    ASSERT_EQ(cpu_limits.max_dimension, 16384u);
    const uint64_t memory = platform::memory_limit();
    ASSERT_TRUE(memory > 0);
    ASSERT_EQ(cpu_limits.target_budget, render::cpu::memory_budget(memory));
    ASSERT_EQ(cpu_limits.target_bytes_per_pixel, 9u);
    const render::Info cpu_info = cpu->info();
    ASSERT_TRUE(cpu_info.kind == render::BackendKind::Cpu);
    const render::cpu::Kernels *kernels = *render::cpu::select_kernels(render::CpuIsa::Best);
    ASSERT_TRUE(cpu_info.device == render::cpu::level_name(kernels->level));
    ASSERT_EQ(cpu_info.threads, 3u);
    (void)cpu->render(frame_of(8, 8, look_of(frame::Background::Color)));
    ASSERT_FALSE(cpu->id_at(1, 1).has_value());
    ASSERT_TRUE(std::isinf(cpu->depth_at(1, 1)));
    ASSERT_TRUE(cpu->stats().render_ms >= 0.0);
    ASSERT_EQ(cpu->stats().readback_ms, 0.0);

    const gpu_test::GpuBackend gpu;
    const render::Info gpu_info = gpu->info();
    ASSERT_TRUE(gpu_info.kind == render::BackendKind::Gpu);
    ASSERT_FALSE(gpu_info.device.empty());
    ASSERT_EQ(gpu_info.threads, 0u);
    const render::Limits before = gpu->limits();
    ASSERT_TRUE(before.max_dimension >= 4096);
    ASSERT_TRUE(before.target_budget > 0);
    ASSERT_EQ(before.target_bytes_per_pixel, 28u);
    // The budget shrinks by exactly what the targets of a frame take.
    (void)gpu->render(frame_of(512, 256, look_of(frame::Background::Color)));
    const render::Limits after = gpu->limits();
    ASSERT_EQ(before.target_budget - after.target_budget, uint64_t{ 512 } * 256 * 28);
    ASSERT_FALSE(gpu->id_at(1, 1).has_value());
    ASSERT_TRUE(std::isinf(gpu->depth_at(1, 1)));
    ASSERT_TRUE(gpu->stats().render_ms > 0.0);
    for (const render::PassTime &t : gpu->stats().passes)
    {
        ASSERT_TRUE(t.ms >= 0.0);
    }
}
