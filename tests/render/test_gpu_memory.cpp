#include "tests/test.h"

#include "src/app/terminal/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/prep/material.h"
#include "src/prep/panorama.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/gpu/ao.h"
#include "src/render/gpu/memory_plan.h"
#include "src/render/gpu/post.h"
#include "src/render/gpu/wire_lines.h"
#include "src/render/image.h"
#include "tests/render/gpu_test.h"
#include "tests/render/render_test.h"
#include "tests/scoped_env.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using render_test::upload;

    constexpr uint32_t WIDTH = 64;
    constexpr uint32_t HEIGHT = 48;
    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    constexpr uint64_t MEBIBYTE = uint64_t{ 1 } << 20U;
    constexpr uint64_t GIBIBYTE = uint64_t{ 1 } << 30U;
    constexpr const char *BUDGET_VAR = "RASTERMINAL_GPU_MEMORY_BUDGET";
    constexpr const char *POOL_VAR = "RASTERMINAL_GPU_POOL_LIMIT";
    // The upload's reserve for render targets: a 1920 by 1080 frame at factor 1 with every target
    // a look can add, and the shadow maps. These scenes have no lights, which leaves the derived
    // light's orthographic map.
    constexpr uint64_t RESERVE_PIXELS = uint64_t{ 1920 } * 1080;
    constexpr uint64_t LOOK_BYTES_PER_PIXEL = uint64_t{ render::gpu::AO_BYTES_PER_PIXEL } +
                                              render::gpu::FXAA_BYTES_PER_PIXEL + render::gpu::WIRE_BYTES_PER_PIXEL;
    constexpr uint64_t SHADOW_RESERVE =
        uint64_t{ frame::ORTHOGRAPHIC_MAP_SIZE } * frame::ORTHOGRAPHIC_MAP_SIZE * sizeof(float);

    // A backend made with RASTERMINAL_GPU_MEMORY_BUDGET at `budget` bytes. The variable is set
    // only while the backend is made.
    gpu_test::GpuBackend budget_backend(uint64_t budget)
    {
        const ScopedEnv hook(BUDGET_VAR, std::to_string(budget).c_str());
        return {};
    }

    // Device bytes of everything but the render targets, from a backend made with a budget of `budget`.
    uint64_t used_bytes(const render::Backend &backend, uint64_t budget)
    {
        return budget - backend.limits({}).target_budget;
    }

    std::vector<uint8_t> pixels_of(const render::Image &image)
    {
        std::vector<uint8_t> out;
        for (uint32_t y = 0; y < image.height; ++y)
        {
            const uint8_t *row = image.row(y);
            out.insert(out.end(), row, row + (size_t{ image.width } * 4));
        }
        return out;
    }

    std::array<uint8_t, 4> pixel_at(const std::vector<uint8_t> &pixels, uint32_t x, uint32_t y)
    {
        const size_t i = ((size_t{ y } * WIDTH) + x) * 4;
        return { pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3] };
    }

    // The eye at the origin looking down -Z over a black background, without tone mapping.
    frame::FrameDesc frame_of()
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        frame::View &v = f.view;
        v.projection = perspective_reverse_z(YFOV, static_cast<float>(WIDTH) / static_cast<float>(HEIGHT), ZNEAR);
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = ZNEAR;
        v.render_width = WIDTH;
        v.render_height = HEIGHT;
        v.output_width = WIDTH;
        v.output_height = HEIGHT;
        return f;
    }

    void add_draw(frame::FrameDesc &f, uint32_t mesh, uint32_t material, frame::DrawClass draw_class)
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.draw_class = draw_class;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        f.draws.push_back(draw);
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.0f, 1.0f, 0.0f } };
        f.instances.push_back(t);
        f.instance_nodes.push_back(0);
    }

    // A square in the plane z = -1 facing +Z, `half` wide each way around (cx, 0), with UVs from
    // (0, 0) to (uv, uv).
    prep::PreparedMesh square(float cx, float half, float uv)
    {
        prep::PreparedPrimitive p;
        p.positions = { { cx - half, -half, -1.0f },
                        { cx + half, -half, -1.0f },
                        { cx + half, half, -1.0f },
                        { cx - half, half, -1.0f } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.uvs = { { { 0.0f, 0.0f }, { uv, 0.0f }, { uv, uv }, { 0.0f, uv } } };
        p.vertex_count = 4;
        p.indices = { 0, 1, 2, 0, 2, 3 };
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    // Level k of an RGBA8 sRGB image, every texel colors[k % 3].
    constexpr std::array<std::array<uint8_t, 4>, 3> LEVEL_COLORS = {
        { { 255, 0, 0, 255 }, { 0, 255, 0, 255 }, { 0, 0, 255, 255 } }
    };

    prep::PreparedImage level_colored(uint32_t width, uint32_t height)
    {
        prep::PreparedImage image;
        image.srgb = true;
        prep::lay_out_levels(image, width, height);
        for (size_t k = 0; k < image.levels.size(); ++k)
        {
            const prep::MipLevel &level = image.levels[k];
            for (size_t t = 0; t < size_t{ level.width } * level.height; ++t)
            {
                std::memcpy(image.texels.data() + level.offset + (t * 4), LEVEL_COLORS.at(k % 3).data(), 4);
            }
        }
        return image;
    }

    // One texture `image` on two unlit squares: the left one shows the whole image over about
    // 18 pixels, so it samples a level well below the top; the right one shows a 64th of each side
    // magnified, so it samples level 0 of what was uploaded.
    prep::PreparedScene textured(prep::PreparedImage image)
    {
        prep::PreparedScene scene;
        scene.meshes = { square(-0.25f, 0.2f, 1.0f), square(0.25f, 0.2f, 1.0f / 64.0f) };
        scene.images.push_back(std::move(image));
        scene.samplers.push_back({ .mag = prep::Filter::Linear,
                                   .min = prep::Filter::Linear,
                                   .mip = prep::Filter::Nearest,
                                   .wrap_u = prep::Wrap::ClampToEdge,
                                   .wrap_v = prep::Wrap::ClampToEdge,
                                   .anisotropy = 1.0f });
        scene.textures.push_back({ .image = 0, .sampler = 0 });
        prep::Material m;
        m.unlit = true;
        m.base_color = { 1.0f, 1.0f, 1.0f, 1.0f };
        m.base_color_texture.texture = 0;
        scene.materials.push_back(m);
        return scene;
    }

    frame::FrameDesc textured_frame()
    {
        frame::FrameDesc f = frame_of();
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        add_draw(f, 1, 0, frame::DrawClass::Opaque);
        return f;
    }

    constexpr uint32_t LEFT_X = WIDTH / 4;
    constexpr uint32_t RIGHT_X = WIDTH - (WIDTH / 4);
    constexpr uint32_t MIDDLE_Y = HEIGHT / 2;

    // The channel that dominates a pixel: 0 red, 1 green, 2 blue.
    size_t dominant(const std::array<uint8_t, 4> &p)
    {
        return p[1] > p[0] && p[1] > p[2] ? 1 : (p[2] > p[0] && p[2] > p[1] ? 2 : 0);
    }

    // What the unconstrained backend needs for `scene` with its textures whole: the used bytes
    // and the reserve, read from a backend made with a budget of a gibibyte. The default look's
    // bytes per pixel count none of the targets a look can add.
    uint64_t whole_need(const prep::PreparedScene &scene)
    {
        const gpu_test::GpuBackend probe = budget_backend(GIBIBYTE);
        upload(*probe, scene);
        ASSERT_TRUE(probe->upload_notes().empty());
        const render::Limits limits = probe->limits({});
        return used_bytes(*probe, GIBIBYTE) +
               (RESERVE_PIXELS * (limits.target_bytes_per_pixel + LOOK_BYTES_PER_PIXEL)) + SHADOW_RESERVE;
    }

    bool contains(std::span<const std::string> notes, const std::string &text)
    {
        return std::ranges::any_of(
            notes, [&](const std::string &note) { return note.find(text) != std::string::npos; }
        );
    }

    // An error from create_gpu_backend with `name` set to `value`, before any device is made.
    void expect_hook_rejected(const char *name, const char *value)
    {
        const ScopedEnv hook(name, value);
        render::GpuOptions options;
        options.device = gpu_test::device_selector();
        const platform::Expected<std::unique_ptr<render::Backend>, render::FallbackReason> made =
            render::create_gpu_backend(options);
        ASSERT_FALSE(made.has_value());
        const std::string want = std::string(name) + "=" + value;
        if (made.error().message.find(want) == std::string::npos)
        {
            ASSERT_FAIL("'" + made.error().message + "' does not name " + want);
        }
    }
} // namespace

TEST(gpu_memory, hooks_rejected)
{
    for (const char *name : { BUDGET_VAR, POOL_VAR })
    {
        for (const char *value : { "bogus", "0", "64k", "-1", "1e9", "99999999999999999999999" })
        {
            expect_hook_rejected(name, value);
        }
    }
}

// The budget hook lowers what the device states, so the targets' budget follows.
TEST(gpu_memory, budget_hook)
{
    const prep::PreparedScene scene = textured(level_colored(64, 64));
    const gpu_test::GpuBackend gpu = budget_backend(GIBIBYTE);
    upload(*gpu, scene);
    const uint64_t used = used_bytes(*gpu, GIBIBYTE);
    ASSERT_TRUE(used > 0 && used < MEBIBYTE);
}

// A texture whose whole chain misses the budget by two mebibytes drops its top level, a quarter
// of its texels, and the note says so. The minified square samples the same level of the
// original chain as before, so it looks the same; the magnified one shows level 1's color where
// level 0's was.
TEST(gpu_memory, one_halving)
{
    const prep::PreparedScene scene = textured(level_colored(1024, 1024));
    const uint64_t need = whole_need(scene);
    std::vector<uint8_t> whole;
    {
        const gpu_test::GpuBackend gpu;
        upload(*gpu, scene);
        whole = pixels_of(gpu->render(textured_frame()));
    }
    const uint64_t budget = need - (2 * MEBIBYTE);
    const gpu_test::GpuBackend gpu = budget_backend(budget);
    upload(*gpu, scene);
    const std::span<const std::string> notes = gpu->upload_notes();
    ASSERT_EQ(notes.size(), size_t{ 1 });
    ASSERT_TRUE(contains(notes, "textures at 1/2 size to fit the GPU memory budget"));
    // Level 0 of 1024 by 1024 RGBA8 is four mebibytes.
    const uint64_t used = used_bytes(*gpu, budget);
    const gpu_test::GpuBackend reference = budget_backend(GIBIBYTE);
    upload(*reference, scene);
    ASSERT_EQ(used_bytes(*reference, GIBIBYTE) - used, 4 * MEBIBYTE);
    const std::vector<uint8_t> halved = pixels_of(gpu->render(textured_frame()));
    ASSERT_TRUE(pixel_at(halved, LEFT_X, MIDDLE_Y) == pixel_at(whole, LEFT_X, MIDDLE_Y));
    ASSERT_EQ(dominant(pixel_at(whole, RIGHT_X, MIDDLE_Y)), size_t{ 0 });
    ASSERT_EQ(dominant(pixel_at(halved, RIGHT_X, MIDDLE_Y)), size_t{ 1 });
}

// A scene that fits with two mebibytes to spare uploads its textures whole, without a note, and
// renders the image it renders without a budget.
TEST(gpu_memory, fits)
{
    const prep::PreparedScene scene = textured(level_colored(1024, 1024));
    const uint64_t need = whole_need(scene);
    std::vector<uint8_t> whole;
    {
        const gpu_test::GpuBackend gpu;
        upload(*gpu, scene);
        ASSERT_TRUE(gpu->upload_notes().empty());
        whole = pixels_of(gpu->render(textured_frame()));
    }
    const gpu_test::GpuBackend gpu = budget_backend(need + (2 * MEBIBYTE));
    upload(*gpu, scene);
    ASSERT_TRUE(gpu->upload_notes().empty());
    ASSERT_TRUE(pixels_of(gpu->render(textured_frame())) == whole);
}

// Without a frame between two uploads, the first scene's texels and vertices still wait to be copied
// when the second scene takes its handles.
TEST(gpu_memory, a_scene_replaces_one_no_frame_has_drawn)
{
    const prep::PreparedScene large = textured(level_colored(512, 512));
    const prep::PreparedScene small = textured(level_colored(8, 8));
    const auto draw = [](const prep::PreparedScene *first, const prep::PreparedScene &second)
    {
        const gpu_test::GpuBackend gpu;
        if (first != nullptr)
        {
            upload(*gpu, *first);
        }
        upload(*gpu, second);
        return pixels_of(gpu->render(textured_frame()));
    };
    ASSERT_TRUE(draw(&large, small) == draw(nullptr, small));
    ASSERT_TRUE(draw(&small, large) == draw(nullptr, large));
}

// The next frame reuses the targets, so a size that fit fits again.
TEST(gpu_memory, a_drawn_size_still_fits)
{
    const prep::PreparedScene scene = textured(level_colored(64, 64));
    const gpu_test::GpuBackend gpu = budget_backend(whole_need(scene));
    upload(*gpu, scene);
    const render::Limits limits = gpu->limits({});
    const auto height = static_cast<uint32_t>(limits.target_budget / limits.target_bytes_per_pixel / 1024);
    ASSERT_TRUE(height > 0);
    frame::FrameDesc f = frame_of();
    f.view.render_width = 1024;
    f.view.render_height = height;
    f.view.output_width = 1024;
    f.view.output_height = height;
    for (int run = 0; run < 2; ++run)
    {
        ASSERT_TRUE(app::fit_supersample(1, 1024, height, gpu->limits({})).has_value());
        static_cast<void>(gpu->render(f));
    }
}

// A tall frame after a wide one would grow the targets to a square past the budget.
TEST(gpu_memory, targets_stay_in_the_budget)
{
    const gpu_test::GpuBackend gpu = budget_backend(32 * MEBIBYTE);
    const auto bytes_after = [&gpu](uint32_t width, uint32_t height)
    {
        frame::FrameDesc f = frame_of();
        f.view.render_width = width;
        f.view.render_height = height;
        f.view.output_width = width;
        f.view.output_height = height;
        static_cast<void>(gpu->render(f));
        return gpu->limits({}).target_bytes;
    };
    const uint64_t none = gpu->limits({}).target_bytes;
    const uint64_t per_pixel = gpu->limits({}).target_bytes_per_pixel;
    ASSERT_EQ(bytes_after(1920, 200), none + (per_pixel * 1920 * 200));
    ASSERT_EQ(bytes_after(200, 1920), none + (per_pixel * 1920 * 200));
    // Within the budget they keep the larger size.
    ASSERT_EQ(bytes_after(400, 200), none + (per_pixel * 400 * 1920));
}

// Targets grown past the reserve make way for a scene that does not fit beside them, as on a reload
// in a window larger than 1920 by 1080.
TEST(gpu_memory, an_upload_takes_the_room_of_large_targets)
{
    const prep::PreparedScene scene = textured(level_colored(64, 64));
    const gpu_test::GpuBackend gpu = budget_backend(whole_need(scene) + MEBIBYTE);
    upload(*gpu, scene);
    const render::Limits limits = gpu->limits({});
    const auto height = static_cast<uint32_t>(limits.target_budget / limits.target_bytes_per_pixel / 1920);
    ASSERT_TRUE(height > 1080);
    frame::FrameDesc large = textured_frame();
    large.view.render_width = 1920;
    large.view.render_height = height;
    large.view.output_width = 1920;
    large.view.output_height = height;
    static_cast<void>(gpu->render(large));
    upload(*gpu, scene);
    ASSERT_TRUE(gpu->upload_notes().empty());
    const std::vector<uint8_t> after = pixels_of(gpu->render(textured_frame()));
    const gpu_test::GpuBackend fresh;
    upload(*fresh, scene);
    ASSERT_TRUE(after == pixels_of(fresh->render(textured_frame())));
}

// Below what the geometry, the reserve and 1 by 1 textures need, the upload fails and says how
// much each part needs.
TEST(gpu_memory, floor)
{
    const prep::PreparedScene scene = textured(level_colored(1024, 1024));
    const gpu_test::GpuBackend gpu = budget_backend(MEBIBYTE);
    try
    {
        upload(*gpu, scene);
    }
    catch (const std::runtime_error &e)
    {
        const std::string message = e.what();
        for (const char *part : { "geometry", "environments", "materials", "render targets", "budget is 1 MiB" })
        {
            if (message.find(part) == std::string::npos)
            {
                ASSERT_FAIL("'" + message + "' does not name " + part);
            }
        }
        return;
    }
    ASSERT_FAIL("the upload fit a mebibyte");
}

// A texture twice as wide as the GPU's largest image uploads from level 1, which matches a
// texture of that level's size exactly: the same bytes and the same image.
TEST(gpu_memory, oversized)
{
    uint32_t limit = 0;
    {
        const gpu_test::GpuBackend gpu;
        limit = gpu->limits({}).max_dimension;
    }
    const prep::PreparedScene wide = textured(level_colored(limit * 2, 1));
    prep::PreparedScene fitting = textured(level_colored(limit, 1));
    // The colors of the wide chain's levels from 1 on.
    for (size_t k = 0; k < fitting.images[0].levels.size(); ++k)
    {
        const prep::MipLevel &level = fitting.images[0].levels[k];
        for (size_t t = 0; t < level.width; ++t)
        {
            std::memcpy(
                fitting.images[0].texels.data() + level.offset + (t * 4), LEVEL_COLORS.at((k + 1) % 3).data(), 4
            );
        }
    }
    const gpu_test::GpuBackend gpu = budget_backend(GIBIBYTE);
    upload(*gpu, wide);
    const std::span<const std::string> notes = gpu->upload_notes();
    ASSERT_EQ(notes.size(), size_t{ 1 });
    ASSERT_TRUE(contains(notes, "a texture larger than the GPU's limit of " + std::to_string(limit)));
    const gpu_test::GpuBackend reference = budget_backend(GIBIBYTE);
    upload(*reference, fitting);
    ASSERT_TRUE(reference->upload_notes().empty());
    ASSERT_EQ(used_bytes(*gpu, GIBIBYTE), used_bytes(*reference, GIBIBYTE));
    ASSERT_TRUE(pixels_of(gpu->render(textured_frame())) == pixels_of(reference->render(textured_frame())));
}

namespace
{
    constexpr uint64_t PANORAMA_4K = uint64_t{ 4096 } * 2048 * 4;

    // The layout of a square texture without its texels, which plan_memory does not read.
    prep::PreparedImage without_texels(uint32_t side)
    {
        prep::PreparedImage image;
        prep::lay_out_levels(image, side, side);
        image.texels = std::vector<uint8_t>(); // = {} would keep the allocation
        return image;
    }

    // A 4096 by 2048 background whose levels each have their own gray, beside the texture `image`.
    prep::PreparedScene with_background(prep::PreparedImage image)
    {
        prep::PreparedScene scene = textured(std::move(image));
        prep::Environment env;
        env.background = prep::panorama_layout(4096, 2048);
        for (size_t k = 0; k < env.background.levels.size(); ++k)
        {
            const prep::Panorama::Level &level = env.background.levels[k];
            const float gray = 0.07f * static_cast<float>(k + 1);
            std::fill_n(
                env.background.texels.begin() + static_cast<ptrdiff_t>(level.first),
                size_t{ level.width } * level.height, prep::rgb9e5({ gray, gray, gray })
            );
        }
        scene.environments.push_back(std::move(env));
        return scene;
    }
} // namespace

// Backgrounds and textures share the memory: whichever is larger loses levels first, and the GPU's
// largest image caps both.
TEST(gpu_memory, plan_shares_between_backgrounds_and_textures)
{
    constexpr uint32_t any_size = 16384;
    const prep::PreparedScene small_texture = with_background(without_texels(1024));
    const render::gpu::MemoryPlan whole = render::gpu::plan_memory(small_texture, any_size, GIBIBYTE);
    ASSERT_TRUE(whole.fits);
    ASSERT_EQ(whole.environments.first_levels.at(0), 0U);
    ASSERT_EQ(whole.textures.dropped, 0U);
    const uint64_t need = whole.environments.bytes + whole.textures.texel_bytes + whole.textures.table_bytes;
    ASSERT_TRUE(whole.environments.background_bytes > PANORAMA_4K);

    // Exactly enough, then a byte short.
    ASSERT_EQ(render::gpu::plan_memory(small_texture, any_size, need).environments.first_levels.at(0), 0U);
    const render::gpu::MemoryPlan tight = render::gpu::plan_memory(small_texture, any_size, need - 1);
    ASSERT_TRUE(tight.fits);
    ASSERT_EQ(tight.environments.first_levels.at(0), 1U);
    ASSERT_EQ(tight.textures.dropped, 0U);
    ASSERT_EQ(whole.environments.background_bytes - tight.environments.background_bytes, PANORAMA_4K);

    const prep::PreparedScene large_texture = with_background(without_texels(8192));
    // Without the background the texture would fit whole, but the larger of the two gives way.
    const render::gpu::MemoryPlan textures_first = render::gpu::plan_memory(large_texture, any_size, 360 * MEBIBYTE);
    ASSERT_TRUE(textures_first.fits);
    ASSERT_EQ(textures_first.environments.first_levels.at(0), 0U);
    ASSERT_EQ(textures_first.textures.dropped, 1U);

    // Seven textures of 2048 a side: a level less of the background would not give them one back.
    prep::PreparedScene many = with_background(without_texels(2048));
    for (uint32_t i = 1; i < 7; ++i)
    {
        many.images.push_back(many.images[0]);
        many.textures.push_back({ .image = i, .sampler = 0 });
        many.materials.push_back(many.materials[0]);
        many.materials.back().base_color_texture.texture = i;
    }
    const render::gpu::MemoryPlan kept = render::gpu::plan_memory(many, any_size, 86 * MEBIBYTE);
    ASSERT_TRUE(kept.fits);
    ASSERT_EQ(kept.textures.dropped, 1U);
    ASSERT_EQ(kept.environments.first_levels.at(0), 0U);

    const render::gpu::MemoryPlan limited = render::gpu::plan_memory(small_texture, 1024, GIBIBYTE);
    ASSERT_TRUE(limited.fits);
    ASSERT_EQ(limited.environments.first_levels.at(0), 2U);
    ASSERT_EQ(limited.textures.dropped, 0U);

    const render::gpu::MemoryPlan none = render::gpu::plan_memory(small_texture, any_size, 0);
    ASSERT_FALSE(none.fits);
    ASSERT_TRUE(none.environments.smallest);
    ASSERT_EQ(none.environments.background_bytes, uint64_t{ 4 });
}

// A background that misses the budget loads from its next level, says so, and still renders.
TEST(gpu_memory, background_halves_to_fit)
{
    const prep::PreparedScene scene = with_background(level_colored(64, 64));
    const uint64_t budget = whole_need(scene) - (2 * MEBIBYTE);
    const gpu_test::GpuBackend gpu = budget_backend(budget);
    upload(*gpu, scene);
    const std::span<const std::string> notes = gpu->upload_notes();
    ASSERT_EQ(notes.size(), size_t{ 1 });
    ASSERT_TRUE(contains(notes, "the environment background loads at 2048 by 1024 to fit the GPU memory budget"));
    const gpu_test::GpuBackend reference = budget_backend(GIBIBYTE);
    upload(*reference, scene);
    ASSERT_EQ(used_bytes(*reference, GIBIBYTE) - used_bytes(*gpu, budget), PANORAMA_4K);
    frame::FrameDesc f = textured_frame();
    f.look.background = frame::Background::Environment;
    f.look.environment = 0;
    // A pixel covers several texels of the full background, so both show the same levels of the chain,
    // up to the rounding of a level index that counts from another first level.
    const std::vector<uint8_t> halved = pixels_of(gpu->render(f));
    const std::vector<uint8_t> whole = pixels_of(reference->render(f));
    for (size_t i = 0; i < whole.size(); ++i)
    {
        ASSERT_NEAR(halved[i], whole[i], 1);
    }
}

// The pool hook caps the transparency pool, so a frame of eight full-frame glass layers runs in
// strips, and the frame's stats say so.
TEST(gpu_memory, pool_hook)
{
    prep::PreparedScene scene;
    frame::FrameDesc f = frame_of();
    for (uint32_t i = 0; i < 8; ++i)
    {
        scene.meshes.push_back(square(0.0f, 2.0f, 1.0f));
        prep::Material glass;
        glass.unlit = true;
        glass.alpha_class = prep::AlphaClass::Blend;
        glass.base_color = { 1.0f, 0.5f, 0.25f, 0.25f };
        scene.materials.push_back(glass);
        add_draw(f, i, i, frame::DrawClass::Blend);
    }
    const ScopedEnv hook(POOL_VAR, std::to_string(uint64_t{ 4096 } * 24).c_str());
    const gpu_test::GpuBackend gpu;
    upload(*gpu, scene);
    static_cast<void>(gpu->render(f));
    const render::FrameStats &stats = gpu->stats();
    ASSERT_EQ(stats.transparent_nodes, uint64_t{ WIDTH } * HEIGHT * 8);
    ASSERT_TRUE(stats.strips > 1);
    ASSERT_FALSE(stats.truncated);
}
