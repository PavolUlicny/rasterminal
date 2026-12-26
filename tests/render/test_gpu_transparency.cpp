#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/backdrop.h"
#include "src/render/gpu/transparency.h"
#include "src/render/image.h"
#include "tests/render/brdf_table.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"
#include "tests/render/mixed_scene.h"
#include "tests/render/dispersion_cases.h"
#include "tests/render/refraction_cases.h"
#include "tests/render/transmission_materials.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    namespace ref = shared_math_cases::reference;
    using prep::BlendMode;
    using refraction_cases::add_all;
    using refraction_cases::add_draw;
    using refraction_cases::add_wall;
    using refraction_cases::BACKGROUND;
    using refraction_cases::class_of;
    using refraction_cases::code_of;
    using refraction_cases::CX;
    using refraction_cases::CY;
    using refraction_cases::D3;
    using refraction_cases::decoded;
    using refraction_cases::dielectric;
    using refraction_cases::expect_codes;
    using refraction_cases::frame_of;
    using refraction_cases::glass;
    using refraction_cases::has_pass;
    using refraction_cases::HEIGHT;
    using refraction_cases::OPAQUE_COLOR;
    using refraction_cases::Pixel;
    using refraction_cases::Pixels;
    using refraction_cases::pixels_of;
    using refraction_cases::ran;
    using refraction_cases::refracting_frame;
    using refraction_cases::refracting_stack;
    using refraction_cases::remainder_at;
    using refraction_cases::square;
    using refraction_cases::transmissive;
    using refraction_cases::unlit;
    using refraction_cases::upload;
    using refraction_cases::WHITE;
    using refraction_cases::WIDTH;
    using refraction_cases::with_volume;
    using refraction_cases::YFOV;
    using refraction_cases::ZNEAR;

    // gpu_test::GpuBackend with transparency options, which only GPU builds have.
    class GpuBackend : public gpu_test::GpuBackend
    {
      public:
        explicit GpuBackend(const render::gpu::TransparencyOptions &transparency = {})
            : gpu_test::GpuBackend([&](const render::GpuOptions &options)
                                   { return render::gpu::create_gpu_backend(options, transparency); })
        {
        }
    };

    // A fragment as the composite's front-to-back recurrences read it.
    struct Fragment
    {
        D3 color;
        double alpha = 0.0;
        BlendMode mode = BlendMode::Blend;
        D3 weight = { 0.0, 0.0, 0.0 }; // the background's weight through a transmission fragment
    };

    Fragment fragment_of(const prep::Material &m)
    {
        return { { static_cast<double>(m.base_color.x), static_cast<double>(m.base_color.y),
                   static_cast<double>(m.base_color.z) },
                 static_cast<double>(m.base_color.w),
                 m.blend_mode };
    }

    struct Composite
    {
        D3 l;
        D3 t;
    };

    // The composite's recurrences in double: `fragments` front to back over L and T.
    Composite composite(const std::vector<Fragment> &fragments, const D3 &l, const D3 &t)
    {
        D3 lf = { 0.0, 0.0, 0.0 };
        D3 tf = { 1.0, 1.0, 1.0 };
        for (const Fragment &f : fragments)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                if (f.mode == BlendMode::Transmission)
                {
                    lf.at(c) += tf.at(c) * f.alpha * f.color.at(c);
                    tf.at(c) *= (1.0 - f.alpha) + (f.alpha * f.weight.at(c));
                    continue;
                }
                if (f.mode == BlendMode::Multiply)
                {
                    tf.at(c) *= 1.0 + ((f.color.at(c) - 1.0) * f.alpha);
                    continue;
                }
                lf.at(c) += tf.at(c) * f.alpha * f.color.at(c);
                if (f.mode == BlendMode::Blend)
                {
                    tf.at(c) *= 1.0 - f.alpha;
                }
            }
        }
        Composite out{};
        for (size_t c = 0; c < 3; ++c)
        {
            out.l.at(c) = lf.at(c) + (tf.at(c) * l.at(c));
            out.t.at(c) = tf.at(c) * t.at(c);
        }
        return out;
    }

    // The display value over the sRGB background `background`.
    D3 display(const Composite &c, const D3 &background)
    {
        D3 out;
        for (size_t i = 0; i < 3; ++i)
        {
            out.at(i) = c.l.at(i) + (c.t.at(i) * ref::srgb_decode(background.at(i)));
        }
        return out;
    }

} // namespace

TEST(gpu_transparency, pool_sizes)
{
    using render::gpu::grown_capacity;
    using render::gpu::strip_rows;
    ASSERT_EQ(grown_capacity(1000, 1U << 20U), uint64_t{ 1500 });
    ASSERT_EQ(grown_capacity(1001, 1U << 20U), uint64_t{ 1502 });
    ASSERT_EQ(grown_capacity(1000, 1200), uint64_t{ 1200 });
    // Fits whole: one strip.
    ASSERT_EQ(strip_rows(1080, 100, 100), 1080U);
    // 1080 * 1/3 = 360, a multiple of 32 below it is 352.
    ASSERT_EQ(strip_rows(1080, 100, 300), 352U);
    // At least 32 rows, at most the height.
    ASSERT_EQ(strip_rows(1080, 1, 1000000), 32U);
    ASSERT_EQ(strip_rows(20, 1, 1000), 20U);
}

// A blend quad fully behind an opaque one appends nothing: early fragment tests reject it before
// its shader runs, so the counter stays 0 and no head pointer is set.
TEST(gpu_transparency, early_depth_test)
{
    render::gpu::PoolReport report;
    const GpuBackend owned({ .report = &report });
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0), square(-3.0) };
    scene.materials = { unlit(OPAQUE_COLOR), glass({ 1.0, 0.0, 0.0 }, 0.5, BlendMode::Blend) };
    upload(gpu, scene);

    frame::FrameDesc opaque = frame_of();
    add_draw(opaque, 0, 0, frame::DrawClass::Opaque);
    const Pixels alone = pixels_of(gpu.render(opaque));
    frame::FrameDesc behind = opaque;
    add_draw(behind, 1, 1, frame::DrawClass::Blend);
    const Pixels both = pixels_of(gpu.render(behind));
    ASSERT_EQ(report.needed, uint64_t{ 0 });
    ASSERT_TRUE(report.capacity > 0);
    ASSERT_TRUE(both == alone);
}

// One fragment of each mode over a known opaque color (left half) and over the background (right
// half), against the composite's recurrences in double.
TEST(gpu_transparency, blend_modes)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    for (const BlendMode mode : { BlendMode::Blend, BlendMode::Additive, BlendMode::Multiply })
    {
        prep::PreparedScene scene;
        scene.meshes = { square(-3.0, 10.0, -10.0), square(-2.0) };
        const prep::Material front = glass({ 1.0, 0.25, 0.125 }, 0.375, mode);
        scene.materials = { unlit(OPAQUE_COLOR), front };
        upload(gpu, scene);
        frame::FrameDesc f = frame_of(BACKGROUND);
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        add_draw(f, 1, 1, frame::DrawClass::Blend);
        const Pixels image = pixels_of(gpu.render(f));
        const std::vector<Fragment> one = { fragment_of(front) };
        const std::string name = "mode " + std::to_string(static_cast<int>(mode));
        expect_codes(
            image.at(CX / 2, CY), display(composite(one, OPAQUE_COLOR, { 0.0, 0.0, 0.0 }), BACKGROUND), 1,
            name + " over opaque"
        );
        expect_codes(
            image.at(CX + (CX / 2), CY), display(composite(one, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }), BACKGROUND), 1,
            name + " over background"
        );
    }
}

// The fragments of a lit blend material are shaded by the opaque pass's own code: with opacity 1
// it shows what the material shows drawn opaque.
TEST(gpu_transparency, lit_fragments_match_opaque)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    prep::PreparedMesh tilted = square(-3.0, 1.0);
    tilted.primitives[0].positions[2].z = -4.0f;
    tilted.primitives[0].positions[3].z = -4.0f;
    scene.meshes = { tilted };
    prep::Material lit;
    lit.base_color = { 0.8f, 0.6f, 0.4f, 1.0f };
    lit.roughness = 0.4f;
    lit.metallic = 0.3f;
    lit.emissive = { 0.05f, 0.0f, 0.1f };
    prep::Material blended = lit;
    blended.alpha_class = prep::AlphaClass::Blend;
    scene.materials = { lit, blended };
    upload(gpu, scene);
    frame::Light light;
    light.type = frame::LightType::Point;
    light.position = { 0.5f, 1.0f, -1.0f };
    light.radiance = { 3.0f, 3.0f, 3.0f };
    std::array<Pixels, 2> images;
    for (uint32_t material = 0; material < 2; ++material)
    {
        frame::FrameDesc f = frame_of();
        f.lights.push_back(light);
        add_draw(f, 0, material, class_of(scene.materials[material]));
        images.at(material) = pixels_of(gpu.render(f));
    }
    size_t lit_pixels = 0;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            const Pixel a = images[0].at(x, y);
            const Pixel b = images[1].at(x, y);
            lit_pixels += a[0] > 0 ? 1U : 0U;
            for (size_t c = 0; c < 3; ++c)
            {
                ASSERT_TRUE(std::abs(static_cast<int>(a.at(c)) - static_cast<int>(b.at(c))) <= 1);
            }
        }
    }
    ASSERT_TRUE(lit_pixels > 200);
}

// Three overlapping quads at different depths, one of each mode, submitted in every order: the
// sort by depth gives one image.
TEST(gpu_transparency, order)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-5.0), square(-2.0), square(-2.5), square(-3.0) };
    scene.materials = { unlit(OPAQUE_COLOR), glass({ 1.0, 0.5, 0.25 }, 0.5, BlendMode::Blend),
                        glass({ 0.25, 0.75, 0.5 }, 0.625, BlendMode::Additive),
                        glass({ 0.5, 0.25, 1.0 }, 0.75, BlendMode::Multiply) };
    upload(gpu, scene);
    std::array<uint32_t, 3> layers = { 1, 2, 3 };
    std::optional<Pixels> first;
    do
    {
        frame::FrameDesc f = frame_of();
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        for (const uint32_t layer : layers)
        {
            add_draw(f, layer, layer, frame::DrawClass::Blend);
        }
        const Pixels image = pixels_of(gpu.render(f));
        if (!first)
        {
            first = image;
            const std::vector<Fragment> sorted = { fragment_of(scene.materials[1]), fragment_of(scene.materials[2]),
                                                   fragment_of(scene.materials[3]) };
            expect_codes(
                image.at(CX, CY), display(composite(sorted, OPAQUE_COLOR, { 0.0, 0.0, 0.0 }), { 0.0, 0.0, 0.0 }), 1,
                "sorted"
            );
        }
        ASSERT_TRUE(image == *first);
    } while (std::ranges::next_permutation(layers).found);
}

// Coplanar fragments composite in draw-instance order, then primitive order, whatever order the
// draws or triangles were submitted in.
TEST(gpu_transparency, ties)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    // Two coplanar triangles in one primitive, each covering the center, told apart by vertex
    // colors: red then green, or green then red after the index swap.
    prep::PreparedPrimitive pair;
    pair.positions = { { -10.0f, -10.0f, -2.0f }, { 10.0f, -10.0f, -2.0f }, { 0.0f, 10.0f, -2.0f },
                       { -10.0f, -10.0f, -2.0f }, { 10.0f, -10.0f, -2.0f }, { 0.0f, 10.0f, -2.0f } };
    pair.normals.assign(6, vec3{ 0.0f, 0.0f, 1.0f });
    pair.vertex_count = 6;
    constexpr uint16_t full = 0xFFFF;
    const prep::Color16 red{ full, 0, 0, full };
    const prep::Color16 green{ 0, full, 0, full };
    pair.colors = { red, red, red, green, green, green };
    pair.indices = { 0, 1, 2, 3, 4, 5 };
    prep::PreparedMesh swapped_mesh;
    swapped_mesh.primitives.push_back(pair);
    swapped_mesh.primitives[0].indices = { 3, 4, 5, 0, 1, 2 };
    prep::PreparedMesh pair_mesh;
    pair_mesh.primitives.push_back(std::move(pair));
    scene.meshes = { square(-3.0), square(-2.0), std::move(pair_mesh), std::move(swapped_mesh) };
    scene.materials = { unlit(OPAQUE_COLOR), glass({ 1.0, 0.25, 0.0 }, 0.5, BlendMode::Blend),
                        glass({ 0.0, 0.5, 1.0 }, 0.75, BlendMode::Blend),
                        glass({ 1.0, 1.0, 1.0 }, 0.5, BlendMode::Blend) };
    upload(gpu, scene);

    const std::array<std::array<uint32_t, 2>, 2> orders = { { { 1, 2 }, { 2, 1 } } };
    for (const std::array<uint32_t, 2> &order : orders)
    {
        frame::FrameDesc f = frame_of();
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        for (const uint32_t material : order)
        {
            add_draw(f, 1, material, frame::DrawClass::Blend);
        }
        const Pixels image = pixels_of(gpu.render(f));
        const std::vector<Fragment> want = { fragment_of(scene.materials[order[0]]),
                                             fragment_of(scene.materials[order[1]]) };
        expect_codes(
            image.at(CX, CY), display(composite(want, OPAQUE_COLOR, { 0.0, 0.0, 0.0 }), { 0.0, 0.0, 0.0 }), 1,
            "draw order " + std::to_string(order[0])
        );
    }
    const Fragment red_glass{ { 1.0, 0.0, 0.0 }, 0.5, BlendMode::Blend };
    const Fragment green_glass{ { 0.0, 1.0, 0.0 }, 0.5, BlendMode::Blend };
    for (const uint32_t mesh : { 2U, 3U })
    {
        frame::FrameDesc f = frame_of();
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        add_draw(f, mesh, 3, frame::DrawClass::Blend);
        const Pixels image = pixels_of(gpu.render(f));
        const std::vector<Fragment> want = mesh == 2 ? std::vector<Fragment>{ red_glass, green_glass }
                                                     : std::vector<Fragment>{ green_glass, red_glass };
        expect_codes(
            image.at(CX, CY), display(composite(want, OPAQUE_COLOR, { 0.0, 0.0, 0.0 }), { 0.0, 0.0, 0.0 }), 1,
            "primitive order in mesh " + std::to_string(mesh)
        );
    }
}

// 100 layers at a pixel, more than three batches of 32, submitted out of depth order: exact
// against the double recurrence, since nothing stops early on accumulated opacity.
TEST(gpu_transparency, deep_pixel)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t layers = 100;
    prep::PreparedScene scene;
    scene.meshes.push_back(square(-20.0));
    scene.materials.push_back(unlit(OPAQUE_COLOR));
    std::vector<Fragment> front_to_back;
    for (uint32_t i = 0; i < layers; ++i)
    {
        scene.meshes.push_back(square(-2.0 - (0.1 * i)));
        const std::array<BlendMode, 3> modes = { BlendMode::Blend, BlendMode::Additive, BlendMode::Multiply };
        const D3 color = { ((i * 5) % 16) / 16.0, ((i * 7) % 16) / 16.0, ((i * 3) % 16) / 16.0 };
        const double alpha = (1 + (i % 6)) / 64.0;
        const prep::Material m = glass(color, alpha, modes.at(i % 3));
        scene.materials.push_back(m);
        front_to_back.push_back(fragment_of(m));
    }
    upload(gpu, scene);
    frame::FrameDesc f = frame_of();
    add_draw(f, 0, 0, frame::DrawClass::Opaque);
    for (uint32_t k = 0; k < layers; ++k)
    {
        const uint32_t i = 1 + ((k * 37) % layers);
        add_draw(f, i, i, frame::DrawClass::Blend);
    }
    const Pixels image = pixels_of(gpu.render(f));
    expect_codes(
        image.at(CX, CY), display(composite(front_to_back, OPAQUE_COLOR, { 0.0, 0.0, 0.0 }), { 0.0, 0.0, 0.0 }), 1,
        "100 layers"
    );
}

namespace
{
    // Six full-frame layers over an opaque quad on the left half: six nodes per pixel, more than
    // the starting pool of one per four pixels.
    prep::PreparedScene stack()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(square(-10.0, 10.0, -10.0));
        scene.materials.push_back(unlit(OPAQUE_COLOR));
        for (uint32_t i = 0; i < 6; ++i)
        {
            scene.meshes.push_back(square(-2.0 - i));
            scene.materials.push_back(
                glass({ (i % 4) / 4.0, 0.5, 1.0 - (i / 8.0) }, 0.25 + (i / 16.0), static_cast<BlendMode>(i % 3))
            );
        }
        return scene;
    }

    frame::FrameDesc stack_frame(const prep::PreparedScene &scene)
    {
        frame::FrameDesc f = frame_of(BACKGROUND);
        for (uint32_t i = 0; i < scene.meshes.size(); ++i)
        {
            add_draw(f, i, i, class_of(scene.materials[i]));
        }
        return f;
    }

    // Fails unless every pixel of stack()'s image shows some subset of its layers and each row's
    // subsets can hold `nodes` layers in all. Which fragments of a row take a truncated pool's nodes is
    // up to the device.
    void expect_rows_of_nodes(const Pixels &image, const prep::PreparedScene &scene, uint32_t nodes)
    {
        const auto layers = static_cast<uint32_t>(scene.materials.size()) - 1;
        std::array<std::vector<std::array<int, 3>>, 2> subsets;
        for (uint32_t mask = 0; mask < 1U << layers; ++mask)
        {
            std::vector<Fragment> kept;
            for (uint32_t i = 0; i < layers; ++i)
            {
                if ((mask >> i & 1U) != 0)
                {
                    kept.push_back(fragment_of(scene.materials[i + 1]));
                }
            }
            for (const bool opaque : { false, true })
            {
                const D3 shown = display(
                    opaque ? composite(kept, OPAQUE_COLOR, { 0.0, 0.0, 0.0 })
                           : composite(kept, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }),
                    BACKGROUND
                );
                subsets.at(opaque ? 1 : 0).push_back({ code_of(shown[0]), code_of(shown[1]), code_of(shown[2]) });
            }
        }
        for (uint32_t y = 0; y < HEIGHT; ++y)
        {
            // Subsets that look alike leave a range of counts.
            uint32_t fewest = 0;
            uint32_t most = 0;
            for (uint32_t x = 0; x < WIDTH; ++x)
            {
                const Pixel got = image.at(x, y);
                uint32_t low = layers + 1;
                uint32_t high = 0;
                for (uint32_t mask = 0; mask < 1U << layers; ++mask)
                {
                    const std::array<int, 3> &want = subsets.at(x < CX ? 1 : 0).at(mask);
                    if (std::abs(got[0] - want[0]) <= 1 && std::abs(got[1] - want[1]) <= 1 &&
                        std::abs(got[2] - want[2]) <= 1)
                    {
                        const auto count = static_cast<uint32_t>(std::popcount(mask));
                        low = std::min(low, count);
                        high = std::max(high, count);
                    }
                }
                if (low > layers)
                {
                    ASSERT_FAIL(
                        "pixel " + std::to_string(x) + ", " + std::to_string(y) + " shows no subset of the layers"
                    );
                }
                fewest += low;
                most += high;
            }
            if (nodes < fewest || nodes > most)
            {
                ASSERT_FAIL(
                    "row " + std::to_string(y) + " shows " + std::to_string(fewest) + " to " + std::to_string(most) +
                    " fragments, not " + std::to_string(nodes)
                );
            }
        }
    }
} // namespace

// A pool too small for the frame grows to 1.5 times the count and the frame renders again: the
// image equals the next frame's, rendered with the grown pool.
TEST(gpu_transparency, overflow)
{
    render::gpu::PoolReport report;
    const GpuBackend owned({ .report = &report });
    render::Backend &gpu = *owned;
    const prep::PreparedScene scene = stack();
    upload(gpu, scene);
    const frame::FrameDesc f = stack_frame(scene);
    const Pixels grown = pixels_of(gpu.render(f));
    const uint64_t needed = uint64_t{ WIDTH } * HEIGHT * 6;
    ASSERT_EQ(report.needed, needed);
    ASSERT_EQ(report.capacity, needed * 3 / 2);
    ASSERT_EQ(report.growths, 1U);
    ASSERT_EQ(report.strips, 0U);
    const Pixels again = pixels_of(gpu.render(f));
    ASSERT_EQ(report.growths, 1U);
    ASSERT_TRUE(grown == again);
    std::vector<Fragment> layers;
    for (uint32_t i = 1; i < scene.materials.size(); ++i)
    {
        layers.push_back(fragment_of(scene.materials[i]));
    }
    expect_codes(
        grown.at(CX / 2, CY), display(composite(layers, OPAQUE_COLOR, { 0.0, 0.0, 0.0 }), BACKGROUND), 1,
        "stack over opaque"
    );
    expect_codes(
        grown.at(CX + (CX / 2), CY), display(composite(layers, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }), BACKGROUND), 1,
        "stack over the background"
    );
}

// After a frame that overflowed and rendered again with the grown pool, a smaller frame with fewer
// layers equals a fresh backend's: neither render of the overflowing frame leaves a list behind,
// whatever the head pointers' new row stride.
TEST(gpu_transparency, growth_then_reuse)
{
    const prep::PreparedScene scene = stack();
    frame::FrameDesc smaller = frame_of(BACKGROUND);
    for (uint32_t i = 0; i < 3; ++i)
    {
        add_draw(smaller, i, i, class_of(scene.materials[i]));
    }
    smaller.view.render_width = WIDTH / 2;
    smaller.view.render_height = HEIGHT / 2;
    smaller.view.output_width = WIDTH / 2;
    smaller.view.output_height = HEIGHT / 2;
    Pixels fresh;
    {
        const GpuBackend owned;
        upload(*owned, scene);
        fresh = pixels_of(owned->render(smaller));
    }
    render::gpu::PoolReport report;
    const GpuBackend owned({ .report = &report });
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    static_cast<void>(gpu.render(stack_frame(scene)));
    ASSERT_EQ(report.growths, 1U);
    ASSERT_TRUE(pixels_of(gpu.render(smaller)) == fresh);
}

// release_targets drops the pool with the other targets after a larger frame: the next frame
// starts from the starting pool again, grows it without strips, and equals a fresh backend's.
TEST(gpu_transparency, release_targets_then_render)
{
    const prep::PreparedScene scene = stack();
    const frame::FrameDesc f = stack_frame(scene);
    frame::FrameDesc larger = f;
    larger.view.render_width = WIDTH * 2;
    larger.view.render_height = HEIGHT * 2;
    larger.view.output_width = WIDTH * 2;
    larger.view.output_height = HEIGHT * 2;
    Pixels fresh;
    {
        const GpuBackend owned;
        upload(*owned, scene);
        fresh = pixels_of(owned->render(f));
    }
    render::gpu::PoolReport report;
    const GpuBackend owned({ .report = &report });
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    static_cast<void>(gpu.render(larger));
    ASSERT_TRUE(gpu.id_at(CX / 2, CY).has_value());
    gpu.release_targets();
    ASSERT_FALSE(gpu.id_at(CX / 2, CY).has_value());
    ASSERT_TRUE(pixels_of(gpu.render(f)) == fresh);
    ASSERT_EQ(report.strips, 0U);
    ASSERT_EQ(report.growths, 2U);
}

// The post pass empties every list it composites: the next frame, with the glass moved to the
// other half, shows none of the first frame's fragments.
TEST(gpu_transparency, heads_reset)
{
    prep::PreparedScene scene;
    scene.meshes = { square(-3.0), square(-2.0, 10.0, -10.0), square(-2.0, 10.0, 10.0) };
    scene.materials = { unlit(OPAQUE_COLOR), glass({ 1.0, 0.0, 0.0 }, 0.5, BlendMode::Blend) };
    std::array<frame::FrameDesc, 2> frames = { frame_of(), frame_of() };
    for (uint32_t side = 0; side < 2; ++side)
    {
        add_draw(frames.at(side), 0, 0, frame::DrawClass::Opaque);
        add_draw(frames.at(side), 1 + side, 1, frame::DrawClass::Blend);
    }
    Pixels fresh;
    {
        const GpuBackend owned;
        upload(*owned, scene);
        fresh = pixels_of(owned->render(frames[1]));
    }
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    const Pixels left = pixels_of(gpu.render(frames[0]));
    const Pixels right = pixels_of(gpu.render(frames[1]));
    ASSERT_TRUE(right == fresh);
    ASSERT_TRUE(left.at(CX / 2, CY) != right.at(CX / 2, CY));
}

// A pool capped below the frame's nodes renders the transparent passes in strips, halving those
// that still overflow: the image equals the unconstrained one.
TEST(gpu_transparency, strips)
{
    Pixels whole;
    {
        const GpuBackend owned;
        const prep::PreparedScene scene = stack();
        upload(*owned, scene);
        whole = pixels_of(owned->render(stack_frame(scene)));
    }
    render::gpu::PoolReport report;
    // 4096 nodes: 32-row strips need 12288, so each is halved twice before it fits.
    const GpuBackend owned({ .pool_limit = 4096 * render::gpu::NODE_BYTES, .report = &report });
    render::Backend &gpu = *owned;
    const prep::PreparedScene scene = stack();
    upload(gpu, scene);
    const frame::FrameDesc f = stack_frame(scene);
    for (int frame = 0; frame < 2; ++frame)
    {
        const Pixels image = pixels_of(gpu.render(f));
        ASSERT_EQ(report.capacity, uint64_t{ 4096 });
        ASSERT_EQ(report.strips, HEIGHT / 8);
        ASSERT_FALSE(report.truncated);
        ASSERT_EQ(report.needed, uint64_t{ WIDTH } * HEIGHT * 6);
        ASSERT_TRUE(image == whole);
    }
}

// The frame's stats carry the pool's report to the app: growths in that frame only, strips and
// truncation.
TEST(gpu_transparency, frame_stats)
{
    const prep::PreparedScene scene = stack();
    const frame::FrameDesc f = stack_frame(scene);
    const uint64_t needed = uint64_t{ WIDTH } * HEIGHT * 6;
    {
        const GpuBackend owned;
        upload(*owned, scene);
        static_cast<void>(owned->render(f));
        const render::FrameStats &stats = owned->stats();
        ASSERT_EQ(stats.pool_growths, 1U);
        ASSERT_EQ(stats.strips, 0U);
        ASSERT_EQ(stats.transparent_nodes, needed);
        ASSERT_FALSE(stats.truncated);
        static_cast<void>(owned->render(f));
        ASSERT_EQ(owned->stats().pool_growths, 0U);
    }
    {
        const GpuBackend owned({ .pool_limit = 4096 * render::gpu::NODE_BYTES });
        upload(*owned, scene);
        static_cast<void>(owned->render(f));
        ASSERT_EQ(owned->stats().strips, HEIGHT / 8);
        ASSERT_EQ(owned->stats().transparent_nodes, needed);
        ASSERT_FALSE(owned->stats().truncated);
    }
    // A single row that overflows the capped pool keeps the fragments that fit and says so.
    constexpr uint32_t nodes = 100;
    const GpuBackend owned({ .pool_limit = nodes * render::gpu::NODE_BYTES });
    upload(*owned, scene);
    const Pixels image = pixels_of(owned->render(f));
    ASSERT_TRUE(owned->stats().truncated);
    ASSERT_EQ(owned->stats().strips, HEIGHT);
    expect_rows_of_nodes(image, scene, nodes);
}

// With a transparent background, coverage is max(1 - mean(T), max(P)).
TEST(gpu_transparency, transparent_background)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0, 10.0, -10.0), square(-2.0, 10.0, 10.0) };
    const prep::Material clear = glass({ 0.25, 0.125, 0.0625 }, 0.5, BlendMode::Blend);
    const prep::Material tint = glass({ 1.0, 0.5, 0.25 }, 1.0, BlendMode::Multiply);
    scene.materials = { clear, tint };
    upload(gpu, scene);
    frame::FrameDesc f = frame_of();
    f.look.transparent_background = true;
    add_draw(f, 0, 0, frame::DrawClass::Blend);
    add_draw(f, 1, 1, frame::DrawClass::Blend);
    const render::Image &rendered = gpu.render(f);
    ASSERT_TRUE(rendered.has_alpha);
    const Pixels image = pixels_of(rendered);

    // Blend glass: P = 0.5 c, T = 0.5, so alpha 0.5 and straight color c.
    const Pixel left = image.at(CX / 2, CY);
    ASSERT_TRUE(std::abs(static_cast<int>(left[3]) - 128) <= 1);
    expect_codes(left, { 0.25, 0.125, 0.0625 }, 1, "blend glass");
    // Multiply glass keeps only its average darkening: T = (1, 0.5, 0.25), mean 7/12.
    const Pixel right = image.at(CX + (CX / 2), CY);
    const int alpha = static_cast<int>(std::floor(((1.0 - (7.0 / 12.0)) * 255.0) + 0.5));
    ASSERT_TRUE(std::abs(static_cast<int>(right[3]) - alpha) <= 1);
    ASSERT_EQ(right[0], uint8_t{ 0 });
}

// Transparent fragments leave the visibility buffer alone: a pixel under glass reports the
// opaque surface behind it, and glass over nothing reports nothing.
TEST(gpu_transparency, id_at)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-3.0, 10.0, -10.0), square(-2.0) };
    scene.materials = { unlit(OPAQUE_COLOR), glass({ 1.0, 0.0, 0.0 }, 0.5, BlendMode::Blend) };
    upload(gpu, scene);
    frame::FrameDesc f = frame_of();
    add_draw(f, 1, 1, frame::DrawClass::Blend);
    add_draw(f, 0, 0, frame::DrawClass::Opaque);
    static_cast<void>(gpu.render(f));
    const std::optional<render::Hit> under = gpu.id_at(CX / 2, CY);
    ASSERT_TRUE(under.has_value());
    ASSERT_EQ(under->draw, 1U);
    ASSERT_EQ(under->material, 0U);
    ASSERT_FALSE(gpu.id_at(CX + (CX / 2), CY).has_value());
}

// A frame without blend draws runs no transparent pass and allocates no pool or head pointers,
// and its image is the same whether or not the scene has blend materials.
TEST(gpu_transparency, no_blend_draws)
{
    render::gpu::PoolReport report{ .capacity = 7 };
    const GpuBackend owned({ .report = &report });
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-3.0, 10.0, -10.0) };
    scene.materials = { unlit(OPAQUE_COLOR) };
    upload(gpu, scene);
    ASSERT_EQ(gpu.limits({}).target_bytes_per_pixel, 28U);
    frame::FrameDesc f = frame_of(BACKGROUND);
    add_draw(f, 0, 0, frame::DrawClass::Opaque);
    const Pixels base = pixels_of(gpu.render(f));
    ASSERT_EQ(report.capacity, uint64_t{ 0 });
    for (const render::PassTime &pass : gpu.stats().passes)
    {
        ASSERT_TRUE(std::string_view(pass.pass).find("transparent") == std::string_view::npos);
    }

    scene.materials.push_back(glass({ 1.0, 0.0, 0.0 }, 0.5, BlendMode::Blend));
    upload(gpu, scene);
    ASSERT_EQ(gpu.limits({}).target_bytes_per_pixel, 28U + render::gpu::transparency_bytes_per_pixel({}));
    ASSERT_TRUE(pixels_of(gpu.render(f)) == base);
    ASSERT_EQ(report.capacity, uint64_t{ 0 });
}

namespace
{
    // The node's coverage, stored as a unorm8 code.
    double coverage_code(double a)
    {
        return std::floor((a * 255.0) + 0.5) / 255.0;
    }

    // A transmission fragment under the Unlit style: the base color c lets t through tinted by c
    // and shows (1 - t) c.
    Fragment unlit_transmission(const D3 &c, double t, double a)
    {
        return { { (1.0 - t) * c[0], (1.0 - t) * c[1], (1.0 - t) * c[2] },
                 coverage_code(a),
                 BlendMode::Transmission,
                 { t * c[0], t * c[1], t * c[2] } };
    }

} // namespace

// Transmission layers composite exactly among blend fragments: each adds its coverage of S and
// scales T by (1 - a) + a W, front to back with the others. The Unlit style makes S and W the
// base color's shares, values the nodes store exactly.
TEST(gpu_transparency, transmission_composite)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-3.0), square(-2.5), square(-2.0), square(-1.5) };
    const D3 near_color = { 0.25, 0.5, 0.75 };
    const D3 far_color = { 1.0, 0.5, 0.25 };
    const prep::Material front = glass({ 0.5, 0.25, 0.125 }, 0.5, BlendMode::Blend);
    scene.materials = { unlit(OPAQUE_COLOR) };
    scene.materials.push_back(transmissive(unlit(far_color, 0.5), 0.75, prep::AlphaClass::Blend, scene));
    scene.materials.push_back(transmissive(unlit(near_color), 0.5, prep::AlphaClass::Opaque, scene));
    scene.materials.push_back(front);
    upload(gpu, scene);
    frame::FrameDesc f = frame_of(BACKGROUND);
    f.look.style = frame::Style::Unlit;
    for (uint32_t i = 0; i < 4; ++i)
    {
        add_draw(f, i, i, class_of(scene.materials[i]));
    }
    const Pixels image = pixels_of(gpu.render(f));
    const std::vector<Fragment> fragments = { fragment_of(front), unlit_transmission(near_color, 0.5, 1.0),
                                              unlit_transmission(far_color, 0.75, 0.5) };
    const D3 want = display(composite(fragments, OPAQUE_COLOR, { 0.0, 0.0, 0.0 }), BACKGROUND);
    expect_codes(image.at(CX, CY), want, 1, "transmission among blend glass");

    // Without the opaque square, the background shows through every layer.
    frame::FrameDesc open = frame_of(BACKGROUND);
    open.look.style = frame::Style::Unlit;
    for (uint32_t i = 1; i < 4; ++i)
    {
        add_draw(open, i, i, class_of(scene.materials[i]));
    }
    const Pixels through = pixels_of(gpu.render(open));
    const D3 want_through = display(composite(fragments, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }), BACKGROUND);
    expect_codes(through.at(CX, CY), want_through, 1, "transmission over the background");
}

// Each channel of a node keeps its own precision: a dim one beside a bright one stays what it is.
TEST(gpu_transparency, transmission_keeps_dim_channels)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    for (const D3 &color : { D3{ 16.0, 0.011, 0.02 }, D3{ 0.02, 16.0, 0.011 }, D3{ 0.011, 0.02, 16.0 } })
    {
        prep::PreparedScene scene;
        scene.meshes = { square(-2.0) };
        scene.materials.push_back(transmissive(unlit(color), 0.5, prep::AlphaClass::Opaque, scene));
        upload(gpu, scene);
        const D3 background = { 0.9, 0.9, 0.9 };
        frame::FrameDesc f = frame_of(background);
        f.look.style = frame::Style::Unlit;
        add_draw(f, 0, 0, class_of(scene.materials[0]));
        const D3 want = display(
            composite({ unlit_transmission(color, 0.5, 1.0) }, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }), background
        );
        expect_codes(pixels_of(gpu.render(f)).at(CX, CY), want, 1, "transmission of a dim channel");
    }
}

// A masked transmissive surface below its cutoff appends nothing; above it, it covers fully
// whatever its opacity.
TEST(gpu_transparency, transmission_mask_coverage)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0, 10.0, -10.0), square(-2.0, 10.0, 10.0) };
    const D3 color = { 0.25, 0.5, 0.75 };
    scene.materials.push_back(transmissive(unlit(color, 0.25), 0.5, prep::AlphaClass::Mask, scene));
    scene.materials.push_back(transmissive(unlit(color, 0.75), 0.5, prep::AlphaClass::Mask, scene));
    upload(gpu, scene);
    frame::FrameDesc f = frame_of(BACKGROUND);
    f.look.style = frame::Style::Unlit;
    add_draw(f, 0, 0, frame::DrawClass::Blend);
    add_draw(f, 1, 1, frame::DrawClass::Blend);
    const Pixels image = pixels_of(gpu.render(f));
    const D3 background = display(composite({}, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }), BACKGROUND);
    expect_codes(image.at(CX / 2, CY), background, 1, "below the cutoff");
    const D3 covered =
        display(composite({ unlit_transmission(color, 0.5, 1.0) }, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }), BACKGROUND);
    expect_codes(image.at(CX + (CX / 2), CY), covered, 1, "above the cutoff");
}

// A layer slot that reads alpha takes the sRGB view of an image preparation gave no linear one.
TEST(gpu_transparency, transmission_through_an_srgb_images_alpha)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0) };
    const D3 color = { 0.25, 0.5, 0.75 };
    const uint32_t texture = mixed_scene::add_texture(
        scene, mixed_scene::image_of(
                   1, 1, prep::TexelFormat::RGBA8, true, [](double, double) { return std::array{ 1.0, 1.0, 1.0, 0.4 }; }
               )
    );
    scene.materials = { transmissive(unlit(color), 0.0f, prep::AlphaClass::Opaque, scene) };
    scene.layer_table.clear();
    render_test::append_block(
        scene.layer_table,
        prep::TransmissionParams{ .texture = mixed_scene::slot(texture, prep::Channel::A), .factor = 0.5f }
    );
    upload(gpu, scene);
    frame::FrameDesc f = frame_of(BACKGROUND);
    f.look.style = frame::Style::Unlit;
    add_draw(f, 0, 0, frame::DrawClass::Blend);
    const D3 want =
        display(composite({ unlit_transmission(color, 0.2, 1.0) }, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }), BACKGROUND);
    expect_codes(pixels_of(gpu.render(f)).at(CX, CY), want, 1, "transmission from alpha");
}

// The Solid style shows transmission as its own color over the background, unrefracted and
// untinted with neutral color: (1 - t) times the opaque surface's color plus t times the background.
TEST(gpu_transparency, transmission_solid_style)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0) };
    const prep::Material surface = dielectric({ 0.25, 0.5, 0.75 }, 0.5);
    scene.materials = { surface };
    scene.materials.push_back(transmissive(surface, 0.5, prep::AlphaClass::Opaque, scene));
    upload(gpu, scene);
    frame::FrameDesc f = frame_of(BACKGROUND);
    f.look.style = frame::Style::Solid;
    f.look.solid_color = frame::SolidColor::Neutral;
    add_draw(f, 0, 0, frame::DrawClass::Opaque);
    const D3 solid = decoded(pixels_of(gpu.render(f)).at(CX, CY));
    f.draws[0].material = 1;
    f.draws[0].draw_class = frame::DrawClass::Blend;
    const Pixels image = pixels_of(gpu.render(f));
    D3 want{};
    for (size_t c = 0; c < 3; ++c)
    {
        want.at(c) = (0.5 * solid.at(c)) + (0.5 * ref::srgb_decode(BACKGROUND.at(c)));
    }
    expect_codes(image.at(CX, CY), want, 1, "solid transmission");
}

// Under PBR the background's weight is the albedo times what the dielectric's specular lobes
// leave, read from the BRDF table with or without image light; metals let nothing through. Two
// backgrounds isolate the weight from the surface's own light.
TEST(gpu_transparency, transmission_background_weight)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0, 10.0, -10.0), square(-2.0, 10.0, 10.0) };
    const D3 albedo = { 1.0, 0.5, 0.25 };
    prep::Material metal = dielectric(albedo);
    metal.metallic = 1.0f;
    scene.materials.push_back(transmissive(dielectric(albedo), 1.0, prep::AlphaClass::Opaque, scene));
    scene.materials.push_back(transmissive(metal, 1.0, prep::AlphaClass::Opaque, scene));
    platform::ThreadPool pool(1);
    scene.brdf_table = prep::brdf_table(&pool);
    upload(gpu, scene);
    const auto render_over = [&](const D3 &background)
    {
        frame::FrameDesc f = frame_of(background);
        add_draw(f, 0, 0, frame::DrawClass::Blend);
        add_draw(f, 1, 1, frame::DrawClass::Blend);
        return pixels_of(gpu.render(f));
    };
    const Pixels white = render_over({ 1.0, 1.0, 1.0 });
    const Pixels black = render_over({ 0.0, 0.0, 0.0 });

    const uint32_t x = CX / 2;
    const double ndc_x = ((2.0 * (x + 0.5)) / WIDTH) - 1.0;
    const double ndc_y = ((2.0 * (CY + 0.5)) / HEIGHT) - 1.0;
    const double tan_half = std::tan(static_cast<double>(YFOV) / 2.0);
    const D3 ray = { ndc_x * tan_half * WIDTH / HEIGHT, ndc_y * tan_half, -1.0 };
    const double n_dot_v = 1.0 / std::sqrt((ray[0] * ray[0]) + (ray[1] * ray[1]) + 1.0);
    const std::array<double, 2> table = render_test::table_at(*scene.brdf_table, n_dot_v, 0.03);
    const double f0 = ref::f0_from_ior(1.5);
    const double single = ref::fss_ess(f0, 0.03, n_dot_v, table[0], table[1]);
    const double remainder = 1.0 - single - ref::fms_ems(f0, single, table[0], table[1]);
    const D3 on_white = decoded(white.at(x, CY));
    const D3 on_black = decoded(black.at(x, CY));
    for (size_t c = 0; c < 3; ++c)
    {
        ASSERT_NEAR(on_white.at(c) - on_black.at(c), albedo.at(c) * remainder, 0.01);
    }
    ASSERT_TRUE(white.at(CX + (CX / 2), CY) == black.at(CX + (CX / 2), CY));
}

// Scenes with transmission keep each node's extras beside the pool, and those with dispersion twice as many.
TEST(gpu_transparency, transmission_extras)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0) };
    scene.materials = { glass({ 1.0, 0.0, 0.0 }, 0.5, BlendMode::Blend) };
    const auto bytes = [&gpu, &scene]
    {
        upload(gpu, scene);
        return gpu.limits({}).target_bytes_per_pixel;
    };
    const uint32_t without = bytes();
    prep::Material splitting = with_volume(unlit({ 0.5, 0.5, 0.5 }), 1.0, scene);
    scene.materials.push_back(splitting);
    ASSERT_EQ(bytes(), without + 2 + render::BACKDROP_BYTES_PER_PIXEL);
    render_test::add_layer(splitting, prep::Layer::Dispersion, prep::DispersionParams{ 1.0f }, scene);
    scene.transmission.dispersion = true;
    scene.materials.back() = splitting;
    ASSERT_EQ(bytes(), without + 4 + render::BACKDROP_BYTES_PER_PIXEL);
}

// A smooth slab with a volume shows the backdrop where its refracted ray leaves, projected to the
// screen. Off the axis the ray bends toward it, so pixels over one wall half show the other near
// the split. The weight carries the volume's attenuation over the thickness, and a frame with the
// wall black gives the glass's own light. Each supersample factor resolves the shifted samples.
TEST(gpu_transparency, refraction_shift)
{
    const GpuBackend owned;
    refraction_cases::shift(*owned);
}

TEST(gpu_transparency, refraction_any_scale)
{
    const GpuBackend owned;
    refraction_cases::any_scale(*owned);
}

// In an orthographic view a slab refracts only where it tilts: the ray bends toward the slab's
// normal, sideways on the screen by the same amount everywhere on it.
TEST(gpu_transparency, refraction_orthographic)
{
    const GpuBackend owned;
    refraction_cases::orthographic(*owned);
}

// Content of the backdrop in front of the refracting node does not show through it at an offset:
// where a pixel's refracted ray lands on an opaque quad nearer than the glass, the pixel shows the
// wall behind it instead.
TEST(gpu_transparency, refraction_depth_guard)
{
    const GpuBackend owned;
    refraction_cases::depth_guard(*owned);
}

// Masked glass below its cutoff appends no node, so the slab's rays that land behind it show the
// wall.
TEST(gpu_transparency, refraction_masked_out_glass)
{
    const GpuBackend owned;
    refraction_cases::masked_out_glass(*owned);
}

// A refracting frame over the starting pool grows it and renders again; capped below its nodes, it
// renders in strips, resolving every strip's backdrop before any post samples it across strips.
// Each image equals the grown pool's. Dispersion adds 8 bytes to each node's extras.
TEST(gpu_transparency, refraction_growth_and_strips)
{
    for (const double dispersion : { 0.0, 10.0 })
    {
        const prep::PreparedScene scene = refracting_stack(dispersion);
        const frame::FrameDesc f = refracting_frame(scene);
        Pixels whole;
        {
            render::gpu::PoolReport report;
            const GpuBackend owned({ .report = &report });
            upload(*owned, scene);
            whole = pixels_of(owned->render(f));
            ASSERT_EQ(report.growths, 1U);
            ASSERT_TRUE(ran(*owned, "backdrop mips"));
            ASSERT_TRUE(pixels_of(owned->render(f)) == whole);
            ASSERT_EQ(report.growths, 1U);
        }
        render::gpu::PoolReport report;
        // 1536 nodes with their extras. At 3 nodes a pixel a 32-row strip needs 6144 and is halved twice.
        const uint64_t node = render::gpu::NODE_BYTES + (dispersion > 0.0 ? 16 : 8);
        const GpuBackend owned({ .pool_limit = 1536 * node, .report = &report });
        render::Backend &gpu = *owned;
        upload(gpu, scene);
        for (int frame = 0; frame < 2; ++frame)
        {
            const Pixels image = pixels_of(gpu.render(f));
            ASSERT_EQ(report.capacity, uint64_t{ 1536 });
            ASSERT_TRUE(report.strips > 1U);
            ASSERT_FALSE(report.truncated);
            ASSERT_EQ(report.needed, uint64_t{ WIDTH } * HEIGHT * 3);
            ASSERT_TRUE(image == whole);
        }
    }
}

// With nothing behind the glass, the backdrop is the background alone, so a refracting slab shows
// what the same glass without a volume does at the mirrored pixel. Environment backgrounds enter
// the backdrop exposed and scaled, the others join through the transmittance.
TEST(gpu_transparency, refraction_backgrounds)
{
    const GpuBackend owned;
    refraction_cases::backgrounds(*owned);
}

// An environment background enters the backdrop and refracts with the rest: with the sky split
// where the wall was, pixels near the split show its other side. Reflections off the slab look
// behind the eye, where the sky is all dark, so a frame under a dark sky gives the glass's own
// light plus the dark sky it lets through.
TEST(gpu_transparency, refraction_environment)
{
    const GpuBackend owned;
    refraction_cases::environment(*owned);
}

TEST(gpu_transparency, refraction_minified_environment)
{
    const GpuBackend owned;
    refraction_cases::minified_environment(*owned);
}

// Transmission that cannot refract costs nothing: no backdrop pass or memory. A volume adds the
// backdrop's bytes per pixel and caps the render's pixels, and styles other than PBR skip it.
// release_targets frees it with the other targets.
TEST(gpu_transparency, refraction_cost)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(1);
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0) };
    scene.materials.push_back(transmissive(dielectric(WHITE), 1.0, prep::AlphaClass::Opaque, scene));
    scene.brdf_table = prep::brdf_table(&pool);
    upload(gpu, scene);
    const render::Limits thin = gpu.limits({});
    frame::FrameDesc f = frame_of(BACKGROUND);
    add_all(f, scene);
    static_cast<void>(gpu.render(f));
    ASSERT_FALSE(has_pass(gpu, "backdrop"));

    prep::PreparedScene deep;
    deep.meshes = scene.meshes;
    deep.materials.push_back(with_volume(dielectric(WHITE), 1.0, deep));
    deep.brdf_table = scene.brdf_table;
    upload(gpu, deep);
    const render::Limits limits = gpu.limits({});
    ASSERT_EQ(limits.target_bytes_per_pixel, thin.target_bytes_per_pixel + render::BACKDROP_BYTES_PER_PIXEL);
    ASSERT_TRUE(limits.max_render_pixels < thin.max_render_pixels);
    gpu.release_targets();
    const uint64_t released = gpu.limits({}).target_bytes;
    static_cast<void>(gpu.render(f));
    ASSERT_TRUE(ran(gpu, "backdrop"));
    ASSERT_FALSE(has_pass(gpu, "backdrop mips"));
    ASSERT_TRUE(gpu.limits({}).target_bytes > released);
    gpu.release_targets();
    ASSERT_EQ(gpu.limits({}).target_bytes, released);

    for (const frame::Style style : { frame::Style::Solid, frame::Style::Unlit })
    {
        frame::FrameDesc styled = f;
        styled.look.style = style;
        static_cast<void>(gpu.render(styled));
        ASSERT_FALSE(has_pass(gpu, "backdrop"));
    }
}

// Blur alone refracts from the smallest code whose level reaches BACKDROP_MIN_LOD: one code below
// it, the scene builds no backdrop.
TEST(gpu_transparency, refraction_blur_threshold)
{
    const GpuBackend owned;
    refraction_cases::blur_threshold(*owned);
}

TEST(gpu_transparency, dispersion_spectrum)
{
    const GpuBackend owned;
    dispersion_cases::spectrum(*owned);
}

TEST(gpu_transparency, dispersion_unrelated_blur)
{
    const GpuBackend owned;
    dispersion_cases::unrelated_blur(*owned);
}

TEST(gpu_transparency, dispersion_lights)
{
    const GpuBackend owned;
    dispersion_cases::lights(*owned);
}

TEST(gpu_transparency, dispersion_beside_plain_glass)
{
    const GpuBackend owned;
    dispersion_cases::beside_plain_glass(*owned);
}

TEST(gpu_transparency, dispersion_in_front)
{
    const GpuBackend owned;
    dispersion_cases::in_front(*owned);
}

TEST(gpu_transparency, dispersion_behind_the_eye)
{
    const GpuBackend owned;
    dispersion_cases::behind_the_eye(*owned);
}

// A mirrored instance of a volume refracts as the unmirrored one: its winding flips back before
// its back faces cull, and its normal and thickness follow the mirror. The slab tilts, so a normal
// mirrored the wrong way moves the refraction.
TEST(gpu_transparency, refraction_mirrored_volume)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(1);
    prep::PreparedScene scene;
    add_wall(scene, -6.0, 0.0, { 0.25, 0.5, 0.75 }, { 0.75, 0.5, 0.25 });
    scene.meshes.push_back(square(0.0, 4.0));
    scene.materials.push_back(with_volume(dielectric(WHITE), 2.0, scene));
    scene.brdf_table = prep::brdf_table(&pool);
    upload(gpu, scene);
    const auto c = static_cast<float>(std::cos(0.5));
    const auto s = static_cast<float>(std::sin(0.5));
    const auto render_slab = [&](bool slab, bool mirror)
    {
        frame::FrameDesc f = frame_of(BACKGROUND);
        add_all(f, scene);
        // Mirroring x before the tilt maps the symmetric square onto itself, wound the other way.
        const float x = mirror ? -1.0f : 1.0f;
        f.instances.back().rows = { vec4{ c * x, 0.0f, s, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f },
                                    vec4{ -s * x, 0.0f, c, -2.0f } };
        f.draws.back().cull_back = true;
        f.draws.back().flip_winding = mirror;
        if (!slab)
        {
            f.draws.pop_back();
        }
        return pixels_of(gpu.render(f));
    };
    const Pixels plain = render_slab(true, false);
    const Pixels mirrored = render_slab(true, true);
    ASSERT_TRUE(plain.at(CX, CY) != render_slab(false, false).at(CX, CY));
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            expect_codes(mirrored.at(x, y), decoded(plain.at(x, y)), 1, "mirrored slab");
        }
    }
}

// From inside a volume the eye sees only the far sides of its faces, which cull, so the glass
// vanishes. Drawn, the same face would cover the view.
TEST(gpu_transparency, refraction_inside_a_volume)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(1);
    prep::PreparedScene scene;
    add_wall(scene, -6.0, 0.0, { 0.25, 0.5, 0.75 }, { 0.75, 0.5, 0.25 });
    prep::PreparedMesh far_side = square(-1.0);
    far_side.primitives[0].indices = { 0, 2, 1, 0, 3, 2 };
    far_side.primitives[0].normals.assign(4, vec3{ 0.0f, 0.0f, -1.0f });
    scene.meshes.push_back(std::move(far_side));
    scene.materials.push_back(with_volume(dielectric({ 1.0, 0.5, 0.25 }), 2.0, scene));
    scene.brdf_table = prep::brdf_table(&pool);
    upload(gpu, scene);
    const auto render_with = [&](bool face, bool cull)
    {
        frame::FrameDesc f = frame_of(BACKGROUND);
        add_all(f, scene);
        f.draws.back().cull_back = cull;
        if (!face)
        {
            f.draws.pop_back();
        }
        return pixels_of(gpu.render(f));
    };
    const Pixels without = render_with(false, true);
    ASSERT_TRUE(render_with(true, true) == without);
    ASSERT_TRUE(render_with(true, false).at(CX, CY) != without.at(CX, CY));
}

// Smooth thin glass has no blur and no offset, so it builds no backdrop at any width, even past
// 1024 pixels, where rough glass refracts from a smaller roughness, and stays an exact layer.
TEST(gpu_transparency, smooth_thin_glass_on_a_wide_render)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t wide = 1100;
    constexpr uint32_t rows = 4;
    platform::ThreadPool pool(1);
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0) };
    scene.materials.push_back(transmissive(dielectric(WHITE), 1.0, prep::AlphaClass::Opaque, scene));
    scene.brdf_table = prep::brdf_table(&pool);
    upload(gpu, scene);
    const double aspect = static_cast<double>(wide) / rows;
    const auto render_over = [&](const D3 &background)
    {
        frame::FrameDesc f = frame_of(background);
        frame::View &v = f.view;
        v.projection = perspective_reverse_z(YFOV, static_cast<float>(aspect), ZNEAR);
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.render_width = wide;
        v.render_height = rows;
        v.output_width = wide;
        v.output_height = rows;
        add_all(f, scene);
        Pixels image = pixels_of(gpu.render(f));
        ASSERT_FALSE(has_pass(gpu, "backdrop"));
        return image;
    };
    const Pixels white = render_over({ 1.0, 1.0, 1.0 });
    const Pixels black = render_over({ 0.0, 0.0, 0.0 });
    const uint32_t x = wide / 2;
    const uint32_t y = rows / 2;
    const double tan_half = std::tan(static_cast<double>(YFOV) / 2.0);
    const double ray_x = (((2.0 * (x + 0.5)) / wide) - 1.0) * tan_half * aspect;
    const double ray_y = (((2.0 * (y + 0.5)) / rows) - 1.0) * tan_half;
    const double n_dot_v = 1.0 / std::sqrt((ray_x * ray_x) + (ray_y * ray_y) + 1.0);
    const D3 on_white = decoded(white.at(x, y));
    const D3 on_black = decoded(black.at(x, y));
    for (size_t c = 0; c < 3; ++c)
    {
        ASSERT_NEAR(on_white.at(c) - on_black.at(c), remainder_at(*scene.brdf_table, n_dot_v), 0.01);
    }
}

// A draw switching between an opaque and a refracting material, as a material variant switches
// it, renders each frame as a backend that only ever drew that one.
TEST(gpu_transparency, transmission_variant_switch)
{
    platform::ThreadPool pool(1);
    prep::PreparedScene scene;
    add_wall(scene, -6.0, 0.0, { 0.25, 0.5, 0.75 }, { 0.75, 0.5, 0.25 });
    scene.meshes.push_back(square(-2.0, 1.0));
    const uint32_t slab = static_cast<uint32_t>(scene.meshes.size()) - 1;
    scene.materials.push_back(unlit({ 1.0, 0.5, 0.25 }));
    scene.materials.push_back(with_volume(dielectric(WHITE), 2.0, scene));
    scene.brdf_table = prep::brdf_table(&pool);
    const auto frame_with = [&](uint32_t material)
    {
        frame::FrameDesc f = frame_of(BACKGROUND);
        add_draw(f, 0, 0, frame::DrawClass::Opaque);
        add_draw(f, 1, 1, frame::DrawClass::Opaque);
        add_draw(f, slab, material, class_of(scene.materials[material]));
        return f;
    };
    const frame::FrameDesc opaque = frame_with(2);
    const frame::FrameDesc glass = frame_with(3);
    const auto fresh = [&](const frame::FrameDesc &f)
    {
        const GpuBackend owned;
        upload(*owned, scene);
        return pixels_of(owned->render(f));
    };
    const Pixels opaque_alone = fresh(opaque);
    const Pixels glass_alone = fresh(glass);
    ASSERT_TRUE(opaque_alone.at(CX, CY) != glass_alone.at(CX, CY));

    const GpuBackend owned;
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    ASSERT_TRUE(pixels_of(gpu.render(opaque)) == opaque_alone);
    ASSERT_TRUE(pixels_of(gpu.render(glass)) == glass_alone);
    ASSERT_TRUE(ran(gpu, "backdrop"));
    ASSERT_TRUE(pixels_of(gpu.render(opaque)) == opaque_alone);
    ASSERT_FALSE(has_pass(gpu, "backdrop"));
}
