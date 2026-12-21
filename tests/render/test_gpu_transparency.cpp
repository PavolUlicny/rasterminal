#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/gpu/transparency.h"
#include "src/render/image.h"
#include "tests/render/brdf_table.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The host references need IEEE results (CMakeLists.txt).
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace
{
    namespace ref = shared_math_cases::reference;
    using D3 = std::array<double, 3>;
    using Pixel = std::array<uint8_t, 4>;
    using prep::BlendMode;

    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    constexpr uint32_t WIDTH = 64;
    constexpr uint32_t HEIGHT = 48;

    // gpu_test::GpuBackend with transparency options, which only GPU builds have.
    class GpuBackend
    {
      public:
        explicit GpuBackend(const render::gpu::TransparencyOptions &transparency = {})
            : m_messages(std::make_shared<gpu_test::Messages>())
        {
            render::GpuOptions options;
            options.device = gpu_test::device_selector();
            options.on_message = gpu_test::collect_into(m_messages);
            auto made = render::gpu::create_gpu_backend(options, transparency);
            if (!made)
            {
                gpu_test::no_gpu("no GPU backend: " + made.error().message);
            }
            m_backend = std::move(*made);
        }

        ~GpuBackend() noexcept(false)
        {
            m_backend.reset();
            if (std::uncaught_exceptions() == m_uncaught)
            {
                gpu_test::expect_none(*m_messages);
            }
        }

        GpuBackend(const GpuBackend &) = delete;
        GpuBackend &operator=(const GpuBackend &) = delete;
        GpuBackend(GpuBackend &&) = delete;
        GpuBackend &operator=(GpuBackend &&) = delete;

        render::Backend &operator*() const { return *m_backend; }
        render::Backend *operator->() const { return m_backend.get(); }

      private:
        std::shared_ptr<gpu_test::Messages> m_messages;
        std::unique_ptr<render::Backend> m_backend;
        int m_uncaught = std::uncaught_exceptions();
    };

    void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        backend.upload(scene, progress);
    }

    // The image without row padding.
    struct Pixels
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> rgba;

        [[nodiscard]] Pixel at(uint32_t x, uint32_t y) const
        {
            const size_t i = ((size_t{ y } * width) + x) * 4;
            return { rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3] };
        }
        bool operator==(const Pixels &) const = default;
    };

    Pixels pixels_of(const render::Image &image)
    {
        Pixels p{ image.width, image.height, {} };
        for (uint32_t y = 0; y < image.height; ++y)
        {
            const uint8_t *row = image.row(y);
            p.rgba.insert(p.rgba.end(), row, row + (size_t{ image.width } * 4));
        }
        return p;
    }

    int code_of(double linear)
    {
        return static_cast<int>(std::floor((ref::srgb_encode(ref::clamp01(linear)) * 255.0) + 0.5));
    }

    // Fails unless every color channel's code is within `tolerance` of the linear value's code.
    void expect_codes(const Pixel &p, const D3 &linear, int tolerance, std::string_view what)
    {
        for (size_t c = 0; c < 3; ++c)
        {
            const int want = code_of(linear.at(c));
            if (std::abs(static_cast<int>(p.at(c)) - want) > tolerance)
            {
                ASSERT_FAIL(
                    std::string(what) + ": channel " + std::to_string(c) + " is " + std::to_string(p.at(c)) +
                    ", want " + std::to_string(want) + " (" + std::to_string(linear.at(c)) + ")"
                );
            }
        }
    }

    // The eye at the origin looking down -Z over a solid background of sRGB `background`, without
    // tone mapping, so a pixel shows its display value clamped to 1.
    frame::FrameDesc frame_of(const D3 &background = { 0.0, 0.0, 0.0 })
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        const vec3 color{ static_cast<float>(background[0]), static_cast<float>(background[1]),
                          static_cast<float>(background[2]) };
        f.look.background_colors = { color, color };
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

    // A square in the plane z = `z` facing +Z, `half` wide each way around (cx, 0).
    prep::PreparedMesh square(double z, double half = 10.0, double cx = 0.0)
    {
        const auto x0 = static_cast<float>(cx - half);
        const auto x1 = static_cast<float>(cx + half);
        const auto y = static_cast<float>(half);
        const auto depth = static_cast<float>(z);
        prep::PreparedPrimitive p;
        p.positions = { { x0, -y, depth }, { x1, -y, depth }, { x1, y, depth }, { x0, y, depth } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.vertex_count = 4;
        p.indices = { 0, 1, 2, 0, 2, 3 };
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    // Unlit, so a fragment's color is its base color and the expected values need no lighting.
    prep::Material unlit(const D3 &color, double alpha = 1.0)
    {
        prep::Material m;
        m.unlit = true;
        m.base_color = { static_cast<float>(color[0]), static_cast<float>(color[1]), static_cast<float>(color[2]),
                         static_cast<float>(alpha) };
        return m;
    }

    prep::Material glass(const D3 &color, double alpha, BlendMode mode)
    {
        prep::Material m = unlit(color, alpha);
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = mode;
        return m;
    }

    frame::DrawClass class_of(const prep::Material &m)
    {
        return m.alpha_class == prep::AlphaClass::Blend ? frame::DrawClass::Blend : frame::DrawClass::Opaque;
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

    // Values whose halves are exact, so the nodes' storage adds no error.
    constexpr D3 OPAQUE_COLOR = { 0.25, 0.5, 0.75 };
    constexpr D3 BACKGROUND = { 0.5, 0.25, 0.75 };
    constexpr uint32_t CX = WIDTH / 2;
    constexpr uint32_t CY = HEIGHT / 2;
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

// A single row that overflows the capped pool keeps the fragments that fit and says so.
TEST(gpu_transparency, truncated_row)
{
    render::gpu::PoolReport report;
    const GpuBackend owned({ .pool_limit = 100 * render::gpu::NODE_BYTES, .report = &report });
    render::Backend &gpu = *owned;
    const prep::PreparedScene scene = stack();
    upload(gpu, scene);
    static_cast<void>(gpu.render(stack_frame(scene)));
    ASSERT_TRUE(report.truncated);
    ASSERT_EQ(report.strips, HEIGHT);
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
    const GpuBackend owned({ .pool_limit = 100 * render::gpu::NODE_BYTES });
    upload(*owned, scene);
    static_cast<void>(owned->render(f));
    ASSERT_TRUE(owned->stats().truncated);
    ASSERT_EQ(owned->stats().strips, HEIGHT);
}

// Multiply glass over a colored background: each channel of T reaches the display.
TEST(gpu_transparency, transmittance)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0) };
    const prep::Material tint = glass({ 1.0, 0.5, 0.125 }, 1.0, BlendMode::Multiply);
    scene.materials = { tint };
    upload(gpu, scene);
    frame::FrameDesc f = frame_of({ 0.75, 0.75, 0.75 });
    add_draw(f, 0, 0, frame::DrawClass::Blend);
    const Pixels image = pixels_of(gpu.render(f));
    const D3 background = { 0.75, 0.75, 0.75 };
    const D3 want = display(composite({ fragment_of(tint) }, { 0.0, 0.0, 0.0 }, { 1.0, 1.0, 1.0 }), background);
    ASSERT_TRUE(want[0] > want[1] && want[1] > want[2]);
    expect_codes(image.at(CX, CY), want, 1, "tinted background");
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
    ASSERT_EQ(gpu.limits().target_bytes_per_pixel, 28U);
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
    ASSERT_EQ(gpu.limits().target_bytes_per_pixel, 28U + render::gpu::transparency_bytes_per_pixel(false));
    ASSERT_TRUE(pixels_of(gpu.render(f)) == base);
    ASSERT_EQ(report.capacity, uint64_t{ 0 });
}

namespace
{
    // A material's layer block as the layer table stores it.
    template <class Params> void append_block(std::vector<uint32_t> &table, const Params &params)
    {
        const size_t at = table.size();
        table.resize(at + prep::block_words<Params>());
        std::memcpy(table.data() + at, &params, sizeof(Params));
    }

    // `m` letting `transmission` of the light through, covered as `coverage` says, with its block
    // appended to `scene`'s layer table.
    prep::Material
    transmissive(prep::Material m, double transmission, prep::AlphaClass coverage, prep::PreparedScene &scene)
    {
        m.alpha_class = prep::AlphaClass::Blend;
        m.blend_mode = BlendMode::Transmission;
        m.coverage = coverage;
        m.layer_mask |= 1U << static_cast<uint32_t>(prep::Layer::Transmission);
        m.layer_offset = static_cast<uint32_t>(scene.layer_table.size());
        append_block(scene.layer_table, prep::TransmissionParams{ .factor = static_cast<float>(transmission) });
        scene.transmission.present = true;
        return m;
    }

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

    // A dielectric with nothing but transmission, smooth or with `roughness`.
    prep::Material dielectric(const D3 &color, double roughness = 0.0)
    {
        prep::Material m;
        m.base_color = { static_cast<float>(color[0]), static_cast<float>(color[1]), static_cast<float>(color[2]),
                         1.0f };
        m.metallic = 0.0f;
        m.roughness = static_cast<float>(roughness);
        return m;
    }

    D3 decoded(const Pixel &p)
    {
        return { ref::srgb_decode(p[0] / 255.0), ref::srgb_decode(p[1] / 255.0), ref::srgb_decode(p[2] / 255.0) };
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

// Scenes with transmission keep each node's extras beside the pool.
TEST(gpu_transparency, transmission_extras)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0) };
    scene.materials = { glass({ 1.0, 0.0, 0.0 }, 0.5, BlendMode::Blend) };
    upload(gpu, scene);
    const uint64_t without = gpu.limits().target_bytes_per_pixel;
    scene.materials.push_back(transmissive(unlit({ 0.5, 0.5, 0.5 }), 0.5, prep::AlphaClass::Opaque, scene));
    upload(gpu, scene);
    ASSERT_EQ(
        gpu.limits().target_bytes_per_pixel - without,
        uint64_t{ render::gpu::transparency_bytes_per_pixel(true) - render::gpu::transparency_bytes_per_pixel(false) }
    );
    ASSERT_EQ(render::gpu::transparency_bytes_per_pixel(true), 4U + 8U);
}
