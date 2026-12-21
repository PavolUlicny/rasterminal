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
#include "src/scene/scene.h"
#include "src/render/backend.h"
#include "src/render/backdrop.h"
#include "src/render/gpu/refraction.h"
#include "src/render/gpu/transparency.h"
#include "src/render/image.h"
#include "tests/render/brdf_table.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/environments.h"
#include "tests/render/gpu_test.h"
#include "tests/render/transmission_materials.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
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
    using render_test::transmissive;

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

namespace
{
    constexpr double IOR = 1.5;
    constexpr D3 WHITE = { 1.0, 1.0, 1.0 };
    constexpr D3 NEAR_COLOR = { 0.75, 0.5, 0.25 };

    // `m`, made transmissive, with a volume of `thickness` behind its surface.
    prep::Material with_volume(
        const prep::Material &m,
        double thickness,
        prep::PreparedScene &scene,
        const std::array<float, 3> &attenuation_color = { 1.0f, 1.0f, 1.0f },
        double attenuation_distance = 0.0
    )
    {
        return render_test::with_volume(
            transmissive(m, 1.0, prep::AlphaClass::Opaque, scene),
            prep::VolumeParams{ .thickness = static_cast<float>(thickness),
                                .attenuation_distance = static_cast<float>(attenuation_distance),
                                .attenuation_color = attenuation_color },
            scene
        );
    }

    // An eye at the origin looking down -Z over a `width` x `height` render: a pinhole whose half
    // angles have tangents half_x and half_y, or an orthographic view half_x by half_y each way.
    struct Eye
    {
        bool ortho = false;
        double half_x = 0.0;
        double half_y = 0.0;
        uint32_t width = 0;
        uint32_t height = 0;

        // The origin and direction of the ray through render position (sx, sy), in pixels from
        // the top left corner.
        [[nodiscard]] std::array<D3, 2> ray(double sx, double sy) const
        {
            const double nx = (2.0 * sx / width) - 1.0;
            const double ny = 1.0 - (2.0 * sy / height);
            if (ortho)
            {
                return { D3{ nx * half_x, ny * half_y, 0.0 }, D3{ 0.0, 0.0, -1.0 } };
            }
            return { D3{ 0.0, 0.0, 0.0 }, D3{ nx * half_x, ny * half_y, -1.0 } };
        }

        // The render x position of point `p`.
        [[nodiscard]] double screen_x(const D3 &p) const
        {
            const double nx = ortho ? p[0] / half_x : p[0] / (-p[2] * half_x);
            return ((nx * 0.5) + 0.5) * width;
        }

        // The x at which the ray through render position (sx, sy) meets the plane z = `z`.
        [[nodiscard]] double x_at(double sx, double sy, double z) const
        {
            const auto [o, r] = ray(sx, sy);
            return o[0] + (r[0] * (z - o[2]) / r[2]);
        }
    };

    Eye perspective_eye(uint32_t n)
    {
        const double tan_half = std::tan(static_cast<double>(YFOV) / 2.0);
        return { false, tan_half * WIDTH / HEIGHT, tan_half, WIDTH * n, HEIGHT * n };
    }

    // The smooth glass plane through (0, 0, `z`) with unit normal `n`, `thickness` deep, as the
    // render pixel (x, y) sees it: the render x position of the backdrop it shows, which is where
    // its refracted ray leaves the volume, and the cosine of its view angle.
    struct Refracted
    {
        double sample_x = 0.0;
        double n_dot_v = 0.0;
    };

    Refracted refracted_at(const Eye &eye, double z, const D3 &n, double thickness, uint32_t x, uint32_t y)
    {
        const auto [o, r] = eye.ray(x + 0.5, y + 0.5);
        const double t = ((n[2] * (z - o[2])) - (n[0] * o[0]) - (n[1] * o[1])) / ref::dot(r, n);
        const D3 p = { o[0] + (r[0] * t), o[1] + (r[1] * t), o[2] + (r[2] * t) };
        const double length = std::sqrt(ref::dot(r, r));
        const D3 v = { -r[0] / length, -r[1] / length, -r[2] / length };
        const D3 d = ref::refraction_direction(n, v, IOR);
        const D3 exit = { p[0] + (d[0] * thickness), p[1] + (d[1] * thickness), p[2] + (d[2] * thickness) };
        return { eye.screen_x(exit), ref::dot(n, v) };
    }

    // The background weight of a white, smooth dielectric seen at `n_dot_v`.
    double remainder_at(const prep::PreparedImage &table, double n_dot_v)
    {
        const std::array<double, 2> t = render_test::table_at(table, n_dot_v, 0.03);
        const double f0 = ref::f0_from_ior(IOR);
        const double single = ref::fss_ess(f0, 0.03, n_dot_v, t[0], t[1]);
        return 1.0 - single - ref::fms_ems(f0, single, t[0], t[1]);
    }

    bool has_pass(const render::Backend &backend, std::string_view name)
    {
        const std::vector<render::PassTime> &passes = backend.stats().passes;
        return std::ranges::any_of(passes, [&](const render::PassTime &p) { return p.pass == name; });
    }

    // Opaque, unlit wall halves at z = `z` meeting at x = `split`: `left` and `right` colored.
    void add_wall(prep::PreparedScene &scene, double z, double split, const D3 &left, const D3 &right)
    {
        scene.meshes.push_back(square(z, (split + 40.0) / 2.0, (split - 40.0) / 2.0));
        scene.meshes.push_back(square(z, (40.0 - split) / 2.0, (split + 40.0) / 2.0));
        scene.materials.push_back(unlit(left));
        scene.materials.push_back(unlit(right));
    }

    void add_all(frame::FrameDesc &f, const prep::PreparedScene &scene)
    {
        for (uint32_t i = 0; i < scene.meshes.size(); ++i)
        {
            add_draw(f, i, i, class_of(scene.materials[i]));
        }
    }

    // Checks each output pixel of row CY whose render samples all show one wall half clear of the
    // split: its display value is the glass's own light, from `own`, plus each sample's weight
    // times the half its refracted ray shows. Returns the pixels whose half the refraction changed.
    uint32_t expect_refracted_row(
        const Pixels &image,
        const Pixels &own,
        uint32_t n,
        const std::function<Refracted(uint32_t, uint32_t)> &at,
        double split_x,
        const std::function<D3(double)> &weight,
        const D3 &left,
        const D3 &right
    )
    {
        uint32_t changed = 0;
        for (uint32_t ox = 0; ox < WIDTH; ++ox)
        {
            D3 sum = { 0.0, 0.0, 0.0 };
            bool clear = true;
            bool moved = false;
            for (uint32_t j = 0; j < n && clear; ++j)
            {
                for (uint32_t i = 0; i < n && clear; ++i)
                {
                    const uint32_t x = (ox * n) + i;
                    const uint32_t y = (CY * n) + j;
                    const Refracted r = at(x, y);
                    clear = std::abs(r.sample_x - split_x) > 1.5 && std::abs(x + 0.5 - split_x) > 1.5;
                    const bool on_left = r.sample_x < split_x;
                    moved = moved || on_left != (x + 0.5 < split_x);
                    const D3 w = weight(r.n_dot_v);
                    for (size_t c = 0; c < 3; ++c)
                    {
                        sum.at(c) += w.at(c) * (on_left ? left : right).at(c) / (n * n);
                    }
                }
            }
            if (!clear)
            {
                continue;
            }
            const D3 base = decoded(own.at(ox, CY));
            const D3 want = { base[0] + sum[0], base[1] + sum[1], base[2] + sum[2] };
            expect_codes(image.at(ox, CY), want, 1, "refracted pixel " + std::to_string(ox));
            changed += moved ? 1 : 0;
        }
        return changed;
    }
} // namespace

// A smooth slab with a volume shows the backdrop where its refracted ray leaves, projected to the
// screen. Off the axis the ray bends toward it, so pixels over one wall half show the other near
// the split. The weight carries the volume's attenuation over the thickness, and a frame with the
// wall black gives the glass's own light. Each supersample factor resolves the shifted samples.
TEST(gpu_transparency, refraction_shift)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr double thickness = 3.0;
    constexpr double distance = 6.0;
    const std::array<float, 3> attenuation = { 0.5f, 0.75f, 1.0f };
    const D3 left = { 0.25, 0.5, 0.75 };
    const D3 right = { 0.75, 0.5, 0.25 };
    platform::ThreadPool pool(1);
    const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
    for (uint32_t n = 1; n <= 4; ++n)
    {
        const Eye eye = perspective_eye(n);
        // The split sits at 0.8 of the width, where the samples move inward by several pixels.
        const double split_x = 0.8 * eye.width;
        const double split = eye.x_at(split_x, eye.height / 2.0, -4.0);
        const auto scene_with = [&](const D3 &l, const D3 &r)
        {
            prep::PreparedScene scene;
            add_wall(scene, -4.0, split, l, r);
            scene.meshes.push_back(square(-2.0));
            scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene, attenuation, distance));
            scene.brdf_table = table;
            return scene;
        };
        const auto render_wall = [&](const D3 &l, const D3 &r)
        {
            const prep::PreparedScene scene = scene_with(l, r);
            upload(gpu, scene);
            frame::FrameDesc f = frame_of(BACKGROUND);
            f.view.supersample = n;
            f.view.render_width = WIDTH * n;
            f.view.render_height = HEIGHT * n;
            add_all(f, scene);
            return pixels_of(gpu.render(f));
        };
        const Pixels own = render_wall({ 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 });
        const Pixels image = render_wall(left, right);
        ASSERT_TRUE(has_pass(gpu, "backdrop"));
        const auto weight = [&](double n_dot_v)
        {
            const double r = remainder_at(*table, n_dot_v);
            D3 w{};
            for (size_t c = 0; c < 3; ++c)
            {
                w.at(c) = r * std::pow(static_cast<double>(attenuation.at(c)), thickness / distance);
            }
            return w;
        };
        const auto at = [&](uint32_t x, uint32_t y)
        { return refracted_at(eye, -2.0, { 0.0, 0.0, 1.0 }, thickness, x, y); };
        const uint32_t changed = expect_refracted_row(image, own, n, at, split_x, weight, left, right);
        if (changed < 2)
        {
            ASSERT_FAIL("only " + std::to_string(changed) + " pixels changed halves at factor " + std::to_string(n));
        }
    }
}

// In an orthographic view a slab refracts only where it tilts: the ray bends toward the slab's
// normal, sideways on the screen by the same amount everywhere on it.
TEST(gpu_transparency, refraction_orthographic)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr double thickness = 3.0;
    constexpr double tilt = 0.5;
    constexpr double ymag = 2.0;
    const D3 left = { 0.25, 0.5, 0.75 };
    const D3 right = { 0.75, 0.5, 0.25 };
    const Eye eye{ true, ymag * WIDTH / HEIGHT, ymag, WIDTH, HEIGHT };
    const D3 normal = { std::sin(tilt), 0.0, std::cos(tilt) };
    const double split_x = 0.5 * WIDTH;
    platform::ThreadPool pool(1);
    const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
    const auto render_wall = [&](const D3 &l, const D3 &r)
    {
        prep::PreparedScene scene;
        add_wall(scene, -8.0, 0.0, l, r);
        scene.meshes.push_back(square(0.0, 4.0));
        scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene));
        scene.brdf_table = table;
        upload(gpu, scene);
        frame::FrameDesc f = frame_of(BACKGROUND);
        frame::View &v = f.view;
        v.projection =
            orthographic_reverse_z(static_cast<float>(ymag), static_cast<float>(WIDTH) / HEIGHT, 0.1f, 100.0f);
        v.projection_kind = scene::Projection::Orthographic;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.znear = 0.1f;
        f.scene_diameter = 16.0f;
        add_all(f, scene);
        const auto c = static_cast<float>(std::cos(tilt));
        const auto s = static_cast<float>(std::sin(tilt));
        f.instances.back().rows = { vec4{ c, 0.0f, s, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f },
                                    vec4{ -s, 0.0f, c, -2.0f } };
        return pixels_of(gpu.render(f));
    };
    const Pixels own = render_wall({ 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 });
    const Pixels image = render_wall(left, right);
    const auto weight = [&](double n_dot_v)
    {
        const double r = remainder_at(*table, n_dot_v);
        return D3{ r, r, r };
    };
    const auto at = [&](uint32_t x, uint32_t y) { return refracted_at(eye, -2.0, normal, thickness, x, y); };
    const uint32_t changed = expect_refracted_row(image, own, 1, at, split_x, weight, left, right);
    ASSERT_TRUE(changed >= 2);
}

// Content of the backdrop in front of the refracting node does not show through it at an offset:
// where a pixel's refracted ray lands on an opaque quad nearer than the glass, the pixel shows the
// wall behind it instead.
TEST(gpu_transparency, refraction_depth_guard)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr double thickness = 3.0;
    const Eye eye = perspective_eye(1);
    // The near quad covers the screen left of `edge_x`, past which pixels shift onto it.
    const double edge_x = 0.8 * WIDTH;
    const double edge = eye.x_at(edge_x, HEIGHT / 2.0, -1.0);
    platform::ThreadPool pool(1);
    const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
    const auto render_wall = [&](const D3 &wall)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(square(-4.0));
        scene.materials.push_back(unlit(wall));
        scene.meshes.push_back(square(-1.0, (edge + 40.0) / 2.0, (edge - 40.0) / 2.0));
        scene.materials.push_back(unlit(NEAR_COLOR));
        scene.meshes.push_back(square(-2.0));
        scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene));
        scene.brdf_table = table;
        upload(gpu, scene);
        frame::FrameDesc f = frame_of(BACKGROUND);
        add_all(f, scene);
        return pixels_of(gpu.render(f));
    };
    const D3 wall = { 0.25, 0.5, 0.75 };
    const Pixels own = render_wall({ 0.0, 0.0, 0.0 });
    const Pixels image = render_wall(wall);
    uint32_t guarded = 0;
    for (uint32_t x = 0; x < WIDTH; ++x)
    {
        const Refracted r = refracted_at(eye, -2.0, { 0.0, 0.0, 1.0 }, thickness, x, CY);
        if (x + 0.5 < edge_x + 1.5 || r.sample_x > edge_x - 1.5)
        {
            continue;
        }
        const double w = remainder_at(*table, r.n_dot_v);
        const D3 base = decoded(own.at(x, CY));
        expect_codes(
            image.at(x, CY), { base[0] + (w * wall[0]), base[1] + (w * wall[1]), base[2] + (w * wall[2]) }, 1,
            "guarded pixel " + std::to_string(x)
        );
        ++guarded;
    }
    ASSERT_TRUE(guarded >= 2);
}

namespace
{
    // A refracting slab between blend layers over a two-colored wall: three nodes per pixel, with
    // the backdrop holding the layer behind the slab.
    prep::PreparedScene refracting_stack()
    {
        prep::PreparedScene scene;
        add_wall(scene, -4.0, 0.5, { 0.25, 0.5, 0.75 }, { 0.75, 0.5, 0.25 });
        scene.meshes.push_back(square(-3.0));
        scene.materials.push_back(glass({ 1.0, 0.25, 0.25 }, 0.5, BlendMode::Blend));
        scene.meshes.push_back(square(-2.0));
        scene.materials.push_back(with_volume(dielectric({ 0.75, 1.0, 0.75 }, 0.6), 2.0, scene));
        scene.meshes.push_back(square(-1.5));
        scene.materials.push_back(glass({ 0.25, 0.25, 1.0 }, 0.25, BlendMode::Blend));
        platform::ThreadPool pool(1);
        scene.brdf_table = prep::brdf_table(&pool);
        // Rough enough for level 2 at this width.
        scene.transmission.max_blur = 0.6f;
        return scene;
    }

    frame::FrameDesc refracting_frame(const prep::PreparedScene &scene)
    {
        frame::FrameDesc f = frame_of(BACKGROUND);
        add_all(f, scene);
        return f;
    }
} // namespace

// A refracting frame over the starting pool grows it and renders again; capped below its nodes, it
// renders in strips, resolving every strip's backdrop before any post samples it across strips.
// Each image equals the grown pool's.
TEST(gpu_transparency, refraction_growth_and_strips)
{
    const prep::PreparedScene scene = refracting_stack();
    const frame::FrameDesc f = refracting_frame(scene);
    Pixels whole;
    {
        render::gpu::PoolReport report;
        const GpuBackend owned({ .report = &report });
        upload(*owned, scene);
        whole = pixels_of(owned->render(f));
        ASSERT_EQ(report.growths, 1U);
        ASSERT_TRUE(has_pass(*owned, "backdrop mips"));
        ASSERT_TRUE(pixels_of(owned->render(f)) == whole);
        ASSERT_EQ(report.growths, 1U);
    }
    render::gpu::PoolReport report;
    // 3 nodes a pixel: 16-row strips need 3072 and are halved once.
    const GpuBackend owned({ .pool_limit = 2048 * render::gpu::NODE_BYTES, .report = &report });
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    for (int frame = 0; frame < 2; ++frame)
    {
        const Pixels image = pixels_of(gpu.render(f));
        ASSERT_TRUE(report.strips > 1U);
        ASSERT_FALSE(report.truncated);
        ASSERT_EQ(report.needed, uint64_t{ WIDTH } * HEIGHT * 3);
        ASSERT_TRUE(image == whole);
    }
}

// With nothing behind the glass, the backdrop is the background alone, so a refracting slab shows
// what the same glass without a volume does at the mirrored pixel. Environment backgrounds enter
// the backdrop exposed and scaled, the others join through the transmittance.
TEST(gpu_transparency, refraction_backgrounds)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(1);
    prep::PreparedScene scene;
    scene.meshes = { square(-2.0, 10.0, -10.0), square(-2.0, 10.0, 10.0) };
    scene.materials.push_back(with_volume(dielectric({ 1.0, 0.75, 0.5 }), 1.0, scene));
    scene.materials.push_back(transmissive(dielectric({ 1.0, 0.75, 0.5 }), 1.0, prep::AlphaClass::Opaque, scene));
    scene.brdf_table = prep::brdf_table(&pool);
    scene.environments.push_back(render_test::uniform_environment(0.5f, pool));
    upload(gpu, scene);
    const std::array<frame::Background, 4> backgrounds = { frame::Background::Color, frame::Background::Gradient,
                                                           frame::Background::Environment, frame::Background::Color };
    for (size_t b = 0; b < backgrounds.size(); ++b)
    {
        frame::FrameDesc f = frame_of(BACKGROUND);
        f.look.background = backgrounds.at(b);
        f.look.background_colors = { vec3{ 0.25f, 0.5f, 0.75f }, vec3{ 0.75f, 0.5f, 0.25f } };
        f.look.transparent_background = b == 3;
        f.look.exposure = 1.0f;
        add_all(f, scene);
        const Pixels image = pixels_of(gpu.render(f));
        ASSERT_TRUE(has_pass(gpu, "backdrop"));
        for (const uint32_t y : { 2U, CY, HEIGHT - 3 })
        {
            for (const uint32_t x : { 4U, CX / 2 })
            {
                const Pixel volume = image.at(x, y);
                const Pixel thin = image.at(WIDTH - 1 - x, y);
                for (size_t c = 0; c < 4; ++c)
                {
                    if (std::abs(static_cast<int>(volume.at(c)) - static_cast<int>(thin.at(c))) > 1)
                    {
                        ASSERT_FAIL(
                            "background " + std::to_string(b) + " at " + std::to_string(x) + "," + std::to_string(y) +
                            " channel " + std::to_string(c) + ": " + std::to_string(volume.at(c)) + " against " +
                            std::to_string(thin.at(c))
                        );
                    }
                }
            }
        }
    }
}

// An environment background enters the backdrop and refracts with the rest: with the sky split
// where the wall was, pixels near the split show its other side. Reflections off the slab look
// behind the eye, where the sky is all dark, so a frame under a dark sky gives the glass's own
// light plus the dark sky it lets through.
TEST(gpu_transparency, refraction_environment)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr double thickness = 3.0;
    constexpr D3 dark = { 0.25, 0.25, 0.25 };
    constexpr D3 bright = { 0.75, 0.5, 1.0 };
    const Eye eye = perspective_eye(1);
    const double split_x = 0.8 * WIDTH;
    // The tangent of the split's angle from the view axis.
    const double split = ((2.0 * split_x / WIDTH) - 1.0) * eye.half_x;
    platform::ThreadPool pool(4);
    const std::shared_ptr<const prep::PreparedImage> table = prep::brdf_table(&pool);
    const auto render_under = [&](const std::function<D3(const D3 &)> &sky)
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(square(-2.0));
        scene.materials.push_back(with_volume(dielectric(WHITE), thickness, scene));
        scene.brdf_table = table;
        // Wide enough that the background blends across the split over a fraction of a pixel.
        scene.environments.push_back(render_test::environment_of(sky, pool, 512));
        upload(gpu, scene);
        frame::FrameDesc f = frame_of();
        f.look.background = frame::Background::Environment;
        add_all(f, scene);
        return pixels_of(gpu.render(f));
    };
    const Pixels own = render_under([&](const D3 &) { return dark; });
    const Pixels image = render_under([&](const D3 &d) { return d[2] < 0.0 && d[0] > -d[2] * split ? bright : dark; });
    const auto weight = [&](double n_dot_v)
    {
        const double r = remainder_at(*table, n_dot_v);
        return D3{ r, r, r };
    };
    const auto at = [&](uint32_t x, uint32_t y) { return refracted_at(eye, -2.0, { 0.0, 0.0, 1.0 }, thickness, x, y); };
    const D3 lift = { bright[0] - dark[0], bright[1] - dark[1], bright[2] - dark[2] };
    const uint32_t changed = expect_refracted_row(image, own, 1, at, split_x, weight, { 0.0, 0.0, 0.0 }, lift);
    ASSERT_TRUE(changed >= 2);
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
    const render::Limits thin = gpu.limits();
    frame::FrameDesc f = frame_of(BACKGROUND);
    add_all(f, scene);
    static_cast<void>(gpu.render(f));
    ASSERT_FALSE(has_pass(gpu, "backdrop"));

    prep::PreparedScene deep;
    deep.meshes = scene.meshes;
    deep.materials.push_back(with_volume(dielectric(WHITE), 1.0, deep));
    deep.brdf_table = scene.brdf_table;
    upload(gpu, deep);
    const render::Limits limits = gpu.limits();
    ASSERT_EQ(limits.target_bytes_per_pixel, thin.target_bytes_per_pixel + render::gpu::BACKDROP_BYTES_PER_PIXEL);
    ASSERT_TRUE(limits.max_render_pixels < thin.max_render_pixels);
    gpu.release_targets();
    const uint64_t budget = gpu.limits().target_budget;
    static_cast<void>(gpu.render(f));
    ASSERT_TRUE(has_pass(gpu, "backdrop"));
    ASSERT_FALSE(has_pass(gpu, "backdrop mips"));
    ASSERT_TRUE(gpu.limits().target_budget < budget);
    gpu.release_targets();
    ASSERT_EQ(gpu.limits().target_budget, budget);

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
    render::Backend &gpu = *owned;
    platform::ThreadPool pool(1);
    const uint32_t r_min =
        render::backdrop_r_min(render::backdrop_width_scale(WIDTH), render::backdrop_chain_top(WIDTH, HEIGHT));
    ASSERT_TRUE(r_min < 256U);
    for (const uint32_t code : { r_min - 1, r_min })
    {
        const double roughness = code / 255.0;
        prep::PreparedScene scene;
        scene.meshes = { square(-2.0) };
        scene.materials.push_back(transmissive(dielectric(WHITE, roughness), 1.0, prep::AlphaClass::Opaque, scene));
        scene.transmission.max_blur = static_cast<float>(roughness);
        scene.brdf_table = prep::brdf_table(&pool);
        upload(gpu, scene);
        frame::FrameDesc f = frame_of(BACKGROUND);
        add_all(f, scene);
        static_cast<void>(gpu.render(f));
        ASSERT_EQ(has_pass(gpu, "backdrop"), code == r_min);
    }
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
    ASSERT_TRUE(has_pass(gpu, "backdrop"));
    ASSERT_TRUE(pixels_of(gpu.render(opaque)) == opaque_alone);
    ASSERT_FALSE(has_pass(gpu, "backdrop"));
}
