#include "tests/test.h"

#include "src/app/terminal/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/progress.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/gpu/transparency.h"
#include "src/render/image.h"
#include "src/scene/types.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/render/gpu_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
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
    using F3 = std::array<float, 3>;
    using Pixel = std::array<uint8_t, 4>;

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

    // The linear value whose encoding is exactly code k, so quantizing to the plane's 11 or 10 bits
    // and then to 8 gives k back.
    double linear_of_code(int k)
    {
        return ref::srgb_decode(k / 255.0);
    }

    void expect_near(int got, int want, int tolerance, const std::string &what)
    {
        if (std::abs(got - want) > tolerance)
        {
            ASSERT_FAIL(what + " is " + std::to_string(got) + ", want " + std::to_string(want));
        }
    }

    std::string where(uint32_t x, uint32_t y)
    {
        return "(" + std::to_string(x) + ", " + std::to_string(y) + ")";
    }

    // An orthographic camera at the origin looking down -Z, one world unit per output pixel: image
    // point (x, y), from the top-left corner with y down, is world (x - width / 2, height / 2 - y).
    // A solid background of sRGB `background`, no tone mapping, so a pixel shows its display value
    // clamped to 1.
    frame::FrameDesc frame_of(uint32_t width, uint32_t height, uint32_t n, const D3 &background = { 0.0, 0.0, 0.0 })
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        const vec3 color{ static_cast<float>(background[0]), static_cast<float>(background[1]),
                          static_cast<float>(background[2]) };
        f.look.background_colors = { color, color };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        v.projection = orthographic_reverse_z(
            static_cast<float>(height) * 0.5f, static_cast<float>(width) / static_cast<float>(height), 0.1f, 100.0f
        );
        v.projection_kind = scene::Projection::Orthographic;
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        v.znear = 0.1f;
        v.supersample = n;
        v.render_width = width * n;
        v.render_height = height * n;
        v.output_width = width;
        v.output_height = height;
        return f;
    }

    // Quads in the plane z = `z`, each given by its image-space corners in order around it.
    struct QuadMesh
    {
        uint32_t width = 0;
        uint32_t height = 0;
        double z = -1.0;
        prep::PreparedPrimitive primitive;

        void add(const std::array<std::array<double, 2>, 4> &corners)
        {
            const auto first = static_cast<uint32_t>(primitive.positions.size());
            for (const std::array<double, 2> &c : corners)
            {
                primitive.positions.emplace_back(
                    static_cast<float>(c[0] - (width * 0.5)), static_cast<float>((height * 0.5) - c[1]),
                    static_cast<float>(z)
                );
            }
            for (const uint32_t i : { 0U, 1U, 2U, 0U, 2U, 3U })
            {
                primitive.indices.push_back(first + i);
            }
        }

        // The axis-aligned rectangle [x0, x1] by [y0, y1].
        void add_rect(double x0, double y0, double x1, double y1)
        {
            add({ { { x0, y0 }, { x1, y0 }, { x1, y1 }, { x0, y1 } } });
        }

        [[nodiscard]] prep::PreparedMesh mesh() const
        {
            prep::PreparedPrimitive p = primitive;
            p.normals.assign(p.positions.size(), vec3{ 0.0f, 0.0f, 1.0f });
            p.vertex_count = static_cast<uint32_t>(p.positions.size());
            prep::PreparedMesh m;
            m.primitives.push_back(std::move(p));
            return m;
        }
    };

    // Unlit, so a fragment's color is its linear base color.
    prep::Material unlit(const D3 &color)
    {
        prep::Material m;
        m.unlit = true;
        m.double_sided = true;
        m.base_color = { static_cast<float>(color[0]), static_cast<float>(color[1]), static_cast<float>(color[2]),
                         1.0f };
        return m;
    }

    void add_draw(frame::FrameDesc &f, uint32_t mesh, uint32_t material)
    {
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        f.draws.push_back(draw);
        frame::InstanceTransform t;
        t.rows = { vec4{ 1.0f, 0.0f, 0.0f, 0.0f }, vec4{ 0.0f, 1.0f, 0.0f, 0.0f }, vec4{ 0.0f, 0.0f, 1.0f, 0.0f } };
        f.instances.push_back(t);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    // One unlit mesh per (mesh, color) pair, drawn in order.
    struct Scene
    {
        prep::PreparedScene prepared;

        void add(const QuadMesh &quads, const D3 &color)
        {
            prepared.meshes.push_back(quads.mesh());
            prepared.materials.push_back(unlit(color));
        }

        void draw_all(frame::FrameDesc &f) const
        {
            for (uint32_t i = 0; i < prepared.meshes.size(); ++i)
            {
                add_draw(f, i, i);
            }
        }
    };

    Pixels draw_frame(render::Backend &gpu, const Scene &scene, frame::FrameDesc f)
    {
        scene.draw_all(f);
        return pixels_of(gpu.render(f));
    }

    // The FXAA test image at `width` by `height`: a quad whose left and right sides are vertical at
    // x = 8 and x = width - 8, whose bottom is horizontal at y = height - 8, and whose top rises one
    // pixel in four from y = 10.3 at the left. No pixel center lies on an edge.
    QuadMesh slanted(uint32_t width, uint32_t height)
    {
        QuadMesh q{ .width = width, .height = height };
        const double left = 8.0;
        const double right = width - 8.0;
        const double bottom = height - 8.0;
        q.add({ { { left, 10.3 }, { right, 10.3 + ((right - left) / 4.0) }, { right, bottom }, { left, bottom } } });
        return q;
    }

    bool inside_slanted(uint32_t width, uint32_t height, double x, double y)
    {
        const double left = 8.0;
        const double right = width - 8.0;
        const double bottom = height - 8.0;
        return x > left && x < right && y < bottom && y > 10.3 + ((x - left) / 4.0);
    }

    // The backends' FXAA on the host in float, over an image of encoded colors; what each branch
    // decided.
    namespace fxaa
    {
        constexpr std::array<float, 5> STEPS = { 1.0f, 1.5f, 2.0f, 4.0f, 12.0f };

        struct Image
        {
            uint32_t width = 0;
            uint32_t height = 0;
            std::vector<F3> colors;

            [[nodiscard]] F3 at(int x, int y) const
            {
                const auto cx = static_cast<uint32_t>(std::clamp(x, 0, static_cast<int>(width) - 1));
                const auto cy = static_cast<uint32_t>(std::clamp(y, 0, static_cast<int>(height) - 1));
                return colors[(size_t{ cy } * width) + cx];
            }
            [[nodiscard]] float luma(int x, int y) const
            {
                const F3 c = at(x, y);
                return ((0.299f * c[0]) + (0.587f * c[1])) + (0.114f * c[2]);
            }
            // The filtered fetch at (hx / 2, hy / 2) in texels, from a texel's center.
            [[nodiscard]] float fetch(int hx, int hy) const
            {
                const auto low = [](int h) { return h >= 0 ? h / 2 : -((1 - h) / 2); };
                const int x0 = low(hx);
                const int x1 = low(hx + 1);
                const int y0 = low(hy);
                const int y1 = low(hy + 1);
                if (y0 == y1)
                {
                    return x0 == x1 ? luma(x0, y0) : (luma(x0, y0) + luma(x1, y0)) * 0.5f;
                }
                if (x0 == x1)
                {
                    return (luma(x0, y0) + luma(x0, y1)) * 0.5f;
                }
                return ((luma(x0, y0) + luma(x1, y0)) + (luma(x0, y1) + luma(x1, y1))) * 0.25f;
            }
        };

        struct Result
        {
            F3 color{};
            bool early = false;
            bool horizontal = false;
            bool pair_n = false;
            int moves = 0; // steps moved past the first fetch, up to 4
        };

        Result at(const Image &image, int x, int y)
        {
            Result r;
            const F3 cm = image.at(x, y);
            r.color = cm;
            const float m = image.luma(x, y);
            const float n = image.luma(x, y - 1);
            const float s = image.luma(x, y + 1);
            const float e = image.luma(x + 1, y);
            const float w = image.luma(x - 1, y);
            const float high = std::max({ n, w, e, s, m });
            const float low = std::min({ n, w, e, s, m });
            const float range = high - low;
            if (range < std::max(0.0833f, high * 0.166f))
            {
                r.early = true;
                return r;
            }
            const float nw = image.luma(x - 1, y - 1);
            const float ne = image.luma(x + 1, y - 1);
            const float sw = image.luma(x - 1, y + 1);
            const float se = image.luma(x + 1, y + 1);
            const float h = std::abs((-2.0f * w) + (nw + sw)) +
                            ((std::abs((-2.0f * m) + (n + s)) * 2.0f) + std::abs((-2.0f * e) + (ne + se)));
            const float v = std::abs((-2.0f * s) + (sw + se)) +
                            ((std::abs((-2.0f * m) + (w + e)) * 2.0f) + std::abs((-2.0f * n) + (nw + ne)));
            r.horizontal = h - v >= 0.0f;
            const float mean = ((((n + s) + (w + e)) * 2.0f) + ((nw + sw) + (ne + se))) * (1.0f / 12.0f);
            const float c = std::clamp(std::abs(mean - m) / range, 0.0f, 1.0f);
            const float f = ((-2.0f * c) + 3.0f) * (c * c);
            const float subpixel = (f * f) * 0.75f;
            const float pn = r.horizontal ? n : w;
            const float ps = r.horizontal ? s : e;
            const float gradient_n = pn - m;
            const float gradient_s = ps - m;
            r.pair_n = std::abs(gradient_n) >= std::abs(gradient_s);
            const float gradient = std::max(std::abs(gradient_n), std::abs(gradient_s));
            const float pair = r.pair_n ? pn : ps;
            const int side = r.pair_n ? -1 : 1;
            const float half = (m + pair) * 0.5f;
            const float threshold = gradient * 0.25f;
            const float center = m - half;
            const auto luma_at = [&](float u)
            {
                const int du = static_cast<int>(u * 2.0f);
                return r.horizontal ? image.fetch((2 * x) + du, (2 * y) + side)
                                    : image.fetch((2 * x) + side, (2 * y) + du);
            };
            float u_n = -STEPS[0];
            float u_p = STEPS[0];
            float end_n = luma_at(u_n) - half;
            float end_p = luma_at(u_p) - half;
            bool done_n = std::abs(end_n) >= threshold;
            bool done_p = std::abs(end_p) >= threshold;
            for (size_t k = 1; k <= 4; ++k)
            {
                if (!done_n)
                {
                    u_n -= STEPS.at(k);
                }
                if (!done_p)
                {
                    u_p += STEPS.at(k);
                }
                if (done_n && done_p)
                {
                    break;
                }
                r.moves = static_cast<int>(k);
                if (k == 4)
                {
                    break;
                }
                if (!done_n)
                {
                    end_n = luma_at(u_n) - half;
                    done_n = std::abs(end_n) >= threshold;
                }
                if (!done_p)
                {
                    end_p = luma_at(u_p) - half;
                    done_p = std::abs(end_p) >= threshold;
                }
            }
            const float dist_n = -u_n;
            const float dist_p = u_p;
            const bool center_low = center < 0.0f;
            const bool good = dist_n < dist_p ? (end_n < 0.0f) != center_low : (end_p < 0.0f) != center_low;
            const float shift = (std::min(dist_n, dist_p) * (-1.0f / (dist_n + dist_p))) + 0.5f;
            const float offset = std::max(good ? shift : 0.0f, subpixel);
            const F3 other = r.horizontal ? image.at(x, y + side) : image.at(x + side, y);
            for (size_t i = 0; i < 3; ++i)
            {
                r.color.at(i) = cm.at(i) + ((other.at(i) - cm.at(i)) * offset);
            }
            return r;
        }

        int code(float e)
        {
            return static_cast<int>(std::floor((std::clamp(e, 0.0f, 1.0f) * 255.0f) + 0.5f));
        }
    } // namespace fxaa

    // A checkerboard of render-pixel squares at factor `n` over `width` by `height` output pixels:
    // the squares whose render column plus row is even.
    QuadMesh checkerboard(uint32_t width, uint32_t height, uint32_t n)
    {
        QuadMesh q{ .width = width, .height = height };
        const double s = 1.0 / n;
        for (uint32_t ry = 0; ry < height * n; ++ry)
        {
            for (uint32_t rx = ry % 2; rx < width * n; rx += 2)
            {
                q.add_rect(rx * s, ry * s, (rx + 1) * s, (ry + 1) * s);
            }
        }
        return q;
    }
} // namespace

// N = 1 without FXAA takes the single-pass path; the GPU's codes match the shared encode of the
// display value, with and without dithering keeping black and white exact.
TEST(gpu_aa, identity_at_one)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    const D3 color = { 0.2, 0.5, 0.8 };
    Scene scene;
    QuadMesh q{ .width = 16, .height = 12 };
    q.add_rect(4.0, 0.0, 16.0, 12.0);
    scene.add(q, color);
    upload(gpu, scene.prepared);
    for (const bool dither : { false, true })
    {
        frame::FrameDesc f = frame_of(16, 12, 1, { 1.0, 1.0, 1.0 });
        f.look.dither = dither;
        const Pixels image = draw_frame(gpu, scene, f);
        for (size_t c = 0; c < 3; ++c)
        {
            expect_near(image.at(8, 6).at(c), code_of(color.at(c)), 1, "covered channel " + std::to_string(c));
            ASSERT_EQ(static_cast<int>(image.at(1, 6).at(c)), 255);
        }
        ASSERT_EQ(static_cast<int>(image.at(8, 6)[3]), 255);
    }
}

// A flat color stays its N = 1 code at every factor with FXAA: the average of equal samples is
// the sample, and FXAA leaves a pixel without contrast alone. The color's codes sit at code
// centers, so the plane's quantization keeps them.
TEST(gpu_aa, flat)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    const D3 color = { linear_of_code(77), linear_of_code(154), linear_of_code(200) };
    constexpr uint32_t W = 24;
    constexpr uint32_t H = 18;
    Scene scene;
    QuadMesh q{ .width = W, .height = H };
    q.add_rect(-4.0, -4.0, W + 4.0, H + 4.0);
    scene.add(q, color);
    upload(gpu, scene.prepared);
    const Pixel want = draw_frame(gpu, scene, frame_of(W, H, 1)).at(W / 2, H / 2);
    ASSERT_EQ(static_cast<int>(want[0]), 77);
    ASSERT_EQ(static_cast<int>(want[1]), 154);
    ASSERT_EQ(static_cast<int>(want[2]), 200);
    for (uint32_t n = 1; n <= 4; ++n)
    {
        frame::FrameDesc f = frame_of(W, H, n);
        f.look.fxaa = true;
        const Pixels image = draw_frame(gpu, scene, f);
        for (uint32_t y = 0; y < H; ++y)
        {
            for (uint32_t x = 0; x < W; ++x)
            {
                if (image.at(x, y) != want)
                {
                    ASSERT_FAIL("factor " + std::to_string(n) + " at " + where(x, y));
                }
            }
        }
    }
}

// Each output pixel is the mean of its block's display values, linear, then encoded: white and
// black average to 188, not the 128 that averaging codes gives.
TEST(gpu_aa, box_average)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t W = 16;
    constexpr uint32_t H = 12;
    const D3 a = { 1.0, 0.25, 0.0 };
    const D3 background = { 0.0, 0.5, 1.0 };
    for (const uint32_t n : { 2U, 3U })
    {
        Scene scene;
        scene.add(checkerboard(W, H, n), a);
        upload(gpu, scene.prepared);
        const Pixels image = draw_frame(gpu, scene, frame_of(W, H, n, background));
        for (uint32_t y = 0; y < H; ++y)
        {
            for (uint32_t x = 0; x < W; ++x)
            {
                uint32_t covered = 0;
                for (uint32_t j = 0; j < n; ++j)
                {
                    for (uint32_t i = 0; i < n; ++i)
                    {
                        covered += ((x * n) + i + (y * n) + j) % 2 == 0 ? 1U : 0U;
                    }
                }
                const double share = static_cast<double>(covered) / (n * n);
                for (size_t c = 0; c < 3; ++c)
                {
                    const double mean = (a.at(c) * share) + (ref::srgb_decode(background.at(c)) * (1.0 - share));
                    expect_near(
                        image.at(x, y).at(c), code_of(mean), 1,
                        "factor " + std::to_string(n) + " channel " + std::to_string(c) + " at " + where(x, y)
                    );
                }
            }
        }
        if (n == 2)
        {
            ASSERT_EQ(static_cast<int>(image.at(0, 0)[0]), 188);
        }
    }
}

// Over a transparent background the block averages premultiplied color and coverage: a block a
// quarter covered keeps the covering color, straight, at alpha 64.
TEST(gpu_aa, transparent_average)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t W = 12;
    constexpr uint32_t H = 8;
    const D3 a = { 0.75, 0.25, 0.5 };
    for (const uint32_t n : { 2U, 3U })
    {
        // Render pixels with even column and row.
        QuadMesh q{ .width = W, .height = H };
        const double s = 1.0 / n;
        for (uint32_t ry = 0; ry < H * n; ry += 2)
        {
            for (uint32_t rx = 0; rx < W * n; rx += 2)
            {
                q.add_rect(rx * s, ry * s, (rx + 1) * s, (ry + 1) * s);
            }
        }
        Scene scene;
        scene.add(q, a);
        upload(gpu, scene.prepared);
        frame::FrameDesc f = frame_of(W, H, n);
        f.look.transparent_background = true;
        scene.draw_all(f);
        const render::Image &raw = gpu.render(f);
        ASSERT_TRUE(raw.has_alpha);
        const Pixels image = pixels_of(raw);
        for (uint32_t y = 0; y < H; ++y)
        {
            for (uint32_t x = 0; x < W; ++x)
            {
                const auto evens = [n](uint32_t first)
                {
                    uint32_t count = 0;
                    for (uint32_t k = 0; k < n; ++k)
                    {
                        count += (first + k) % 2 == 0 ? 1U : 0U;
                    }
                    return count;
                };
                const double share = static_cast<double>(evens(x * n) * evens(y * n)) / (n * n);
                const std::string at = "factor " + std::to_string(n) + " at " + where(x, y);
                ASSERT_EQ(static_cast<int>(image.at(x, y)[3]), static_cast<int>(std::floor((share * 255.0) + 0.5)));
                for (size_t c = 0; c < 3; ++c)
                {
                    expect_near(image.at(x, y).at(c), code_of(a.at(c)), 1, at + " channel " + std::to_string(c));
                }
            }
        }
        if (n == 2)
        {
            ASSERT_EQ(static_cast<int>(image.at(0, 0)[3]), 64);
        }
    }
}

// A hard black and white edge rising one pixel in four, and the quad's vertical and long horizontal
// sides: the GPU's codes equal the host FXAA in namespace fxaa, and pixels taking each branch are
// among them.
TEST(gpu_aa, fxaa_edge)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t W = 64;
    constexpr uint32_t H = 48;
    Scene scene;
    scene.add(slanted(W, H), { 1.0, 1.0, 1.0 });
    upload(gpu, scene.prepared);
    frame::FrameDesc f = frame_of(W, H, 1);
    const Pixels plain = draw_frame(gpu, scene, f);
    fxaa::Image host{ W, H, {} };
    for (uint32_t y = 0; y < H; ++y)
    {
        for (uint32_t x = 0; x < W; ++x)
        {
            const bool in = inside_slanted(W, H, x + 0.5, y + 0.5);
            ASSERT_EQ(static_cast<int>(plain.at(x, y)[0]), in ? 255 : 0);
            host.colors.push_back(in ? F3{ 1.0f, 1.0f, 1.0f } : F3{ 0.0f, 0.0f, 0.0f });
        }
    }
    f.look.fxaa = true;
    const Pixels image = draw_frame(gpu, scene, f);

    // The first pixel in row order taking each branch.
    std::array<std::optional<std::array<uint32_t, 2>>, 5> chosen{};
    const std::array<const char *, 5> names = { "early exit", "horizontal", "vertical", "pair north", "four steps" };
    const std::array<std::function<bool(const fxaa::Result &)>, 5> takes = {
        [](const fxaa::Result &r) { return r.early; },
        [](const fxaa::Result &r) { return !r.early && r.horizontal && !r.pair_n; },
        [](const fxaa::Result &r) { return !r.early && !r.horizontal; },
        [](const fxaa::Result &r) { return !r.early && r.pair_n; },
        [](const fxaa::Result &r) { return !r.early && r.moves == 4; },
    };
    for (uint32_t y = 0; y < H; ++y)
    {
        for (uint32_t x = 0; x < W; ++x)
        {
            const fxaa::Result r = fxaa::at(host, static_cast<int>(x), static_cast<int>(y));
            for (size_t c = 0; c < 3; ++c)
            {
                expect_near(image.at(x, y).at(c), fxaa::code(r.color.at(c)), 1, "pixel " + where(x, y));
            }
            for (size_t b = 0; b < takes.size(); ++b)
            {
                if (!chosen.at(b) && takes.at(b)(r))
                {
                    chosen.at(b) = std::array<uint32_t, 2>{ x, y };
                }
            }
        }
    }
    for (size_t b = 0; b < takes.size(); ++b)
    {
        ASSERT_TRUE(chosen.at(b).has_value());
        const auto [x, y] = *chosen.at(b);
        const fxaa::Result r = fxaa::at(host, static_cast<int>(x), static_cast<int>(y));
        for (size_t c = 0; c < 3; ++c)
        {
            expect_near(
                image.at(x, y).at(c), fxaa::code(r.color.at(c)), 0, std::string(names.at(b)) + " at " + where(x, y)
            );
        }
        // Every branch but the early exit changes the pixel on this image.
        if (b != 0)
        {
            ASSERT_TRUE(image.at(x, y) != plain.at(x, y));
        }
    }
}

// An edge whose luma range is under FXAA's floor is left alone; both grays sit at code centers, so
// the plane's quantization keeps them.
TEST(gpu_aa, fxaa_dark)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t W = 64;
    constexpr uint32_t H = 48;
    const double gray = linear_of_code(100);
    Scene scene;
    scene.add(slanted(W, H), { gray, gray, gray });
    upload(gpu, scene.prepared);
    const D3 background = { 90.0 / 255.0, 90.0 / 255.0, 90.0 / 255.0 };
    frame::FrameDesc f = frame_of(W, H, 1, background);
    const Pixels off = draw_frame(gpu, scene, f);
    ASSERT_EQ(static_cast<int>(off.at(W / 2, H / 2)[0]), 100);
    ASSERT_EQ(static_cast<int>(off.at(1, 1)[0]), 90);
    f.look.fxaa = true;
    ASSERT_TRUE(draw_frame(gpu, scene, f) == off);
}

// FXAA changes color, never alpha.
TEST(gpu_aa, fxaa_alpha)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t W = 64;
    constexpr uint32_t H = 48;
    Scene scene;
    scene.add(slanted(W, H), { 1.0, 0.5, 0.25 });
    upload(gpu, scene.prepared);
    for (const uint32_t n : { 1U, 2U })
    {
        frame::FrameDesc f = frame_of(W, H, n);
        f.look.transparent_background = true;
        const Pixels off = draw_frame(gpu, scene, f);
        f.look.fxaa = true;
        const Pixels on = draw_frame(gpu, scene, f);
        bool partial = false;
        bool changed = false;
        for (uint32_t y = 0; y < H; ++y)
        {
            for (uint32_t x = 0; x < W; ++x)
            {
                ASSERT_EQ(on.at(x, y)[3], off.at(x, y)[3]);
                partial = partial || (off.at(x, y)[3] != 0 && off.at(x, y)[3] != 255);
                changed = changed || on.at(x, y) != off.at(x, y);
            }
        }
        ASSERT_TRUE(changed);
        ASSERT_EQ(partial, n > 1);
    }
}

// On a rotated square at 1080p, FXAA brings the image nearer a 16-sample supersampled one.
TEST(gpu_aa, fxaa_quality)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t W = 1920;
    constexpr uint32_t H = 1080;
    QuadMesh q{ .width = W, .height = H };
    const double angle = 0.35;
    const double half = 300.0;
    std::array<std::array<double, 2>, 4> corners{};
    for (size_t k = 0; k < 4; ++k)
    {
        const double a = angle + (static_cast<double>(k) * std::numbers::pi * 0.5);
        corners.at(k) = { (W * 0.5) + (half * std::cos(a)), (H * 0.5) + (half * std::sin(a)) };
    }
    q.add(corners);
    Scene scene;
    scene.add(q, { 1.0, 1.0, 1.0 });
    upload(gpu, scene.prepared);
    const Pixels truth = draw_frame(gpu, scene, frame_of(W, H, 4));
    frame::FrameDesc f = frame_of(W, H, 1);
    const Pixels off = draw_frame(gpu, scene, f);
    f.look.fxaa = true;
    const Pixels on = draw_frame(gpu, scene, f);
    const auto error = [&truth](const Pixels &image)
    {
        double sum = 0.0;
        for (size_t i = 0; i < image.rgba.size(); ++i)
        {
            if (i % 4 != 3)
            {
                sum += std::abs(static_cast<int>(image.rgba[i]) - static_cast<int>(truth.rgba[i]));
            }
        }
        return sum / (static_cast<double>(image.rgba.size()) * 0.75);
    };
    const double without = error(off);
    const double with = error(on);
    std::fprintf(stderr, "fxaa_quality: mean code error %.5f without FXAA, %.5f with\n", without, with);
    ASSERT_TRUE(with < without);
}

// The backend states factor 4; a factor whose render exceeds the largest dimension, or the
// target budget when that binds first, falls back with a note, and factor 4 renders at a small
// size.
TEST(gpu_aa, limits)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    const render::Limits limits = gpu.limits();
    ASSERT_EQ(limits.max_supersample, 4U);
    const uint32_t wide = (limits.max_dimension / 4) + 1;
    const auto by_dimension = app::choose_supersample(4, 0, wide, 2, limits);
    ASSERT_TRUE(by_dimension.has_value());
    ASSERT_EQ(by_dimension->factor, 3U);
    ASSERT_TRUE(by_dimension->note.has_value());
    ASSERT_TRUE(by_dimension->note->find("pixels per axis") != std::string::npos);

    // A square whose factor 4 render needs a third more than the budget holds at factor 3.5.
    const auto side = static_cast<uint32_t>(
        std::sqrt(static_cast<double>(limits.target_budget) / (12.25 * limits.target_bytes_per_pixel))
    );
    if (uint64_t{ side } * 4 <= limits.max_dimension)
    {
        const auto by_budget = app::choose_supersample(4, 0, side, side, limits);
        ASSERT_TRUE(by_budget.has_value());
        ASSERT_EQ(by_budget->factor, 3U);
        ASSERT_TRUE(by_budget->note.has_value());
        ASSERT_TRUE(by_budget->note->find("render targets") != std::string::npos);
    }

    Scene scene;
    scene.add(slanted(32, 24), { 1.0, 1.0, 1.0 });
    upload(gpu, scene.prepared);
    for (const bool on : { false, true })
    {
        frame::FrameDesc f = frame_of(32, 24, 4);
        f.look.fxaa = on;
        const Pixels image = draw_frame(gpu, scene, f);
        ASSERT_EQ(image.width, 32U);
        ASSERT_EQ(image.height, 24U);
        ASSERT_EQ(static_cast<int>(image.at(16, 14)[0]), 255);
        ASSERT_EQ(static_cast<int>(image.at(1, 1)[0]), 0);
    }
}

// Picks take output pixels and read the render pixel at the block's center: the boundary between
// two quads at x = 10.4 leaves output pixel 10's center on the right one, though its first render
// column at factor 3 lies on the left one.
TEST(gpu_aa, picks)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t W = 16;
    constexpr uint32_t H = 12;
    QuadMesh left{ .width = W, .height = H, .z = -2.0 };
    left.add_rect(0.0, 0.0, 10.4, H);
    QuadMesh right{ .width = W, .height = H, .z = -3.0 };
    right.add_rect(10.4, 0.0, W, H);
    Scene scene;
    scene.add(left, { 1.0, 0.0, 0.0 });
    scene.add(right, { 0.0, 0.0, 1.0 });
    upload(gpu, scene.prepared);
    frame::FrameDesc f = frame_of(W, H, 3);
    scene.draw_all(f);
    static_cast<void>(gpu.render(f));
    const std::optional<render::Hit> at_9 = gpu.id_at(9, 6);
    const std::optional<render::Hit> at_10 = gpu.id_at(10, 6);
    ASSERT_TRUE(at_9.has_value() && at_10.has_value());
    ASSERT_EQ(at_9->draw, 0U);
    ASSERT_EQ(at_10->draw, 1U);
    ASSERT_TRUE(std::abs(gpu.depth_at(9, 6) - 2.0f) < 1e-3f);
    ASSERT_TRUE(std::abs(gpu.depth_at(10, 6) - 3.0f) < 1e-3f);
    ASSERT_FALSE(gpu.id_at(W, 6).has_value());
    ASSERT_TRUE(std::isinf(gpu.depth_at(6, H)));
}

// The FXAA planes exist only while FXAA is on, at the output size: the target budget the backend
// states drops by their bytes and comes back once FXAA is off.
TEST(gpu_aa, plane_freed)
{
    const GpuBackend owned;
    render::Backend &gpu = *owned;
    constexpr uint32_t W = 40;
    constexpr uint32_t H = 30;
    Scene scene;
    scene.add(slanted(W, H), { 1.0, 1.0, 1.0 });
    upload(gpu, scene.prepared);
    frame::FrameDesc f = frame_of(W, H, 2);
    static_cast<void>(draw_frame(gpu, scene, f));
    const uint64_t without = gpu.limits().target_budget;
    f.look.fxaa = true;
    static_cast<void>(draw_frame(gpu, scene, f));
    ASSERT_EQ(gpu.limits().target_budget, without - (uint64_t{ W } * H * 4));
    f.look.transparent_background = true;
    static_cast<void>(draw_frame(gpu, scene, f));
    ASSERT_EQ(gpu.limits().target_budget, without - (uint64_t{ W } * H * 5));
    // A smaller output gets planes of its own size.
    frame::FrameDesc smaller = frame_of(W / 2, H / 2, 2);
    smaller.look.fxaa = true;
    static_cast<void>(draw_frame(gpu, scene, smaller));
    ASSERT_EQ(gpu.limits().target_budget, without - (uint64_t{ W / 2 } * (H / 2) * 4));
    f.look.fxaa = false;
    static_cast<void>(draw_frame(gpu, scene, f));
    ASSERT_EQ(gpu.limits().target_budget, without);
}

namespace
{
    // Six full-frame blend layers over an opaque quad on the left half, at z from -2 to -7.
    Scene stack(uint32_t width, uint32_t height)
    {
        Scene scene;
        QuadMesh opaque{ .width = width, .height = height, .z = -10.0 };
        opaque.add_rect(0.0, 0.0, width * 0.5, height);
        scene.add(opaque, { 0.25, 0.5, 0.75 });
        for (uint32_t i = 0; i < 6; ++i)
        {
            QuadMesh layer{ .width = width, .height = height, .z = -2.0 - i };
            layer.add_rect(-1.0, -1.0, width + 1.0, height + 1.0);
            scene.add(layer, { (i % 4) / 4.0, 0.5, 1.0 - (i / 8.0) });
            prep::Material &m = scene.prepared.materials.back();
            m.alpha_class = prep::AlphaClass::Blend;
            m.blend_mode = static_cast<prep::BlendMode>(i % 3);
            m.base_color.w = 0.25f + (static_cast<float>(i) / 16.0f);
        }
        return scene;
    }

    Pixels render_stack(render::Backend &gpu, const Scene &scene, frame::FrameDesc f)
    {
        for (uint32_t i = 0; i < scene.prepared.meshes.size(); ++i)
        {
            add_draw(f, i, i);
            f.draws.back().draw_class = i == 0 ? frame::DrawClass::Opaque : frame::DrawClass::Blend;
        }
        return pixels_of(gpu.render(f));
    }
} // namespace

// Past the pool's cap the transparent passes run in strips of whole blocks, each post emptying the
// lists its append filled: the strips, halved ones included, give the whole frame's image. At
// factor 3 the pool's 32-row strips are not whole blocks.
TEST(gpu_aa, strips_cover_blocks)
{
    constexpr uint32_t W = 64;
    constexpr uint32_t H = 48;
    const Scene scene = stack(W, H);
    for (const uint32_t n : { 2U, 3U })
    {
        for (const bool on : { false, true })
        {
            frame::FrameDesc f = frame_of(W, H, n, { 0.5, 0.25, 0.75 });
            f.look.fxaa = on;
            Pixels whole;
            {
                const GpuBackend owned;
                upload(*owned, scene.prepared);
                whole = render_stack(*owned, scene, f);
            }
            // 40000 nodes fit 30 of factor 3's 144 rows, and 15000 fit 6 after two halvings.
            for (const uint64_t nodes : { uint64_t{ 40000 }, uint64_t{ 15000 } })
            {
                render::gpu::PoolReport report;
                const GpuBackend owned({ .pool_limit = nodes * render::gpu::NODE_BYTES, .report = &report });
                upload(*owned, scene.prepared);
                for (int frame = 0; frame < 2; ++frame)
                {
                    const Pixels image = render_stack(*owned, scene, f);
                    ASSERT_TRUE(report.strips > 1);
                    ASSERT_FALSE(report.truncated);
                    ASSERT_EQ(report.needed, uint64_t{ W } * H * n * n * 6);
                    ASSERT_TRUE(image == whole);
                }
            }
        }
    }
}
