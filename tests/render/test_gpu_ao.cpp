#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/progress.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/gpu/ao.h"
#include "src/render/image.h"
#include "src/scene/types.h"
#include "tests/render/gpu_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <numbers>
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
    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;
    constexpr uint32_t WIDTH = 160;
    constexpr uint32_t HEIGHT = 120;
    // gpu::Ao's world radius scale, shared/ao.slang's AO_RADIUS_MULTIPLIER.
    constexpr double RADIUS_MULTIPLIER = 1.457;

    // gpu_test::GpuBackend with AO options, which only GPU builds have.
    class AoBackend
    {
      public:
        explicit AoBackend(render::gpu::AoReport *report, render::gpu::AoCounts counts = {})
            : m_messages(std::make_shared<gpu_test::Messages>())
        {
            render::GpuOptions options;
            options.device = gpu_test::device_selector();
            options.on_message = gpu_test::collect_into(m_messages);
            auto made = render::gpu::create_gpu_backend(options, {}, { .counts = counts, .report = report });
            if (!made)
            {
                gpu_test::no_gpu("no GPU backend: " + made.error().message);
            }
            m_backend = std::move(*made);
        }

        ~AoBackend() noexcept(false)
        {
            m_backend.reset();
            if (std::uncaught_exceptions() == m_uncaught)
            {
                gpu_test::expect_none(*m_messages);
            }
        }

        AoBackend(const AoBackend &) = delete;
        AoBackend &operator=(const AoBackend &) = delete;
        AoBackend(AoBackend &&) = delete;
        AoBackend &operator=(AoBackend &&) = delete;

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

    vec3 to_float(const dvec3 &v)
    {
        return { static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z) };
    }

    // A camera at `eye` looking at `target` with +Y up, perspective or orthographic with half
    // height `ymag`.
    struct Shot
    {
        dvec3 eye;
        dvec3 target;
        bool orthographic = false;
        double ymag = 1.0;

        [[nodiscard]] dvec3 forward() const { return normalize(target - eye); }
        [[nodiscard]] dvec3 right() const { return normalize(cross(forward(), dvec3{ 0.0, 1.0, 0.0 })); }
        [[nodiscard]] dvec3 up() const { return cross(right(), forward()); }

        // The ray through the center of render pixel (x, y): its origin and direction.
        [[nodiscard]] std::pair<dvec3, dvec3> ray(uint32_t x, uint32_t y) const
        {
            const double aspect = static_cast<double>(WIDTH) / HEIGHT;
            const double nx = (2.0 * (x + 0.5) / WIDTH) - 1.0;
            const double ny = 1.0 - (2.0 * (y + 0.5) / HEIGHT);
            if (orthographic)
            {
                return { eye + (right() * (nx * ymag * aspect)) + (up() * (ny * ymag)), forward() };
            }
            const double t = std::tan(static_cast<double>(YFOV) * 0.5);
            return { eye, normalize((right() * (nx * t * aspect)) + (up() * (ny * t)) + forward()) };
        }
    };

    // The frame of `shot` with AO of world radius `radius` on: a black background, no tone mapping,
    // no environment.
    frame::FrameDesc frame_of(const Shot &shot, double radius)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        f.look.ao = true;
        f.ao_radius = static_cast<float>(radius);
        frame::View &v = f.view;
        const float aspect = static_cast<float>(WIDTH) / static_cast<float>(HEIGHT);
        if (shot.orthographic)
        {
            v.projection = orthographic_reverse_z(static_cast<float>(shot.ymag), aspect, 0.1f, 100.0f);
            v.projection_kind = scene::Projection::Orthographic;
        }
        else
        {
            v.projection = perspective_reverse_z(YFOV, aspect, ZNEAR);
        }
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        const std::array<dvec3, 3> rows = { shot.right(), shot.up(), -shot.forward() };
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        for (size_t r = 0; r < 3; ++r)
        {
            const vec3 row = to_float(rows.at(r));
            v.view.m[0][r] = row.x;
            v.view.m[1][r] = row.y;
            v.view.m[2][r] = row.z;
            v.inverse_view.m[r][0] = row.x;
            v.inverse_view.m[r][1] = row.y;
            v.inverse_view.m[r][2] = row.z;
        }
        v.eye = shot.eye;
        v.znear = ZNEAR;
        v.render_width = WIDTH;
        v.render_height = HEIGHT;
        v.output_width = WIDTH;
        v.output_height = HEIGHT;
        return f;
    }

    // Draws mesh `mesh` with `material` at its own coordinates.
    void add_draw(
        frame::FrameDesc &f, uint32_t mesh, uint32_t material, frame::DrawClass draw_class = frame::DrawClass::Opaque
    )
    {
        const vec3 t = to_float(-f.view.eye);
        frame::InstanceTransform transform;
        transform.rows = { vec4{ 1.0f, 0.0f, 0.0f, t.x }, vec4{ 0.0f, 1.0f, 0.0f, t.y },
                           vec4{ 0.0f, 0.0f, 1.0f, t.z } };
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.draw_class = draw_class;
        f.draws.push_back(draw);
        f.instances.push_back(transform);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    // The quad a, b, c, d, wound counterclockwise seen from its normal's side, with that normal at
    // every corner and UVs (0, 0), (1, 0), (1, 1), (0, 1).
    prep::PreparedMesh quad(const dvec3 &a, const dvec3 &b, const dvec3 &c, const dvec3 &d)
    {
        const vec3 n = to_float(normalize(cross(b - a, c - a)));
        prep::PreparedPrimitive p;
        p.positions = { to_float(a), to_float(b), to_float(c), to_float(d) };
        p.normals.assign(4, n);
        p.uvs.push_back({ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
        p.indices = { 0, 1, 2, 0, 2, 3 };
        p.vertex_count = p.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    // An axis-aligned box from `lo` to `hi` with face normals, counterclockwise from outside.
    prep::PreparedMesh box(const dvec3 &lo, const dvec3 &hi)
    {
        const dvec3 c = (lo + hi) * 0.5;
        const dvec3 h = (hi - lo) * 0.5;
        // Per face its normal and two edges whose cross product is the normal.
        constexpr std::array<std::array<std::array<double, 3>, 3>, 6> faces = { {
            { { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } } },
            { { { -1, 0, 0 }, { 0, 0, 1 }, { 0, 1, 0 } } },
            { { { 0, 1, 0 }, { 0, 0, 1 }, { 1, 0, 0 } } },
            { { { 0, -1, 0 }, { 1, 0, 0 }, { 0, 0, 1 } } },
            { { { 0, 0, 1 }, { 1, 0, 0 }, { 0, 1, 0 } } },
            { { { 0, 0, -1 }, { 0, 1, 0 }, { 1, 0, 0 } } },
        } };
        prep::PreparedPrimitive p;
        p.uvs.emplace_back();
        for (const auto &face : faces)
        {
            const dvec3 n{ face[0][0], face[0][1], face[0][2] };
            const dvec3 u{ face[1][0] * h.x, face[1][1] * h.y, face[1][2] * h.z };
            const dvec3 v{ face[2][0] * h.x, face[2][1] * h.y, face[2][2] * h.z };
            const dvec3 center = c + dvec3{ n.x * h.x, n.y * h.y, n.z * h.z };
            const auto first = static_cast<uint32_t>(p.positions.size());
            for (const dvec3 &corner : { center - u - v, center + u - v, center + u + v, center - u + v })
            {
                p.positions.push_back(to_float(corner));
            }
            p.normals.insert(p.normals.end(), 4, to_float(n));
            p.uvs[0].insert(p.uvs[0].end(), { { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } });
            p.indices.insert(p.indices.end(), { first, first + 1, first + 2, first, first + 2, first + 3 });
        }
        p.vertex_count = p.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(p));
        return mesh;
    }

    prep::Material diffuse(float gray)
    {
        prep::Material m;
        m.base_color = { gray, gray, gray, 1.0f };
        m.metallic = 0.0f;
        m.roughness = 1.0f;
        return m;
    }

    frame::Light ambient(float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Ambient;
        l.radiance = { radiance, radiance, radiance };
        return l;
    }

    uint8_t at(const std::vector<uint8_t> &codes, uint32_t x, uint32_t y)
    {
        return codes.at((size_t{ y } * WIDTH) + x);
    }

    // Where the ray hits the plane through `point` with normal `n`, if in front.
    std::optional<dvec3> hit_plane(const std::pair<dvec3, dvec3> &ray, const dvec3 &point, const dvec3 &n)
    {
        const double facing = dot(ray.second, n);
        if (std::abs(facing) < 1e-12)
        {
            return std::nullopt;
        }
        const double t = dot(point - ray.first, n) / facing;
        if (t <= 0.0)
        {
            return std::nullopt;
        }
        return ray.first + (ray.second * t);
    }

    // Whether the ray passes through the box from `lo` to `hi` before reaching distance `limit`.
    bool crosses_box(const std::pair<dvec3, dvec3> &ray, const dvec3 &lo, const dvec3 &hi, double limit)
    {
        const std::array<double, 3> origin = { ray.first.x, ray.first.y, ray.first.z };
        const std::array<double, 3> dir = { ray.second.x, ray.second.y, ray.second.z };
        const std::array<double, 3> low = { lo.x, lo.y, lo.z };
        const std::array<double, 3> high = { hi.x, hi.y, hi.z };
        double near = 0.0;
        double far = limit;
        for (size_t k = 0; k < 3; ++k)
        {
            if (std::abs(dir.at(k)) < 1e-12)
            {
                if (origin.at(k) < low.at(k) || origin.at(k) > high.at(k))
                {
                    return false;
                }
                continue;
            }
            const double ta = (low.at(k) - origin.at(k)) / dir.at(k);
            const double tb = (high.at(k) - origin.at(k)) / dir.at(k);
            near = std::max(near, std::min(ta, tb));
            far = std::min(far, std::max(ta, tb));
        }
        return near <= far;
    }

    bool ran_ao(const render::Backend &backend)
    {
        return std::ranges::any_of(
            backend.stats().passes, [](const render::PassTime &p) { return std::string_view(p.pass) == "ao main"; }
        );
    }

    // The corner: a floor at y = 0 for z > -1 and a wall at z = -1 above it, both 6 wide, meeting
    // in a crease along x.
    prep::PreparedScene corner_scene()
    {
        prep::PreparedScene scene;
        scene.meshes.push_back(quad({ -3.0, 0.0, -1.0 }, { -3.0, 0.0, 5.0 }, { 3.0, 0.0, 5.0 }, { 3.0, 0.0, -1.0 }));
        scene.meshes.push_back(quad({ -3.0, 0.0, -1.0 }, { 3.0, 0.0, -1.0 }, { 3.0, 6.0, -1.0 }, { -3.0, 6.0, -1.0 }));
        scene.materials = { diffuse(0.8f) };
        return scene;
    }

    // The angle in degrees between the ray through pixel (x, y) and the view axis.
    double off_axis(const Shot &shot, uint32_t x, uint32_t y)
    {
        const double c = std::clamp(dot(shot.ray(x, y).second, shot.forward()), -1.0, 1.0);
        return std::acos(c) * 180.0 / std::numbers::pi;
    }

    // The corner's mesh under a pixel, 0 for the floor and 1 for the wall, and its distance to the
    // crease.
    struct CornerHit
    {
        uint32_t mesh;
        double distance;
    };

    std::optional<CornerHit> corner_hit(const Shot &shot, uint32_t x, uint32_t y)
    {
        const auto ray = shot.ray(x, y);
        std::optional<CornerHit> best;
        double nearest = 1e300;
        const std::optional<dvec3> floor = hit_plane(ray, { 0.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 });
        if (floor && floor->z > -1.0 && std::abs(floor->x) < 3.0)
        {
            nearest = length(*floor - ray.first);
            best = CornerHit{ 0, floor->z + 1.0 };
        }
        const std::optional<dvec3> wall = hit_plane(ray, { 0.0, 0.0, -1.0 }, { 0.0, 0.0, 1.0 });
        if (wall && wall->y > 0.0 && std::abs(wall->x) < 3.0 && length(*wall - ray.first) < nearest)
        {
            best = CornerHit{ 1, wall->y };
        }
        return best;
    }

    // How far apart on `mesh`'s plane pixel (x, y) and its right and lower neighbors land: the
    // pixel's footprint along the surface, which on a grazing plane is many times its width.
    double corner_footprint(const Shot &shot, uint32_t x, uint32_t y, uint32_t mesh)
    {
        const dvec3 point = mesh == 0 ? dvec3{ 0.0, 0.0, 0.0 } : dvec3{ 0.0, 0.0, -1.0 };
        const dvec3 n = mesh == 0 ? dvec3{ 0.0, 1.0, 0.0 } : dvec3{ 0.0, 0.0, 1.0 };
        const std::optional<dvec3> at_pixel = hit_plane(shot.ray(x, y), point, n);
        double footprint = 0.0;
        for (const auto &[dx, dy] : { std::pair{ 1U, 0U }, std::pair{ 0U, 1U } })
        {
            const std::optional<dvec3> beside = hit_plane(shot.ray(x + dx, y + dy), point, n);
            if (!at_pixel || !beside)
            {
                return 1e300;
            }
            footprint = std::max(footprint, length(*beside - *at_pixel));
        }
        return footprint;
    }

    // The final AO of the corner's meshes `meshes` from `shot`.
    std::vector<uint8_t> corner_ao(const Shot &shot, double radius, const std::vector<uint32_t> &meshes)
    {
        render::gpu::AoReport report;
        const AoBackend owned(&report);
        render::Backend &gpu = *owned;
        upload(gpu, corner_scene());
        frame::FrameDesc f = frame_of(shot, radius);
        for (const uint32_t mesh : meshes)
        {
            add_draw(f, mesh, 0);
        }
        (void)gpu.render(f);
        if (gpu_test::names_passes(gpu))
        {
            ASSERT_TRUE(ran_ao(gpu));
        }
        ASSERT_EQ(report.width, WIDTH);
        ASSERT_EQ(report.height, HEIGHT);
        return report.final;
    }

    // The corner seen from its open side: the crease runs across the image's middle rows. Row
    // averages of the final AO over the middle half of the columns fall toward the crease from both
    // sides. Pixels more than an effect radius (and the denoiser's reach along their surface) from
    // it keep the AO of their surface drawn alone: the other surface is out of reach. Away from the
    // image's border that AO is 255 in orthographic views, but in perspective only near the view
    // axis: the slices are spread evenly in screen
    // angle, not around an off-axis view vector, so an open surface tilted from the view loses a
    // few codes away from the axis (down to 245 at this corner's image corners).
    void check_corner(const Shot &shot, double radius)
    {
        const std::vector<uint8_t> corner = corner_ao(shot, radius, { 0, 1 });
        const std::array<std::vector<uint8_t>, 2> alone = { corner_ao(shot, radius, { 0 }),
                                                            corner_ao(shot, radius, { 1 }) };

        std::vector<double> rows(HEIGHT, 0.0);
        for (uint32_t y = 0; y < HEIGHT; ++y)
        {
            for (uint32_t x = WIDTH / 4; x < 3 * WIDTH / 4; ++x)
            {
                ASSERT_TRUE(corner_hit(shot, x, y).has_value());
                rows.at(y) += at(corner, x, y);
            }
            rows.at(y) /= WIDTH / 2.0;
        }
        const auto darkest = static_cast<uint32_t>(std::ranges::min_element(rows) - rows.begin());
        ASSERT_TRUE(rows.at(darkest) < 200.0);
        for (uint32_t y = 1; y <= darkest; ++y)
        {
            ASSERT_TRUE(rows.at(y) <= rows.at(y - 1) + 0.5);
        }
        for (uint32_t y = darkest + 1; y < HEIGHT; ++y)
        {
            ASSERT_TRUE(rows.at(y) + 0.5 >= rows.at(y - 1));
        }

        const double effect = radius * RADIUS_MULTIPLIER;
        uint32_t open = 0;
        uint32_t on_axis = 0;
        for (uint32_t y = 0; y < HEIGHT; ++y)
        {
            for (uint32_t x = 0; x < WIDTH; ++x)
            {
                const std::optional<CornerHit> hit = corner_hit(shot, x, y);
                // Three pixels' footprint past the radius: the denoiser reaches two pixels out.
                if (!hit || hit->distance <= effect + (3.0 * corner_footprint(shot, x, y, hit->mesh)))
                {
                    continue;
                }
                ASSERT_EQ(at(corner, x, y), at(alone.at(hit->mesh), x, y));
                ++open;
                // Within two pixels of the image's border the denoiser's kernel is cut short and no
                // longer cancels the noise pattern: a grazing open floor dips to 250 there.
                const bool whole_kernel = x >= 2 && y >= 2 && x + 2 < WIDTH && y + 2 < HEIGHT;
                if (whole_kernel && (shot.orthographic || off_axis(shot, x, y) < 10.0))
                {
                    ASSERT_EQ(at(corner, x, y), 255);
                    ++on_axis;
                }
            }
        }
        ASSERT_TRUE(open > WIDTH * HEIGHT / 4);
        ASSERT_TRUE(on_axis > 100);
    }

    // The final AO of a plane facing the camera from `shot`, filling the frame, with `extra`
    // meshes in front of it: the plane at z = 0, the camera on +z.
    std::vector<uint8_t> facing_plane_ao(const std::vector<prep::PreparedMesh> &extra, double radius, const Shot &shot)
    {
        render::gpu::AoReport report;
        const AoBackend owned(&report);
        render::Backend &gpu = *owned;
        prep::PreparedScene scene;
        scene.meshes.push_back(
            quad({ -10.0, -10.0, 0.0 }, { 10.0, -10.0, 0.0 }, { 10.0, 10.0, 0.0 }, { -10.0, 10.0, 0.0 })
        );
        scene.meshes.insert(scene.meshes.end(), extra.begin(), extra.end());
        scene.materials = { diffuse(0.8f) };
        upload(gpu, scene);
        frame::FrameDesc f = frame_of(shot, radius);
        for (uint32_t mesh = 0; mesh < scene.meshes.size(); ++mesh)
        {
            add_draw(f, mesh, 0);
        }
        (void)gpu.render(f);
        if (gpu_test::names_passes(gpu))
        {
            ASSERT_TRUE(ran_ao(gpu));
        }
        return report.final;
    }

    const Shot FACING{ { 0.0, 0.0, 4.0 }, { 0.0, 0.0, 0.0 } };
} // namespace

// A plane facing the camera with nothing near it is open everywhere. In orthographic views every
// slice integrates to 1. In perspective the view vector tilts away from the plane's normal off the
// axis while the slices stay spread evenly in screen angle, so the sum falls short there: the
// shared AO formulas give 255 up to 20 degrees from the axis and 239 at two slices at this image's
// corners, 42 degrees out.
TEST(gpu_ao, open_plane)
{
    const std::vector<uint8_t> flat = facing_plane_ao({}, 0.2, { FACING.eye, FACING.target, true, 1.0 });
    ASSERT_TRUE(std::ranges::all_of(flat, [](uint8_t code) { return code == 255; }));

    const std::vector<uint8_t> ao = facing_plane_ao({}, 0.2, FACING);
    uint32_t on_axis = 0;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            ASSERT_TRUE(at(ao, x, y) >= 238);
            if (off_axis(FACING, x, y) < 20.0)
            {
                ASSERT_EQ(at(ao, x, y), 255);
                ++on_axis;
            }
        }
    }
    ASSERT_TRUE(on_axis > WIDTH * HEIGHT / 5);
}

// The same plane at 60 degrees to the view direction: the projected normal and the sign of its
// angle keep a tilted open surface open.
TEST(gpu_ao, tilted_plane)
{
    render::gpu::AoReport report;
    const AoBackend owned(&report);
    render::Backend &gpu = *owned;
    // Turned 60 degrees about x from facing the camera on +z: its normal is (0, sin 60, cos 60).
    const double c = std::cos(std::numbers::pi / 3.0);
    const double s = std::sin(std::numbers::pi / 3.0);
    const dvec3 u{ 10.0, 0.0, 0.0 };
    const dvec3 v{ 0.0, 10.0 * c, -10.0 * s };
    prep::PreparedScene scene;
    scene.meshes.push_back(quad(dvec3{} - u - v, dvec3{} + u - v, dvec3{} + u + v, dvec3{} - u + v));
    scene.materials = { diffuse(0.8f) };
    upload(gpu, scene);
    frame::FrameDesc f = frame_of({ { 0.0, 0.0, 4.0 }, { 0.0, 0.0, 0.0 } }, 0.2);
    add_draw(f, 0, 0);
    (void)gpu.render(f);
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran_ao(gpu));
    }
    ASSERT_TRUE(std::ranges::all_of(report.final, [](uint8_t code) { return code >= 250; }));
}

// Two perpendicular planes meeting in a crease: occlusion grows toward it and vanishes beyond the
// effect radius.
TEST(gpu_ao, corner)
{
    check_corner({ { 0.0, 1.2, 3.0 }, { 0.0, 0.6, -1.0 } }, 0.15);
}

// The corner in an orthographic view: the same shape from positions without perspective.
TEST(gpu_ao, orthographic)
{
    check_corner({ { 0.0, 1.2, 3.0 }, { 0.0, 0.6, -1.0 }, true, 1.2 }, 0.15);
}

// A floor under a floating box. With the box's underside just beyond the effect radius, every
// floor pixel it does not hide, including those seen under it, keeps the AO of the floor alone,
// which is below 255 off the view axis for the reason open_plane gives. With the underside well
// inside the radius, the floor seen under the box darkens. The box sits at 0.6 of the radius, not
// just inside it: an occluder near the radius's edge carries little weight after ao_falloff, and
// the denoiser averages the remaining dip with the open floor around it.
TEST(gpu_ao, radius)
{
    constexpr double radius = 0.2;
    const double effect = radius * RADIUS_MULTIPLIER;
    const double beyond_gap = effect * 1.05;
    const double inside_gap = effect * 0.6;
    const Shot shot{ { 0.0, 2.0, 3.0 }, { 0.0, 0.0, 0.0 } };
    const auto floor_ao = [&](std::optional<double> gap)
    {
        render::gpu::AoReport report;
        const AoBackend owned(&report);
        render::Backend &gpu = *owned;
        prep::PreparedScene scene;
        scene.meshes.push_back(quad({ -6.0, 0.0, -6.0 }, { -6.0, 0.0, 6.0 }, { 6.0, 0.0, 6.0 }, { 6.0, 0.0, -6.0 }));
        if (gap)
        {
            scene.meshes.push_back(box({ -0.5, *gap, -0.5 }, { 0.5, *gap + 0.5, 0.5 }));
        }
        scene.materials = { diffuse(0.8f) };
        upload(gpu, scene);
        frame::FrameDesc f = frame_of(shot, radius);
        for (uint32_t mesh = 0; mesh < scene.meshes.size(); ++mesh)
        {
            add_draw(f, mesh, 0);
        }
        (void)gpu.render(f);
        if (gpu_test::names_passes(gpu))
        {
            ASSERT_TRUE(ran_ao(gpu));
        }
        return report.final;
    };
    const std::vector<uint8_t> alone = floor_ao(std::nullopt);
    const std::vector<uint8_t> beyond = floor_ao(beyond_gap);
    const std::vector<uint8_t> inside = floor_ao(inside_gap);
    // Whether the ray reaches floor point `p` past the box at height `gap`, grown by a margin for
    // pixel edges.
    const auto clear = [](const std::pair<dvec3, dvec3> &ray, const dvec3 &p, double gap)
    { return !crosses_box(ray, { -0.55, gap - 0.05, -0.55 }, { 0.55, gap + 0.55, 0.55 }, length(p - ray.first)); };
    uint32_t compared = 0;
    uint32_t under = 0;
    int darkest_under = 255;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            const auto ray = shot.ray(x, y);
            const std::optional<dvec3> p = hit_plane(ray, {}, { 0.0, 1.0, 0.0 });
            if (!p || std::abs(p->x) > 5.0 || std::abs(p->z) > 5.0)
            {
                continue;
            }
            if (clear(ray, *p, beyond_gap))
            {
                ASSERT_EQ(at(beyond, x, y), at(alone, x, y));
                ++compared;
            }
            if (std::max(std::abs(p->x), std::abs(p->z)) < 0.45 && clear(ray, *p, inside_gap))
            {
                darkest_under = std::min<int>(darkest_under, at(inside, x, y));
                ++under;
            }
        }
    }
    ASSERT_TRUE(compared > WIDTH * HEIGHT / 2);
    ASSERT_TRUE(under >= 10);
    ASSERT_TRUE(darkest_under < 230);
}

// A plane with a low wall across it: near the wall, raw AO carries the 4x4 noise along every row
// parallel to the wall, and the denoiser's kernel cancels it.
TEST(gpu_ao, pattern)
{
    render::gpu::AoReport report;
    const AoBackend owned(&report);
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(quad({ -10.0, -10.0, 0.0 }, { 10.0, -10.0, 0.0 }, { 10.0, 10.0, 0.0 }, { -10.0, 10.0, 0.0 })
    );
    scene.meshes.push_back(box({ -10.0, -0.05, 0.0 }, { 10.0, 0.05, 0.15 }));
    scene.materials = { diffuse(0.8f) };
    upload(gpu, scene);
    frame::FrameDesc f = frame_of({ { 0.0, 0.0, 4.0 }, { 0.0, 0.0, 0.0 } }, 0.2);
    add_draw(f, 0, 0);
    add_draw(f, 1, 0);
    (void)gpu.render(f);
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran_ao(gpu));
    }

    // The middle columns, away from the borders.
    constexpr uint32_t first = (WIDTH / 2) - 16;
    constexpr uint32_t last = (WIDTH / 2) + 16;
    uint32_t noisy_rows = 0;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        bool noisy = true;
        for (uint32_t x = first; x + 4 <= last && noisy; ++x)
        {
            const auto [lo, hi] = std::minmax({ at(report.raw, x, y), at(report.raw, x + 1, y),
                                                at(report.raw, x + 2, y), at(report.raw, x + 3, y) });
            noisy = hi - lo >= 3;
        }
        if (!noisy)
        {
            continue;
        }
        ++noisy_rows;
        // Per 4 pixels only: across the whole span the final AO also follows the slow change of
        // the view vector, a few codes over these columns.
        for (uint32_t x = first; x + 4 <= last; ++x)
        {
            const auto [lo, hi] = std::minmax({ at(report.final, x, y), at(report.final, x + 1, y),
                                                at(report.final, x + 2, y), at(report.final, x + 3, y) });
            ASSERT_TRUE(hi - lo <= 1);
        }
    }
    ASSERT_TRUE(noisy_rows >= 4);
}

// A box well in front of a plane: its silhouette is no edge the denoiser blurs across, so plane
// pixels beside it keep the plane's AO without the box.
TEST(gpu_ao, edges)
{
    const std::vector<uint8_t> without = facing_plane_ao({}, 0.1, FACING);
    const std::vector<uint8_t> with = facing_plane_ao({ box({ -0.5, -0.5, 1.5 }, { 0.5, 0.5, 2.0 }) }, 0.1, FACING);
    // The box's pixels: from the eye at z = 4 its front face at z = 2 spans 0.5 / 2 in tangent.
    const double t = std::tan(static_cast<double>(YFOV) * 0.5);
    const double aspect = static_cast<double>(WIDTH) / HEIGHT;
    const auto covered = [&](int x, int y)
    {
        const double nx = (2.0 * (x + 0.5) / WIDTH) - 1.0;
        const double ny = 1.0 - (2.0 * (y + 0.5) / HEIGHT);
        return std::abs(nx * t * aspect) < 0.25 && std::abs(ny * t) < 0.25;
    };
    uint32_t beside = 0;
    for (int y = 2; y < static_cast<int>(HEIGHT) - 2; ++y)
    {
        for (int x = 2; x < static_cast<int>(WIDTH) - 2; ++x)
        {
            if (covered(x, y))
            {
                continue;
            }
            bool near = false;
            for (int dy = -2; dy <= 2; ++dy)
            {
                for (int dx = -2; dx <= 2; ++dx)
                {
                    near = near || covered(x + dx, y + dy);
                }
            }
            // A pixel straddling the silhouette is neither; the analytic test is a pixel center's.
            const bool clear = !covered(x - 1, y) || !covered(x + 1, y);
            if (!near || !clear)
            {
                continue;
            }
            ++beside;
            const auto ux = static_cast<uint32_t>(x);
            const auto uy = static_cast<uint32_t>(y);
            ASSERT_TRUE(std::abs(static_cast<int>(at(with, ux, uy)) - static_cast<int>(at(without, ux, uy))) <= 2);
        }
    }
    ASSERT_TRUE(beside > 40);
}

// A frame whose surfaces leave pixels empty keeps the background there and the AO-off image
// elsewhere unchanged in coverage; a frame drawing nothing runs no AO pass and holds no AO memory.
TEST(gpu_ao, empty)
{
    render::gpu::AoReport report;
    const AoBackend owned(&report);
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(box({ -0.5, -0.5, -0.5 }, { 0.5, 0.5, 0.5 }));
    scene.materials = { diffuse(0.8f) };
    upload(gpu, scene);
    const Shot shot{ { 0.0, 1.0, 4.0 }, { 0.0, 0.0, 0.0 } };
    frame::FrameDesc f = frame_of(shot, 0.1);
    f.look.background_colors = { vec3{ 0.2f, 0.4f, 0.6f }, vec3{ 0.2f, 0.4f, 0.6f } };
    f.lights.push_back(ambient(1.0f));
    add_draw(f, 0, 0);
    frame::FrameDesc off = f;
    off.look.ao = false;
    const std::vector<uint8_t> without = bytes_of(gpu.render(off));
    const uint64_t budget = gpu.limits().target_budget;
    const std::vector<uint8_t> with = bytes_of(gpu.render(f));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran_ao(gpu));
    }
    const std::array<uint8_t, 4> background = { without[0], without[1], without[2], without[3] };
    uint32_t empty = 0;
    for (size_t i = 0; i < with.size(); i += 4)
    {
        const bool is_background =
            std::equal(background.begin(), background.end(), without.begin() + static_cast<ptrdiff_t>(i));
        if (is_background)
        {
            ++empty;
            ASSERT_TRUE(std::equal(background.begin(), background.end(), with.begin() + static_cast<ptrdiff_t>(i)));
        }
    }
    ASSERT_TRUE(empty > WIDTH * HEIGHT / 2);

    frame::FrameDesc nothing = f;
    nothing.draws.clear();
    nothing.instances.clear();
    nothing.instance_nodes.clear();
    const std::vector<uint8_t> blank = bytes_of(gpu.render(nothing));
    ASSERT_FALSE(ran_ao(gpu));
    ASSERT_EQ(gpu.limits().target_budget, budget);
    ASSERT_TRUE(report.raw.empty() && report.final.empty());
    for (size_t i = 0; i < blank.size(); i += 4)
    {
        ASSERT_TRUE(std::equal(background.begin(), background.end(), blank.begin() + static_cast<ptrdiff_t>(i)));
    }
}

// AO off renders exactly what a backend that never ran AO renders, before and after frames with
// it, with shadows, the ground and blend draws in the frame.
TEST(gpu_ao, off)
{
    prep::PreparedScene scene = corner_scene();
    scene.meshes.push_back(box({ -0.4, 0.0, -0.4 }, { 0.4, 0.8, 0.4 }));
    scene.meshes.push_back(quad({ -1.0, 0.2, 0.8 }, { 1.0, 0.2, 0.8 }, { 1.0, 1.0, 0.8 }, { -1.0, 1.0, 0.8 }));
    prep::Material glass = diffuse(0.5f);
    glass.base_color.w = 0.5f;
    glass.alpha_class = prep::AlphaClass::Blend;
    scene.materials.push_back(glass);
    const Shot shot{ { 0.5, 1.5, 3.5 }, { 0.0, 0.4, 0.0 } };
    frame::FrameDesc f = frame_of(shot, 0.15);
    f.lights.push_back(ambient(0.6f));
    add_draw(f, 0, 0);
    add_draw(f, 1, 0);
    add_draw(f, 2, 0);
    add_draw(f, 3, 1, frame::DrawClass::Blend);
    f.ground.on = true;
    f.ground.center = to_float(dvec3{ 0.0, -0.001, 0.0 } - shot.eye);
    f.ground.half_extent = 20.0f;
    frame::FrameDesc off = f;
    off.look.ao = false;

    std::vector<uint8_t> never;
    {
        const gpu_test::GpuBackend owned;
        upload(*owned, scene);
        never = bytes_of(owned->render(off));
    }
    const AoBackend owned(nullptr);
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    ASSERT_TRUE(bytes_of(gpu.render(off)) == never);
    const std::vector<uint8_t> on = bytes_of(gpu.render(f));
    ASSERT_TRUE(on != never);
    ASSERT_TRUE(bytes_of(gpu.render(off)) == never);
}

// A material whose occlusion texture is 0.5 in a crease whose AO stays above that (its darkest
// is about 0.67): indirect light scales by the smaller of the two, never by their product.
TEST(gpu_ao, min_with_occlusion)
{
    render::gpu::AoReport report;
    const AoBackend owned(&report);
    render::Backend &gpu = *owned;
    prep::PreparedScene scene = corner_scene();
    // A linear RGBA8 texture of 128 everywhere, with its mips.
    prep::PreparedImage image;
    image.format = prep::TexelFormat::RGBA8;
    image.linear = true;
    for (uint32_t s = 4; s >= 1; s /= 2)
    {
        image.levels.push_back({ s, s, image.texels.size() });
        image.texels.insert(image.texels.end(), size_t{ s } * s * 4, 128);
    }
    image.texels.resize(image.texels.size() + prep::RGBA8_TAIL_BYTES);
    scene.images.push_back(std::move(image));
    scene.samplers.emplace_back();
    scene.textures.push_back({ 0, 0 });
    scene.materials[0].base_color = { 1.0f, 1.0f, 1.0f, 1.0f };
    scene.materials[0].occlusion_texture.texture = 0;
    upload(gpu, scene);
    const Shot shot{ { 0.0, 1.2, 3.0 }, { 0.0, 0.6, -1.0 } };
    frame::FrameDesc f = frame_of(shot, 0.15);
    f.lights.push_back(ambient(0.25f));
    add_draw(f, 0, 0);
    add_draw(f, 1, 0);
    const std::vector<uint8_t> pixels = bytes_of(gpu.render(f));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran_ao(gpu));
    }
    const double occlusion = 128.0 / 255.0;
    const auto encode = [](double linear)
    {
        const double s = linear <= 0.0031308 ? linear * 12.92 : (1.055 * std::pow(linear, 1.0 / 2.4)) - 0.055;
        return s * 255.0;
    };
    uint32_t lighter = 0;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            const double ao = at(report.final, x, y) / 255.0;
            const double shown = pixels.at(((size_t{ y } * WIDTH) + x) * 4);
            const double minimum = encode(0.25 * std::min(occlusion, ao));
            ASSERT_TRUE(std::abs(shown - minimum) <= 1.0);
            if (ao > 0.55 && ao < 0.8)
            {
                // Here the product would be visibly darker than the minimum.
                ASSERT_TRUE(encode(0.25 * occlusion * ao) < shown - 3.0);
                ++lighter;
            }
        }
    }
    ASSERT_TRUE(lighter > 0);
}

// A box on the ground catcher with no light: the catcher's shadow amount is 1 - ao, so over a
// white background the ground shows its AO and darkens at the box's foot. The box hides the ground
// nearest its faces, so the visible foot starts a margin out from the crease, lighter than the
// crease itself; it stays well below the open ground beyond the effect radius, which falls a few
// codes under 255 off the view axis for the reason open_plane gives.
TEST(gpu_ao, ground)
{
    render::gpu::AoReport report;
    const AoBackend owned(&report);
    render::Backend &gpu = *owned;
    prep::PreparedScene scene;
    scene.meshes.push_back(box({ -0.5, 0.0, -0.5 }, { 0.5, 1.0, 0.5 }));
    scene.materials = { diffuse(0.8f) };
    upload(gpu, scene);
    const Shot shot{ { 0.0, 2.5, 3.0 }, { 0.0, 0.0, 0.0 } };
    frame::FrameDesc f = frame_of(shot, 0.15);
    f.look.background_colors = { vec3{ 1.0f, 1.0f, 1.0f }, vec3{ 1.0f, 1.0f, 1.0f } };
    add_draw(f, 0, 0);
    f.ground.on = true;
    f.ground.center = to_float(-shot.eye);
    f.ground.half_extent = 20.0f;
    const std::vector<uint8_t> pixels = bytes_of(gpu.render(f));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran_ao(gpu));
    }
    const auto encode = [](double linear)
    {
        const double s = linear <= 0.0031308 ? linear * 12.92 : (1.055 * std::pow(linear, 1.0 / 2.4)) - 0.055;
        return s * 255.0;
    };
    const double effect = 0.15 * RADIUS_MULTIPLIER;
    int foot = 255;
    int open = 255;
    uint32_t ground = 0;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            const auto ray = shot.ray(x, y);
            const std::optional<dvec3> p = hit_plane(ray, {}, { 0.0, 1.0, 0.0 });
            // Ground pixels the box, grown by a margin for pixel edges, does not hide.
            if (!p || crosses_box(ray, { -0.55, -0.05, -0.55 }, { 0.55, 1.05, 0.55 }, length(*p - ray.first)))
            {
                continue;
            }
            const double ao = at(report.final, x, y) / 255.0;
            const double shown = pixels.at(((size_t{ y } * WIDTH) + x) * 4);
            ASSERT_TRUE(std::abs(shown - encode(ao)) <= 1.0);
            const double distance = std::max(std::abs(p->x), std::abs(p->z)) - 0.5;
            if (distance < 0.1)
            {
                foot = std::min<int>(foot, at(report.final, x, y));
            }
            // The denoiser reaches two pixels past the radius, under 0.15 on the ground near the box.
            if (distance > effect + 0.15)
            {
                open = std::min<int>(open, at(report.final, x, y));
            }
            ++ground;
        }
    }
    ASSERT_TRUE(ground > WIDTH * HEIGHT / 2);
    ASSERT_TRUE(foot + 20 < open);
}

// Transparent fragments read visibility 1: an opaque-looking blend quad over the crease shades
// the same with AO on and off.
TEST(gpu_ao, transparent_fragments)
{
    prep::PreparedScene scene = corner_scene();
    scene.meshes.push_back(quad({ -3.0, 0.0, -0.95 }, { 3.0, 0.0, -0.95 }, { 3.0, 0.6, -0.95 }, { -3.0, 0.6, -0.95 }));
    prep::Material sheet = diffuse(0.9f);
    sheet.alpha_class = prep::AlphaClass::Blend;
    scene.materials.push_back(sheet);
    const AoBackend owned(nullptr);
    render::Backend &gpu = *owned;
    upload(gpu, scene);
    const Shot shot{ { 0.0, 1.2, 3.0 }, { 0.0, 0.6, -1.0 } };
    frame::FrameDesc f = frame_of(shot, 0.15);
    f.lights.push_back(ambient(0.5f));
    add_draw(f, 0, 0);
    add_draw(f, 1, 0);
    add_draw(f, 2, 1, frame::DrawClass::Blend);
    frame::FrameDesc off = f;
    off.look.ao = false;
    const std::vector<uint8_t> with = bytes_of(gpu.render(f));
    if (gpu_test::names_passes(gpu))
    {
        ASSERT_TRUE(ran_ao(gpu));
    }
    const std::vector<uint8_t> without = bytes_of(gpu.render(off));
    uint32_t sheet_pixels = 0;
    for (uint32_t y = 0; y < HEIGHT; ++y)
    {
        for (uint32_t x = 0; x < WIDTH; ++x)
        {
            const auto ray = shot.ray(x, y);
            const std::optional<dvec3> p = hit_plane(ray, { 0.0, 0.0, -0.95 }, { 0.0, 0.0, 1.0 });
            // Pixels well inside the sheet, which opacity 1 covers completely.
            if (!p || p->y < 0.05 || p->y > 0.55 || std::abs(p->x) > 2.5)
            {
                continue;
            }
            const size_t i = ((size_t{ y } * WIDTH) + x) * 4;
            ASSERT_TRUE(std::equal(
                with.begin() + static_cast<ptrdiff_t>(i), with.begin() + static_cast<ptrdiff_t>(i) + 4,
                without.begin() + static_cast<ptrdiff_t>(i)
            ));
            ++sheet_pixels;
        }
    }
    ASSERT_TRUE(sheet_pixels > 100);
}

// AO memory exists only while frames run it: turning AO off frees the targets and the tables.
TEST(gpu_ao, memory)
{
    render::gpu::AoReport report;
    const AoBackend owned(&report);
    render::Backend &gpu = *owned;
    upload(gpu, corner_scene());
    frame::FrameDesc f = frame_of({ { 0.0, 1.2, 3.0 }, { 0.0, 0.6, -1.0 } }, 0.15);
    add_draw(f, 0, 0);
    add_draw(f, 1, 0);
    frame::FrameDesc off = f;
    off.look.ao = false;
    (void)gpu.render(off);
    const render::Limits before = gpu.limits();
    (void)gpu.render(f);
    const render::Limits on = gpu.limits();
    ASSERT_TRUE(
        before.target_budget - on.target_budget >= uint64_t{ WIDTH } * HEIGHT * render::gpu::AO_BYTES_PER_PIXEL
    );
    ASSERT_EQ(on.target_bytes_per_pixel, before.target_bytes_per_pixel + render::gpu::AO_BYTES_PER_PIXEL);
    ASSERT_FALSE(report.final.empty());
    (void)gpu.render(off);
    const render::Limits after = gpu.limits();
    ASSERT_EQ(after.target_budget, before.target_budget);
    ASSERT_EQ(after.target_bytes_per_pixel, before.target_bytes_per_pixel);
    ASSERT_TRUE(report.final.empty());
}
