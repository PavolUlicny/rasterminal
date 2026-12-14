#include "tests/test.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "tests/parity/image_diff.h"
#include "tests/render/gpu_test.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Most cases here compare a frame whose draws name FrameDesc::deformed entries with its twin: the
// same frame over a scene whose extra meshes hold those entries' streams as their rest pose. The
// two must agree in every byte and every id_at and depth_at answer.

namespace
{
    using Pixel = std::array<uint8_t, 4>;

    constexpr double PI = std::numbers::pi;
    constexpr float YFOV = 1.0f;
    constexpr float ZNEAR = 0.01f;

    std::unique_ptr<render::Backend> cpu_backend(platform::ThreadPool &pool, render::CpuIsa isa = render::CpuIsa::Best)
    {
        platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::create_cpu_backend(pool, render::CpuOptions{ .isa = isa });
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
        ASSERT_EQ(s.done, s.total);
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

    dvec3 to_double(const vec3 &v)
    {
        return { static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z) };
    }

    // A camera at `eye` looking at `target` with +Y up, rendering `width` by `height` output
    // pixels at supersample factor `factor`.
    struct Shot
    {
        dvec3 eye{ 0.0, 3.0, 5.0 };
        dvec3 target{ 0.0, 0.5, 0.0 };
        uint32_t width = 160;
        uint32_t height = 120;
        uint32_t factor = 1;

        [[nodiscard]] dvec3 forward() const { return normalize(target - eye); }
        [[nodiscard]] dvec3 right() const { return normalize(cross(forward(), dvec3{ 0.0, 1.0, 0.0 })); }
        [[nodiscard]] dvec3 up() const { return cross(right(), forward()); }

        // The output pixel that world point `p` in front of the camera falls in.
        [[nodiscard]] std::array<uint32_t, 2> pixel_of(const dvec3 &p) const
        {
            const dvec3 d = p - eye;
            const double t = std::tan(static_cast<double>(YFOV) * 0.5);
            const double aspect = static_cast<double>(width) / height;
            const double z = dot(d, forward());
            const double x = dot(d, right()) / (z * t * aspect);
            const double y = dot(d, up()) / (z * t);
            return { static_cast<uint32_t>((x + 1.0) * 0.5 * width), static_cast<uint32_t>((1.0 - y) * 0.5 * height) };
        }
    };

    prep::WorldBounds bounds_of(const dvec3 &lo, const dvec3 &hi)
    {
        prep::WorldBounds b;
        b.min = lo;
        b.max = hi;
        b.center = (lo + hi) * 0.5;
        b.radius = length(hi - lo) * 0.5;
        return b;
    }

    // Every case's world: a floor 8 wide at y = 0 and room up to y = 2.5.
    const prep::WorldBounds &world_bounds()
    {
        static const prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 2.5, 4.0 });
        return bounds;
    }

    // The frame of `shot`: a black background, no tone mapping and no environment.
    frame::FrameDesc frame_of(const Shot &shot)
    {
        frame::FrameDesc f;
        f.look.background = frame::Background::Color;
        f.look.background_colors = { vec3{ 0.0f, 0.0f, 0.0f }, vec3{ 0.0f, 0.0f, 0.0f } };
        f.look.tone_mapper = frame::ToneMapper::None;
        f.look.environment = 99;
        frame::View &v = f.view;
        const float aspect = static_cast<float>(shot.width) / static_cast<float>(shot.height);
        v.projection = perspective_reverse_z(YFOV, aspect, ZNEAR);
        const std::optional<mat4> inverse_projection = inverse(v.projection);
        ASSERT_TRUE(inverse_projection.has_value());
        v.inverse_projection = *inverse_projection;
        const std::array<dvec3, 3> rows = { shot.right(), shot.up(), -shot.forward() };
        v.view = mat4::identity();
        v.inverse_view = mat4::identity();
        for (size_t r = 0; r < 3; ++r)
        {
            const vec3 row = to_float(rows.at(r));
            v.view.m[0][r] = v.inverse_view.m[r][0] = row.x;
            v.view.m[1][r] = v.inverse_view.m[r][1] = row.y;
            v.view.m[2][r] = v.inverse_view.m[r][2] = row.z;
        }
        v.eye = shot.eye;
        v.znear = ZNEAR;
        v.render_width = shot.width * shot.factor;
        v.render_height = shot.height * shot.factor;
        v.output_width = shot.width;
        v.output_height = shot.height;
        v.supersample = shot.factor;
        const prep::WorldBounds &bounds = world_bounds();
        f.shadow_anchor = bounds.center;
        f.eye_from_anchor = to_float(shot.eye - bounds.center);
        f.dirty.geometry = true;
        return f;
    }

    // Draws primitive 0 of mesh `mesh` with `material` moved to world position `at`.
    void add_draw(
        frame::FrameDesc &f,
        uint32_t mesh,
        uint32_t material,
        const dvec3 &at,
        frame::DrawClass draw_class = frame::DrawClass::Opaque
    )
    {
        const vec3 t = to_float(at - f.view.eye);
        frame::InstanceTransform transform;
        transform.rows = { vec4{ 1.0f, 0.0f, 0.0f, t.x }, vec4{ 0.0f, 1.0f, 0.0f, t.y },
                           vec4{ 0.0f, 0.0f, 1.0f, t.z } };
        frame::Draw draw;
        draw.mesh = mesh;
        draw.material = material;
        draw.first_instance = static_cast<uint32_t>(f.instances.size());
        draw.instance_count = 1;
        draw.draw_class = draw_class;
        draw.size = draw_class == frame::DrawClass::Points ? 5.0f : 2.0f;
        f.draws.push_back(draw);
        f.instances.push_back(transform);
        f.instance_nodes.push_back(static_cast<uint32_t>(f.instance_nodes.size()));
    }

    // Gives the last draw its own entry `streams`.
    void deform_last(frame::FrameDesc &f, frame::Deformed streams)
    {
        f.draws.back().deformed = static_cast<uint32_t>(f.deformed.size());
        f.deformed.push_back(std::move(streams));
    }

    frame::Light directional(const dvec3 &travel, float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        l.direction = to_float(normalize(travel));
        l.radiance = { radiance, radiance, radiance };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    frame::Light ambient(float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Ambient;
        l.radiance = { radiance, radiance, radiance };
        return l;
    }

    void add_lights(frame::FrameDesc &f)
    {
        f.lights.push_back(directional({ 0.4, -1.0, -0.3 }, 2.0f));
        f.lights.push_back(ambient(0.3f));
    }

    // Gives light `light` its map, fitted to the world as frame fits it.
    void add_map(frame::FrameDesc &f, uint32_t light)
    {
        const prep::WorldBounds &bounds = world_bounds();
        frame::Light &l = f.lights.at(light);
        const dvec3 at = f.view.eye + to_double(l.position) - bounds.center;
        const frame::ShadowLight placed{ l.type, at, normalize(to_double(l.direction)),
                                         static_cast<double>(l.outer_cone) };
        frame::ShadowMap map = frame::fit_shadow_map(placed, bounds);
        map.light = light;
        l.shadow_map = static_cast<uint32_t>(f.shadow_maps.size());
        f.shadow_maps.push_back(map);
    }

    prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        primitive.vertex_count = primitive.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    // Quads as triangles (a, b, c) and (a, c, d): the outline edges, each drawn by the corner it
    // starts at, and not the a-c diagonal.
    constexpr uint8_t FIRST_HALF = 0b011011;
    constexpr uint8_t SECOND_HALF = 0b110110;

    // A square facing +Z in the xy plane, x and y in [-half, half], with u along x and v along y
    // over [0, 1], the tangent +X and edge masks.
    prep::PreparedPrimitive wall(float half)
    {
        prep::PreparedPrimitive p;
        p.positions = { { -half, -half, 0.0f }, { half, -half, 0.0f }, { half, half, 0.0f }, { -half, half, 0.0f } };
        p.normals.assign(4, vec3{ 0.0f, 0.0f, 1.0f });
        p.tangents.assign(4, vec4{ 1.0f, 0.0f, 0.0f, 1.0f });
        p.uvs = { { { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } } };
        p.indices = { 0, 1, 2, 0, 2, 3 };
        p.edge_masks = { FIRST_HALF, SECOND_HALF };
        return p;
    }

    // A square in the xz plane facing +Y, x and z in [-half, half], u along x and v along z.
    prep::PreparedPrimitive floor_quad(float half)
    {
        prep::PreparedPrimitive p;
        p.positions = { { -half, 0.0f, -half }, { -half, 0.0f, half }, { half, 0.0f, half }, { half, 0.0f, -half } };
        p.normals.assign(4, vec3{ 0.0f, 1.0f, 0.0f });
        p.uvs = { { { 0.0f, 0.0f }, { 0.0f, 1.0f }, { 1.0f, 1.0f }, { 1.0f, 0.0f } } };
        p.indices = { 0, 1, 2, 0, 2, 3 };
        p.edge_masks = { FIRST_HALF, SECOND_HALF };
        return p;
    }

    // A box of half extent `half` about the origin with face normals and edge masks, wound
    // counterclockwise seen from outside.
    prep::PreparedPrimitive box(float half)
    {
        // Per face its normal and two edges whose cross product is the normal.
        constexpr std::array<std::array<std::array<float, 3>, 3>, 6> faces = { {
            { { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } } },
            { { { -1, 0, 0 }, { 0, 0, 1 }, { 0, 1, 0 } } },
            { { { 0, 1, 0 }, { 0, 0, 1 }, { 1, 0, 0 } } },
            { { { 0, -1, 0 }, { 1, 0, 0 }, { 0, 0, 1 } } },
            { { { 0, 0, 1 }, { 1, 0, 0 }, { 0, 1, 0 } } },
            { { { 0, 0, -1 }, { 0, 1, 0 }, { 1, 0, 0 } } },
        } };
        prep::PreparedPrimitive p;
        for (const auto &face : faces)
        {
            const vec3 n = { face[0][0], face[0][1], face[0][2] };
            const vec3 u = vec3{ face[1][0], face[1][1], face[1][2] } * half;
            const vec3 v = vec3{ face[2][0], face[2][1], face[2][2] } * half;
            const vec3 c = n * half;
            const auto first = static_cast<uint32_t>(p.positions.size());
            p.positions.insert(p.positions.end(), { c - u - v, c + u - v, c + u + v, c - u + v });
            p.normals.insert(p.normals.end(), 4, n);
            p.indices.insert(p.indices.end(), { first, first + 1, first + 2, first, first + 2, first + 3 });
            p.edge_masks.insert(p.edge_masks.end(), { FIRST_HALF, SECOND_HALF });
        }
        return p;
    }

    // A sphere of radius `radius` about the origin with outward normals.
    prep::PreparedPrimitive sphere(float radius, uint32_t rings, uint32_t segments)
    {
        prep::PreparedPrimitive p;
        for (uint32_t r = 0; r <= rings; ++r)
        {
            const double theta = PI * r / rings;
            for (uint32_t s = 0; s <= segments; ++s)
            {
                const double phi = 2.0 * PI * s / segments;
                const vec3 n = { static_cast<float>(std::sin(theta) * std::cos(phi)),
                                 static_cast<float>(std::cos(theta)),
                                 static_cast<float>(-std::sin(theta) * std::sin(phi)) };
                p.positions.push_back(n * radius);
                p.normals.push_back(n);
            }
        }
        const uint32_t row = segments + 1;
        for (uint32_t r = 0; r < rings; ++r)
        {
            for (uint32_t s = 0; s < segments; ++s)
            {
                const uint32_t a = (r * row) + s;
                const uint32_t b = a + row;
                p.indices.insert(p.indices.end(), { a, b, b + 1, a, b + 1, a + 1 });
            }
        }
        return p;
    }

    // A grid of `count` by `count` points over [-half, half] in the xy plane.
    prep::PreparedPrimitive point_grid(float half, uint32_t count)
    {
        prep::PreparedPrimitive p;
        p.topology = scene::Topology::Points;
        for (uint32_t j = 0; j < count; ++j)
        {
            for (uint32_t i = 0; i < count; ++i)
            {
                const float step = 2.0f * half / static_cast<float>(count - 1);
                p.positions.emplace_back(
                    -half + (step * static_cast<float>(i)), -half + (step * static_cast<float>(j)), 0.0f
                );
            }
        }
        return p;
    }

    // The outline and both diagonals of wall(half) as segments.
    prep::PreparedPrimitive outline(float half)
    {
        prep::PreparedPrimitive p = wall(half);
        p.topology = scene::Topology::Lines;
        p.indices = { 0, 1, 1, 2, 2, 3, 3, 0, 0, 2, 1, 3 };
        p.normals.clear();
        p.tangents.clear();
        p.uvs.clear();
        p.edge_masks.clear();
        return p;
    }

    prep::Material diffuse(float gray)
    {
        prep::Material m;
        m.base_color = { gray, gray, gray, 1.0f };
        m.metallic = 0.0f;
        m.roughness = 0.6f;
        return m;
    }

    // Adds a one-level RGBA8 image of `size` texels square, `texel(x, y)` each, and returns its
    // texture index.
    template <class F> uint32_t add_texture(prep::PreparedScene &scene, uint32_t size, F texel)
    {
        prep::PreparedImage image;
        image.format = prep::TexelFormat::RGBA8;
        image.srgb = true;
        image.linear = true;
        image.levels.push_back({ size, size, 0 });
        for (uint32_t y = 0; y < size; ++y)
        {
            for (uint32_t x = 0; x < size; ++x)
            {
                const Pixel p = texel(x, y);
                image.texels.insert(image.texels.end(), p.begin(), p.end());
            }
        }
        image.texels.resize(image.texels.size() + prep::RGBA8_TAIL_BYTES);
        scene.images.push_back(std::move(image));
        prep::Sampler sampler;
        // Anisotropic filtering is implementation-defined (PLAN 5.13).
        sampler.anisotropy = 1.0f;
        scene.samplers.push_back(sampler);
        scene.textures.push_back({ static_cast<uint32_t>(scene.images.size() - 1),
                                   static_cast<uint32_t>(scene.samplers.size() - 1) });
        return static_cast<uint32_t>(scene.textures.size() - 1);
    }

    // A normal map tilting the normal toward +tangent and +bitangent; returns the material index.
    uint32_t add_mapped_material(prep::PreparedScene &scene)
    {
        prep::Material m = diffuse(0.7f);
        m.normal_texture.texture =
            add_texture(scene, 4, [](uint32_t, uint32_t) { return Pixel{ 210, 170, 200, 255 }; });
        scene.materials.push_back(m);
        return static_cast<uint32_t>(scene.materials.size() - 1);
    }

    // A material whose base color alpha cuts a round hole of radius 0.25 in uv about (0.5, 0.5),
    // drawn masked; returns its index.
    uint32_t add_holed_material(prep::PreparedScene &scene)
    {
        constexpr uint32_t size = 32;
        prep::Material m = diffuse(0.8f);
        m.base_color_texture.texture = add_texture(
            scene, size,
            [](uint32_t x, uint32_t y)
            {
                const double u = (x + 0.5) / size;
                const double v = (y + 0.5) / size;
                const bool hole = std::hypot(u - 0.5, v - 0.5) < 0.25;
                return Pixel{ 200, 200, 200, static_cast<uint8_t>(hole ? 0 : 255) };
            }
        );
        m.opacity_source = prep::OpacitySource::ColorAlpha;
        m.alpha_class = prep::AlphaClass::Mask;
        scene.materials.push_back(m);
        return static_cast<uint32_t>(scene.materials.size() - 1);
    }

    uint32_t add_glass_material(prep::PreparedScene &scene)
    {
        prep::Material m = diffuse(0.9f);
        m.base_color = { 0.2f, 0.6f, 0.9f, 0.5f };
        m.alpha_class = prep::AlphaClass::Blend;
        scene.materials.push_back(m);
        return static_cast<uint32_t>(scene.materials.size() - 1);
    }

    // The streams of `p` turned by `radians` about +Y and moved by `offset`, as a skin would
    // place them.
    frame::Deformed turned(const prep::PreparedPrimitive &p, double radians, const vec3 &offset)
    {
        const auto c = static_cast<float>(std::cos(radians));
        const auto s = static_cast<float>(std::sin(radians));
        const auto turn = [c, s](const vec3 &v) { return vec3{ (c * v.x) + (s * v.z), v.y, (c * v.z) - (s * v.x) }; };
        frame::Deformed d;
        for (const vec3 &q : p.positions)
        {
            d.positions.push_back(turn(q) + offset);
        }
        for (const vec3 &n : p.normals)
        {
            d.normals.push_back(turn(n));
        }
        for (const vec4 &t : p.tangents)
        {
            const vec3 u = turn({ t.x, t.y, t.z });
            d.tangents.emplace_back(u.x, u.y, u.z, t.w);
        }
        return d;
    }

    frame::Deformed moved(const prep::PreparedPrimitive &p, const vec3 &offset)
    {
        return turned(p, 0.0, offset);
    }

    // Positions pushed along their normals by up to `amount`, varying with height, as a morph
    // target would; normals and tangents stay.
    frame::Deformed bulged(const prep::PreparedPrimitive &p, float amount)
    {
        frame::Deformed d = moved(p, { 0.0f, 0.0f, 0.0f });
        for (size_t v = 0; v < d.positions.size(); ++v)
        {
            const float push = amount * (0.5f + (0.5f * std::sin(6.0f * p.positions[v].y)));
            d.positions[v] = d.positions[v] + (p.normals[v] * push);
        }
        return d;
    }

    // `scene` and `f` with every deformed draw drawing a mesh of its own whose rest streams are
    // its entry's.
    struct Twin
    {
        prep::PreparedScene scene;
        frame::FrameDesc frame;
    };

    Twin undeformed(const prep::PreparedScene &scene, const frame::FrameDesc &f)
    {
        Twin twin{ scene, f };
        for (frame::Draw &draw : twin.frame.draws)
        {
            if (draw.deformed == scene::NONE)
            {
                continue;
            }
            const frame::Deformed &d = f.deformed.at(draw.deformed);
            prep::PreparedPrimitive p = scene.meshes.at(draw.mesh).primitives.at(draw.primitive);
            p.positions = d.positions;
            if (!p.normals.empty())
            {
                p.normals = d.normals;
            }
            if (!p.tangents.empty())
            {
                p.tangents = d.tangents;
            }
            draw.mesh = static_cast<uint32_t>(twin.scene.meshes.size());
            draw.primitive = 0;
            draw.deformed = scene::NONE;
            twin.scene.meshes.push_back(mesh_of(std::move(p)));
        }
        twin.frame.deformed.clear();
        return twin;
    }

    // `f` drawing every primitive in its rest pose.
    frame::FrameDesc rest_pose(frame::FrameDesc f)
    {
        for (frame::Draw &draw : f.draws)
        {
            draw.deformed = scene::NONE;
        }
        f.deformed.clear();
        return f;
    }

    bool same_hit(const std::optional<render::Hit> &a, const std::optional<render::Hit> &b)
    {
        if (a.has_value() != b.has_value())
        {
            return false;
        }
        return !a.has_value() || (a->draw == b->draw && a->instance == b->instance && a->primitive == b->primitive &&
                                  a->node == b->node && a->material == b->material);
    }

    // Renders `f` of `scene` with `threads` workers, and its twin, and requires the same bytes and
    // the same id_at and depth_at at every output pixel. Returns the image.
    std::vector<uint8_t> expect_twin(const prep::PreparedScene &scene, const frame::FrameDesc &f, size_t threads = 4)
    {
        const Twin twin = undeformed(scene, f);
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> deformed = cpu_backend(pool);
        const std::unique_ptr<render::Backend> rest = cpu_backend(pool);
        upload(*deformed, scene);
        upload(*rest, twin.scene);
        const std::vector<uint8_t> image = bytes_of(deformed->render(f));
        if (image != bytes_of(rest->render(twin.frame)))
        {
            ASSERT_FAIL("the deformed draws render other bytes than their twin");
        }
        for (uint32_t y = 0; y < f.view.output_height; ++y)
        {
            for (uint32_t x = 0; x < f.view.output_width; ++x)
            {
                const std::string at = " at " + std::to_string(x) + ", " + std::to_string(y);
                if (!same_hit(deformed->id_at(x, y), rest->id_at(x, y)))
                {
                    ASSERT_FAIL("id_at differs" + at);
                }
                if (std::bit_cast<uint32_t>(deformed->depth_at(x, y)) != std::bit_cast<uint32_t>(rest->depth_at(x, y)))
                {
                    ASSERT_FAIL("depth_at differs" + at);
                }
            }
        }
        return image;
    }

    std::vector<uint8_t> render_rest(const prep::PreparedScene &scene, const frame::FrameDesc &f)
    {
        platform::ThreadPool pool(4);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        return bytes_of(cpu->render(rest_pose(f)));
    }
} // namespace

// A box whose deformed positions move it 2 to the right draws there: the image, id_at and depth_at
// show it at its deformed place and the floor where its rest pose stands.
TEST(cpu_deformed, triangles_draw_their_streams)
{
    prep::PreparedScene scene;
    scene.meshes = { mesh_of(floor_quad(4.0f)), mesh_of(box(0.5f)) };
    scene.materials = { diffuse(0.8f), diffuse(0.5f) };
    const Shot shot;
    frame::FrameDesc f = frame_of(shot);
    add_lights(f);
    add_draw(f, 0, 0, {});
    add_draw(f, 1, 1, { -1.0, 0.5, 0.0 });
    deform_last(f, moved(scene.meshes[1].primitives[0], { 2.0f, 0.0f, 0.0f }));
    const std::vector<uint8_t> image = expect_twin(scene, f);
    ASSERT_TRUE(image != render_rest(scene, f));

    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    static_cast<void>(cpu->render(f));
    const dvec3 front{ 1.0, 0.5, 0.5 };
    const std::array<uint32_t, 2> moved_to = shot.pixel_of(front);
    const std::optional<render::Hit> hit = cpu->id_at(moved_to[0], moved_to[1]);
    ASSERT_TRUE(hit.has_value());
    ASSERT_EQ(hit->draw, 1u);
    const double distance = length(front - shot.eye);
    ASSERT_NEAR(static_cast<double>(cpu->depth_at(moved_to[0], moved_to[1])), distance, 0.05 * distance);
    const std::array<uint32_t, 2> rest_at = shot.pixel_of({ -1.0, 0.5, 0.5 });
    const std::optional<render::Hit> floor = cpu->id_at(rest_at[0], rest_at[1]);
    ASSERT_TRUE(floor.has_value());
    ASSERT_EQ(floor->draw, 0u);
}

// Deformed normals change the shading of a sphere whose positions stay, and deformed tangents
// turn a normal map's tilt.
TEST(cpu_deformed, normals_and_tangents_follow)
{
    prep::PreparedScene scene;
    scene.meshes = { mesh_of(sphere(1.0f, 24, 48)), mesh_of(wall(1.0f)) };
    scene.materials = { diffuse(0.8f) };
    const uint32_t mapped = add_mapped_material(scene);
    {
        frame::FrameDesc f = frame_of(Shot{});
        add_lights(f);
        add_draw(f, 0, 0, { 0.0, 1.0, 0.0 });
        frame::Deformed d = moved(scene.meshes[0].primitives[0], { 0.0f, 0.0f, 0.0f });
        for (vec3 &n : d.normals)
        {
            n = normalize(vec3{ n.x + 0.6f, n.y, n.z });
        }
        deform_last(f, d);
        ASSERT_TRUE(expect_twin(scene, f) != render_rest(scene, f));
    }
    {
        frame::FrameDesc f = frame_of(Shot{});
        add_lights(f);
        add_draw(f, 1, mapped, { 0.0, 1.0, 0.0 });
        frame::Deformed d = moved(scene.meshes[1].primitives[0], { 0.0f, 0.0f, 0.0f });
        for (vec4 &t : d.tangents)
        {
            t = { 0.0f, 1.0f, 0.0f, 1.0f };
        }
        deform_last(f, d);
        ASSERT_TRUE(expect_twin(scene, f) != render_rest(scene, f));
    }
}

// One deformed draw of each other class over a floor: masked, blended, points and lines.
TEST(cpu_deformed, every_draw_class)
{
    struct Case
    {
        const char *name = "";
        prep::PreparedPrimitive primitive;
        frame::DrawClass draw_class = frame::DrawClass::Opaque;
    };
    const std::array<Case, 4> cases = { Case{ "masked", wall(0.8f), frame::DrawClass::Mask },
                                        Case{ "blend", wall(0.8f), frame::DrawClass::Blend },
                                        Case{ "points", point_grid(0.8f, 6), frame::DrawClass::Points },
                                        Case{ "lines", outline(0.8f), frame::DrawClass::Lines } };
    for (const Case &c : cases)
    {
        prep::PreparedScene scene;
        scene.meshes = { mesh_of(floor_quad(4.0f)), mesh_of(c.primitive) };
        scene.materials = { diffuse(0.8f), diffuse(0.9f) };
        uint32_t material = 1;
        if (c.draw_class == frame::DrawClass::Mask)
        {
            material = add_holed_material(scene);
        }
        else if (c.draw_class == frame::DrawClass::Blend)
        {
            material = add_glass_material(scene);
        }
        frame::FrameDesc f = frame_of(Shot{});
        add_lights(f);
        add_draw(f, 0, 0, {});
        add_draw(f, 1, material, { -0.5, 1.0, 0.5 }, c.draw_class);
        deform_last(f, turned(scene.meshes[1].primitives[0], 0.4, { 0.9f, 0.1f, 0.0f }));
        if (expect_twin(scene, f) == render_rest(scene, f))
        {
            ASSERT_FAIL(std::string(c.name) + " draws its rest pose");
        }
    }
}

// A deformed box and a deformed masked quad cast their shadows and occlude their ambient light
// where their streams put them. One backend's cached map renders again when a frame with moved
// streams sets dirty.geometry, as frame::Runtime does.
TEST(cpu_deformed, shadows_and_ao_follow)
{
    prep::PreparedScene scene;
    scene.meshes = { mesh_of(floor_quad(4.0f)), mesh_of(box(0.5f)), mesh_of(floor_quad(0.7f)) };
    scene.materials = { diffuse(0.8f), diffuse(0.5f) };
    const uint32_t holed = add_holed_material(scene);
    const auto frame_at = [&](float shift)
    {
        frame::FrameDesc f = frame_of(Shot{});
        add_lights(f);
        add_map(f, 0);
        f.look.ao = true;
        f.ao_radius = 0.2f;
        add_draw(f, 0, 0, {});
        add_draw(f, 1, 1, { -1.5, 0.5, 0.0 });
        deform_last(
            f, turned(
                   scene.meshes[1].primitives[0], 0.5 * static_cast<double>(shift), { 1.5f * shift, 0.0f, 0.5f * shift }
               )
        );
        add_draw(f, 2, holed, { 1.0, 1.6, -0.5 }, frame::DrawClass::Mask);
        deform_last(f, moved(scene.meshes[2].primitives[0], { -1.2f * shift, 0.2f * shift, 0.6f * shift }));
        return f;
    };
    const frame::FrameDesc f = frame_at(1.0f);
    const std::vector<uint8_t> image = expect_twin(scene, f);
    ASSERT_TRUE(image != render_rest(scene, f));

    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const std::vector<uint8_t> first = bytes_of(cpu->render(frame_at(0.0f)));
    ASSERT_TRUE(first != image);
    ASSERT_TRUE(bytes_of(cpu->render(f)) == image);
}

// Two draws of one primitive, as two skinned nodes give, each draw their own entry's streams.
TEST(cpu_deformed, entries_per_draw)
{
    prep::PreparedScene scene;
    scene.meshes = { mesh_of(floor_quad(4.0f)), mesh_of(box(0.4f)) };
    scene.materials = { diffuse(0.8f), diffuse(0.5f) };
    frame::FrameDesc f = frame_of(Shot{});
    add_lights(f);
    add_draw(f, 0, 0, {});
    const prep::PreparedPrimitive &p = scene.meshes[1].primitives[0];
    add_draw(f, 1, 1, { 0.0, 0.4, 0.0 });
    deform_last(f, turned(p, 0.3, { -1.2f, 0.0f, 0.0f }));
    add_draw(f, 1, 1, { 0.0, 0.4, 0.0 });
    deform_last(f, turned(p, -0.6, { 1.2f, 0.3f, 0.5f }));
    expect_twin(scene, f);
}

// An entry the frame lacks, or positions, normals or tangents that the primitive has and the
// entry does not have one per vertex of, fail the frame; the backend renders the next one.
TEST(cpu_deformed, stream_sizes_checked)
{
    prep::PreparedScene scene;
    scene.meshes = { mesh_of(wall(1.0f)), mesh_of(point_grid(1.0f, 3)) };
    scene.materials = { diffuse(0.8f) };
    const uint32_t mapped = add_mapped_material(scene);
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    const prep::PreparedPrimitive &p = scene.meshes[0].primitives[0];
    const auto frame_with = [&](frame::Deformed d, uint32_t entry)
    {
        frame::FrameDesc f = frame_of(Shot{});
        add_lights(f);
        add_draw(f, 0, mapped, { 0.0, 1.0, 0.0 });
        f.deformed.push_back(std::move(d));
        f.draws.back().deformed = entry;
        return f;
    };
    const frame::Deformed good = moved(p, { 0.1f, 0.0f, 0.0f });
    std::vector<frame::FrameDesc> bad;
    frame::Deformed short_positions = good;
    short_positions.positions.pop_back();
    bad.push_back(frame_with(short_positions, 0));
    frame::Deformed no_normals = good;
    no_normals.normals.clear();
    bad.push_back(frame_with(no_normals, 0));
    frame::Deformed long_tangents = good;
    long_tangents.tangents.push_back(long_tangents.tangents.back());
    bad.push_back(frame_with(long_tangents, 0));
    bad.push_back(frame_with(good, 1));
    for (size_t i = 0; i < bad.size(); ++i)
    {
        bool threw = false;
        try
        {
            static_cast<void>(cpu->render(bad[i]));
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        if (!threw)
        {
            ASSERT_FAIL("bad frame " + std::to_string(i) + " rendered");
        }
    }
    ASSERT_EQ(cpu->render(frame_with(good, 0)).width, Shot{}.width);
    // Points have no normals or tangents, so their entries need none.
    frame::FrameDesc points = frame_of(Shot{});
    add_draw(points, 1, 0, { 0.0, 1.0, 0.0 }, frame::DrawClass::Points);
    frame::Deformed bare;
    bare.positions = moved(scene.meshes[1].primitives[0], { 0.2f, 0.0f, 0.0f }).positions;
    deform_last(points, bare);
    ASSERT_EQ(cpu->render(points).width, Shot{}.width);
}

// The overlays read the deformed triangles too: edges, and the back-face highlight of a single-
// sided wall turned to show its back. Supersampled, and the same for every thread count and within
// a code at the baseline level.
TEST(cpu_deformed, overlays_supersampling_and_threads)
{
    prep::PreparedScene scene;
    scene.meshes = { mesh_of(floor_quad(4.0f)), mesh_of(box(0.5f)), mesh_of(wall(0.8f)) };
    scene.materials = { diffuse(0.8f), diffuse(0.5f), diffuse(0.6f) };
    scene.materials[2].double_sided = false;
    Shot shot;
    shot.factor = 2;
    frame::FrameDesc f = frame_of(shot);
    add_lights(f);
    f.look.edges = true;
    f.look.back_faces = frame::BackFaces::Highlighted;
    add_draw(f, 0, 0, {});
    add_draw(f, 1, 1, { -1.0, 0.5, 0.0 });
    deform_last(f, turned(scene.meshes[1].primitives[0], 0.4, { 0.0f, 0.2f, 0.3f }));
    add_draw(f, 2, 2, { 1.2, 1.0, 0.0 });
    deform_last(f, turned(scene.meshes[2].primitives[0], 0.85 * PI, { 0.0f, 0.0f, 0.0f }));
    const std::vector<uint8_t> image = expect_twin(scene, f, 1);
    ASSERT_TRUE(image != render_rest(scene, f));
    for (const size_t threads : { size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
        upload(*cpu, scene);
        ASSERT_TRUE(bytes_of(cpu->render(f)) == image);
    }
    platform::ThreadPool pool(4);
    const std::unique_ptr<render::Backend> baseline = cpu_backend(pool, render::CpuIsa::Baseline);
    upload(*baseline, scene);
    const std::vector<uint8_t> low = bytes_of(baseline->render(f));
    int worst = 0;
    for (size_t i = 0; i < low.size(); ++i)
    {
        worst = std::max(worst, std::abs(static_cast<int>(low[i]) - static_cast<int>(image[i])));
    }
    ASSERT_TRUE(worst <= 1);
}

// A deformed scene on the CPU and the GPU backend within the parity limits: skinned-like and
// morphed-like streams, a normal-mapped wall with deformed tangents, a masked draw and points.
TEST(cpu_shading, deformed_gpu_agreement)
{
    const gpu_test::GpuBackend gpu;
    prep::PreparedScene scene;
    scene.meshes = { mesh_of(floor_quad(4.0f)), mesh_of(box(0.5f)), mesh_of(sphere(0.6f, 24, 48)), mesh_of(wall(0.7f)),
                     mesh_of(point_grid(0.6f, 5)) };
    scene.materials = { diffuse(0.8f), diffuse(0.5f) };
    const uint32_t mapped = add_mapped_material(scene);
    const uint32_t holed = add_holed_material(scene);
    platform::ThreadPool pool(8);
    const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
    upload(*cpu, scene);
    upload(*gpu, scene);
    Shot shot;
    shot.width = 320;
    shot.height = 240;
    frame::FrameDesc f = frame_of(shot);
    add_lights(f);
    add_draw(f, 0, 0, {});
    add_draw(f, 1, 1, { -1.5, 0.5, 0.0 });
    deform_last(f, turned(scene.meshes[1].primitives[0], 0.5, { 0.0f, 0.1f, 0.2f }));
    add_draw(f, 2, 1, { 0.2, 0.7, -0.8 });
    deform_last(f, bulged(scene.meshes[2].primitives[0], 0.2f));
    add_draw(f, 3, mapped, { 1.6, 0.9, 0.0 });
    deform_last(f, turned(scene.meshes[3].primitives[0], -0.6, { 0.0f, 0.0f, 0.0f }));
    add_draw(f, 3, holed, { 0.0, 1.0, 1.0 }, frame::DrawClass::Mask);
    deform_last(f, turned(scene.meshes[3].primitives[0], 0.3, { 0.4f, 0.0f, 0.0f }));
    add_draw(f, 4, 1, { -1.0, 1.6, 0.8 }, frame::DrawClass::Points);
    deform_last(f, turned(scene.meshes[4].primitives[0], 0.7, { 0.3f, 0.0f, 0.0f }));
    const std::vector<uint8_t> on_cpu = bytes_of(cpu->render(f));
    const std::vector<uint8_t> on_gpu = bytes_of(gpu->render(f));
    const parity::DiffStats stats = parity::compare(
        { shot.width, shot.height, on_cpu.data() }, { shot.width, shot.height, on_gpu.data() }, nullptr
    );
    if (!parity::within(stats, parity::PARITY_LIMITS))
    {
        ASSERT_FAIL(
            "mean " + std::to_string(stats.mean) + ", p99 " + std::to_string(stats.p99) + ", share " +
            std::to_string(stats.share)
        );
    }
}
