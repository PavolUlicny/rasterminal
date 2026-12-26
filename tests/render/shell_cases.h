#pragma once

// Shadows of closed meshes that light passes through (frame::CasterFaces), alike on both backends
// (test_cpu_shadows.cpp and test_gpu_shadows.cpp).

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "tests/render/render_test.h"
#include "tests/render/shadow_cases.h"
#include "tests/render/transmission_materials.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace shell_cases
{
    using namespace shadow_cases; // NOLINT(google-build-using-namespace): these checks extend that header's

    inline constexpr double HALF = 0.5; // of the shells

    // How the shell is stored and placed. Each must look the same.
    enum class Way : uint8_t
    {
        Plain,
        Mirrored,
        InsideOut,
        Masked,
        DoubleSided,
    };
    inline constexpr std::array<Way, 5> WAYS = { Way::Plain, Way::Mirrored, Way::InsideOut, Way::Masked,
                                                 Way::DoubleSided };

    struct World
    {
        static constexpr uint32_t FLOOR = 0;
        static constexpr uint32_t SHELL = 1;
        static constexpr uint32_t INSIDE_OUT = 2;
        static constexpr uint32_t BLOCKER = 3;
        // Materials.
        static constexpr uint32_t PLAIN = 0;
        static constexpr uint32_t GLOWING = 1;
        static constexpr uint32_t GLOWING_MASKED = 2;
        static constexpr uint32_t GLOWING_DOUBLE = 3;

        prep::PreparedScene scene;

        explicit World(const dvec3 &half = { HALF, HALF, HALF })
        {
            scene.meshes = { mesh_of(floor_quad(4.0f)), mesh_of(box(half)), mesh_of(box(half, true)),
                             mesh_of(box({ 1.5, 0.05, 1.5 })) };
            prep::Material glowing = diffuse(0.5f);
            prep::DiffuseTransmissionParams through;
            through.factor = 0.8f;
            through.color = { 0.9f, 0.9f, 0.9f };
            render_test::add_layer(glowing, prep::Layer::DiffuseTransmission, through, scene);
            prep::Material masked = glowing;
            masked.opacity_source = prep::OpacitySource::ColorAlpha;
            masked.alpha_class = prep::AlphaClass::Mask;
            prep::Material sheet = glowing;
            sheet.double_sided = true;
            scene.materials = { diffuse(0.8f), glowing, masked, sheet };
            scene.brdf_table = prep::brdf_table(nullptr);
        }
    };

    // Turns the shells, so that no face is square to a map.
    inline dmat4 tilt()
    {
        return to_dmat4(from_axis_angle(normalize(dvec3{ 1.0, 2.0, 3.0 }), 0.45));
    }

    // Draws a shell at `at`, turned by `turn`, as frame draws a closed mesh.
    inline void add_shell(frame::FrameDesc &f, Way way, const dvec3 &at, const dmat4 &turn)
    {
        add_draw(
            f, way == Way::InsideOut ? World::INSIDE_OUT : World::SHELL,
            way == Way::Masked        ? World::GLOWING_MASKED
            : way == Way::DoubleSided ? World::GLOWING_DOUBLE
                                      : World::GLOWING,
            at, way == Way::Masked ? frame::DrawClass::Mask : frame::DrawClass::Opaque
        );
        const float sign = way == Way::Mirrored ? -1.0f : 1.0f;
        for (size_t r = 0; r < 3; ++r)
        {
            vec4 &row = f.instances.back().rows.at(r);
            row = { static_cast<float>(turn.m[r]) * sign, static_cast<float>(turn.m[4 + r]),
                    static_cast<float>(turn.m[8 + r]), row.w };
        }
        f.draws.back().flip_winding = way == Way::Mirrored;
        f.draws.back().casters = way == Way::InsideOut ? frame::CasterFaces::Fronts : frame::CasterFaces::Backs;
    }

    // A shell as a box in its own space, for rays in the world's.
    struct Placed
    {
        dvec3 at;
        dmat4 turn;
        Box box;

        Placed(const dvec3 &center, const dmat4 &rotation, const dvec3 &half)
            : at(center), turn(rotation), box(box_at({}, half))
        {
        }

        [[nodiscard]] dvec3 local(const dvec3 &d) const
        {
            const auto column = [&](size_t c)
            { return dvec3{ turn.m[4 * c], turn.m[(4 * c) + 1], turn.m[(4 * c) + 2] }; };
            return { dot(column(0), d), dot(column(1), d), dot(column(2), d) };
        }
        [[nodiscard]] std::optional<double> hit(const dvec3 &from, const dvec3 &d) const
        {
            return enters(local(from - at), local(d), box, 0.0, 1e9);
        }
        [[nodiscard]] bool blocks(const dvec3 &from, const dvec3 &to, double grow) const
        {
            return shadow_cases::blocks(local(from - at), local(to - at), box.grown(grow));
        }
        // Of `p` on the surface, per axis the share of the way from the middle to the faces.
        [[nodiscard]] std::array<double, 3> reach(const dvec3 &p) const
        {
            const dvec3 q = local(p - at);
            return { std::abs(q.x) / box.hi.x, std::abs(q.y) / box.hi.y, std::abs(q.z) / box.hi.z };
        }
        // How far a shell's pixel at `p` may be from its color without shadows. From the light the far faces
        // are a bowl, and where they meet the filter reaches the next one, which rises toward the light.
        [[nodiscard]] int slack(const dvec3 &p) const
        {
            std::array<double, 3> a = reach(p);
            std::ranges::sort(a);
            return (1.0 - a[1]) * box.hi.x < 0.05 ? 20 : 1;
        }
        // The outward normal where the surface holds `p`.
        [[nodiscard]] dvec3 normal(const dvec3 &p) const
        {
            const dvec3 q = local(p - at);
            const std::array<double, 3> a = reach(p);
            const size_t c = a[0] >= a[1] && a[0] >= a[2] ? 0 : (a[1] >= a[2] ? 1 : 2);
            const std::array<double, 3> v = { q.x, q.y, q.z };
            const double s = v.at(c) < 0.0 ? -1.0 : 1.0;
            return dvec3{ turn.m[4 * c], turn.m[(4 * c) + 1], turn.m[(4 * c) + 2] } * s;
        }
    };

    // The frame without shadows, without light 0, and with light 0's map.
    struct Images
    {
        std::vector<uint8_t> plain;
        std::vector<uint8_t> dark;
        std::vector<uint8_t> shadowed;
    };

    inline Images render_all(render::Backend &backend, frame::FrameDesc f, const prep::WorldBounds &bounds)
    {
        Images out;
        out.plain = bytes_of(backend.render(f));
        frame::FrameDesc unlit = f;
        unlit.lights[0].radiance = {};
        out.dark = bytes_of(backend.render(unlit));
        f.look.shadows = true;
        add_map(f, 0, bounds);
        out.shadowed = bytes_of(backend.render(f));
        return out;
    }

    // A shell above a floor, lit from above and seen from below: the light passes through it, so it looks as
    // it does without shadows, and the floor under it is still in its shadow.
    inline void glow(render::Backend &backend)
    {
        const World world;
        upload(backend, world.scene);
        const prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 2.5, 4.0 });
        const Shot shot{ { -0.9, 0.4, 2.9 }, { 0.0, 0.9, 0.0 }, 240, 180 };
        const dvec3 center{ 0.0, 1.5, 0.0 };
        const Placed shell(center, tilt(), { HALF, HALF, HALF });
        for (const frame::LightType type :
             { frame::LightType::Directional, frame::LightType::Spot, frame::LightType::Point })
        {
            const dvec3 at{ -2.6, 4.5, -1.4 };
            const dvec3 travel = normalize(center - at);
            const auto toward = [&](const dvec3 &p)
            { return type == frame::LightType::Directional ? -travel : normalize(at - p); };
            for (const Way way : WAYS)
            {
                frame::FrameDesc f = frame_of(shot, bounds);
                add_draw(f, World::FLOOR, World::PLAIN, {});
                add_shell(f, way, center, shell.turn);
                f.lights = { type == frame::LightType::Directional ? directional(travel, 2.0f)
                             : type == frame::LightType::Spot      ? spot(f, at, travel, 0.6f, 30.0f)
                                                                   : point(f, at, 30.0f),
                             ambient(0.05f) };
                const Images images = render_all(backend, f, bounds);
                size_t glowing = 0;
                size_t front = 0;
                size_t shade = 0;
                size_t lit = 0;
                for (uint32_t y = 0; y < shot.height; ++y)
                {
                    for (uint32_t x = 0; x < shot.width; ++x)
                    {
                        const dvec3 d = shot.ray(x, y);
                        const Pixel got = pixel_of(images.shadowed, shot.width, x, y);
                        const Pixel plain = pixel_of(images.plain, shot.width, x, y);
                        const Pixel dark = pixel_of(images.dark, shot.width, x, y);
                        if (const std::optional<double> t = shell.hit(shot.eye, d))
                        {
                            const dvec3 p = shot.eye + (d * *t);
                            const double facing = dot(shell.normal(p), toward(p));
                            ASSERT_TRUE(difference(got, plain) <= shell.slack(p));
                            glowing += facing < -0.2 && difference(got, dark) > 40 ? 1U : 0U;
                            front += facing > 0.05 ? 1U : 0U;
                            continue;
                        }
                        const dvec3 p = shot.eye + (d * (-shot.eye.y / d.y));
                        if (d.y >= 0.0 || std::max(std::abs(p.x), std::abs(p.z)) > 4.0 || shell.hit(shot.eye, d))
                        {
                            continue;
                        }
                        const dvec3 source = type == frame::LightType::Directional ? p - (travel * 20.0) : at;
                        if (shell.blocks(p, source, -0.06))
                        {
                            ++shade;
                            ASSERT_EQ(difference(got, dark), 0);
                        }
                        else if (!shell.blocks(p, source, 0.06))
                        {
                            ++lit;
                            ASSERT_EQ(difference(got, plain), 0);
                        }
                    }
                }
                ASSERT_TRUE(glowing > 500);
                ASSERT_TRUE(front > 100);
                ASSERT_TRUE(shade > 100);
                ASSERT_TRUE(lit > 2000);
            }
        }
    }

    // A shell that stands on a floor or on the ground catcher shadows it right from where they touch, although
    // only its far faces cast.
    inline void contact(render::Backend &backend)
    {
        const World world;
        upload(backend, world.scene);
        const prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 1.0, 4.0 });
        const dvec3 center{ 0.0, HALF, 0.0 };
        const Shot shot{ { 1.3, 0.5, 0.1 }, { 0.5, 0.0, 0.0 }, 320, 240 };
        for (const bool on_ground : { false, true })
        {
            for (const double degrees : { 15.0, 27.0, 45.0 })
            {
                const double angle = degrees * PI / 180.0;
                frame::FrameDesc f = frame_of(shot, bounds);
                f.look.background_colors = { vec3{ 0.6f, 0.6f, 0.6f }, vec3{ 0.6f, 0.6f, 0.6f } };
                if (on_ground)
                {
                    put_ground(f, bounds);
                }
                else
                {
                    add_draw(f, World::FLOOR, World::PLAIN, {});
                }
                add_shell(f, Way::Plain, center, {});
                f.lights = { directional({ std::cos(angle), -std::sin(angle), 0.0 }, 2.0f), ambient(0.05f) };
                f.look.shadows = true;
                add_map(f, 0, bounds);
                const std::vector<uint8_t> glowing = bytes_of(backend.render(f));
                // The same shell without light passing through it.
                f.draws.back().material = World::PLAIN;
                f.draws.back().casters = frame::CasterFaces::Both;
                f.shadow_maps.clear();
                add_map(f, 0, bounds);
                const std::vector<uint8_t> opaque = bytes_of(backend.render(f));
                f.shadow_maps.clear();
                f.look.shadows = false;
                f.lights[0].shadow_map = scene::NONE;
                const std::vector<uint8_t> plain = bytes_of(backend.render(f));
                size_t close = 0;
                for (uint32_t y = 0; y < shot.height; ++y)
                {
                    for (uint32_t x = 0; x < shot.width; ++x)
                    {
                        const dvec3 d = shot.ray(x, y);
                        const dvec3 p = shot.eye + (d * (-shot.eye.y / d.y));
                        // On the line where the two meet, either may win the pixel.
                        if (d.y >= 0.0 || p.x <= HALF + 0.002 || p.x > 1.2 || std::abs(p.z) > 0.4)
                        {
                            continue;
                        }
                        const Pixel want = pixel_of(opaque, shot.width, x, y);
                        ASSERT_TRUE(difference(want, pixel_of(plain, shot.width, x, y)) > 40);
                        ASSERT_EQ(difference(pixel_of(glowing, shot.width, x, y), want), 0);
                        close += p.x < HALF + 0.02 ? 1U : 0U;
                    }
                }
                ASSERT_TRUE(close > 300);
            }
        }
    }

    // Shells across the edges and corners of a cube map, and at the rim of a wide spot, glow as without
    // shadows.
    inline void map_edges(render::Backend &backend)
    {
        const World world({ 0.3, 0.3, 0.3 });
        upload(backend, world.scene);
        const prep::WorldBounds bounds = bounds_of({ -4.0, -4.0, -4.0 }, { 4.0, 4.0, 4.0 });
        const double rim = 58.0 * PI / 180.0;
        const std::array<std::pair<bool, dvec3>, 5> places = { {
            { false, normalize(dvec3{ 1.0, 1.0, 1.0 }) },
            { false, normalize(dvec3{ -1.0, 1.0, -1.0 }) },
            { false, normalize(dvec3{ 1.0, 0.1, -1.0 }) },
            { true, { std::sin(rim), -std::cos(rim), 0.0 } },
            { true, { std::sin(rim) * std::sqrt(0.5), -std::cos(rim), std::sin(rim) * std::sqrt(0.5) } },
        } };
        for (const auto &[from_spot, toward] : places)
        {
            const Placed shell(toward * 2.5, tilt(), { 0.3, 0.3, 0.3 });
            // From the far side, a little to the side of the light's way.
            const Shot shot{ shell.at + (toward * 1.2) + dvec3{ 0.0, 0.5, 0.0 }, shell.at, 160, 120 };
            frame::FrameDesc f = frame_of(shot, bounds);
            add_shell(f, Way::Plain, shell.at, shell.turn);
            f.lights = { from_spot ? spot(f, {}, { 0.0, -1.0, 0.0 }, static_cast<float>(PI / 3.0), 20.0f)
                                   : point(f, {}, 20.0f) };
            const Images images = render_all(backend, f, bounds);
            size_t glowing = 0;
            for (uint32_t y = 0; y < shot.height; ++y)
            {
                for (uint32_t x = 0; x < shot.width; ++x)
                {
                    const dvec3 d = shot.ray(x, y);
                    const std::optional<double> t = shell.hit(shot.eye, d);
                    if (!t)
                    {
                        continue;
                    }
                    const Pixel got = pixel_of(images.shadowed, shot.width, x, y);
                    const int off = difference(got, pixel_of(images.plain, shot.width, x, y));
                    ASSERT_TRUE(off <= shell.slack(shot.eye + (d * *t)));
                    glowing += difference(got, pixel_of(images.dark, shot.width, x, y)) > 20 ? 1U : 0U;
                }
            }
            ASSERT_TRUE(glowing > 500);
        }
    }

    // What stands between the light and a shell darkens it, and so does a plate a few texels from an open
    // sheet, whose faces cast as those of any other mesh.
    inline void blocked(render::Backend &backend)
    {
        const World world;
        upload(backend, world.scene);
        const prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 3.0, 4.0 });
        const dvec3 center{ 0.0, 1.5, 0.0 };
        const Shot shot{ { 0.6, 0.3, 2.0 }, center, 160, 120 };
        for (const bool open : { false, true })
        {
            frame::FrameDesc f = frame_of(shot, bounds);
            if (open)
            {
                add_draw(f, World::FLOOR, World::GLOWING_DOUBLE, center);
                // Its lower side is 4 texels above the sheet.
                add_draw(f, World::BLOCKER, World::PLAIN, center + dvec3{ 0.0, 0.05 + (4.0 * 11.4 / 2048.0), 0.0 });
            }
            else
            {
                add_shell(f, Way::Plain, center, tilt());
                add_draw(f, World::BLOCKER, World::PLAIN, { 0.0, 2.8, 0.0 });
            }
            f.lights = { directional({ 0.0, -1.0, 0.0 }, 2.0f), ambient(0.05f) };
            const Images images = render_all(backend, f, bounds);
            const Placed shell(center, tilt(), { HALF, HALF, HALF });
            size_t darkened = 0;
            for (uint32_t y = 0; y < shot.height; ++y)
            {
                for (uint32_t x = 0; x < shot.width; ++x)
                {
                    const dvec3 d = shot.ray(x, y);
                    const dvec3 p = shot.eye + (d * ((center.y - shot.eye.y) / d.y));
                    const bool sheet = d.y > 0.0 && std::max(std::abs(p.x), std::abs(p.z)) < 1.4;
                    if (open ? !sheet : !shell.hit(shot.eye, d))
                    {
                        continue;
                    }
                    const Pixel dark = pixel_of(images.dark, shot.width, x, y);
                    ASSERT_EQ(difference(pixel_of(images.shadowed, shot.width, x, y), dark), 0);
                    darkened += difference(pixel_of(images.plain, shot.width, x, y), dark) > 40 ? 1U : 0U;
                }
            }
            ASSERT_TRUE(darkened > 500);
        }
    }

    // A plate just above a shell darkens the side under it at any distance from the light, although the light finds
    // both through moved depths.
    inline void blocked_from_afar(render::Backend &backend)
    {
        const World world;
        upload(backend, world.scene);
        const prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 3.0, 4.0 });
        const dvec3 center{ 0.0, 1.5, 0.0 };
        const dvec3 at{ -1.0, 9.5, 3.0 };
        const Shot shot{ { 0.0, 1.5, 1.5 }, { 0.0, 1.5, 0.0 }, 160, 120 };
        for (const bool from_spot : { false, true })
        {
            frame::FrameDesc f = frame_of(shot, bounds);
            add_shell(f, Way::Plain, center, {});
            add_draw(f, World::BLOCKER, World::PLAIN, { 0.0, 2.07, 0.0 });
            f.lights = { from_spot ? spot(f, at, normalize(center - at), 0.6f, 600.0f) : point(f, at, 600.0f),
                         ambient(0.05f) };
            const Images images = render_all(backend, f, bounds);
            size_t darkened = 0;
            for (uint32_t y = 0; y < shot.height; ++y)
            {
                for (uint32_t x = 0; x < shot.width; ++x)
                {
                    const dvec3 d = shot.ray(x, y);
                    const dvec3 p = shot.eye + (d * ((HALF - shot.eye.z) / d.z));
                    // A point light's map moves depths by a quarter here, which closer to the plate would pass it.
                    if (std::abs(p.x) > 0.48 || p.y < 1.1 || p.y > 1.65)
                    {
                        continue;
                    }
                    const Pixel dark = pixel_of(images.dark, shot.width, x, y);
                    ASSERT_EQ(difference(pixel_of(images.shadowed, shot.width, x, y), dark), 0);
                    darkened += difference(pixel_of(images.plain, shot.width, x, y), dark) > 40 ? 1U : 0U;
                }
            }
            ASSERT_TRUE(darkened > 500);
        }
    }

    // A single-sided sheet of any other material casts whether it faces the light or not.
    inline void sheets(render::Backend &backend)
    {
        const World world;
        upload(backend, world.scene);
        const prep::WorldBounds bounds = bounds_of({ -4.0, 0.0, -4.0 }, { 4.0, 6.0, 4.0 });
        const Shot shot{ { 0.0, 1.0, 2.0 }, {}, 160, 120 };
        for (const double turn : { 0.0, PI })
        {
            frame::FrameDesc f = frame_of(shot, bounds);
            add_draw(f, World::FLOOR, World::PLAIN, {});
            add_shell(f, Way::Plain, { 0.0, 5.0, 0.0 }, to_dmat4(from_axis_angle({ 1.0, 0.0, 0.0 }, turn)));
            f.draws.back().primitive = World::FLOOR;
            f.draws.back().material = World::PLAIN;
            f.draws.back().casters = frame::CasterFaces::Both;
            f.lights = { directional({ 0.0, -1.0, 0.0 }, 2.0f), ambient(0.05f) };
            const Images images = render_all(backend, f, bounds);
            const Pixel dark = pixel_of(images.dark, shot.width, shot.width / 2, shot.height / 2);
            ASSERT_EQ(difference(pixel_of(images.shadowed, shot.width, shot.width / 2, shot.height / 2), dark), 0);
            ASSERT_TRUE(difference(pixel_of(images.plain, shot.width, shot.width / 2, shot.height / 2), dark) > 40);
        }
    }

    // A flat shell alone in the scene, with nothing else that casts: its faces are at the map's near end,
    // which must leave room to draw them nearer the light.
    inline void alone(render::Backend &backend)
    {
        const dvec3 half{ 1.0, 1e-3, 1.0 };
        const World world(half);
        upload(backend, world.scene);
        const dvec3 center{ 0.0, 1e-3, 0.0 };
        const prep::WorldBounds bounds = bounds_of(center - half, center + half);
        const Shot shot{ { 0.0, 1.0, 4.0 }, { 0.0, 0.0, 0.0 }, 160, 120 };
        for (const Way way : { Way::Plain, Way::Masked })
        {
            frame::FrameDesc f = frame_of(shot, bounds);
            f.look.background_colors = { vec3{ 0.6f, 0.6f, 0.6f }, vec3{ 0.6f, 0.6f, 0.6f } };
            put_ground(f, bounds);
            f.ground.center.y -= 1.0f;
            add_shell(f, way, center, {});
            f.lights = { directional({ 0.0, -1.0, 0.0 }, 2.0f) };
            const Images images = render_all(backend, f, bounds);
            size_t shade = 0;
            for (uint32_t y = 0; y < shot.height; ++y)
            {
                for (uint32_t x = 0; x < shot.width; ++x)
                {
                    const dvec3 d = shot.ray(x, y);
                    const dvec3 p = shot.eye + (d * ((-1.0 - shot.eye.y) / d.y));
                    if (d.y < 0.0 && std::max(std::abs(p.x), std::abs(p.z)) < 0.95 &&
                        !enters(shot.eye, d, box_at(center, half), 0.0, 1e9))
                    {
                        ++shade;
                        ASSERT_EQ(pixel_of(images.shadowed, shot.width, x, y)[0], 0);
                    }
                }
            }
            ASSERT_TRUE(shade > 200);
        }
    }
} // namespace shell_cases
