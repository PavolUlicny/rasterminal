#include "tests/test.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/math/camera.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/scene/scene.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>

namespace
{
    constexpr double EPS = 1e-12;
    constexpr double ASPECT = 16.0 / 9.0;

    double radians(double degrees)
    {
        return degrees * (std::numbers::pi / 180.0);
    }

    prep::WorldBounds bounds_at(dvec3 center, double radius)
    {
        prep::WorldBounds bounds;
        bounds.center = center;
        bounds.radius = radius;
        bounds.min = center - dvec3{ radius, radius, radius };
        bounds.max = center + dvec3{ radius, radius, radius };
        return bounds;
    }

    scene::Scene two_cameras()
    {
        scene::Scene s;
        s.cameras.resize(2);
        s.cameras[0].name = "front";
        s.cameras[1].name = "top";
        return s;
    }

    void expect_near(const dvec3 &a, const dvec3 &b, double eps)
    {
        ASSERT_NEAR(a.x, b.x, eps);
        ASSERT_NEAR(a.y, b.y, eps);
        ASSERT_NEAR(a.z, b.z, eps);
    }

    void expect_contains(const std::string &text, const std::string &part)
    {
        if (text.find(part) == std::string::npos)
        {
            ASSERT_FAIL("'" + part + "' not in: " + text);
        }
    }

    vec3 encoded(viewer::Rgb c)
    {
        return { static_cast<float>(c.r) / 255.0f, static_cast<float>(c.g) / 255.0f, static_cast<float>(c.b) / 255.0f };
    }

    // Release builds use fast math, which may compute a division by 255 as a reciprocal multiply
    // on one side only, so the comparison allows an ulp or two.
    void expect_vec(const vec3 &a, const vec3 &b)
    {
        ASSERT_NEAR(a.x, b.x, 1e-6f);
        ASSERT_NEAR(a.y, b.y, 1e-6f);
        ASSERT_NEAR(a.z, b.z, 1e-6f);
    }
} // namespace

TEST(launch, auto_frames_the_bounds_sphere)
{
    const viewer::Settings settings;
    const auto camera = viewer::launch_camera(settings, scene::Scene{}, bounds_at({ 1.0, 2.0, 3.0 }, 2.0), ASPECT);
    ASSERT_TRUE(camera.has_value());
    ASSERT_EQ(camera->scene_camera, scene::NONE);
    expect_near(camera->orbit.pivot, { 1.0, 2.0, 3.0 }, 0.0);
    ASSERT_NEAR(camera->orbit.distance, frame_distance(2.0, radians(40.0), ASPECT), EPS);
    ASSERT_NEAR(camera->orbit.yaw, 0.0, EPS);
    ASSERT_NEAR(camera->orbit.pitch, radians(-17.2), EPS);
    ASSERT_NEAR(camera->ymag, frame_ymag(2.0, ASPECT), EPS);
    ASSERT_NEAR(camera->yfov, radians(40.0), EPS);
    ASSERT_EQ(camera->scene_radius, 2.0);
}

// A scene with nothing drawn has zero bounds, which would put the camera on the pivot.
TEST(launch, empty_bounds_frame_a_unit_sphere_at_the_origin)
{
    const auto camera = viewer::launch_camera(viewer::Settings{}, scene::Scene{}, prep::WorldBounds{}, ASPECT);
    ASSERT_TRUE(camera.has_value());
    ASSERT_EQ(camera->scene_radius, 1.0);
    expect_near(camera->orbit.pivot, {}, 0.0);
    ASSERT_NEAR(camera->orbit.distance, frame_distance(1.0, radians(40.0), ASPECT), EPS);
}

TEST(launch, scene_camera_by_name_and_index)
{
    const scene::Scene s = two_cameras();
    viewer::Settings settings;
    settings.camera = std::string("top");
    auto camera = viewer::launch_camera(settings, s, bounds_at({}, 1.0), ASPECT);
    ASSERT_TRUE(camera.has_value());
    ASSERT_EQ(camera->scene_camera, 1u);

    settings.camera = uint32_t{ 0 };
    camera = viewer::launch_camera(settings, s, bounds_at({}, 1.0), ASPECT);
    ASSERT_TRUE(camera.has_value());
    ASSERT_EQ(camera->scene_camera, 0u);
}

TEST(launch, unknown_scene_camera_lists_the_cameras)
{
    const scene::Scene s = two_cameras();
    viewer::Settings settings;
    settings.camera = std::string("side");
    auto camera = viewer::launch_camera(settings, s, bounds_at({}, 1.0), ASPECT);
    ASSERT_FALSE(camera.has_value());
    expect_contains(camera.error(), "--camera");
    expect_contains(camera.error(), "'side'");
    expect_contains(camera.error(), "#0 'front', #1 'top'");

    settings.camera = uint32_t{ 2 };
    camera = viewer::launch_camera(settings, s, bounds_at({}, 1.0), ASPECT);
    ASSERT_FALSE(camera.has_value());
    expect_contains(camera.error(), "index 2");

    camera = viewer::launch_camera(settings, scene::Scene{}, bounds_at({}, 1.0), ASPECT);
    ASSERT_FALSE(camera.has_value());
    expect_contains(camera.error(), "has none");
}

// --view sets the angles; --yaw and --pitch then turn from there, and --zoom moves in.
TEST(launch, view_then_yaw_pitch_and_zoom)
{
    viewer::Settings settings;
    settings.view = viewer::View::Iso;
    settings.yaw = 10.0;
    settings.pitch = 5.0;
    settings.zoom = 2.0;
    const auto camera = viewer::launch_camera(settings, scene::Scene{}, bounds_at({}, 3.0), ASPECT);
    ASSERT_TRUE(camera.has_value());
    ASSERT_NEAR(camera->orbit.yaw, (std::numbers::pi / 4.0) + radians(10.0), EPS);
    ASSERT_NEAR(camera->orbit.pitch, -std::atan(1.0 / std::numbers::sqrt2) + radians(5.0), EPS);
    ASSERT_NEAR(camera->orbit.distance, frame_distance(3.0, radians(40.0), ASPECT) / 2.0, EPS);
    ASSERT_NEAR(camera->ymag, frame_ymag(3.0, ASPECT) / 2.0, EPS);

    // Pitch past the pole clamps, as it does interactively.
    settings.view = viewer::View::Top;
    settings.pitch = -30.0;
    const auto top = viewer::launch_camera(settings, scene::Scene{}, bounds_at({}, 3.0), ASPECT);
    ASSERT_TRUE(top.has_value());
    ASSERT_NEAR(top->orbit.pitch, -std::numbers::pi / 2.0, EPS);
}

// A standard view is exact; only the view nobody chose is tilted.
TEST(launch, a_chosen_view_has_no_default_tilt)
{
    viewer::Settings settings;
    const auto pitch = [&]
    {
        const auto camera = viewer::launch_camera(settings, scene::Scene{}, bounds_at({}, 3.0), ASPECT);
        ASSERT_TRUE(camera.has_value());
        return camera->orbit.pitch;
    };
    ASSERT_NEAR(pitch(), radians(-17.2), EPS);
    settings.view = viewer::View::Front;
    ASSERT_NEAR(pitch(), 0.0, EPS);
    settings.pitch = 12.0;
    ASSERT_NEAR(pitch(), radians(12.0), EPS);
}

// The exact camera comes last: it replaces the view, the angles and a scene camera.
TEST(launch, exact_camera_applies_last)
{
    viewer::Settings settings;
    settings.camera = std::string("front");
    settings.view = viewer::View::Back;
    settings.yaw = 40.0;
    settings.camera_position = dvec3{ 0.0, 0.0, 10.0 };
    const auto camera = viewer::launch_camera(settings, two_cameras(), bounds_at({ 0.0, 1.0, 0.0 }, 1.0), ASPECT);
    ASSERT_TRUE(camera.has_value());
    ASSERT_EQ(camera->scene_camera, scene::NONE);
    expect_near(camera->orbit.pivot, { 0.0, 1.0, 0.0 }, 0.0); // the framed pivot is the default target
    expect_near(pose(camera->orbit).position, { 0.0, 0.0, 10.0 }, 1e-9);

    settings.camera_target = dvec3{ 5.0, 0.0, 10.0 };
    settings.camera_up = dvec3{ 0.0, 0.0, 1.0 };
    const auto aimed = viewer::launch_camera(settings, two_cameras(), bounds_at({}, 1.0), ASPECT);
    ASSERT_TRUE(aimed.has_value());
    const Pose p = pose(aimed->orbit);
    expect_near(p.position, { 0.0, 0.0, 10.0 }, 1e-9);
    expect_near(rotate(p.orientation, { 0.0, 0.0, -1.0 }), { 1.0, 0.0, 0.0 }, 1e-9);
    expect_near(rotate(p.orientation, { 0.0, 1.0, 0.0 }), { 0.0, 0.0, 1.0 }, 1e-9);
}

TEST(launch, orthographic_free_camera)
{
    viewer::Settings settings;
    settings.projection = scene::Projection::Orthographic;
    settings.zoom = 4.0;
    const auto camera = viewer::launch_camera(settings, scene::Scene{}, bounds_at({}, 2.0), 0.5);
    ASSERT_TRUE(camera.has_value());
    const frame::FreeCamera camera_now = viewer::free_camera(*camera);
    ASSERT_EQ(camera_now.projection, scene::Projection::Orthographic);
    ASSERT_NEAR(camera_now.ymag, frame_ymag(2.0, 0.5) / 4.0, EPS);
    // However far the view zooms in, the whole scene stays in front of the eye.
    const double depth_of_center =
        dot(dvec3{} - camera_now.position, rotate(camera_now.orientation, { 0.0, 0.0, -1.0 }));
    ASSERT_TRUE(depth_of_center - 2.0 > camera_now.znear);
}

// The orbit camera's near plane follows the pivot distance; first person uses the scene
// size alone.
TEST(launch, near_plane_per_camera_mode)
{
    viewer::Settings settings;
    auto camera = viewer::launch_camera(settings, scene::Scene{}, bounds_at({}, 50.0), ASPECT);
    ASSERT_TRUE(camera.has_value());
    ASSERT_NEAR(viewer::free_camera(*camera).znear, orbit_near(camera->orbit.distance, 50.0), EPS);

    settings.first_person = true;
    camera = viewer::launch_camera(settings, scene::Scene{}, bounds_at({}, 50.0), ASPECT);
    ASSERT_TRUE(camera.has_value());
    ASSERT_NEAR(viewer::free_camera(*camera).znear, first_person_near(50.0), EPS);
}

TEST(launch, look_takes_every_setting)
{
    viewer::Settings settings;
    settings.style = frame::Style::Solid;
    settings.solid_lighting = frame::SolidLighting::Matcap;
    settings.solid_color = frame::SolidColor::Random;
    settings.inspect = frame::Inspect::Normals;
    settings.flat_shading = true;
    settings.edges = true;
    settings.edge_color = viewer::Rgb{ 255, 0, 128 };
    settings.cull = false;
    settings.textures = false;
    settings.point_size = 7.0;
    settings.point_shape = frame::PointShape::Sphere;
    settings.line_width = 2.5;
    settings.environment_intensity = 0.25;
    settings.environment_rotation = 90.0;
    settings.shadows = true;
    settings.ground = true;
    settings.ao = true;
    settings.exposure = -1.5;
    settings.tone_mapping = frame::ToneMapper::Agx;
    settings.background = frame::Background::Gradient;
    settings.background_color = viewer::BackgroundColor{ .top = { 10, 20, 30 }, .bottom = viewer::Rgb{ 40, 50, 60 } };
    settings.fxaa = true;
    settings.transparent_background = true;

    const frame::Look look = viewer::launch_look(settings, viewer::KITTY_DEFAULTS);
    ASSERT_EQ(look.style, frame::Style::Solid);
    ASSERT_EQ(look.solid_lighting, frame::SolidLighting::Matcap);
    ASSERT_EQ(look.solid_color, frame::SolidColor::Random);
    ASSERT_EQ(look.inspect, frame::Inspect::Normals);
    ASSERT_EQ(look.back_faces, frame::BackFaces::Shown);
    ASSERT_TRUE(look.flat_shading);
    ASSERT_TRUE(look.edges);
    // Option colors are sRGB; the look holds them linear.
    expect_vec(look.edge_color, { 1.0f, 0.0f, prep::srgb_to_linear(128.0f / 255.0f) });
    expect_vec(look.wire_color, look.edge_color);
    ASSERT_FALSE(look.textures);
    ASSERT_EQ(look.point_size, 7.0f);
    ASSERT_EQ(look.point_shape, frame::PointShape::Sphere);
    ASSERT_EQ(look.line_width, 2.5f);
    ASSERT_EQ(look.environment, 0u);
    ASSERT_EQ(look.environment_intensity, 0.25f);
    ASSERT_NEAR(look.environment_rotation, std::numbers::pi / 2.0, 1e-6);
    settings.environment_rotation = 1e300; // past what a float holds
    ASSERT_TRUE(std::isfinite(viewer::launch_look(settings, viewer::KITTY_DEFAULTS).environment_rotation));
    ASSERT_TRUE(look.shadows);
    ASSERT_TRUE(look.ground);
    ASSERT_TRUE(look.ao);
    ASSERT_EQ(look.exposure, -1.5f);
    ASSERT_EQ(look.tone_mapper, frame::ToneMapper::Agx);
    ASSERT_EQ(look.background, frame::Background::Gradient);
    // Background colors stay sRGB, since the gradient mixes them in sRGB.
    expect_vec(look.background_colors[0], encoded({ 10, 20, 30 }));
    expect_vec(look.background_colors[1], encoded({ 40, 50, 60 }));
    ASSERT_TRUE(look.fxaa);
    ASSERT_FALSE(look.dither);
    ASSERT_TRUE(look.transparent_background);
}

TEST(launch, look_provisional_defaults)
{
    const frame::Look look = viewer::launch_look(viewer::Settings{}, viewer::KITTY_DEFAULTS);
    ASSERT_EQ(look.background, frame::Background::Gradient);
    expect_vec(look.background_colors[0], encoded(viewer::KITTY_BACKGROUND.gradient[0]));
    expect_vec(look.background_colors[1], encoded(viewer::KITTY_BACKGROUND.gradient[1]));
    ASSERT_EQ(look.fxaa, viewer::KITTY_DEFAULTS.fxaa);
    ASSERT_EQ(look.ao, viewer::DEFAULT_AO);
    const vec3 edge = encoded(viewer::EDGE_COLOR);
    expect_vec(
        look.edge_color, { prep::srgb_to_linear(edge.x), prep::srgb_to_linear(edge.y), prep::srgb_to_linear(edge.z) }
    );
    const vec3 wire = encoded(viewer::WIRE_COLOR);
    expect_vec(
        look.wire_color, { prep::srgb_to_linear(wire.x), prep::srgb_to_linear(wire.y), prep::srgb_to_linear(wire.z) }
    );
    ASSERT_EQ(look.back_faces, frame::BackFaces::Culled);
    ASSERT_FALSE(look.transparent_background);

    viewer::Settings color;
    color.background = frame::Background::Color;
    const frame::Look solid = viewer::launch_look(color, viewer::KITTY_DEFAULTS);
    ASSERT_EQ(solid.background, frame::Background::Color);
    expect_vec(solid.background_colors[0], encoded(viewer::KITTY_BACKGROUND.color));

    // The presenter's defaults, for either background mode, and its FXAA unless --[no-]fxaa says.
    constexpr viewer::PresenterDefaults other = {
        .backgrounds = { .color = { 7, 8, 9 }, .gradient = { viewer::Rgb{ 4, 5, 6 }, viewer::Rgb{ 1, 2, 3 } } },
        .fxaa = !viewer::KITTY_DEFAULTS.fxaa
    };
    expect_vec(viewer::launch_look(color, other).background_colors[0], encoded({ 7, 8, 9 }));
    const frame::Look ramp = viewer::launch_look(viewer::Settings{}, other);
    expect_vec(ramp.background_colors[0], encoded({ 4, 5, 6 }));
    expect_vec(ramp.background_colors[1], encoded({ 1, 2, 3 }));
    ASSERT_EQ(ramp.fxaa, other.fxaa);
    viewer::Settings fxaa_asked;
    fxaa_asked.fxaa = !other.fxaa;
    ASSERT_EQ(viewer::launch_look(fxaa_asked, other).fxaa, !other.fxaa);

    // One given color serves both ends of a gradient.
    viewer::Settings one;
    one.background_color = viewer::BackgroundColor{ .top = { 1, 2, 3 }, .bottom = {} };
    const frame::Look flat = viewer::launch_look(one, viewer::KITTY_DEFAULTS);
    expect_vec(flat.background_colors[0], encoded({ 1, 2, 3 }));
    expect_vec(flat.background_colors[1], encoded({ 1, 2, 3 }));
}

// Highlighting draws back faces whatever --cull says.
TEST(launch, back_face_highlight_overrides_cull)
{
    viewer::Settings settings;
    settings.backface_highlight = true;
    ASSERT_EQ(viewer::launch_look(settings, viewer::KITTY_DEFAULTS).back_faces, frame::BackFaces::Highlighted);
    settings.cull = false;
    ASSERT_EQ(viewer::launch_look(settings, viewer::KITTY_DEFAULTS).back_faces, frame::BackFaces::Highlighted);
}

TEST(launch, input_resolves_animation_variant_and_size)
{
    scene::Scene s;
    s.animations.resize(2);
    s.animations[0].name = "walk";
    s.animations[1].name = "run";
    s.variants = { "red", "blue" };

    viewer::Settings settings;
    settings.up = scene::Axis::PosZ;
    settings.animation_time = 1.5;
    settings.scene_lights = false;
    settings.headlight = true;
    const auto camera = viewer::launch_camera(settings, s, bounds_at({}, 1.0), 2.0);
    ASSERT_TRUE(camera.has_value());
    const frame::Look look = viewer::launch_look(settings, viewer::KITTY_DEFAULTS);

    auto input = viewer::launch_input(settings, s, *camera, look, 640, 320);
    ASSERT_TRUE(input.has_value());
    ASSERT_EQ(input->animation, 0u); // the first animation
    ASSERT_EQ(input->variant, scene::NONE);
    ASSERT_EQ(input->time, 1.5);
    ASSERT_EQ(input->up, scene::Axis::PosZ);
    ASSERT_FALSE(input->scene_lights);
    ASSERT_TRUE(input->headlight);
    ASSERT_EQ(input->output_width, 640u);
    ASSERT_EQ(input->output_height, 320u);
    ASSERT_EQ(input->supersample, 1u);
    ASSERT_EQ(input->scene_camera, scene::NONE);
    expect_near(input->camera.position, pose(camera->orbit).position, 0.0);

    settings.animation = { .select = viewer::AnimationSelect::One, .item = std::string("run") };
    settings.variant = std::string("blue");
    input = viewer::launch_input(settings, s, *camera, look, 640, 320);
    ASSERT_TRUE(input.has_value());
    ASSERT_EQ(input->animation, 1u);
    ASSERT_EQ(input->variant, 1u);

    settings.animation = { .select = viewer::AnimationSelect::All, .item = {} };
    input = viewer::launch_input(settings, s, *camera, look, 640, 320);
    ASSERT_TRUE(input.has_value());
    ASSERT_EQ(input->animation, frame::ALL_ANIMATIONS);

    settings.animation = { .select = viewer::AnimationSelect::None, .item = {} };
    input = viewer::launch_input(settings, s, *camera, look, 640, 320);
    ASSERT_TRUE(input.has_value());
    ASSERT_EQ(input->animation, scene::NONE);

    settings.variant = std::string("green");
    input = viewer::launch_input(settings, s, *camera, look, 640, 320);
    ASSERT_FALSE(input.has_value());
    expect_contains(input.error(), "--variant");
    expect_contains(input.error(), "#0 'red', #1 'blue'");

    settings.variant.reset();
    settings.animation = { .select = viewer::AnimationSelect::One, .item = uint32_t{ 5 } };
    input = viewer::launch_input(settings, s, *camera, look, 640, 320);
    ASSERT_FALSE(input.has_value());
    expect_contains(input.error(), "--animation");
}

// A file without animations starts at its rest pose whatever --animation's default says.
TEST(launch, first_animation_of_a_file_without_any_is_none)
{
    viewer::Settings settings;
    settings.play = true;
    const auto camera = viewer::launch_camera(settings, scene::Scene{}, bounds_at({}, 1.0), 1.0);
    ASSERT_TRUE(camera.has_value());
    const auto input = viewer::launch_input(
        settings, scene::Scene{}, *camera, viewer::launch_look(settings, viewer::KITTY_DEFAULTS), 8, 8
    );
    ASSERT_TRUE(input.has_value());
    ASSERT_EQ(input->animation, scene::NONE);
}

// By default the file keeps its own pose; --play, --animation-time and an image sequence need an
// animation and take the first, but not over --animation none.
TEST(launch, the_default_animation_applies_only_when_asked)
{
    scene::Scene s;
    s.animations.resize(2);
    const auto animation_for = [&](const viewer::Settings &settings)
    {
        const auto camera = viewer::launch_camera(settings, s, bounds_at({}, 1.0), 1.0);
        ASSERT_TRUE(camera.has_value());
        const auto input =
            viewer::launch_input(settings, s, *camera, viewer::launch_look(settings, viewer::KITTY_DEFAULTS), 8, 8);
        ASSERT_TRUE(input.has_value());
        return input.has_value() ? input->animation : scene::NONE;
    };

    viewer::Settings settings;
    ASSERT_EQ(animation_for(settings), scene::NONE);
    settings.output = "still.png";
    ASSERT_EQ(animation_for(settings), scene::NONE);
    settings.output = "-";
    ASSERT_EQ(animation_for(settings), scene::NONE);
    settings.output = "f{frame}.png";
    ASSERT_EQ(animation_for(settings), 0U);

    settings = {};
    settings.animation_time = 0.0;
    ASSERT_EQ(animation_for(settings), 0U);

    settings = {};
    settings.play = true;
    ASSERT_EQ(animation_for(settings), 0U);
    settings.animation = { .select = viewer::AnimationSelect::None, .item = {} };
    ASSERT_EQ(animation_for(settings), scene::NONE);
}

// With --environment none and no direct light in use, the image would be black.
TEST(launch, the_headlight_turns_on_when_nothing_else_lights_the_scene)
{
    scene::Scene s;
    s.scenes.emplace_back();
    s.default_scene = 0;
    const auto add_light = [&](scene::LightType type)
    {
        scene::Light light;
        light.type = type;
        s.lights.push_back(light);
        scene::Node node;
        node.light = static_cast<uint32_t>(s.lights.size() - 1);
        s.scenes[0].nodes.push_back(static_cast<uint32_t>(s.nodes.size()));
        s.nodes.push_back(node);
    };
    viewer::Settings settings;
    const auto camera = viewer::launch_camera(settings, s, bounds_at({}, 1.0), 1.0);
    ASSERT_TRUE(camera.has_value());
    const auto headlight = [&]
    {
        const auto input =
            viewer::launch_input(settings, s, *camera, viewer::launch_look(settings, viewer::KITTY_DEFAULTS), 64, 64);
        ASSERT_TRUE(input.has_value());
        return input->headlight;
    };

    ASSERT_FALSE(headlight()); // the default environment lights it
    settings.environment.source = viewer::EnvironmentSource::None;
    ASSERT_TRUE(headlight());
    add_light(scene::LightType::Ambient);
    ASSERT_TRUE(headlight());
    add_light(scene::LightType::Point);
    ASSERT_FALSE(headlight());
    settings.scene_lights = false;
    ASSERT_TRUE(headlight());
}

// A file's own image-based light replaces the built-in environment and nothing the user named.
TEST(launch, the_default_scene_picks_its_image_based_light)
{
    scene::Scene s;
    s.image_based_lights.resize(3);
    s.scenes.resize(2);
    s.scenes[0].image_based_light = 0;
    s.scenes[1].image_based_light = 2;
    s.default_scene = 1;

    viewer::Settings settings;
    const auto camera = viewer::launch_camera(settings, s, bounds_at({}, 1.0), 1.0);
    ASSERT_TRUE(camera.has_value());
    const auto environment = [&]
    {
        const auto input =
            viewer::launch_input(settings, s, *camera, viewer::launch_look(settings, viewer::KITTY_DEFAULTS), 8, 8);
        ASSERT_TRUE(input.has_value());
        ASSERT_FALSE(input->headlight);
        return input->look.environment;
    };
    ASSERT_EQ(environment(), 1u); // environments[0] is the --environment one
    settings.environment.source = viewer::EnvironmentSource::Default;
    ASSERT_EQ(environment(), 0u);
    settings.environment = { viewer::EnvironmentSource::File, "sky.hdr" };
    ASSERT_EQ(environment(), 0u);

    settings.environment = {};
    s.scenes[1].image_based_light = scene::NONE;
    ASSERT_EQ(environment(), 0u);
    s.scenes.clear();
    ASSERT_EQ(environment(), 0u);
}
