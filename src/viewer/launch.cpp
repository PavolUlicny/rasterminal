#include "src/viewer/launch.h"

#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/math/camera.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/viewer/filename_template.h"
#include "src/viewer/settings.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace viewer
{
    namespace
    {
        // Tilts the front view down enough to see the top of a model.
        constexpr double DEFAULT_PITCH = -17.2; // degrees

        // Without these the model keeps the file's own pose until a key plays or steps an animation.
        bool wants_animation(const Settings &settings)
        {
            if (settings.play || settings.animation_time)
            {
                return true;
            }
            if (!settings.output)
            {
                return false;
            }
            const auto output = FilenameTemplate::parse(*settings.output);
            return output && output->has_frame();
        }

        double radians(double degrees)
        {
            return degrees * (std::numbers::pi / 180.0);
        }

        StandardView standard_view(View view)
        {
            switch (view)
            {
            case View::Front:
                return StandardView::Front;
            case View::Back:
                return StandardView::Back;
            case View::Left:
                return StandardView::Left;
            case View::Right:
                return StandardView::Right;
            case View::Top:
                return StandardView::Top;
            case View::Bottom:
                return StandardView::Bottom;
            case View::Iso:
                return StandardView::Iso;
            }
            return StandardView::Front;
        }

        bool finite(const dvec3 &v)
        {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        // The index `ref` names among `count` items: an index below count, or the first item
        // whose name matches exactly. The error names the option and lists the items.
        template <class NameOf>
        platform::Expected<uint32_t, std::string>
        resolve(const ItemRef &ref, size_t count, NameOf name_of, std::string_view option, std::string_view kind)
        {
            if (const auto *index = std::get_if<uint32_t>(&ref))
            {
                if (*index < count)
                {
                    return *index;
                }
            }
            else
            {
                const auto &wanted = std::get<std::string>(ref);
                for (size_t i = 0; i < count; ++i)
                {
                    if (name_of(i) == wanted)
                    {
                        return static_cast<uint32_t>(i);
                    }
                }
            }
            std::string error(option);
            error += ": the file has no ";
            error += kind;
            if (const auto *index = std::get_if<uint32_t>(&ref))
            {
                error += " with index " + std::to_string(*index);
            }
            else
            {
                error += " named '" + std::get<std::string>(ref) + "'";
            }
            if (count == 0)
            {
                return platform::Unexpected{ error + ", and it has none" };
            }
            error += "; it has";
            for (size_t i = 0; i < count; ++i)
            {
                error += i == 0 ? " " : ", ";
                error += "#" + std::to_string(i) + " '" + std::string(name_of(i)) + "'";
            }
            return platform::Unexpected{ std::move(error) };
        }

        vec3 encoded(Rgb color)
        {
            return { static_cast<float>(color.r) / 255.0f, static_cast<float>(color.g) / 255.0f,
                     static_cast<float>(color.b) / 255.0f };
        }

        vec3 linear(Rgb color)
        {
            const vec3 e = encoded(color);
            return { prep::srgb_to_linear(e.x), prep::srgb_to_linear(e.y), prep::srgb_to_linear(e.z) };
        }

        frame::BackFaces back_faces(const Settings &settings)
        {
            // Highlighting draws back faces whatever --cull says.
            if (settings.backface_highlight)
            {
                return frame::BackFaces::Highlighted;
            }
            return settings.cull ? frame::BackFaces::Culled : frame::BackFaces::Shown;
        }
    } // namespace

    platform::Expected<LaunchCamera, std::string>
    launch_camera(const Settings &settings, const scene::Scene &scene, const prep::WorldBounds &bounds, double aspect)
    {
        LaunchCamera out;
        // An empty scene, or one point, has no size to frame; a unit sphere stands in.
        const bool sized = std::isfinite(bounds.radius) && bounds.radius > 0.0 && finite(bounds.center);
        out.scene_radius = sized ? bounds.radius : 1.0;
        out.scene_center = sized ? bounds.center : dvec3{};
        const dvec3 &center = out.scene_center;
        out.projection = settings.projection;
        out.yfov = radians(settings.fov);
        out.first_person = settings.first_person;

        if (settings.camera)
        {
            const auto index = resolve(
                *settings.camera, scene.cameras.size(),
                [&](size_t i) -> std::string_view { return scene.cameras[i].name; }, "--camera", "camera"
            );
            if (!index)
            {
                return platform::Unexpected{ index.error() };
            }
            out.scene_camera = *index;
        }

        Orbit &o = out.orbit;
        o.pivot = center;
        o.distance = frame_distance(out.scene_radius, out.yfov, aspect);
        out.ymag = frame_ymag(out.scene_radius, aspect);
        set_view(o, standard_view(settings.view.value_or(View::Front)));
        orbit(o, radians(settings.yaw), radians(settings.pitch.value_or(settings.view ? 0.0 : DEFAULT_PITCH)));
        o.distance /= settings.zoom;
        out.ymag /= settings.zoom;

        if (settings.camera_position)
        {
            const dvec3 target = settings.camera_target.value_or(o.pivot);
            const dvec3 up = settings.camera_up.value_or(dvec3{ 0.0, 1.0, 0.0 });
            o = exact_camera(*settings.camera_position, target, up);
            out.scene_camera = scene::NONE;
        }
        return out;
    }

    frame::FreeCamera free_camera(const LaunchCamera &camera)
    {
        Orbit orbit = camera.orbit;
        if (camera.projection == scene::Projection::Orthographic && !camera.first_person)
        {
            // Zooming changes ymag alone and can leave the eye inside the scene. Ambient occlusion
            // weighs its samples by their distance from the eye, so the scene stays in front.
            orbit.distance = orthographic_eye_distance(orbit, camera.scene_center, camera.scene_radius);
        }
        const Pose p = pose(orbit);
        frame::FreeCamera out;
        out.position = p.position;
        out.orientation = p.orientation;
        out.projection = camera.projection;
        out.yfov = camera.yfov;
        out.ymag = camera.ymag;
        out.znear = camera.first_person ? first_person_near(camera.scene_radius)
                                        : orbit_near(orbit.distance, camera.scene_radius);
        return out;
    }

    std::array<vec3, 2> background_colors(
        const std::optional<BackgroundColor> &chosen, frame::Background mode, const BackgroundDefaults &defaults
    )
    {
        if (chosen)
        {
            return { encoded(chosen->top), encoded(chosen->bottom.value_or(chosen->top)) };
        }
        if (mode == frame::Background::Color)
        {
            return { encoded(defaults.color), encoded(defaults.color) };
        }
        return { encoded(defaults.gradient[0]), encoded(defaults.gradient[1]) };
    }

    frame::Look launch_look(const Settings &settings, const PresenterDefaults &defaults)
    {
        frame::Look out;
        out.style = settings.style;
        out.solid_lighting = settings.solid_lighting;
        out.solid_color = settings.solid_color;
        out.inspect = settings.inspect;
        out.back_faces = back_faces(settings);
        out.flat_shading = settings.flat_shading;
        out.edges = settings.edges;
        out.textures = settings.textures;
        out.shadows = settings.shadows;
        out.ground = settings.ground;
        out.ao = settings.ao.value_or(DEFAULT_AO);
        out.edge_color = linear(settings.edge_color.value_or(EDGE_COLOR));
        out.wire_color = linear(settings.edge_color.value_or(WIRE_COLOR));
        out.point_size = static_cast<float>(settings.point_size);
        out.line_width = static_cast<float>(settings.line_width);
        out.point_shape = settings.point_shape;

        out.environment_intensity = static_cast<float>(settings.environment_intensity);
        out.environment_rotation = static_cast<float>(radians(std::remainder(settings.environment_rotation, 360.0)));

        out.background = settings.background;
        out.background_colors = background_colors(settings.background_color, settings.background, defaults.backgrounds);
        out.exposure = static_cast<float>(settings.exposure);
        out.tone_mapper = settings.tone_mapping;
        out.fxaa = settings.fxaa.value_or(defaults.fxaa);
        out.dither = false;
        out.transparent_background = settings.transparent_background;
        return out;
    }

    uint32_t launch_environment(const Settings &settings, const scene::Scene &scene)
    {
        if (settings.environment.source == EnvironmentSource::Auto && scene.default_scene < scene.scenes.size())
        {
            const uint32_t light = scene.scenes[scene.default_scene].image_based_light;
            if (light != scene::NONE)
            {
                return 1 + light;
            }
        }
        return 0;
    }

    bool automatic_headlight(const Settings &settings, const scene::Scene &scene)
    {
        return settings.environment.source == EnvironmentSource::None &&
               !(settings.scene_lights && frame::has_direct_light(scene));
    }

    platform::Expected<frame::FrameInput, std::string> launch_input(
        const Settings &settings,
        const scene::Scene &scene,
        const LaunchCamera &camera,
        const frame::Look &frame_look,
        uint32_t width,
        uint32_t height
    )
    {
        frame::FrameInput input;
        input.scene_camera = camera.scene_camera;
        input.camera = free_camera(camera);
        input.up = settings.up;

        const AnimationChoice &animation = settings.animation;
        switch (animation.select)
        {
        case AnimationSelect::Default:
            input.animation = !scene.animations.empty() && wants_animation(settings) ? 0 : scene::NONE;
            break;
        case AnimationSelect::All:
            input.animation = scene.animations.empty() ? scene::NONE : frame::ALL_ANIMATIONS;
            break;
        case AnimationSelect::None:
            input.animation = scene::NONE;
            break;
        case AnimationSelect::One:
        {
            const auto index = resolve(
                animation.item, scene.animations.size(),
                [&](size_t i) -> std::string_view { return scene.animations[i].name; }, "--animation", "animation"
            );
            if (!index)
            {
                return platform::Unexpected{ index.error() };
            }
            input.animation = *index;
            break;
        }
        }
        input.time = settings.animation_time.value_or(0.0);

        if (settings.variant)
        {
            const auto index = resolve(
                *settings.variant, scene.variants.size(),
                [&](size_t i) -> std::string_view { return scene.variants[i]; }, "--variant", "variant"
            );
            if (!index)
            {
                return platform::Unexpected{ index.error() };
            }
            input.variant = *index;
        }

        input.scene_lights = settings.scene_lights;
        input.headlight = settings.headlight || automatic_headlight(settings, scene);
        input.look = frame_look;
        input.look.environment = launch_environment(settings, scene);
        input.output_width = width;
        input.output_height = height;
        input.supersample = 1;
        return input;
    }
} // namespace viewer
