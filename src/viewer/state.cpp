#include "src/viewer/state.h"

#include "src/frame/animation.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/math/camera.h"
#include "src/math/dlinalg.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/viewer/actions.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace viewer
{
    namespace
    {
        struct Pending
        {
            Action action;
            std::string_view task;
        };

        // Every action the viewer cannot do yet, with the PLAN 10 task that wires it.
        constexpr std::array PENDING = {
            // TODO(6.2): scene cameras, first-person mode, the double-click pivot and the up axis.
            Pending{ Action::SetPivot, "6.2" },
            Pending{ Action::NextCamera, "6.2" },
            Pending{ Action::PreviousCamera, "6.2" },
            Pending{ Action::CycleUp, "6.2" },
            Pending{ Action::ToggleFirstPerson, "6.2" },
            Pending{ Action::MoveForward, "6.2" },
            Pending{ Action::MoveLeft, "6.2" },
            Pending{ Action::MoveBack, "6.2" },
            Pending{ Action::MoveRight, "6.2" },
            Pending{ Action::MoveUp, "6.2" },
            Pending{ Action::MoveDown, "6.2" },
            // TODO(6.3): files, reload, screenshots and material variants.
            Pending{ Action::NextVariant, "6.3" },
            Pending{ Action::PreviousVariant, "6.3" },
            Pending{ Action::PreviousFile, "6.3" },
            Pending{ Action::NextFile, "6.3" },
            Pending{ Action::Reload, "6.3" },
            Pending{ Action::Screenshot, "6.3" },
        };
        // B's order (CONTROLS.md).
        constexpr std::array BACKGROUNDS = { frame::Background::Gradient, frame::Background::Color,
                                             frame::Background::Environment };
        // M's, I's and K's orders (CONTROLS.md).
        constexpr std::array STYLES = { frame::Style::Pbr, frame::Style::Solid, frame::Style::Unlit,
                                        frame::Style::Wireframe };
        constexpr std::array INSPECTIONS = { frame::Inspect::None, frame::Inspect::BaseColor, frame::Inspect::Normals,
                                             frame::Inspect::UvChecker };
        constexpr std::array BACK_FACES = { frame::BackFaces::Culled, frame::BackFaces::Shown,
                                            frame::BackFaces::Highlighted };
        constexpr double PI = std::numbers::pi;
        constexpr double DEGREE = PI / 180.0;
        constexpr double ARROW_TURN = 15.0 * DEGREE;
        constexpr double WHEEL_TURN = 5.0 * DEGREE;
        // A drag across the viewport's height turns half a circle.
        constexpr double DRAG_TURN = PI;
        // Shift+arrows pan as a drag of this fraction of the viewport height.
        constexpr double ARROW_PAN = 0.1;
        constexpr double KEY_ZOOM = 1.25;
        constexpr double WHEEL_ZOOM = 1.1;
        // `,` and `.` step the animation by one frame at this rate (PLAN 4.6).
        constexpr double STEP_SECONDS = 1.0 / 30.0;
        // `<` and `>` halve and double the speed within these magnitudes.
        constexpr double SLOWEST = 1.0 / 64.0;
        constexpr double FASTEST = 64.0;

        // `time` within [0, span), as the animation plays it.
        double wrapped(double time, double span)
        {
            if (!(span > 0.0) || !std::isfinite(time))
            {
                return 0.0;
            }
            double offset = std::fmod(time, span);
            if (offset < 0.0)
            {
                offset += span;
            }
            // A tiny negative remainder plus the span rounds to the span itself.
            return offset < span ? offset : 0.0;
        }

        // The entry `step` places after `current` in `order`, wrapping around; the first entry when
        // `current` is not in it.
        template <class T, size_t N> T cycled(const std::array<T, N> &order, T current, int step)
        {
            const std::span<const T> entries(order);
            const auto found = std::ranges::find(entries, current);
            const auto count = static_cast<ptrdiff_t>(N);
            const ptrdiff_t index = found == entries.end() ? 0 : found - entries.begin();
            return entries[static_cast<size_t>((index + step + count) % count)];
        }

        bool is_camera_action(Action action)
        {
            switch (action)
            {
            case Action::OrbitLeft:
            case Action::OrbitRight:
            case Action::OrbitUp:
            case Action::OrbitDown:
            case Action::PanLeft:
            case Action::PanRight:
            case Action::PanUp:
            case Action::PanDown:
            case Action::ZoomIn:
            case Action::ZoomOut:
            case Action::DragOrbit:
            case Action::DragPan:
            case Action::WheelZoom:
            case Action::WheelTurn:
            case Action::Frame:
            case Action::Reset:
            case Action::ViewFront:
            case Action::ViewRight:
            case Action::ViewTop:
            case Action::ViewOpposite:
            case Action::ToggleProjection:
                return true;
            default:
                return false;
            }
        }

        // Turns the scene so its near side moves `right` and `down` on screen, in radians, as a
        // drag that way would. The camera goes the other way around the pivot.
        void turn(Orbit &o, double right, double down)
        {
            orbit(o, -right, -down);
        }

        std::string_view background_name(frame::Background background)
        {
            switch (background)
            {
            case frame::Background::Color:
                return "color";
            case frame::Background::Gradient:
                return "gradient";
            case frame::Background::Environment:
                break;
            }
            return "environment";
        }

        bool same_camera(const frame::FreeCamera &a, const frame::FreeCamera &b)
        {
            const auto same = [](const dvec3 &u, const dvec3 &v) { return u.x == v.x && u.y == v.y && u.z == v.z; };
            const dquat &p = a.orientation;
            const dquat &q = b.orientation;
            return same(a.position, b.position) && p.x == q.x && p.y == q.y && p.z == q.z && p.w == q.w &&
                   a.projection == b.projection && a.yfov == b.yfov && a.ymag == b.ymag && a.znear == b.znear;
        }
    } // namespace

    std::string_view pending_task(Action action) noexcept
    {
        // Through a span: a std::array iterator is a pointer only in some standard libraries.
        const std::span<const Pending> table(PENDING);
        const auto entry = std::ranges::find(table, action, &Pending::action);
        return entry == table.end() ? std::string_view{} : entry->task;
    }

    State::State(
        const Settings &settings,
        const frame::FrameInput &input,
        const LaunchCamera &camera,
        const scene::Scene &scene,
        const BackgroundDefaults &backgrounds
    )
        : m_input(input), m_camera(camera), m_launch(camera), m_scene_cameras(scene.cameras),
          m_background_color(settings.background_color), m_backgrounds(backgrounds), m_spin(settings.spin),
          m_spin_rate((settings.spin_direction == SpinDirection::Left ? 1.0 : -1.0) * settings.spin_speed * DEGREE),
          m_playing(settings.play), m_speed(settings.animation_speed),
          m_headlight_automatic(input.headlight && !settings.headlight), m_hud(settings.hud), m_fps(settings.show_fps),
          m_input_enabled(settings.input)
    {
        for (size_t i = 0; i < scene.animations.size(); ++i)
        {
            const frame::PlaybackRange range = frame::playback_range(scene, static_cast<uint32_t>(i));
            m_animation_names.push_back(scene.animations[i].name);
            m_animation_spans.push_back(range.end - range.start);
        }
        const frame::PlaybackRange all = frame::playback_range(scene, frame::ALL_ANIMATIONS);
        m_all_span = all.end - all.start;
        commit_camera();
    }

    Changes State::apply(Action action, Clock::time_point now, const Pointer &pointer)
    {
        Changes changes;
        if (action == Action::Quit)
        {
            changes.quit = true;
            return changes;
        }
        if (action == Action::Help)
        {
            m_help = !m_help;
            m_clock_from.reset();
            changes.help = true;
            return changes;
        }
        if (m_help)
        {
            return changes;
        }
        switch (action)
        {
        case Action::ToggleHud:
            m_hud = !m_hud;
            changes.render = true;
            changes.viewport = true;
            return changes;
        case Action::ToggleFps:
            m_fps = !m_fps;
            changes.hud = true;
            return changes;
        case Action::ToggleSpin:
        {
            // The loop renders while continuous() holds, so turning it on needs no render here.
            // A clock that keeps running for playback keeps its count.
            const bool running = clock_running();
            m_spin = !m_spin;
            if (running != clock_running())
            {
                m_clock_from.reset();
            }
            return changes;
        }
        case Action::ToggleShadows:
            m_input.look.shadows = !m_input.look.shadows;
            changes.render = true;
            return changes;
        case Action::ToggleGround:
            m_input.look.ground = !m_input.look.ground;
            changes.render = true;
            return changes;
        case Action::ToggleAo:
            m_input.look.ao = !m_input.look.ao;
            changes.render = true;
            return changes;
        case Action::ToggleHeadlight:
            m_input.headlight = !m_input.headlight;
            m_headlight_automatic = false;
            changes.render = true;
            return changes;
        case Action::NextStyle:
        case Action::PreviousStyle:
            m_input.look.style = cycled(STYLES, m_input.look.style, action == Action::NextStyle ? 1 : -1);
            changes.render = true;
            return changes;
        case Action::NextInspection:
        case Action::PreviousInspection:
            m_input.look.inspect = cycled(INSPECTIONS, m_input.look.inspect, action == Action::NextInspection ? 1 : -1);
            changes.render = true;
            return changes;
        case Action::ToggleEdges:
            m_input.look.edges = !m_input.look.edges;
            changes.render = true;
            return changes;
        case Action::ToggleFlatShading:
            m_input.look.flat_shading = !m_input.look.flat_shading;
            changes.render = true;
            return changes;
        case Action::CycleBackFaces:
            m_input.look.back_faces = cycled(BACK_FACES, m_input.look.back_faces, 1);
            changes.render = true;
            return changes;
        case Action::ToggleTextures:
            m_input.look.textures = !m_input.look.textures;
            changes.render = true;
            return changes;
        case Action::NextBackground:
        case Action::PreviousBackground:
        {
            cycle_background(action == Action::NextBackground ? 1 : -1);
            // A transparent background hides the mode, so the bar names it.
            std::string text = "Background: " + std::string(background_name(m_input.look.background));
            if (m_input.look.transparent_background)
            {
                text += " (output transparent)";
            }
            show_message({ std::move(text), MessageKind::Info }, now);
            changes.render = true;
            return changes;
        }
        default:
            break;
        }
        if (is_camera_action(action))
        {
            if (action == Action::Reset)
            {
                m_camera = m_launch;
            }
            else
            {
                leave_scene_camera();
                move_camera(action, pointer);
            }
            changes.render = commit_camera();
            return changes;
        }
        if (info(action).section == Section::Animation)
        {
            const bool running = clock_running();
            if (!animate(action))
            {
                show_message({ "This file has no animations", MessageKind::Info }, now);
                changes.hud = true;
                return changes;
            }
            if (running != clock_running())
            {
                m_clock_from.reset();
            }
            changes.render = true;
            return changes;
        }
        if (!pending_task(action).empty())
        {
            show_message({ std::string(info(action).name) + " is not available yet", MessageKind::Info }, now);
            changes.hud = true;
        }
        return changes;
    }

    bool State::animate(Action action)
    {
        const auto count = static_cast<uint32_t>(m_animation_names.size());
        if (count == 0)
        {
            return false;
        }
        uint32_t &selected = m_input.animation;
        switch (action)
        {
        case Action::TogglePlay:
            if (selected == scene::NONE)
            {
                selected = 0;
                m_input.time = 0.0;
                m_playing = true;
            }
            else
            {
                m_playing = !m_playing;
            }
            break;
        case Action::StepBack:
        case Action::StepForward:
            if (selected == scene::NONE)
            {
                selected = 0;
                m_input.time = 0.0;
            }
            m_playing = false;
            m_input.time =
                wrapped(m_input.time + (action == Action::StepForward ? STEP_SECONDS : -STEP_SECONDS), span());
            break;
        case Action::PreviousAnimation:
        case Action::NextAnimation:
        {
            const bool next = action == Action::NextAnimation;
            if (selected >= count)
            {
                selected = next ? 0 : count - 1;
            }
            else
            {
                selected = (selected + (next ? 1 : count - 1)) % count;
            }
            m_input.time = 0.0;
            break;
        }
        case Action::Slower:
        case Action::Faster:
        {
            const double magnitude =
                std::clamp(std::abs(m_speed) * (action == Action::Faster ? 2.0 : 0.5), SLOWEST, FASTEST);
            m_speed = std::copysign(magnitude, m_speed);
            break;
        }
        default:
            break;
        }
        return true;
    }

    double State::span() const noexcept
    {
        const uint32_t selected = m_input.animation;
        if (selected == frame::ALL_ANIMATIONS)
        {
            return m_animation_names.empty() ? 0.0 : m_all_span;
        }
        return selected < m_animation_spans.size() ? m_animation_spans[selected] : 0.0;
    }

    Changes State::close_help()
    {
        Changes changes;
        if (m_help)
        {
            m_help = false;
            m_clock_from.reset();
            changes.help = true;
        }
        return changes;
    }

    void State::start_frame(Clock::time_point now)
    {
        if (!clock_running())
        {
            m_clock_from.reset();
            return;
        }
        if (m_clock_from && now > *m_clock_from)
        {
            const double seconds = std::chrono::duration<double>(now - *m_clock_from).count();
            if (m_spin)
            {
                leave_scene_camera();
                Orbit &o = m_camera.orbit;
                spin(o, m_spin_rate * seconds);
                // Hours of spin would otherwise grow the yaw until the step loses precision.
                o.yaw = std::remainder(o.yaw, 2.0 * PI);
                commit_camera();
            }
            if (playing())
            {
                // Wrapped for the same reason; the frame module loops the time the same way.
                m_input.time = wrapped(m_input.time + (m_speed * seconds), span());
            }
        }
        m_clock_from = now;
    }

    void State::leave_scene_camera()
    {
        const uint32_t index = m_camera.scene_camera;
        if (index == scene::NONE)
        {
            return;
        }
        m_camera.scene_camera = scene::NONE;
        if (!m_scene_pose || index >= m_scene_cameras.size())
        {
            return;
        }
        const scene::Camera &camera = m_scene_cameras[index];
        const dvec3 back = normalize(m_scene_pose->back);
        const dvec3 &eye = m_scene_pose->eye;
        // The pivot goes where the view axis passes the scene's center, so orbiting keeps the
        // scene in view.
        double depth = dot(m_camera.scene_center - eye, -back);
        if (!(depth > 0.0))
        {
            depth = m_camera.scene_radius;
        }
        m_camera.orbit = exact_camera(eye, eye - (back * depth), m_scene_pose->up);
        m_camera.projection = camera.projection;
        if (camera.projection == scene::Projection::Orthographic)
        {
            m_camera.ymag = camera.ymag;
        }
        else
        {
            m_camera.yfov = camera.yfov;
        }
    }

    void State::move_camera(Action action, const Pointer &pointer)
    {
        Orbit &o = m_camera.orbit;
        const bool orthographic = m_camera.projection == scene::Projection::Orthographic;
        const double height = view_height_world(o, orthographic, m_camera.yfov, m_camera.ymag);
        const auto zoom_at_pivot = [&](double factor)
        {
            if (orthographic)
            {
                m_camera.ymag /= factor;
            }
            else
            {
                o.distance /= factor;
            }
        };
        switch (action)
        {
        case Action::OrbitLeft:
            turn(o, -ARROW_TURN, 0.0);
            break;
        case Action::OrbitRight:
            turn(o, ARROW_TURN, 0.0);
            break;
        case Action::OrbitUp:
            turn(o, 0.0, -ARROW_TURN);
            break;
        case Action::OrbitDown:
            turn(o, 0.0, ARROW_TURN);
            break;
        case Action::PanLeft:
            pan(o, -ARROW_PAN, 0.0, height);
            break;
        case Action::PanRight:
            pan(o, ARROW_PAN, 0.0, height);
            break;
        case Action::PanUp:
            pan(o, 0.0, -ARROW_PAN, height);
            break;
        case Action::PanDown:
            pan(o, 0.0, ARROW_PAN, height);
            break;
        case Action::ZoomIn:
            zoom_at_pivot(KEY_ZOOM);
            break;
        case Action::ZoomOut:
            zoom_at_pivot(1.0 / KEY_ZOOM);
            break;
        case Action::DragOrbit:
            turn(o, pointer.dx * DRAG_TURN, pointer.dy * DRAG_TURN);
            break;
        case Action::DragPan:
            pan(o, pointer.dx, pointer.dy, height);
            break;
        case Action::WheelZoom:
        {
            // Over the HUD row or past the image's edge, the nearest point of the image.
            const double half_width = aspect() / 2.0;
            const double x = std::clamp(pointer.x, -half_width, half_width);
            const double y = std::clamp(pointer.y, -0.5, 0.5);
            const dvec3 point = pivot_plane_point(o, x, y, height);
            const double factor = std::pow(WHEEL_ZOOM, pointer.steps);
            if (orthographic)
            {
                o.pivot = point + ((o.pivot - point) / factor);
                m_camera.ymag /= factor;
            }
            else
            {
                zoom_toward(o, point, factor);
            }
            break;
        }
        case Action::WheelTurn:
            turn(o, pointer.steps * WHEEL_TURN, 0.0);
            break;
        case Action::Frame:
            o.pivot = m_camera.scene_center;
            if (orthographic)
            {
                m_camera.ymag = frame_ymag(m_camera.scene_radius, aspect());
            }
            else
            {
                o.distance = frame_distance(m_camera.scene_radius, m_camera.yfov, aspect());
            }
            break;
        case Action::ViewFront:
            set_view(o, StandardView::Front);
            break;
        case Action::ViewRight:
            set_view(o, StandardView::Right);
            break;
        case Action::ViewTop:
            set_view(o, StandardView::Top);
            break;
        case Action::ViewOpposite:
            opposite_view(o);
            break;
        case Action::ToggleProjection:
        {
            // The pivot keeps its apparent size.
            const double half_height = std::tan(m_camera.yfov / 2.0);
            if (orthographic)
            {
                o.distance = m_camera.ymag / half_height;
                m_camera.projection = scene::Projection::Perspective;
            }
            else
            {
                m_camera.ymag = o.distance * half_height;
                m_camera.projection = scene::Projection::Orthographic;
            }
            break;
        }
        default:
            break;
        }
        o.yaw = std::remainder(o.yaw, 2.0 * PI);
    }

    bool State::commit_camera()
    {
        frame::FreeCamera camera = free_camera(m_camera);
        if (m_camera.projection == scene::Projection::Orthographic && !m_camera.first_person)
        {
            // Zooming changes ymag alone, so the eye backs off on its own to keep the scene in
            // front of the near plane.
            Orbit eye = m_camera.orbit;
            eye.distance = orthographic_eye_distance(eye, m_camera.scene_center, m_camera.scene_radius);
            camera.position = pose(eye).position;
            camera.znear = orbit_near(eye.distance, m_camera.scene_radius);
        }
        const bool changed = m_input.scene_camera != m_camera.scene_camera || !same_camera(m_input.camera, camera);
        m_input.scene_camera = m_camera.scene_camera;
        m_input.camera = camera;
        return changed;
    }

    void State::cycle_background(int step)
    {
        const frame::Background next = cycled(BACKGROUNDS, m_input.look.background, step);
        m_input.look.background = next;
        m_input.look.background_colors = background_colors(m_background_color, next, m_backgrounds);
    }

    double State::aspect() const noexcept
    {
        if (m_input.output_width == 0 || m_input.output_height == 0)
        {
            return 1.0;
        }
        return static_cast<double>(m_input.output_width) / static_cast<double>(m_input.output_height);
    }

    void State::queue_message(HudMessage message, Clock::time_point now)
    {
        if (m_messages.empty())
        {
            m_message_end = now + MESSAGE_TIME;
        }
        m_messages.push_back(std::move(message));
    }

    void State::show_message(HudMessage message, Clock::time_point now)
    {
        m_messages.clear();
        queue_message(std::move(message), now);
    }

    bool State::expire_messages(Clock::time_point now)
    {
        if (m_messages.empty() || now < m_message_end)
        {
            return false;
        }
        m_messages.pop_front();
        // The next one gets its full time from when it shows.
        m_message_end = now + MESSAGE_TIME;
        return true;
    }

    std::optional<State::Clock::time_point> State::message_deadline() const
    {
        if (m_messages.empty())
        {
            return std::nullopt;
        }
        return m_message_end;
    }

    void State::set_output_size(uint32_t width, uint32_t height) noexcept
    {
        m_input.output_width = width;
        m_input.output_height = height;
    }

    HudState State::hud(std::optional<double> fps) const
    {
        HudState state;
        if (!m_messages.empty())
        {
            state.message = m_messages.front();
        }
        state.look = m_input.look;
        state.headlight = m_input.headlight;
        state.headlight_automatic = m_headlight_automatic;
        if (m_input.scene_camera < m_scene_cameras.size())
        {
            state.scene_camera = m_scene_cameras[m_input.scene_camera].name;
        }
        const bool all = m_input.animation == frame::ALL_ANIMATIONS && !m_animation_names.empty();
        if (all || m_input.animation < m_animation_names.size())
        {
            HudAnimation animation;
            animation.name = all ? "all" : m_animation_names[m_input.animation];
            animation.index = all ? 0 : m_input.animation;
            animation.playing = playing();
            animation.duration = span();
            animation.time = wrapped(m_input.time, animation.duration);
            animation.speed = m_speed;
            state.animation = std::move(animation);
        }
        state.orthographic =
            m_input.scene_camera == scene::NONE && m_input.camera.projection == scene::Projection::Orthographic;
        if (m_fps)
        {
            state.fps = fps;
        }
        state.help_hint = m_input_enabled;
        return state;
    }
} // namespace viewer
