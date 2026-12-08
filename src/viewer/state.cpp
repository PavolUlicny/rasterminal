#include "src/viewer/state.h"

#include "src/frame/frame_input.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/viewer/actions.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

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
            // TODO(3.6): camera controls and spin.
            Pending{ Action::OrbitLeft, "3.6" },
            Pending{ Action::OrbitRight, "3.6" },
            Pending{ Action::OrbitUp, "3.6" },
            Pending{ Action::OrbitDown, "3.6" },
            Pending{ Action::PanLeft, "3.6" },
            Pending{ Action::PanRight, "3.6" },
            Pending{ Action::PanUp, "3.6" },
            Pending{ Action::PanDown, "3.6" },
            Pending{ Action::ZoomIn, "3.6" },
            Pending{ Action::ZoomOut, "3.6" },
            Pending{ Action::DragOrbit, "3.6" },
            Pending{ Action::DragPan, "3.6" },
            Pending{ Action::WheelZoom, "3.6" },
            Pending{ Action::WheelTurn, "3.6" },
            Pending{ Action::Frame, "3.6" },
            Pending{ Action::Reset, "3.6" },
            Pending{ Action::ViewFront, "3.6" },
            Pending{ Action::ViewRight, "3.6" },
            Pending{ Action::ViewTop, "3.6" },
            Pending{ Action::ViewOpposite, "3.6" },
            Pending{ Action::ToggleProjection, "3.6" },
            Pending{ Action::ToggleSpin, "3.6" },
            // TODO(4.4): shadows, the ground catcher and the headlight.
            Pending{ Action::ToggleShadows, "4.4" },
            Pending{ Action::ToggleGround, "4.4" },
            Pending{ Action::ToggleHeadlight, "4.4" },
            // TODO(4.5): ambient occlusion.
            Pending{ Action::ToggleAo, "4.5" },
            // TODO(4.6): backgrounds.
            Pending{ Action::NextBackground, "4.6" },
            Pending{ Action::PreviousBackground, "4.6" },
            // TODO(5.1): styles.
            Pending{ Action::NextStyle, "5.1" },
            Pending{ Action::PreviousStyle, "5.1" },
            // TODO(5.2): edges, flat shading, back faces and textures.
            Pending{ Action::ToggleEdges, "5.2" },
            Pending{ Action::ToggleFlatShading, "5.2" },
            Pending{ Action::CycleBackFaces, "5.2" },
            Pending{ Action::ToggleTextures, "5.2" },
            // TODO(5.3): inspection views.
            Pending{ Action::NextInspection, "5.3" },
            Pending{ Action::PreviousInspection, "5.3" },
            // TODO(6.1): animation playback.
            Pending{ Action::TogglePlay, "6.1" },
            Pending{ Action::StepBack, "6.1" },
            Pending{ Action::StepForward, "6.1" },
            Pending{ Action::PreviousAnimation, "6.1" },
            Pending{ Action::NextAnimation, "6.1" },
            Pending{ Action::Slower, "6.1" },
            Pending{ Action::Faster, "6.1" },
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
    } // namespace

    std::string_view pending_task(Action action) noexcept
    {
        // Through a span: a std::array iterator is a pointer only in some standard libraries.
        const std::span<const Pending> table(PENDING);
        const auto entry = std::ranges::find(table, action, &Pending::action);
        return entry == table.end() ? std::string_view{} : entry->task;
    }

    State::State(const Settings &settings, const frame::FrameInput &input)
        : m_input(input), m_hud(settings.hud), m_fps(settings.show_fps)
    {
    }

    Changes State::apply(Action action, Clock::time_point now)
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
        default:
            break;
        }
        if (!pending_task(action).empty())
        {
            show_message({ std::string(info(action).name) + " is not available yet", MessageKind::Info }, now);
            changes.hud = true;
        }
        return changes;
    }

    Changes State::close_help()
    {
        Changes changes;
        if (m_help)
        {
            m_help = false;
            changes.help = true;
        }
        return changes;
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
        state.orthographic =
            m_input.scene_camera == scene::NONE && m_input.camera.projection == scene::Projection::Orthographic;
        if (m_fps)
        {
            state.fps = fps;
        }
        return state;
    }
} // namespace viewer
