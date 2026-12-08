#pragma once

// The viewer state that actions change (PLAN 7.1): HUD and help visibility, transient messages,
// and the frame input the next frame is drawn from. Knows no keys, escape codes or pixels; the
// app maps input to actions and draws what this state says.

#include "src/frame/frame_input.h"
#include "src/viewer/actions.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/settings.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <optional>
#include <string_view>

namespace viewer
{
    // How long a transient message stays in the bar.
    inline constexpr std::chrono::seconds MESSAGE_TIME{ 3 };

    // What a change needs redrawn. A render implies redrawing the HUD with it.
    struct Changes
    {
        bool render = false;   // the image, at the current viewport
        bool viewport = false; // the image area changed size (the HUD was shown or hidden)
        bool hud = false;      // the HUD row alone
        bool help = false;     // the help screen opened or closed
        bool quit = false;

        Changes &operator|=(const Changes &other) noexcept
        {
            render = render || other.render;
            viewport = viewport || other.viewport;
            hud = hud || other.hud;
            help = help || other.help;
            quit = quit || other.quit;
            return *this;
        }
    };

    // The task in PLAN 10 that wires an action, or empty when it works now.
    [[nodiscard]] std::string_view pending_task(Action action) noexcept;

    class State
    {
      public:
        using Clock = std::chrono::steady_clock;

        // `input` is the launch frame input (viewer::launch_input).
        State(const Settings &settings, const frame::FrameInput &input);

        // One press of an action's binding. While the help screen is open only `help` and `quit`
        // act. An action that is not wired yet shows a message naming it.
        Changes apply(Action action, Clock::time_point now);

        // Esc closes the help screen; it has no action of its own, since it closes nothing else.
        Changes close_help();

        // Shows `message` after the ones already waiting, each for MESSAGE_TIME.
        void queue_message(HudMessage message, Clock::time_point now);
        // Shows `message` now, dropping the shown and waiting ones.
        void show_message(HudMessage message, Clock::time_point now);
        // Drops the shown message once its time is up; true when the bar changed.
        bool expire_messages(Clock::time_point now);
        // When the shown message expires, if one is shown.
        [[nodiscard]] std::optional<Clock::time_point> message_deadline() const;

        [[nodiscard]] bool hud_visible() const noexcept { return m_hud; }
        [[nodiscard]] bool fps_shown() const noexcept { return m_fps; }
        [[nodiscard]] bool help_open() const noexcept { return m_help; }

        // Whether frames follow each other without input: a playing animation or a spinning
        // camera, paced by --max-fps.
        [[nodiscard]] bool continuous() const noexcept { return m_continuous; }

        // The output size in pixels for the next frame.
        void set_output_size(uint32_t width, uint32_t height) noexcept;
        [[nodiscard]] const frame::FrameInput &frame_input() const noexcept { return m_input; }

        // The bar's content; `fps` is the counter's value, shown only while the fps field is on.
        [[nodiscard]] HudState hud(std::optional<double> fps) const;

      private:
        frame::FrameInput m_input;
        bool m_hud;
        bool m_fps;
        bool m_help = false;
        // TODO(3.6): set while spinning; TODO(6.1): set while an animation plays.
        bool m_continuous = false;
        std::deque<HudMessage> m_messages; // the front one is shown
        Clock::time_point m_message_end;
    };
} // namespace viewer
