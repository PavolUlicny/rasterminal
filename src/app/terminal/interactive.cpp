#include "src/app/terminal/interactive.h"

#include "src/app/common/bindings.h"
#include "src/app/common/gpu_messages.h"
#include "src/app/common/launch.h"
#include "src/app/common/pacing.h"
#include "src/app/common/progress_line.h"
#include "src/app/common/scene_view.h"
#include "src/app/common/startup.h"
#include "src/app/common/supersample.h"
#include "src/app/terminal/presentation.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/input/bindings.h"
#include "src/input/mapper.h"
#include "src/output/adapt/frame_sender.h"
#include "src/output/presenter.h"
#include "src/output/protocol.h"
#include "src/platform/console.h"
#include "src/platform/control.h"
#include "src/platform/shared_memory.h"
#include "src/platform/terminal_io.h"
#include "src/platform/thread_pool.h"
#include "src/render/backend.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/color.h"
#include "src/terminal/input.h"
#include "src/terminal/input_reader.h"
#include "src/terminal/session.h"
#include "src/terminal/viewport.h"
#include "src/ui/cells.h"
#include "src/ui/hud.h"
#include "src/ui/terminal_cells.h"
#include "src/viewer/actions.h"
#include "src/viewer/drag_smoother.h"
#include "src/viewer/files.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"
#include "src/viewer/state.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace app
{
    namespace
    {
        terminal::CellRect image_viewport(const terminal::Size &size, bool hud, const output::Presenter &presenter)
        {
            return terminal::image_viewport(size, hud ? 1 : 0, presenter.traits().reserved_rows);
        }

        constexpr int64_t HELP_WHEEL_LINES = 3;

        // A resting picture waits this long for the shaders of the look asked for, since one without them
        // would be replaced at once.
        constexpr std::chrono::milliseconds SHADER_WAIT{ 500 };

        // Frames are taken to be at most this far apart when a drag is spread over them.
        constexpr double SLOWEST_DRAG_FPS = 60.0;

        // Input to viewer state, then a frame, the help screen or the HUD row alone, then a wait
        // until input or the next deadline.
        class Loop
        {
          public:
            Loop(
                const viewer::Settings &settings,
                SceneView &view,
                terminal::Session &session,
                output::Presenter &presenter,
                const input::Bindings &bindings,
                viewer::State &state,
                const output::FrameSender::Options &sending
            )
                : m_view(view), m_session(session), m_reader(session.input_reader()),
                  // Releases wait for the flags reply to the session's push.
                  m_mapper(bindings, { .no_input = !settings.input }),
                  // Pixel mouse reports reach the pointer conversion only with input on.
                  m_cell_size_used(
                      presenter.traits().needs_cell_size || (session.capabilities().pixel_mouse && settings.input)
                  ),
                  m_presenter(presenter), m_sender(presenter, sending, Clock::now()),
                  m_cells(color_mode(settings, session.capabilities())), m_state(state),
                  m_smooths_drags(sending.starts_small), m_limits(frame_limits(settings)), m_pacer(m_limits.animation),
                  m_help(help_entries(bindings)), m_help_key(first_key(bindings, "help"))
            {
                m_mapper.set_first_person(state.first_person());
                m_state.set_hint_keys(m_help_key, first_key(bindings, "toggle-play"));
            }

            Loop(const Loop &) = delete;
            Loop &operator=(const Loop &) = delete;
            Loop(Loop &&) = delete;
            Loop &operator=(Loop &&) = delete;
            ~Loop() = default;

            // The size and layout the first frame renders at.
            void layout() { layout(m_session.size()); }

            // Runs until quit; the status for a clean exit.
            int run()
            {
                m_need.clear = true;
                for (;;)
                {
                    const Clock::time_point now = Clock::now();
                    try
                    {
                        if (!pass(now))
                        {
                            return 0;
                        }
                    }
                    catch (const render::DeviceLost &)
                    {
                        m_view.recover(now);
                        follow_view();
                    }
                    wait(deadline());
                }
            }

            // Leaves the terminal, removing an image that outlives the alternate screen in some
            // terminals, as kitty's, after finishing a transmission a cut write left open.
            void finish()
            {
                withdraw_image();
                m_session.leave(m_out, last_question());
            }

          private:
            struct Need
            {
                bool clear = false;   // the whole screen, then everything is drawn again
                bool repaint = false; // the last image again, the terminal lost it
                bool cut = false;     // the last write stopped partway, perhaps inside an image
                bool unsent = false;  // the removal of the image may not have gone out
            };

            // A frame that waits for the terminal to be through with the one before.
            struct Finished
            {
                Clock::time_point start;
                std::optional<output::FrameSender::Seconds> work;
            };

            // Input, the view's own work, then drawing; false on quit.
            bool pass(Clock::time_point now)
            {
                if (!take_input(now) || platform::interrupt_requested())
                {
                    return false;
                }
                if (platform::suspend_requested())
                {
                    suspend();
                }
                if (!follow_size())
                {
                    return false;
                }
                m_view.update(now);
                follow_view();
                return draw(now);
            }

            // Carries what the view changed over to the input and the terminal's title.
            void follow_view()
            {
                const SceneView::Events events = m_view.take_events();
                if (events.released)
                {
                    m_mapper.release_all();
                }
                if (events.opened)
                {
                    m_session.set_title(m_view.title());
                }
                m_mapper.set_first_person(m_state.first_person());
            }

            // Applies waiting input; false on quit.
            bool take_input(Clock::time_point now)
            {
                for (;;)
                {
                    terminal::InputEvent event;
                    if (m_events.empty())
                    {
                        event = m_reader.poll();
                    }
                    else
                    {
                        event = m_events.front();
                        m_events.pop_front();
                    }
                    if (event.type == terminal::InputEvent::Type::None)
                    {
                        return true;
                    }
                    if (!handle(event, now))
                    {
                        return false;
                    }
                }
            }

            // Passes the answers that came meanwhile on to the sender, which would take them for late ones
            // otherwise. Other input waits for the next pass.
            void take_answers()
            {
                for (;;)
                {
                    const terminal::InputEvent event = m_reader.poll();
                    if (event.type == terminal::InputEvent::Type::None)
                    {
                        return;
                    }
                    if (!answer(event))
                    {
                        m_events.push_back(event);
                    }
                    if (event.type == terminal::InputEvent::Type::Closed)
                    {
                        return;
                    }
                }
            }

            // Whether the event is an answer to a question of the sender, which gets it.
            bool answer(const terminal::InputEvent &event)
            {
                switch (event.type)
                {
                case terminal::InputEvent::Type::Status:
                    m_sender.answered(output::Answer::Status, event.at);
                    return true;
                case terminal::InputEvent::Type::DeviceAttributes:
                    m_sender.answered(output::Answer::DeviceAttributes, event.at);
                    return true;
                case terminal::InputEvent::Type::SecondaryDeviceAttributes:
                    m_sender.answered(output::Answer::SecondaryDeviceAttributes, event.at);
                    return true;
                default:
                    return false;
                }
            }

            // The question to ask before the terminal goes to another program, while answers to others are
            // still on their way.
            [[nodiscard]] terminal::LastQuestion last_question()
            {
                // Those behind the key that quit are here already and will not come again.
                take_answers();
                if (!m_sender.waiting())
                {
                    return terminal::LastQuestion::None;
                }
                switch (m_sender.final_question())
                {
                case output::Answer::DeviceAttributes:
                    return terminal::LastQuestion::DeviceAttributes;
                case output::Answer::CursorPosition:
                    return terminal::LastQuestion::CursorPosition;
                case output::Answer::SecondaryDeviceAttributes:
                case output::Answer::Status:
                    break;
                }
                return terminal::LastQuestion::SecondaryDeviceAttributes;
            }

            bool handle(const terminal::InputEvent &event, Clock::time_point now)
            {
                if (event.type == terminal::InputEvent::Type::Closed)
                {
                    return false;
                }
                if (answer(event))
                {
                    return true;
                }
                if (event.type == terminal::InputEvent::Type::CellSize)
                {
                    m_session.set_cell_size({ static_cast<uint32_t>(event.x), static_cast<uint32_t>(event.y) });
                    return true;
                }
                if (event.type == terminal::InputEvent::Type::SixelGeometry)
                {
                    if (m_presenter.set_pixel_limit({ static_cast<uint32_t>(event.x), static_cast<uint32_t>(event.y) }))
                    {
                        relayout();
                    }
                    return true;
                }
                if (event.type == terminal::InputEvent::Type::FocusOut)
                {
                    // The terminal sends no release for a key let go in another window.
                    m_state.release_all();
                    m_mapper.release_all();
                    return true;
                }
                if (m_state.help_open() && event.type == terminal::InputEvent::Type::Key &&
                    event.key.key == terminal::keys::ESC && event.key.kind != terminal::KeyKind::Release)
                {
                    m_state.close_help();
                    help_changed();
                    return true;
                }
                if (m_state.help_open())
                {
                    if (const std::optional<int64_t> lines = help_scroll(event))
                    {
                        scroll_help(*lines);
                        return true;
                    }
                }
                const std::optional<input::Result> result = m_mapper.feed(event, now);
                if (m_mapper.take_lost_holds())
                {
                    m_state.release_all();
                }
                if (!result)
                {
                    return true;
                }
                switch (result->type)
                {
                case input::Result::Type::Quit:
                    return false;
                case input::Result::Type::Suspend:
                    suspend();
                    return true;
                case input::Result::Type::Action:
                    break;
                }
                // make_bindings registers the actions in table order.
                const auto action = static_cast<viewer::Action>(result->action);
                if (result->phase == input::Phase::Start || result->phase == input::Phase::Stop)
                {
                    // The loop renders while the state is continuous, so a press needs no render.
                    m_state.hold(action, result->phase == input::Phase::Start);
                    return true;
                }
                viewer::Pointer pointer;
                const viewer::Payload payload = viewer::info(action).payload;
                if (payload == viewer::Payload::Drag || payload == viewer::Payload::Wheel ||
                    payload == viewer::Payload::Point)
                {
                    const std::optional<viewer::Pointer> converted = to_pointer(*result);
                    if (!converted)
                    {
                        return true;
                    }
                    pointer = *converted;
                }
                if (payload == viewer::Payload::Drag && m_smooths_drags && !m_state.help_open())
                {
                    apply(m_drag.add(action, pointer), now);
                    m_view.redraw().image = true;
                    return true;
                }
                apply(m_drag.rest(), now);
                const viewer::Changes changes = m_view.act(action, now, pointer);
                follow_view();
                if (changes.viewport)
                {
                    relayout();
                }
                if (changes.help)
                {
                    help_changed();
                }
                return !changes.quit;
            }

            void apply(const std::optional<viewer::DragSmoother::Drag> &drag, Clock::time_point now)
            {
                if (drag)
                {
                    m_view.act(drag->action, now, drag->pointer);
                    follow_view();
                }
            }

            // Lines a scroll key or the wheel moves the open help screen by, as Esc closes it: the
            // bindings have no actions for these, and the keys act differently with help closed.
            [[nodiscard]] std::optional<int64_t> help_scroll(const terminal::InputEvent &event) const
            {
                const int64_t page = std::max<int64_t>(int64_t{ m_size.rows } - 1, 1);
                if (event.type == terminal::InputEvent::Type::Mouse && event.mouse.kind == terminal::MouseKind::Wheel)
                {
                    switch (event.mouse.button)
                    {
                    case terminal::MouseButton::WheelUp:
                        return -HELP_WHEEL_LINES;
                    case terminal::MouseButton::WheelDown:
                        return HELP_WHEEL_LINES;
                    default:
                        return std::nullopt;
                    }
                }
                if (event.type != terminal::InputEvent::Type::Key || event.key.kind == terminal::KeyKind::Release)
                {
                    return std::nullopt;
                }
                switch (event.key.key)
                {
                case terminal::keys::UP:
                    return -1;
                case terminal::keys::DOWN:
                    return 1;
                case terminal::keys::PAGE_UP:
                    return -page;
                case terminal::keys::PAGE_DOWN:
                    return page;
                case terminal::keys::HOME:
                    return INT32_MIN;
                case terminal::keys::END:
                    return INT32_MAX;
                default:
                    return std::nullopt;
                }
            }

            void scroll_help(int64_t lines)
            {
                const auto page = std::max<int64_t>(int64_t{ m_size.rows } - 1, 1);
                const int64_t total = ui::help_line_count(m_help, m_size.cols);
                const int64_t last = std::max<int64_t>(total - page, 0);
                const auto first =
                    static_cast<uint32_t>(std::clamp(int64_t{ m_help_first } + lines, int64_t{ 0 }, last));
                if (first != m_help_first)
                {
                    m_help_first = first;
                    m_need.clear = true;
                }
            }

            // After the help screen opened or closed. A frame that came due under it renders when it closes.
            void help_changed()
            {
                m_help_first = 0;
                m_need.clear = true;
                m_need.repaint = true;
                if (m_view.image() == nullptr)
                {
                    m_view.redraw().image = true;
                }
            }

            // A mouse result in viewport fractions. Reports land in cells or, with pixel mouse
            // reports, in pixels from the text area's top left, 1-based; a report stands for
            // the middle of its cell or pixel. Nothing when the image is empty, or the reports
            // are in pixels and the terminal gave no cell size to place them with.
            [[nodiscard]] std::optional<viewer::Pointer> to_pointer(const input::Result &result) const
            {
                const terminal::CellMetrics cell = m_size.cell;
                if (m_view.size().height == 0 || (result.pixels && (cell.width == 0 || cell.height == 0)))
                {
                    return std::nullopt;
                }
                const output::PixelSize per_cell = m_presenter.pixels_per_cell(cell);
                const auto cell_w = static_cast<double>(per_cell.width);
                const auto cell_h = static_cast<double>(per_cell.height);
                // Image pixels from report units; the product comes first, so a motion of whole
                // cells gives the same value in either unit.
                const auto along_x = [&](double units)
                { return result.pixels ? units * cell_w / static_cast<double>(cell.width) : units * cell_w; };
                const auto along_y = [&](double units)
                { return result.pixels ? units * cell_h / static_cast<double>(cell.height) : units * cell_h; };
                // Sixel may cap the image and centers it in whole cells, so its center can sit up
                // to half a cell off the viewport's center this measures from.
                const double center_x = (m_viewport.col + (m_viewport.cols / 2.0)) * cell_w;
                const double center_y = (m_viewport.row + (m_viewport.rows / 2.0)) * cell_h;
                const auto height = static_cast<double>(m_view.size().height);
                viewer::Pointer pointer;
                pointer.dx = along_x(result.dx) / height;
                pointer.dy = along_y(result.dy) / height;
                pointer.x = (along_x(result.x - 0.5) - center_x) / height;
                pointer.y = (along_y(result.y - 0.5) - center_y) / height;
                pointer.steps = result.steps;
                return pointer;
            }

            // Leaves m_out with the bytes that remove the image, which some terminals keep past the
            // alternate screen.
            void withdraw_image()
            {
                m_out.clear();
                m_held.reset();
                if (m_need.cut || m_need.unsent)
                {
                    m_presenter.forget(true);
                    m_need.cut = false;
                    m_need.unsent = false;
                }
                m_sender.close(m_out);
                m_presenter.withdraw(m_out);
            }

            void suspend()
            {
                m_state.pause_clock();
                // Releases that arrive while suspended are lost.
                m_state.release_all();
                m_mapper.release_all();
                withdraw_image();
                m_presenter.release_memory();
                m_session.suspend(m_out, last_question());
                m_sender.forget_answers();
                m_events.clear();
                // The terminal dropped its queued input with the mode changes, so a sequence the
                // reader holds the start of has lost its end; the next byte must not extend it.
                m_reader = m_session.input_reader();
                m_need.clear = true;
                m_need.repaint = true;
            }

            void layout(const terminal::Size &size)
            {
                m_size = size;
                m_viewport = image_viewport(m_size, m_state.hud_visible(), m_presenter);
                const output::PixelSize pixels = m_presenter.render_size(m_viewport, m_size.cell);
                m_view.resize({ .width = pixels.width, .height = pixels.height });
                // A wider or taller screen shows more of the help, so its top line can pass the last page.
                scroll_help(0);
            }

            // Lays out again when the size changed. A new grid or window pixel size can be a font
            // zoom, which makes the cell size the terminal last reported stale, so it is asked
            // again; the reply changes the size once more, without asking. False when the
            // terminal hung up.
            bool follow_size()
            {
                const terminal::Size size = m_session.size();
                const bool window = size.cols != m_size.cols || size.rows != m_size.rows ||
                                    size.pixel_width != m_size.pixel_width || size.pixel_height != m_size.pixel_height;
                if (!window && size.cell.width == m_size.cell.width && size.cell.height == m_size.cell.height)
                {
                    return true;
                }
                if (window && m_cell_size_used && !written(m_session.request_cell_size()))
                {
                    return false;
                }
                // A limit that followed the old window would keep the image at its size.
                if (window && m_presenter.traits().pixel_limit && m_session.capabilities().sixel_max_width > 0 &&
                    !written(m_session.request_sixel_geometry()))
                {
                    return false;
                }
                layout(size);
                m_need.clear = true;
                return true;
            }

            void relayout()
            {
                layout(m_size);
                m_need.clear = true;
            }

            // One pass of drawing: a frame, the help screen, or the HUD alone. False when the
            // terminal hung up.
            bool draw(Clock::time_point now)
            {
                SceneView::Redraw &redraw = m_view.redraw();
                m_need.clear = m_need.clear || redraw.blank;
                m_out.clear();
                if (m_need.clear)
                {
                    m_presenter.forget(m_need.cut || m_need.unsent);
                    m_need.unsent = true;
                    m_need.cut = false;
                    m_sender.close(m_out);
                    // VS Code hatches the cells of a deleted image until something clears them.
                    m_presenter.withdraw(m_out);
                    m_out += terminal::CLEAR_SCREEN;
                }
                if (m_state.help_open())
                {
                    if (!m_need.clear)
                    {
                        return true;
                    }
                    const ui::CellLayout help =
                        ui::layout_help(m_help, m_help_key, m_size.cols, m_size.rows, m_help_first);
                    m_cells.draw(help, 0, 0, m_out);
                    // A render asked for while the help is open happens when it closes.
                    m_need = {};
                    redraw = { .image = redraw.image };
                    return write();
                }
                const bool again = m_need.repaint || m_need.clear;
                if (m_held && !again)
                {
                    return now < m_sender.send_at() || send_held();
                }
                m_held.reset();
                const bool moves = redraw.image || (m_view.animating() && now >= m_pacer.next_start());
                if (moves && !again && now < m_sender.next_frame())
                {
                    if (redraw.hud)
                    {
                        draw_hud();
                    }
                    redraw = { .image = redraw.image };
                    return write();
                }
                if (redraw.refresh && !moves && !m_view.animating())
                {
                    m_sender.restart_rest(now);
                }
                if (moves)
                {
                    const double fps = std::max<double>(m_limits.drag.value_or(0), SLOWEST_DRAG_FPS);
                    // Less than half a pixel shows nothing.
                    const double least = 0.5 / m_view.size().height;
                    apply(m_drag.step(now, viewer::DragSmoother::Seconds(1.0 / fps), least), now);
                }
                output::FrameSender::Write part;
                bool framed = false;
                if (moves || again)
                {
                    framed = draw_frame(now, moves, again);
                    if (m_need.cut)
                    {
                        return true; // the question did not go out, so the frame waits for the next pass
                    }
                }
                else if (!m_view.animating())
                {
                    m_sender.free_memory(now);
                    part = draw_rest(now);
                    m_out += part.update;
                }
                // A frame that keeps its image can still follow a key the HUD shows.
                if (redraw.hud || redraw.image || framed || again)
                {
                    draw_hud();
                }
                m_need = {};
                redraw = { .image = !m_drag.empty() };
                if (!framed)
                {
                    return written(m_session.write(m_out, part.after));
                }
                m_held = Finished{ .start = now, .work = m_work };
                m_frame.swap(m_out);
                return (!again && Clock::now() < m_sender.send_at()) || send_held();
            }

            // False when the terminal hung up.
            bool send_held()
            {
                if (!m_held)
                {
                    return true;
                }
                const Finished frame = *m_held;
                m_held.reset();
                m_sender.sent_moving(frame.start, Clock::now(), m_frame.size(), frame.work);
                return written(m_session.write(m_frame, m_sender.behind()));
            }

            [[nodiscard]] output::FrameSender::Picture picture()
            {
                const SceneView::Samples wanted = m_view.samples();
                return { .area = m_viewport,
                         .cell = m_size.cell,
                         .supersample = wanted.factor,
                         .fixed = wanted.fixed,
                         .any_factor = wanted.any_factor };
            }

            static SceneView::Draft draft(const output::FrameSender::Render &render)
            {
                return { .size = { .width = render.size.width, .height = render.size.height },
                         .supersample = render.supersample };
            }

            // Leaves the bytes of a moving frame in m_out, or none when the image on screen still holds.
            // `again`: the terminal lost that image.
            bool draw_frame(Clock::time_point now, bool moves, bool again)
            {
                if (!m_view.drawable())
                {
                    // The viewport is empty: the terminal has no rows left for the image.
                    m_view.render(now);
                    m_presenter.withdraw(m_out);
                    return false;
                }
                if (moves)
                {
                    m_pacer.started(now);
                }
                m_sender.set_top(m_view.animating() ? m_limits.animation : m_limits.drag);
                const output::FrameSender::Picture full = picture();
                const bool drawn = m_view.render(now, draft(m_sender.next_motion(now, full)), !again);
                if (!drawn && !again)
                {
                    return false;
                }
                take_answers();
                if (!written(m_session.write({}, m_sender.ask(Clock::now()))) || m_need.cut)
                {
                    return false;
                }
                m_sender.encode_moving(*m_view.image(), full, m_out);
                m_work.reset();
                if (drawn)
                {
                    m_work = Clock::now() - now;
                }
                return true;
            }

            // The next part of the resting picture, when one is due.
            output::FrameSender::Write draw_rest(Clock::time_point now)
            {
                const std::optional<Clock::time_point> due = m_sender.rest_deadline();
                if (!due || now < *due || !m_view.drawable())
                {
                    return {};
                }
                if (m_sender.sending() || !m_view.awaiting())
                {
                    m_shader_wait.reset();
                }
                else
                {
                    m_shader_wait = m_shader_wait.value_or(now);
                    if (now - *m_shader_wait < SHADER_WAIT)
                    {
                        return {};
                    }
                }
                const output::FrameSender::Picture full = picture();
                if (const std::optional<output::FrameSender::Render> step = m_sender.next_rest(now, full))
                {
                    const Clock::time_point began = Clock::now();
                    const bool drawn = m_view.render(now, draft(*step), false);
                    const auto drawing =
                        drawn ? std::optional<output::FrameSender::Seconds>(Clock::now() - began) : std::nullopt;
                    m_sender.encode_resting(*m_view.image(), full, drawing);
                    take_answers();
                }
                return m_sender.next_part(Clock::now());
            }

            void draw_hud()
            {
                if (!m_state.hud_visible() || m_size.rows == 0)
                {
                    return;
                }
                m_cells.draw(ui::layout_hud(m_view.hud(m_sender.quality()), m_size.cols), 0, m_size.rows - 1, m_out);
            }

            bool write() { return written(m_session.write(m_out)); }

            // False when the terminal hung up.
            bool written(terminal::WriteResult result)
            {
                switch (result)
                {
                case terminal::WriteResult::Written:
                    return true;
                case terminal::WriteResult::Interrupted:
                    // The frame was cut short by a control request; draw it all again after it.
                    m_need.clear = true;
                    m_need.repaint = true;
                    m_need.cut = true;
                    return true;
                case terminal::WriteResult::Closed:
                    break;
                }
                return false;
            }

            // The view's next work or the next frame or part of a picture, which the help screen covers.
            [[nodiscard]] std::optional<Clock::time_point> deadline() const
            {
                std::optional<Clock::time_point> next = m_view.deadline();
                const auto earlier = [&next](Clock::time_point at) { next = next ? std::min(*next, at) : at; };
                if (!m_events.empty())
                {
                    earlier(Clock::now());
                }
                if (m_state.help_open())
                {
                    return next;
                }
                if (m_held)
                {
                    earlier(m_sender.send_at());
                    return next;
                }
                // What changed while a frame waited to go out.
                if (m_view.redraw().hud)
                {
                    earlier(Clock::now());
                }
                if (m_view.redraw().image)
                {
                    earlier(m_sender.next_frame());
                }
                if (m_view.animating())
                {
                    earlier(std::max(m_pacer.next_start(), m_sender.next_frame()));
                }
                else if (!(m_shader_wait && m_view.awaiting()) && m_view.drawable())
                {
                    if (const std::optional<Clock::time_point> rest = m_sender.rest_deadline())
                    {
                        earlier(*rest);
                    }
                }
                return next;
            }

            // Input, a resize and control requests end the wait; the next pass reads what changed.
            void wait(std::optional<Clock::time_point> until) const { m_reader.wait(until); }

            SceneView &m_view;
            terminal::Session &m_session;
            terminal::InputReader m_reader;
            input::Mapper m_mapper;
            bool m_cell_size_used; // the presenter or the pointer conversion reads the cell size
            output::Presenter &m_presenter;
            output::FrameSender m_sender;
            std::deque<terminal::InputEvent> m_events;          // came while a frame was drawn
            std::optional<output::FrameSender::Seconds> m_work; // what drawing and encoding the frame took
            std::optional<Clock::time_point> m_shader_wait;     // since when the resting picture waits
            std::optional<Finished> m_held;
            ui::TerminalCells m_cells;
            viewer::State &m_state;
            bool m_smooths_drags; // their input came over a link
            viewer::DragSmoother m_drag;
            FrameLimits m_limits;
            FramePacer m_pacer;
            std::vector<ui::HelpEntry> m_help;
            std::string m_help_key;    // empty when unbound
            uint32_t m_help_first = 0; // the help screen's top line
            terminal::Size m_size;
            terminal::CellRect m_viewport;
            std::string m_out;
            std::string m_frame; // the bytes of m_held
            Need m_need;
        };

        int fail(const std::string &message)
        {
            print_line(stderr, "rasterminal: ", message);
            return 1;
        }

        // After the session has given the terminal back. Destroying the view waits for a load still
        // running, which only sees its cancel between stages; from here a signal ends the process
        // meanwhile, and one that came earlier does now.
        int end_terminal_use(int status)
        {
#ifndef _WIN32
            // Nothing is left to do it once a signal's default action ends the process.
            platform::unlink_remembered_shm();
#endif
            platform::remove_interrupt_handler();
            return platform::finish_termination(status);
        }

        // The terminal part of startup and the loop; the session is gone when this returns.
        int run_session(
            const viewer::Settings &settings,
            const std::vector<std::string> &files,
            Loaded &loaded,
            const frame::Look &first_look,
            platform::ThreadPool &pool,
            const input::Bindings &bindings,
            viewer::FileWatch watch
        )
        {
            // Declared before the session, so what it holds prints once the terminal is back.
            HeldMessages held(gpu_messages());
            std::optional<terminal::Session> session;
            try
            {
                session.emplace();
            }
            catch (const std::exception &e)
            {
                return fail(e.what());
            }
            const terminal::Capabilities &caps = session->capabilities();
            const terminal::Size size = session->size();
            const ColorMode color = color_mode(settings, caps);
            const output::Protocol chosen = choose_protocol(settings.graphics, caps, size.cell);
            const std::unique_ptr<output::Presenter> presenter =
                output::make_presenter(chosen, caps, presenter_options(settings, color), &pool);
            const output::Traits traits = presenter->traits();
            if (traits.needs_cell_size && (size.cell.width == 0 || size.cell.height == 0))
            {
                return fail(
                    "--graphics " + std::string(output::protocol_name(chosen)) +
                    ": the terminal does not report its cell size in pixels"
                );
            }

            const Sampling sampled = sampling(chosen, traits);
            // The launch camera needs an aspect before the loop knows its first size.
            const output::PixelSize pixels =
                presenter->render_size(image_viewport(size, settings.hud, *presenter), size.cell);
            auto launched = launch(
                settings, loaded, first_look, sampled, std::max(pixels.width, 1U), std::max(pixels.height, 1U), stderr
            );
            if (!launched)
            {
                return fail(launched.error());
            }
            const viewer::PresenterDefaults defaults = presenter_defaults(chosen, color);
            frame::Look &launched_look = launched->input.look;
            launched_look.dither = traits.dithers;
            launched_look.background_colors =
                viewer::background_colors(settings.background_color, launched_look.background, defaults.backgrounds);
            launched_look.fxaa = settings.fxaa.value_or(defaults.fxaa);
            launched_look.transparent_background = launched_look.transparent_background && traits.keeps_alpha;

            viewer::State state(
                settings, launched->input, launched->camera, loaded.scene.metadata, defaults.backgrounds
            );
            SceneView view(settings, files, loaded, pool, sampled, state, std::move(watch));
            const OutputLog log = open_output_log();
            output::FrameSender::Options sending = sender_options(settings, chosen, caps);
            sending.log = log.get();
            Loop loop(settings, view, *session, *presenter, bindings, state, sending);
            std::string error;
            try
            {
                loop.layout();
                // Before the alternate screen, so the first update's notes reach stderr.
                print_notes(view.prepare().notes(), stderr);
                view.announce(undetected_protocol(settings.graphics, caps), Clock::now());
                session->set_title(view.title());
                // Mouse reporting stays on with --no-input, so the wheel does not scroll the
                // terminal or turn into arrow keys.
                held.hold();
                session->set_emergency_removal(presenter->emergency_removal());
                session->enter(true);
                const int status = loop.run();
                loop.finish();
                if (log)
                {
                    // Ctrl+C ends the process before the file is closed.
                    std::fflush(log.get());
                }
                session.reset();
                held.release();
                return end_terminal_use(status);
            }
            catch (const std::exception &e)
            {
                error = e.what();
            }
            loop.finish();
            session.reset();
            held.release();
            return end_terminal_use(fail(error));
        }
    } // namespace

    int run_interactive(
        const viewer::Settings &settings, const std::vector<std::string> &files, const input::Bindings &bindings
    )
    {
        platform::ThreadPool pool(thread_count(settings));
        // The presenter's defaults replace these once the session picks it.
        const frame::Look first_look = viewer::launch_look(settings, viewer::KITTY_DEFAULTS);
        // Before the load and the session: the session's console snapshot then has QuickEdit
        // off, so this guard, restoring last, turns it back on.
        // cppcheck-suppress unusedVariable -- held for its constructor and destructor, which are empty off Windows.
        const platform::QuickEditGuard quick_edit;
        ProgressLine line(stderr, platform::is_tty(2));
        const AttachedLine attached(gpu_messages(), line);
        // From the time the file had before the load, so a write during it reloads the file.
        viewer::FileWatch watch = settings.watch ? viewer::FileWatch(files.front(), Clock::now()) : viewer::FileWatch{};
        auto loaded = start(settings, files.front(), pool, line, 0);
        if (!loaded)
        {
            return fail(loaded.error());
        }

        int status = 0;
        {
            // Installed before the session, which installs its own restore handlers for SIGTERM
            // and SIGHUP over these and puts these back when it is destroyed.
            const platform::InterruptHandlerGuard interrupts;
            // Windows has no job control or resize signal, which cppcheck's multi-config scan
            // reports as constant.
            // cppcheck-suppress knownConditionTrueFalse
            if (!platform::install_interrupt_handler() || !platform::install_job_control_handler() ||
                // cppcheck-suppress knownConditionTrueFalse
                !platform::install_resize_handler())
            {
                return fail("cannot install the signal handlers");
            }
            status = run_session(settings, files, **loaded, first_look, pool, bindings, std::move(watch));
        }
        return platform::finish_termination(status);
    }
} // namespace app
