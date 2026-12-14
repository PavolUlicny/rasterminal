#include "src/app/terminal/interactive.h"

#include "src/app/terminal/fps_counter.h"
#include "src/app/terminal/launch.h"
#include "src/app/terminal/pacing.h"
#include "src/app/terminal/progress_line.h"
#include "src/app/terminal/startup.h"
#include "src/app/terminal/supersample.h"
#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/input/bindings.h"
#include "src/input/mapper.h"
#include "src/math/dlinalg.h"
#include "src/output/presenter.h"
#include "src/output/protocol.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/control.h"
#include "src/platform/expected.h"
#include "src/platform/path.h"
#include "src/platform/terminal_io.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "src/scene/types.h"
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
#include "src/viewer/config.h"
#include "src/viewer/hud_content.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"
#include "src/viewer/state.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace app
{
    namespace
    {
        input::ActionKind action_kind(viewer::Payload payload)
        {
            switch (payload)
            {
            case viewer::Payload::None:
                return input::ActionKind::Trigger;
            case viewer::Payload::Held:
                return input::ActionKind::Held;
            case viewer::Payload::Drag:
                return input::ActionKind::Drag;
            case viewer::Payload::Wheel:
                return input::ActionKind::Wheel;
            case viewer::Payload::Point:
                return input::ActionKind::Point;
            }
            return input::ActionKind::Trigger;
        }

        std::string_view section_name(viewer::Section section)
        {
            switch (section)
            {
            case viewer::Section::Camera:
                return "Camera";
            case viewer::Section::FirstPerson:
                return "First person";
            case viewer::Section::Look:
                return "Look";
            case viewer::Section::Lighting:
                return "Lighting";
            case viewer::Section::Animation:
                return "Animation";
            case viewer::Section::Files:
                return "Files";
            case viewer::Section::Interface:
                return "Interface";
            }
            return {};
        }

        ColorMode color_mode(const viewer::Settings &settings, const terminal::Capabilities &caps)
        {
            switch (settings.color)
            {
            case viewer::ColorDepth::Truecolor:
                return ColorMode::TrueColor;
            case viewer::ColorDepth::Palette256:
                return ColorMode::Palette256;
            case viewer::ColorDepth::Auto:
                break;
            }
            return caps.truecolor ? ColorMode::TrueColor : ColorMode::Palette256;
        }

        output::Protocol
        protocol(viewer::Graphics option, const terminal::Capabilities &caps, terminal::CellMetrics cell)
        {
            switch (option)
            {
            case viewer::Graphics::Auto:
                break;
            case viewer::Graphics::Blocks:
                return output::Protocol::Blocks;
            case viewer::Graphics::Kitty:
                return output::Protocol::Kitty;
            case viewer::Graphics::Sixel:
                return output::Protocol::Sixel;
            }
            return output::auto_protocol(caps, cell);
        }

        output::PresenterOptions presenter_options(const viewer::Settings &settings, const terminal::Capabilities &caps)
        {
            output::PresenterOptions options;
            options.color = color_mode(settings, caps);
            if (settings.sixel_colors)
            {
                options.sixel_colors = { .min = settings.sixel_colors->min, .max = settings.sixel_colors->max };
            }
            return options;
        }

        terminal::CellRect image_viewport(const terminal::Size &size, bool hud, const output::Presenter &presenter)
        {
            return terminal::image_viewport(size, hud ? 1 : 0, presenter.traits().reserved_rows);
        }

        // The load warnings as one message: the first, and how many more there are.
        std::optional<viewer::HudMessage> warnings_message(const Loaded &loaded, const frame::Runtime &runtime)
        {
            const std::array<const std::vector<std::string> *, 3> lists = { &loaded.import_notes.messages(),
                                                                            &loaded.scene.notes, &runtime.notes() };
            size_t count = loaded.import_notes.dropped();
            const std::string *first = nullptr;
            for (const std::vector<std::string> *list : lists)
            {
                count += list->size();
                if (first == nullptr && !list->empty())
                {
                    first = &list->front();
                }
            }
            if (first == nullptr)
            {
                return std::nullopt;
            }
            std::string text = *first;
            if (count > 1)
            {
                text += " (+" + std::to_string(count - 1) + " more)";
            }
            return viewer::HudMessage{ std::move(text), viewer::MessageKind::Warning };
        }

        // The help screen's entries: each bound action with its keys by section, then the keys
        // the bindings cannot change.
        std::vector<ui::HelpEntry> help_entries(const input::Bindings &bindings)
        {
            std::vector<ui::HelpEntry> entries;
            for (const viewer::ActionInfo &action : viewer::ACTIONS)
            {
                const std::optional<input::ActionId> id = bindings.find(action.name);
                if (!id || bindings.bindings(*id).empty())
                {
                    continue;
                }
                std::string keys;
                for (const input::Binding &binding : bindings.bindings(*id))
                {
                    keys += keys.empty() ? "" : ", ";
                    keys += input::describe(binding);
                }
                entries.push_back({ std::string(section_name(action.section)), std::move(keys),
                                    std::string(action.help) });
            }
            const std::string interface_section(section_name(viewer::Section::Interface));
            entries.push_back({ interface_section, "Ctrl+C", "Quit" });
            if constexpr (platform::JOB_CONTROL)
            {
                entries.push_back({ interface_section, "Ctrl+Z", "Suspend to the shell" });
            }
            return entries;
        }

        // Input to viewer state, then a frame, the help screen or the HUD row alone, then a wait
        // until input or the next deadline.
        class Loop
        {
          public:
            Loop(
                const viewer::Settings &settings,
                Loaded &loaded,
                platform::ThreadPool &pool,
                terminal::Session &session,
                output::Presenter &presenter,
                const input::Bindings &bindings,
                viewer::State &state,
                uint64_t auto_budget
            )
                : m_loaded(loaded), m_session(session), m_reader(session.input_reader()),
                  m_mapper(
                      bindings, { .key_releases = session.capabilities().kitty_keyboard, .no_input = !settings.input }
                  ),
                  // Pixel mouse reports reach the pointer conversion only with input on.
                  m_cell_size_used(
                      presenter.traits().needs_cell_size || (session.capabilities().pixel_mouse && settings.input)
                  ),
                  m_presenter(presenter), m_cells(color_mode(settings, session.capabilities())), m_state(state),
                  m_settings(settings), m_runtime(loaded.scene, &pool), m_pacer(settings.max_fps),
                  m_help(help_entries(bindings)),
                  m_supersample{ .asked = settings.supersample, .auto_budget = auto_budget, .note = {} }
            {
                m_mapper.set_first_person(state.first_person());
            }

            // The size and layout the first frame renders at.
            void layout() { layout(m_session.size()); }

            // The first update, before the alternate screen, so its load notes reach stderr.
            [[nodiscard]] const frame::Runtime &prepare()
            {
                update();
                return m_runtime;
            }

            // Runs until quit; the status for a clean exit.
            int run()
            {
                m_need.clear = true;
                m_need.render = true;
                for (;;)
                {
                    const Clock::time_point now = Clock::now();
                    if (!take_input(now) || platform::interrupt_requested())
                    {
                        return 0;
                    }
                    if (platform::suspend_requested())
                    {
                        suspend();
                    }
                    if (!follow_size())
                    {
                        return 0;
                    }
                    if (m_state.expire_messages(now))
                    {
                        m_need.hud = true;
                    }
                    if (m_fps.update(now) && m_state.fps_shown())
                    {
                        m_need.hud = true;
                    }
                    if (!draw(now))
                    {
                        return 0;
                    }
                    wait(deadline());
                }
            }

            // Removes an image that outlives the alternate screen in some terminals, as kitty's.
            void finish()
            {
                m_out.clear();
                m_presenter.withdraw(m_out);
                write();
            }

          private:
            struct Need
            {
                bool render = false;  // a new image
                bool clear = false;   // the whole screen, then everything is drawn again
                bool repaint = false; // the last image again, the terminal lost it
                bool hud = false;
            };

            // Applies waiting input; false on quit.
            bool take_input(Clock::time_point now)
            {
                for (;;)
                {
                    const terminal::InputEvent event = m_reader.poll();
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

            bool handle(const terminal::InputEvent &event, Clock::time_point now)
            {
                if (event.type == terminal::InputEvent::Type::Closed)
                {
                    return false;
                }
                if (event.type == terminal::InputEvent::Type::CellSize)
                {
                    m_session.set_cell_size({ static_cast<uint32_t>(event.x), static_cast<uint32_t>(event.y) });
                    return true;
                }
                if (m_state.help_open() && event.type == terminal::InputEvent::Type::Key &&
                    event.key.key == terminal::keys::ESC && event.key.kind != terminal::KeyKind::Release)
                {
                    apply(m_state.close_help());
                    return true;
                }
                const std::optional<input::Result> result = m_mapper.feed(event, now);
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
                    if (payload == viewer::Payload::Point)
                    {
                        pointer.surface = surface_under(pointer);
                    }
                }
                const viewer::Changes changes = m_state.apply(action, now, pointer);
                m_mapper.set_first_person(m_state.first_person());
                apply(changes);
                return !changes.quit;
            }

            // The surface under the cursor in the frame on screen, if one is shown and was hit.
            [[nodiscard]] std::optional<dvec3> surface_under(const viewer::Pointer &pointer) const
            {
                if (m_image == nullptr || m_render.width == 0)
                {
                    return std::nullopt;
                }
                const auto height = static_cast<double>(m_render.height);
                const double x = std::floor((pointer.x * height) + (static_cast<double>(m_render.width) / 2.0));
                const double y = std::floor((pointer.y * height) + (height / 2.0));
                if (x < 0.0 || y < 0.0 || x >= static_cast<double>(m_render.width) || y >= height)
                {
                    return std::nullopt;
                }
                const float depth = m_loaded.backend->depth_at(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
                return viewer::surface_point(m_desc.view, pointer.x, pointer.y, depth);
            }

            // A new launch camera framing the scene's bounds about the new up axis.
            void reframe()
            {
                viewer::Settings settings = m_settings;
                settings.up = m_state.frame_input().up;
                const prep::WorldBounds bounds = frame::world_bounds(m_loaded.scene, settings.up);
                const double aspect = m_render.height == 0
                                          ? 1.0
                                          : static_cast<double>(m_render.width) / static_cast<double>(m_render.height);
                const auto camera = viewer::launch_camera(settings, m_loaded.scene.metadata, bounds, aspect);
                if (camera)
                {
                    m_state.relaunch(*camera);
                }
            }

            void apply(const viewer::Changes &changes)
            {
                if (changes.reframe)
                {
                    reframe();
                }
                if (changes.viewport)
                {
                    relayout();
                }
                m_need.render = m_need.render || changes.render;
                m_need.hud = m_need.hud || changes.hud;
                if (changes.help)
                {
                    m_need.clear = true;
                    m_need.render = m_need.render || !m_image;
                    m_need.repaint = true;
                }
            }

            // A mouse result in viewport fractions. Reports land in cells or, with pixel mouse
            // reports, in pixels from the text area's top left, 1-based; a report stands for
            // the middle of its cell or pixel. Nothing when the image is empty, or the reports
            // are in pixels and the terminal gave no cell size to place them with.
            [[nodiscard]] std::optional<viewer::Pointer> to_pointer(const input::Result &result) const
            {
                const terminal::CellMetrics cell = m_size.cell;
                if (m_render.height == 0 || (result.pixels && (cell.width == 0 || cell.height == 0)))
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
                const auto height = static_cast<double>(m_render.height);
                viewer::Pointer pointer;
                pointer.dx = along_x(result.dx) / height;
                pointer.dy = along_y(result.dy) / height;
                pointer.x = (along_x(result.x - 0.5) - center_x) / height;
                pointer.y = (along_y(result.y - 0.5) - center_y) / height;
                pointer.steps = result.steps;
                return pointer;
            }

            void suspend()
            {
                m_state.pause_clock();
                // Releases that arrive while suspended are lost.
                m_state.release_all();
                m_session.suspend();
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
                m_render = m_presenter.render_size(m_viewport, m_size.cell);
                if (m_render.width == 0 || m_render.height == 0)
                {
                    m_render = {};
                }
                m_state.set_output_size(m_render.width, m_render.height);
                refit_supersample();
            }

            // Auto's factor follows the size through its sample budget, and any factor can pass the
            // backend's limits at a larger size, so each size chooses it again. A reduction's note
            // shows when it differs from the last one.
            void refit_supersample()
            {
                if (m_render.width == 0)
                {
                    return;
                }
                auto choice = choose_supersample(
                    m_supersample.asked, m_supersample.auto_budget, m_render.width, m_render.height,
                    m_loaded.backend->limits()
                );
                if (!choice)
                {
                    throw std::runtime_error(choice.error());
                }
                m_state.set_supersample(choice->factor);
                if (choice->note && choice->note != m_supersample.note)
                {
                    m_state.queue_message({ *choice->note, viewer::MessageKind::Info }, Clock::now());
                }
                m_supersample.note = std::move(choice->note);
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
                layout(size);
                m_need.clear = true;
                m_need.render = true;
                return true;
            }

            void relayout()
            {
                layout(m_size);
                m_need.clear = true;
                m_need.render = true;
            }

            // One pass of drawing: a frame, the help screen, or the HUD alone. False when the
            // terminal hung up.
            bool draw(Clock::time_point now)
            {
                m_out.clear();
                if (m_need.clear)
                {
                    m_out += terminal::CLEAR_SCREEN;
                    m_presenter.forget();
                }
                if (m_state.help_open())
                {
                    if (!m_need.clear)
                    {
                        return true;
                    }
                    // An image above the text, as kitty's, comes back with the next encode.
                    m_presenter.withdraw(m_out);
                    const ui::CellLayout help = ui::layout_help(m_help, m_size.cols, m_size.rows, 0);
                    m_cells.draw(help, 0, 0, m_out);
                    // A render asked for while the help is open happens when it closes.
                    m_need = { .render = m_need.render };
                    return write();
                }
                const bool due = m_state.continuous() && now >= m_pacer.next_start();
                if (m_need.render || due)
                {
                    render(now);
                }
                if (m_need.repaint || m_need.render || due)
                {
                    if (m_image)
                    {
                        m_presenter.encode(*m_image, m_viewport, m_size.cell, m_out);
                    }
                    else
                    {
                        // The viewport is empty: the terminal has no rows left for the image.
                        m_presenter.withdraw(m_out);
                    }
                    m_need.hud = true;
                }
                if (m_need.hud)
                {
                    draw_hud();
                }
                m_need = {};
                return write();
            }

            void render(Clock::time_point now)
            {
                m_state.start_frame(now);
                if (m_render.width == 0)
                {
                    m_image = nullptr;
                    return;
                }
                m_fps.frame(now);
                m_pacer.started(now);
                update();
                m_image = &m_loaded.backend->render(m_desc);
            }

            // The frame description for the state's input; a scene camera's pose goes back to
            // the state, which a camera action starts a free orbit from.
            void update()
            {
                m_runtime.update(m_state.frame_input(), m_desc);
                if (m_state.frame_input().scene_camera != scene::NONE)
                {
                    const frame::View &view = m_desc.view;
                    // inverse_view's columns are the camera's axes in world space.
                    const auto axis = [&view](size_t column)
                    {
                        const auto at = [&](size_t row)
                        { return static_cast<double>(view.inverse_view.m[column][row]); };
                        return dvec3{ at(0), at(1), at(2) };
                    };
                    m_state.set_scene_pose({ .eye = view.eye, .back = axis(2), .up = axis(1) });
                }
            }

            void draw_hud()
            {
                if (!m_state.hud_visible() || m_size.rows == 0)
                {
                    return;
                }
                const std::vector<ui::Field> fields = viewer::hud_fields(m_state.hud(m_fps.value()));
                m_cells.draw(ui::layout_hud(fields, m_size.cols), 0, m_size.rows - 1, m_out);
            }

            bool write() { return m_out.empty() || written(m_session.write(m_out)); }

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
                    return true;
                case terminal::WriteResult::Closed:
                    break;
                }
                return false;
            }

            // The earliest of the next message expiry, fps update and continuous frame.
            [[nodiscard]] std::optional<Clock::time_point> deadline() const
            {
                std::optional<Clock::time_point> next = m_state.message_deadline();
                const auto earlier = [&next](Clock::time_point at) { next = next ? std::min(*next, at) : at; };
                if (m_state.fps_shown())
                {
                    if (const std::optional<Clock::time_point> fps = m_fps.deadline())
                    {
                        earlier(*fps);
                    }
                }
                if (m_state.continuous() && !m_state.help_open())
                {
                    earlier(m_pacer.next_start());
                }
                return next;
            }

            // Input, a resize and control requests end the wait; the next pass reads what changed.
            void wait(std::optional<Clock::time_point> until) const { m_reader.wait(until); }

            Loaded &m_loaded;
            terminal::Session &m_session;
            terminal::InputReader m_reader;
            input::Mapper m_mapper;
            bool m_cell_size_used; // the presenter or the pointer conversion reads the cell size
            output::Presenter &m_presenter;
            ui::TerminalCells m_cells;
            viewer::State &m_state;
            const viewer::Settings &m_settings;
            frame::Runtime m_runtime;
            frame::FrameDesc m_desc;
            FpsCounter m_fps;
            FramePacer m_pacer;
            std::vector<ui::HelpEntry> m_help;

            terminal::Size m_size;
            terminal::CellRect m_viewport;
            output::PixelSize m_render;
            // The last rendered image, valid until the next render; null before the first.
            const render::Image *m_image = nullptr;
            std::string m_out;
            Need m_need;
            struct
            {
                std::optional<uint32_t> asked;   // --supersample, unset for auto
                uint64_t auto_budget = 0;        // samples per frame --supersample auto may render
                std::optional<std::string> note; // the last reduction's
            } m_supersample;
        };

        int fail(const std::string &message)
        {
            std::fprintf(stderr, "rasterminal: %s\n", message.c_str());
            return 1;
        }

        // The terminal part of startup and the loop; the session is gone when this returns.
        int run_session(
            const viewer::Settings &settings,
            const std::string &file,
            Loaded &loaded,
            const frame::Look &first_look,
            platform::ThreadPool &pool,
            const input::Bindings &bindings
        )
        {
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
            const output::Protocol chosen = protocol(settings.graphics, caps, size.cell);
            const std::unique_ptr<output::Presenter> presenter =
                output::make_presenter(chosen, caps, presenter_options(settings, caps), &pool);
            const output::Traits traits = presenter->traits();
            if (traits.needs_cell_size && (size.cell.width == 0 || size.cell.height == 0))
            {
                return fail(
                    "--graphics " + std::string(output::protocol_name(chosen)) +
                    ": the terminal does not report its cell size in pixels"
                );
            }

            const ColorMode color = presenter_options(settings, caps).color;
            const uint64_t auto_budget = sample_budget(chosen, loaded.backend->info());
            // The launch camera needs an aspect before the loop knows its first size.
            const output::PixelSize pixels =
                presenter->render_size(image_viewport(size, settings.hud, *presenter), size.cell);
            auto launched = launch(
                settings, loaded, first_look, auto_budget, std::max(pixels.width, 1U), std::max(pixels.height, 1U),
                stderr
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
            Loop loop(settings, loaded, pool, *session, *presenter, bindings, state, auto_budget);
            std::string error;
            try
            {
                loop.layout();
                const frame::Runtime &runtime = loop.prepare();
                print_notes(runtime.notes(), stderr);
                const Clock::time_point now = Clock::now();
                if (loaded.fallback)
                {
                    state.queue_message({ "CPU backend: " + *loaded.fallback, viewer::MessageKind::Warning }, now);
                }
                if (std::optional<viewer::HudMessage> warnings = warnings_message(loaded, runtime))
                {
                    state.queue_message(std::move(*warnings), now);
                }
                session->set_title(platform::path_utf8(platform::utf8_path(file).filename()));
                // Mouse reporting stays on with --no-input, so the wheel does not scroll the
                // terminal or turn into arrow keys.
                session->enter(true);
                const int status = loop.run();
                loop.finish();
                return status;
            }
            catch (const render::DeviceLost &e)
            {
                // TODO(7.1): reload into a new device, or the CPU backend after a second loss.
                error = std::string("the GPU device was lost: ") + e.what();
            }
            catch (const std::exception &e)
            {
                error = e.what();
            }
            loop.finish();
            session.reset();
            return fail(error);
        }
    } // namespace

    platform::Expected<input::Bindings, std::string> make_bindings(const viewer::Config &config)
    {
        input::Bindings bindings;
        for (const viewer::ActionInfo &action : viewer::ACTIONS)
        {
            const input::Layer layer =
                action.section == viewer::Section::FirstPerson ? input::Layer::FirstPerson : input::Layer::Orbit;
            bindings.add(action.name, action_kind(action.payload), layer);
        }
        std::vector<input::ConfigLine> lines;
        lines.reserve(config.bindings.size());
        std::ranges::transform(
            config.bindings, std::back_inserter(lines),
            [&config](const viewer::KeyBinding &binding)
            {
                return input::ConfigLine{ .action = std::string(viewer::info(binding.action).name),
                                          .key = binding.key,
                                          .file = config.file,
                                          .line = static_cast<int>(binding.line) };
            }
        );
        if (std::optional<std::string> error = bindings.apply(lines))
        {
            return platform::Unexpected{ std::move(*error) };
        }
        return bindings;
    }

    int run_interactive(const viewer::Settings &settings, const std::string &file, const input::Bindings &bindings)
    {
        platform::ThreadPool pool(thread_count(settings));
        // The presenter's defaults replace these once the session picks it.
        const frame::Look first_look = viewer::launch_look(settings, viewer::KITTY_DEFAULTS);
        ProgressLine line(stderr, platform::is_tty(2));
        auto loaded = start(settings, file, first_look, pool, line);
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
            status = run_session(settings, file, **loaded, first_look, pool, bindings);
        }
        return platform::finish_termination(status);
    }
} // namespace app
