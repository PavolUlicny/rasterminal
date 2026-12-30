#include "src/viewer/hud_content.h"

#include "src/frame/look.h"
#include "src/ui/text.h"
#include "src/ui/cells.h"
#include "src/ui/hud.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace viewer
{
    namespace
    {
        // Higher stays longer as the bar narrows. Tags take TAG_PRIORITY down, one per tag.
        constexpr uint32_t FPS_PRIORITY = 110;
        constexpr uint32_t LOADING_PRIORITY = 105;
        constexpr uint32_t MESSAGE_PRIORITY = 100;
        constexpr uint32_t FIRST_PERSON_PRIORITY = 90;
        constexpr uint32_t ANIMATION_PRIORITY = 80;
        constexpr uint32_t CAMERA_PRIORITY = 70;
        constexpr uint32_t VARIANT_PRIORITY = 60;
        constexpr uint32_t INSPECTION_PRIORITY = 50;
        constexpr uint32_t STYLE_PRIORITY = 40;
        // The help hint outranks the tags: it is how people find the keys.
        constexpr uint32_t HELP_PRIORITY = 39;
        constexpr uint32_t TAG_PRIORITY = 38;

        // to_chars ignores the locale. A negative zero prints as zero.
        std::string number(double value, std::chars_format format, int precision)
        {
            std::array<char, 64> buffer{};
            const auto [end, error] =
                std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, format, precision);
            if (error != std::errc{})
            {
                return "?";
            }
            std::string out(buffer.data(), end);
            if (out == "-0" || out == "-0.0")
            {
                out.erase(0, 1);
            }
            return out;
        }

        // Three significant digits at most, trailing zeros dropped.
        std::string factor(double value)
        {
            return number(value, std::chars_format::general, 3);
        }

        std::string tenths(double value)
        {
            return number(value, std::chars_format::fixed, 1);
        }

        // One decimal below 10 fps. The test is on the rounded text, so 9.96 shows as 10.
        std::string frame_rate(double fps)
        {
            std::string out = tenths(fps);
            if (out.size() != 3 || out[1] != '.')
            {
                out = number(fps, std::chars_format::fixed, 0);
            }
            return out;
        }

        ui::Role message_role(MessageKind kind)
        {
            switch (kind)
            {
            case MessageKind::Info:
                return ui::Role::Normal;
            case MessageKind::Warning:
                return ui::Role::Warning;
            case MessageKind::Error:
                return ui::Role::Error;
            }
            return ui::Role::Normal;
        }

        ui::Field animation_field(const HudAnimation &animation)
        {
            const std::string mark = animation.playing ? ">" : "||";
            const std::string name =
                animation.name.empty() ? '#' + std::to_string(animation.index) : sanitize_controls(animation.name);
            const std::string time = tenths(animation.time);
            std::string text = mark + ' ' + name + ' ' + time + '/' + tenths(animation.duration) + 's';
            const std::string speed = factor(animation.speed);
            if (speed != "1")
            {
                text += ' ' + speed + 'x';
            }
            return { text, mark + ' ' + time + 's', ANIMATION_PRIORITY, 10, ui::Role::Normal, ui::Column::Left };
        }

        // `Cam <name>` and the like, shortened to the label alone.
        ui::Field named_field(std::string_view label, const std::string &name, uint32_t priority)
        {
            std::string text(label);
            std::string short_text(label);
            if (name.empty())
            {
                short_text.clear();
            }
            else
            {
                text += ' ' + sanitize_controls(name);
            }
            return { text, short_text, priority, 8, ui::Role::Normal, ui::Column::Left };
        }

        ui::Field inspection_field(frame::Inspect inspect)
        {
            std::string_view text;
            std::string_view short_text;
            switch (inspect)
            {
            case frame::Inspect::None:
                break;
            case frame::Inspect::BaseColor:
                text = "Base color";
                short_text = "Base";
                break;
            case frame::Inspect::Normals:
                text = "Normals";
                short_text = "Norm";
                break;
            case frame::Inspect::UvChecker:
                text = "UV checker";
                short_text = "UV";
                break;
            }
            return { std::string(text), std::string(short_text), INSPECTION_PRIORITY, 0,
                     ui::Role::Accent,  ui::Column::Left };
        }

        ui::Field style_field(frame::Style style)
        {
            std::string_view text;
            std::string_view short_text;
            switch (style)
            {
            case frame::Style::Pbr:
                text = "PBR";
                break;
            case frame::Style::Solid:
                text = "Solid";
                break;
            case frame::Style::Unlit:
                text = "Unlit";
                break;
            case frame::Style::Wireframe:
                text = "Wireframe";
                short_text = "Wire";
                break;
            }
            return {
                std::string(text), std::string(short_text), STYLE_PRIORITY, 0, ui::Role::Accent, ui::Column::Left
            };
        }
    } // namespace

    std::vector<ui::Field> hud_fields(const HudState &state)
    {
        std::vector<ui::Field> fields;
        if (state.loading)
        {
            fields.push_back({ sanitize_controls(*state.loading), "Loading", LOADING_PRIORITY, 8, ui::Role::Dim,
                               ui::Column::Left });
        }
        if (state.message)
        {
            fields.push_back({ sanitize_controls(state.message->text),
                               {},
                               MESSAGE_PRIORITY,
                               8,
                               message_role(state.message->kind),
                               ui::Column::Left });
        }
        if (state.first_person_speed)
        {
            fields.push_back({ "Walk " + factor(*state.first_person_speed) + 'x', "Walk", FIRST_PERSON_PRIORITY, 0,
                               ui::Role::Accent, ui::Column::Left });
        }
        if (state.animation)
        {
            fields.push_back(animation_field(*state.animation));
        }
        else if (state.unshown_animations)
        {
            const size_t count = *state.unshown_animations;
            std::string text = std::to_string(count) + (count == 1 ? " animation" : " animations");
            std::string short_text;
            if (!state.play_key.empty())
            {
                short_text = text;
                text += ", " + state.play_key + " plays";
            }
            fields.push_back({ std::move(text), std::move(short_text), ANIMATION_PRIORITY, 10, ui::Role::Normal,
                               ui::Column::Left });
        }
        if (state.scene_camera)
        {
            fields.push_back(named_field("Cam", *state.scene_camera, CAMERA_PRIORITY));
        }
        if (state.variant)
        {
            fields.push_back(named_field("Var", *state.variant, VARIANT_PRIORITY));
        }
        const frame::Look &look = state.look;
        if (look.inspect != frame::Inspect::None)
        {
            fields.push_back(inspection_field(look.inspect));
        }
        fields.push_back(style_field(look.style));

        // Tags name what is on, not what differs from a default: defaults depend on flags and
        // measured values, and the same state should read the same.
        struct Tag
        {
            bool on;
            std::string_view text;
            std::string_view short_text;
        };
        const std::array<Tag, 10> tags = { {
            { state.orthographic, "Ortho" },
            { look.flat_shading, "Flat" },
            { look.edges, "Edges" },
            { look.back_faces == frame::BackFaces::Shown, "Backs" },
            { look.back_faces == frame::BackFaces::Highlighted, "Back tint" },
            { !look.textures, "No tex" },
            { look.shadows, "Shadows" },
            { look.ground, "Ground" },
            { look.ao, "AO" },
            { state.headlight, state.headlight_automatic ? "Headlight (no other light)" : "Headlight",
              state.headlight_automatic ? "Headlight" : "" },
        } };
        for (size_t i = 0; i < tags.size(); ++i)
        {
            if (tags[i].on)
            {
                fields.push_back({ std::string(tags[i].text), std::string(tags[i].short_text),
                                   TAG_PRIORITY - static_cast<uint32_t>(i), 0, ui::Role::Normal, ui::Column::Left });
            }
        }

        if (!state.help_key.empty())
        {
            fields.push_back({ state.help_key + " help", state.help_key, HELP_PRIORITY, 0, ui::Role::Dim,
                               ui::Column::Right });
        }
        if (state.fps)
        {
            const std::string rate = frame_rate(*state.fps);
            std::string text = rate + " fps";
            if (state.motion_quality)
            {
                text += ' ' + std::to_string(*state.motion_quality) + '%';
            }
            fields.push_back({ std::move(text), rate, FPS_PRIORITY, 0, ui::Role::Dim, ui::Column::Right });
        }
        return fields;
    }
} // namespace viewer
