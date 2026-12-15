#include "tests/test.h"
#include "src/frame/look.h"
#include "src/ui/cells.h"
#include "src/ui/hud.h"
#include "src/viewer/hud_content.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace
{
    void expect_text(const std::string &actual, const std::string &expected)
    {
        if (actual != expected)
        {
            ASSERT_FAIL("got [" + actual + "], expected [" + expected + "]");
        }
    }

    std::vector<std::string> texts(const viewer::HudState &state)
    {
        std::vector<std::string> out;
        for (const ui::Field &field : viewer::hud_fields(state))
        {
            out.push_back(field.text);
        }
        return out;
    }

    void expect_texts(const viewer::HudState &state, const std::vector<std::string> &expected)
    {
        const std::vector<std::string> actual = texts(state);
        std::string joined;
        for (const std::string &text : actual)
        {
            joined += '[' + text + ']';
        }
        std::string wanted;
        for (const std::string &text : expected)
        {
            wanted += '[' + text + ']';
        }
        expect_text(joined, wanted);
    }

    // The field whose full text is `text`; fails when there is none.
    ui::Field find(const viewer::HudState &state, const std::string &text)
    {
        for (const ui::Field &field : viewer::hud_fields(state))
        {
            if (field.text == text)
            {
                return field;
            }
        }
        ASSERT_FAIL("no field [" + text + "]");
    }

    void expect_field(
        const ui::Field &field,
        const std::string &short_text,
        uint32_t priority,
        uint32_t min_width,
        ui::Role role,
        ui::Column column = ui::Column::Left
    )
    {
        expect_text(field.short_text, short_text);
        ASSERT_EQ(field.priority, priority);
        ASSERT_EQ(field.min_width, min_width);
        ASSERT_TRUE(field.role == role);
        ASSERT_TRUE(field.column == column);
    }
} // namespace

TEST(viewer_hud_content, default_state_shows_the_style_and_the_help_hint)
{
    const viewer::HudState state;
    expect_texts(state, { "PBR", "? help" });
    expect_field(find(state, "PBR"), "", 40, 0, ui::Role::Accent);
    expect_field(find(state, "? help"), "?", 39, 0, ui::Role::Dim, ui::Column::Right);
}

// The hint names the key bound to help; with --no-input or no key bound the bar does not offer it.
TEST(viewer_hud_content, the_help_hint_names_its_key)
{
    viewer::HudState state;
    state.help_key = "F1";
    expect_field(find(state, "F1 help"), "F1", 39, 0, ui::Role::Dim, ui::Column::Right);
    state.help_key.clear();
    expect_texts(state, { "PBR" });
}

TEST(viewer_hud_content, every_field_in_bar_order)
{
    viewer::HudState state;
    state.message = viewer::HudMessage{ "Saved shot.png" };
    state.first_person_speed = 1.5;
    state.animation = viewer::HudAnimation{ "run", 0, true, 1.2, 3.4, 1.0 };
    state.scene_camera = "Lobby";
    state.variant = "Red";
    state.look.inspect = frame::Inspect::BaseColor;
    state.look.style = frame::Style::Wireframe;
    state.orthographic = true;
    state.look.flat_shading = true;
    state.look.edges = true;
    state.look.back_faces = frame::BackFaces::Shown;
    state.look.textures = false;
    state.look.shadows = true;
    state.look.ground = true;
    state.look.ao = true;
    state.headlight = true;
    state.fps = 60.0;
    expect_texts(
        state,
        { "Saved shot.png", "Walk 1.5x", "> run 1.2/3.4s", "Cam Lobby", "Var Red", "Base color", "Wireframe", "Ortho",
          "Flat", "Edges", "Backs", "No tex", "Shadows", "Ground", "AO", "Headlight", "? help", "60 fps" }
    );

    expect_field(find(state, "Saved shot.png"), "", 100, 8, ui::Role::Normal);
    expect_field(find(state, "Walk 1.5x"), "Walk", 90, 0, ui::Role::Accent);
    expect_field(find(state, "> run 1.2/3.4s"), "> 1.2s", 80, 10, ui::Role::Normal);
    expect_field(find(state, "Cam Lobby"), "Cam", 70, 8, ui::Role::Normal);
    expect_field(find(state, "Var Red"), "Var", 60, 8, ui::Role::Normal);
    expect_field(find(state, "Base color"), "Base", 50, 0, ui::Role::Accent);
    expect_field(find(state, "Wireframe"), "Wire", 40, 0, ui::Role::Accent);
    expect_field(find(state, "Ortho"), "", 38, 0, ui::Role::Normal);
    expect_field(find(state, "Flat"), "", 37, 0, ui::Role::Normal);
    expect_field(find(state, "Edges"), "", 36, 0, ui::Role::Normal);
    expect_field(find(state, "Backs"), "", 35, 0, ui::Role::Normal);
    expect_field(find(state, "No tex"), "", 33, 0, ui::Role::Normal);
    expect_field(find(state, "Shadows"), "", 32, 0, ui::Role::Normal);
    expect_field(find(state, "Ground"), "", 31, 0, ui::Role::Normal);
    expect_field(find(state, "AO"), "", 30, 0, ui::Role::Normal);
    expect_field(find(state, "Headlight"), "", 29, 0, ui::Role::Normal);
    expect_field(find(state, "60 fps"), "60", 110, 0, ui::Role::Dim, ui::Column::Right);

    state.look.back_faces = frame::BackFaces::Highlighted;
    expect_field(find(state, "Back tint"), "", 34, 0, ui::Role::Normal);

    // The automatic headlight names why it is on, and shortens to the plain tag.
    state.headlight_automatic = true;
    expect_field(find(state, "Headlight (no other light)"), "Headlight", 29, 0, ui::Role::Normal);
}

TEST(viewer_hud_content, message_kinds_set_the_role)
{
    viewer::HudState state;
    state.message = viewer::HudMessage{ "GPU unavailable", viewer::MessageKind::Warning };
    ASSERT_TRUE(find(state, "GPU unavailable").role == ui::Role::Warning);
    state.message = viewer::HudMessage{ "Reload failed", viewer::MessageKind::Error };
    ASSERT_TRUE(find(state, "Reload failed").role == ui::Role::Error);
}

TEST(viewer_hud_content, inspections_and_styles)
{
    viewer::HudState state;
    state.look.inspect = frame::Inspect::Normals;
    expect_field(find(state, "Normals"), "Norm", 50, 0, ui::Role::Accent);
    state.look.inspect = frame::Inspect::UvChecker;
    expect_field(find(state, "UV checker"), "UV", 50, 0, ui::Role::Accent);

    state.look.style = frame::Style::Solid;
    expect_field(find(state, "Solid"), "", 40, 0, ui::Role::Accent);
    state.look.style = frame::Style::Unlit;
    expect_field(find(state, "Unlit"), "", 40, 0, ui::Role::Accent);
}

TEST(viewer_hud_content, animation_spellings)
{
    viewer::HudState state;
    state.animation = viewer::HudAnimation{ "run", 0, false, 1.2, 3.4, 0.5 };
    expect_field(find(state, "|| run 1.2/3.4s 0.5x"), "|| 1.2s", 80, 10, ui::Role::Normal);
    state.animation = viewer::HudAnimation{ "", 3, true, 0.0, 2.0, 2.0 };
    expect_field(find(state, "> #3 0.0/2.0s 2x"), "> 0.0s", 80, 10, ui::Role::Normal);
    state.animation = viewer::HudAnimation{ "walk", 1, true, 0.25, 1.0, -1.0 };
    find(state, "> walk 0.2/1.0s -1x");
    state.animation->speed = 0.25;
    find(state, "> walk 0.2/1.0s 0.25x");
}

// With no animation shown the bar counts them; the key hint goes with the keys.
TEST(viewer_hud_content, unshown_animations_are_counted)
{
    viewer::HudState state;
    state.unshown_animations = 3;
    expect_field(find(state, "3 animations, Space plays"), "3 animations", 80, 10, ui::Role::Normal);
    state.play_key = "p";
    find(state, "3 animations, p plays");
    state.unshown_animations = 1;
    state.play_key.clear();
    expect_field(find(state, "1 animation"), "", 80, 10, ui::Role::Normal);
}

// Up to three significant digits without trailing zeros; one decimal below 10 fps.
TEST(viewer_hud_content, number_formatting)
{
    viewer::HudState state;
    state.first_person_speed = 2.0;
    find(state, "Walk 2x");
    state.first_person_speed = 0.25;
    find(state, "Walk 0.25x");
    state.first_person_speed = 1.0 / 3.0;
    find(state, "Walk 0.333x");
    state.first_person_speed = -1.0;
    find(state, "Walk -1x");

    state.fps = 7.5;
    expect_field(find(state, "7.5 fps"), "7.5", 110, 0, ui::Role::Dim, ui::Column::Right);
    state.fps = 60.0;
    find(state, "60 fps");
    state.fps = 9.96;
    find(state, "10 fps");
    state.fps = 143.6;
    find(state, "144 fps");
}

TEST(viewer_hud_content, names_and_messages_are_sanitized)
{
    viewer::HudState state;
    state.scene_camera = "a\nb\033[31m";
    state.variant = std::string("x\0y", 3);
    state.message = viewer::HudMessage{ "bad\033]0;title\007" };
    state.animation = viewer::HudAnimation{ "r\tun", 0, true, 0.0, 1.0, 1.0 };
    expect_texts(state, { "bad?]0;title?", "> r?un 0.0/1.0s", "Cam a?b?[31m", "Var x?y", "PBR", "? help" });
}

TEST(viewer_hud_content, an_empty_camera_name_has_no_short_form)
{
    viewer::HudState state;
    state.scene_camera = "";
    expect_field(find(state, "Cam"), "", 70, 8, ui::Role::Normal);
}
