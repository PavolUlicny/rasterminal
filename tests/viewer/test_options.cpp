#include "tests/test.h"
#include "src/app/terminal/help.h"
#include "src/viewer/actions.h"
#include "src/viewer/options.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    bool is_kebab_case(std::string_view text)
    {
        if (text.empty() || text.front() == '-' || text.back() == '-' || text.find("--") != std::string_view::npos)
        {
            return false;
        }
        return std::ranges::all_of(
            text, [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-'; }
        );
    }

    bool is_ascii(std::string_view text)
    {
        return std::ranges::all_of(
            text, [](char c) { return static_cast<unsigned char>(c) <= 0x7e && (c >= 0x20 || c == '\n'); }
        );
    }

    std::vector<std::string_view> lines_of(std::string_view text)
    {
        std::vector<std::string_view> lines;
        size_t start = 0;
        while (start < text.size())
        {
            size_t end = text.find('\n', start);
            if (end == std::string_view::npos)
            {
                end = text.size();
            }
            lines.push_back(text.substr(start, end - start));
            start = end + 1;
        }
        return lines;
    }
} // namespace

TEST(viewer_options, table_lists_options_md_in_order)
{
    // Every option in --help order, written down separately from the table in
    // src/viewer/options.cpp, so an option added, dropped or moved by mistake shows here.
    const std::array<std::string_view, 79> expected = {
        // Files and modes
        "output", "output-fps", "size", "info", "formats", "screenshot-file", "screenshot-size", "up", "watch",
        "config", "no-config", "input", "threads", "help", "version",
        // Rendering backend and terminal output
        "backend", "gpu", "graphics", "color", "sixel-colors", "max-fps", "hud", "show-fps", "fxaa", "supersample",
        "transparent-background",
        // Look
        "style", "solid-lighting", "solid-color", "inspect", "flat-shading", "edges", "edge-color", "cull",
        "backface-highlight", "textures", "smooth-angle", "point-size", "point-shape", "line-width", "variant",
        // Lighting
        "environment", "environment-intensity", "environment-rotation", "scene-lights", "headlight", "shadows",
        "ground", "ao", "exposure", "tone-mapping", "background", "background-color",
        // Camera
        "camera", "view", "yaw", "pitch", "zoom", "camera-position", "camera-target", "camera-up", "projection", "fov",
        "first-person", "first-person-speed", "spin", "spin-speed", "spin-direction",
        // Animation
        "animation", "play", "animation-speed", "animation-time",
        // Developer
        "bench", "bench-size", "bench-warmup", "bench-graphics", "bench-json", "gpu-validation", "max-anisotropy"
    };
    const auto table = viewer::options();
    ASSERT_EQ(table.size(), expected.size());
    std::set<std::string_view> seen;
    for (size_t i = 0; i < table.size(); ++i)
    {
        if (table[i].name != expected[i])
        {
            ASSERT_FAIL("entry " + std::to_string(i) + " is " + std::string(table[i].name));
        }
        ASSERT_TRUE(seen.insert(table[i].name).second);
        ASSERT_TRUE(viewer::find_option(table[i].name) == &table[i]);
    }
}

TEST(viewer_options, short_names_are_exactly_h_v_o_j)
{
    std::string shorts;
    for (const viewer::OptionInfo &option : viewer::options())
    {
        if (option.short_name != 0)
        {
            shorts += option.short_name;
        }
    }
    ASSERT_TRUE(shorts == "ojhV");
    ASSERT_TRUE(viewer::find_short_option('h')->option == viewer::Option::Help);
    ASSERT_TRUE(viewer::find_short_option('V')->option == viewer::Option::Version);
    ASSERT_TRUE(viewer::find_short_option('o')->option == viewer::Option::Output);
    ASSERT_TRUE(viewer::find_short_option('j')->option == viewer::Option::Threads);
    ASSERT_TRUE(viewer::find_short_option('v') == nullptr);
    ASSERT_TRUE(viewer::find_short_option(0) == nullptr);
}

TEST(viewer_options, lookup_is_exact)
{
    ASSERT_TRUE(viewer::find_option("sty") == nullptr);
    ASSERT_TRUE(viewer::find_option("Style") == nullptr);
    ASSERT_TRUE(viewer::find_option("--style") == nullptr);
    ASSERT_TRUE(viewer::find_option("no-watch") == nullptr);
    ASSERT_TRUE(viewer::find_option("") == nullptr);
    ASSERT_TRUE(viewer::find_option("no-config")->option == viewer::Option::NoConfig);
}

TEST(viewer_options, entries_follow_the_naming_rules)
{
    for (const viewer::OptionInfo &option : viewer::options())
    {
        const std::string name(option.name);
        if (!is_kebab_case(option.name))
        {
            ASSERT_FAIL(name + " is not kebab-case");
        }
        if (option.help.empty() || !is_ascii(option.help) || !is_ascii(option.default_text))
        {
            ASSERT_FAIL(name + " needs plain ASCII help text");
        }
        const bool takes_value = option.kind != viewer::ValueKind::Switch && option.kind != viewer::ValueKind::Command;
        if (takes_value == option.value_name.empty())
        {
            ASSERT_FAIL(name + ": a value name goes with a value");
        }
        if (option.kind == viewer::ValueKind::Word && option.words.size() < 2)
        {
            ASSERT_FAIL(name + " offers fewer than two words");
        }
        for (const std::string_view word : option.words)
        {
            // --up's words are signed axes, spelled with the sign.
            const bool valid = option.option == viewer::Option::Up
                                   ? word.size() == 2 && (word[0] == '+' || word[0] == '-') &&
                                         std::string_view("xyz").find(word[1]) != std::string_view::npos
                                   : is_kebab_case(word);
            if (!valid)
            {
                ASSERT_FAIL(name + " has the word '" + std::string(word) + "'");
            }
        }
    }
}

TEST(viewer_options, only_commands_config_and_modes_stay_out_of_the_config_file)
{
    std::set<std::string_view> outside;
    for (const viewer::OptionInfo &option : viewer::options())
    {
        if (!option.config)
        {
            outside.insert(option.name);
        }
        if (option.kind == viewer::ValueKind::Command)
        {
            ASSERT_FALSE(option.config);
        }
    }
    const std::set<std::string_view> expected = { "help",   "version",   "formats", "info",
                                                  "config", "no-config", "output",  "bench" };
    ASSERT_TRUE(outside == expected);
}

TEST(viewer_options, sections_are_contiguous_and_in_order)
{
    const auto table = viewer::options();
    for (size_t i = 1; i < table.size(); ++i)
    {
        ASSERT_TRUE(table[i - 1].section <= table[i].section);
    }
    ASSERT_TRUE(table.front().section == viewer::OptionSection::Files);
    ASSERT_TRUE(table.back().section == viewer::OptionSection::Developer);
}

TEST(help, lists_every_option_by_section_within_80_columns)
{
    const std::string text = app::help_text();
    ASSERT_TRUE(is_ascii(text));
    for (const std::string_view line : lines_of(text))
    {
        if (line.size() > 80 || (!line.empty() && line.back() == ' '))
        {
            ASSERT_FAIL("line '" + std::string(line) + "'");
        }
    }
    for (const viewer::OptionInfo &option : viewer::options())
    {
        std::string flag = option.kind == viewer::ValueKind::Switch ? "--[no-]" : "--";
        flag += option.name;
        if (text.find(flag + " ") == std::string::npos && text.find(flag + "\n") == std::string::npos)
        {
            ASSERT_FAIL("missing " + flag);
        }
    }
    const std::array<std::string_view, 7> headings = { "\nFiles and modes:\n",
                                                       "\nRendering backend and terminal output:\n",
                                                       "\nLook:\n",
                                                       "\nLighting:\n",
                                                       "\nCamera:\n",
                                                       "\nAnimation:\n",
                                                       "\nDeveloper options:\n" };
    size_t previous = 0;
    for (const std::string_view heading : headings)
    {
        const size_t at = text.find(heading);
        ASSERT_TRUE(at != std::string::npos && at > previous);
        previous = at;
    }
    ASSERT_TRUE(text.find("\n  -j, --threads N ") != std::string::npos);
    // Wrapping may break the line anywhere, so compare with the whitespace collapsed.
    std::string flat;
    for (const char c : text)
    {
        const bool space = c == ' ' || c == '\n';
        if (!space || (!flat.empty() && flat.back() != ' '))
        {
            flat += space ? ' ' : c;
        }
    }
    ASSERT_TRUE(
        flat.find("How surfaces are drawn. Values: pbr, solid, unlit, wireframe. Default: pbr.") != std::string::npos
    );
    // The keys follow the options, each action with its default keys and the name a config line
    // rebinds it by.
    const size_t keys = flat.find(" Keys (key.<action> lines in the config file rebind them): ");
    ASSERT_TRUE(keys != std::string::npos && keys > flat.find("Developer options:"));
    for (const viewer::ActionInfo &action : viewer::ACTIONS)
    {
        if (flat.find("Action: " + std::string(action.name) + '.', keys) == std::string::npos)
        {
            ASSERT_FAIL(std::string(action.name) + " is not listed");
        }
    }
    ASSERT_TRUE(flat.find(" Ctrl+P Save a screenshot") != std::string::npos);
}

// The OPTIONS and KEYS sections of the man page come from the tables. When they differ, the test
// writes the page with the block regenerated, ready to copy over man/rasterminal.1.
TEST(help, man_page_matches_the_tables)
{
    std::ifstream in("man/rasterminal.1", std::ios::binary);
    ASSERT_TRUE(in.good());
    const std::string page{ std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
    const std::string begin = ".\\\" generated: begin\n";
    const std::string end = ".\\\" generated: end\n";
    const size_t first = page.find(begin);
    const size_t last = page.find(end);
    ASSERT_TRUE(first != std::string::npos && last != std::string::npos && first < last);
    const size_t start = first + begin.size();
    const std::string block = app::man_reference();
    if (page.compare(start, last - start, block) != 0)
    {
        // The run removes its own temporary directory at the end, so the page goes beside it.
        const std::filesystem::path fresh =
            std::filesystem::canonical(std::filesystem::temp_directory_path() / "..") / "rasterminal.1";
        std::ofstream out(fresh, std::ios::binary);
        out << page.substr(0, start) << block << page.substr(last);
        out.close();
        ASSERT_FAIL(
            "man/rasterminal.1 differs from the option and key tables; the regenerated page is " + fresh.string()
        );
    }
}
