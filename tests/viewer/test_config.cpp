#include "tests/loader_util.h"
#include "tests/test.h"
#include "src/platform/expected.h"
#include "src/viewer/actions.h"
#include "src/viewer/command_line.h"
#include "src/viewer/config.h"
#include "src/viewer/settings.h"

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    // ASSERT_EQ prints through std::to_string, which takes no strings.
    void expect_text(const std::string &actual, const std::string &expected)
    {
        if (actual != expected)
        {
            ASSERT_FAIL("got:\n" + actual + "\nexpected:\n" + expected);
        }
    }

    viewer::Config config_of(std::string_view text)
    {
        auto config = viewer::read_config(text, "test.conf");
        if (!config)
        {
            ASSERT_FAIL("unexpected error: " + config.error());
        }
        return std::move(config).value();
    }

    void expect_config_error(std::string_view text, std::string_view expected)
    {
        auto config = viewer::read_config(text, "test.conf");
        if (config)
        {
            ASSERT_FAIL("no error, expected '" + std::string(expected) + "'");
        }
        expect_text(config.error(), std::string(expected));
    }

    viewer::CommandLine line_of(std::initializer_list<std::string_view> args)
    {
        const std::vector<std::string_view> list(args);
        auto line = viewer::read_command_line(list);
        if (!line)
        {
            ASSERT_FAIL("unexpected error: " + line.error());
        }
        return std::move(line).value();
    }

    viewer::Settings settings_of(std::string_view text, std::initializer_list<std::string_view> args = {})
    {
        auto settings = viewer::resolve_settings(config_of(text), line_of(args));
        if (!settings)
        {
            ASSERT_FAIL("unexpected error: " + settings.error());
        }
        return std::move(settings).value();
    }

    std::string resolve_error(std::string_view text)
    {
        auto settings = viewer::resolve_settings(config_of(text), line_of({}));
        if (settings)
        {
            ASSERT_FAIL("no error");
        }
        return settings.error();
    }
} // namespace

TEST(viewer_config, reads_every_line_form)
{
    const viewer::Config config = config_of("# a comment\n"
                                            "\n"
                                            "   \t \n"
                                            "  # an indented comment\n"
                                            "threads = 3\n"
                                            "hud = false\n"
                                            "key.quit = ctrl+q\n");
    expect_text(config.file, std::string("test.conf"));
    ASSERT_EQ(config.assignments.size(), size_t{ 2 });
    expect_text(config.assignments[0].assignment.name, std::string("threads"));
    expect_text(config.assignments[0].assignment.value, std::string("3"));
    ASSERT_EQ(config.assignments[0].line, size_t{ 5 });
    ASSERT_EQ(config.assignments[1].line, size_t{ 6 });
    ASSERT_EQ(config.bindings.size(), size_t{ 1 });
    ASSERT_TRUE(config.bindings[0].action == viewer::Action::Quit);
    expect_text(config.bindings[0].key, std::string("ctrl+q"));
    ASSERT_EQ(config.bindings[0].line, size_t{ 7 });
}

TEST(viewer_config, strips_bom_crlf_and_spaces)
{
    const viewer::Config config = config_of("\xEF\xBB\xBF"
                                            "threads=2\r\n"
                                            "  yaw   =   -30  \r\n"
                                            "\tpitch\t=\t5\t");
    ASSERT_EQ(config.assignments.size(), size_t{ 3 });
    expect_text(config.assignments[0].assignment.name, std::string("threads"));
    expect_text(config.assignments[0].assignment.value, std::string("2"));
    expect_text(config.assignments[1].assignment.value, std::string("-30"));
    expect_text(config.assignments[2].assignment.name, std::string("pitch"));
    expect_text(config.assignments[2].assignment.value, std::string("5"));
    ASSERT_EQ(config.assignments[2].line, size_t{ 3 });
}

// Paths and #rrggbb colors need no escaping: the value runs to the end of the line.
TEST(viewer_config, value_keeps_hash_and_equals)
{
    const viewer::Config config = config_of("background-color = #102030\n"
                                            "screenshot-file = shots/a=b #1.png\n"
                                            "key.zoom-in = =\n"
                                            "key.help = #\n");
    expect_text(config.assignments[0].assignment.value, std::string("#102030"));
    expect_text(config.assignments[1].assignment.value, std::string("shots/a=b #1.png"));
    expect_text(config.bindings[0].key, std::string("="));
    expect_text(config.bindings[1].key, std::string("#"));
    const viewer::Settings settings = settings_of("background-color = #102030\n");
    ASSERT_TRUE(settings.background_color.has_value());
}

TEST(viewer_config, switch_takes_true_or_false)
{
    const viewer::Config config = config_of("hud = true\nwatch = false\n");
    ASSERT_FALSE(config.assignments[0].assignment.negated);
    ASSERT_TRUE(config.assignments[1].assignment.negated);
    const viewer::Settings settings = settings_of("hud = false\nshadows = true\n");
    ASSERT_FALSE(settings.hud);
    ASSERT_TRUE(settings.shadows);
    expect_config_error("hud = yes\n", "test.conf:1: hud: 'yes' is not true or false");
    expect_config_error("\nhud =\n", "test.conf:2: hud: '' is not true or false");
}

TEST(viewer_config, rejects_unknown_keys_and_commands)
{
    expect_config_error("threads = 2\nthread = 2\n", "test.conf:2: unknown key 'thread'");
    expect_config_error("--threads = 2\n", "test.conf:1: unknown key '--threads'");
    expect_config_error("no-hud = true\n", "test.conf:1: unknown key 'no-hud'");
    expect_config_error("info = true\n", "test.conf:1: 'info' cannot be set in a config file");
    expect_config_error("config = other\n", "test.conf:1: 'config' cannot be set in a config file");
    expect_config_error("no-config = true\n", "test.conf:1: 'no-config' cannot be set in a config file");
    expect_config_error("output = x.png\n", "test.conf:1: 'output' cannot be set in a config file");
    expect_config_error("bench = 200\n", "test.conf:1: 'bench' cannot be set in a config file");
    expect_config_error("threads 2\n", "test.conf:1: expected 'key = value'");
    expect_config_error(" = 2\n", "test.conf:1: no key before '='");
}

TEST(viewer_config, rejects_unknown_actions)
{
    expect_config_error("key.fly-away = f\n", "test.conf:1: unknown action 'fly-away' in 'key.fly-away'");
    expect_config_error("key. = f\n", "test.conf:1: unknown action '' in 'key.'");
}

// apply checks values when the settings are resolved; its message gets the file and line.
TEST(viewer_config, value_errors_name_file_and_line)
{
    expect_text(
        resolve_error("# threads\n\nthreads = 0\n"), std::string("test.conf:3: threads: '0' is not from 1 to 1024")
    );
    // An empty value reaches apply, which decides.
    expect_text(resolve_error("background-color =\n"), std::string("test.conf:1: background-color: needs a value"));
}

TEST(viewer_config, later_line_wins)
{
    const viewer::Settings settings = settings_of("threads = 2\nthreads = 5\nhud = false\nhud = true\n");
    ASSERT_TRUE(settings.threads == 5u);
    ASSERT_TRUE(settings.hud);
}

TEST(viewer_config, command_line_wins_over_config)
{
    const viewer::Settings settings = settings_of("threads = 2\nhud = false\nyaw = 10\n", { "-j", "4", "--hud" });
    ASSERT_TRUE(settings.threads == 4u);
    ASSERT_TRUE(settings.hud);
    ASSERT_EQ(settings.yaw, 10.0);
}

TEST(viewer_config, load_reads_the_named_file)
{
    const TmpFile file(tmp_path("rasterminal_test_config"), std::string("threads = 3\n"));
    auto config = viewer::load_config(line_of({ "--config", file.path }));
    ASSERT_TRUE(config.has_value());
    expect_text(config->file, file.path);
    ASSERT_EQ(config->assignments.size(), size_t{ 1 });

    // The later of --config and --no-config wins.
    config = viewer::load_config(line_of({ "--config", file.path, "--no-config" }));
    ASSERT_TRUE(config.has_value());
    ASSERT_TRUE(config->assignments.empty());
    config = viewer::load_config(line_of({ "--no-config", "--config", file.path }));
    ASSERT_TRUE(config.has_value());
    ASSERT_EQ(config->assignments.size(), size_t{ 1 });
}

TEST(viewer_config, load_fails_on_a_missing_named_file)
{
    const std::string path = tmp_path("rasterminal_test_config_missing");
    std::remove(path.c_str());
    const auto config = viewer::load_config(line_of({ "--config", path }));
    ASSERT_FALSE(config.has_value());
    expect_text(config.error(), path + ": cannot read the config file");
}

TEST(viewer_config, load_reports_errors_with_the_file_name)
{
    const TmpFile file(tmp_path("rasterminal_test_config_bad"), std::string("threads = 3\nbogus = 1\n"));
    const auto config = viewer::load_config(line_of({ "--config", file.path }));
    ASSERT_FALSE(config.has_value());
    expect_text(config.error(), file.path + ":2: unknown key 'bogus'");
}
