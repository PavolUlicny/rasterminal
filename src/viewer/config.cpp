#include "src/viewer/config.h"

#include "src/import/resources.h"
#include "src/platform/config_path.h"
#include "src/platform/expected.h"
#include "src/platform/path.h"
#include "src/viewer/actions.h"
#include "src/viewer/command_line.h"
#include "src/viewer/options.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace viewer
{
    namespace
    {
        using platform::Unexpected;

        constexpr std::string_view BOM = "\xEF\xBB\xBF";
        constexpr std::string_view BINDING_PREFIX = "key.";

        std::string_view trim(std::string_view text)
        {
            const size_t first = text.find_first_not_of(" \t");
            if (first == std::string_view::npos)
            {
                return {};
            }
            return text.substr(first, text.find_last_not_of(" \t") - first + 1);
        }

        std::string quoted(std::string_view text)
        {
            std::string out = "'";
            out += text;
            out += '\'';
            return out;
        }

        std::string located(std::string_view file, size_t line, std::string_view message)
        {
            std::string out(file);
            out += ':';
            out += std::to_string(line);
            out += ": ";
            out += message;
            return out;
        }

        const ActionInfo *find_action(std::string_view name)
        {
            const auto at = static_cast<size_t>(
                std::ranges::distance(ACTIONS.begin(), std::ranges::find(ACTIONS, name, &ActionInfo::name))
            );
            return at == ACTIONS.size() ? nullptr : &ACTIONS[at];
        }

        // One non-blank, non-comment line into `config`, or the message for its error.
        std::optional<std::string> read_line(std::string_view text, size_t line, Config &config)
        {
            const size_t equals = text.find('=');
            if (equals == std::string_view::npos)
            {
                return "expected 'key = value'";
            }
            const std::string_view key = trim(text.substr(0, equals));
            const std::string_view value = trim(text.substr(equals + 1));
            if (key.empty())
            {
                return "no key before '='";
            }
            if (key.starts_with(BINDING_PREFIX))
            {
                const std::string_view name = key.substr(BINDING_PREFIX.size());
                const ActionInfo *action = find_action(name);
                if (action == nullptr)
                {
                    return "unknown action " + quoted(name) + " in " + quoted(key);
                }
                KeyBinding binding{ .action = action->action, .key = std::string(value), .line = line };
                config.bindings.push_back(std::move(binding));
                return std::nullopt;
            }

            const OptionInfo *option = find_option(key);
            if (option == nullptr)
            {
                return "unknown key " + quoted(key);
            }
            if (!option->config || option->kind == ValueKind::Command)
            {
                return quoted(key) + " cannot be set in a config file";
            }
            Assignment assignment{ .option = option, .value = {}, .negated = false, .name = std::string(key) };
            if (option->kind == ValueKind::Switch)
            {
                if (value == "false")
                {
                    assignment.negated = true;
                }
                else if (value != "true")
                {
                    return std::string(key) + ": " + quoted(value) + " is not true or false";
                }
            }
            else
            {
                assignment.value = value;
            }
            ConfigAssignment entry{ .assignment = std::move(assignment), .line = line };
            config.assignments.push_back(std::move(entry));
            return std::nullopt;
        }
    } // namespace

    platform::Expected<Config, std::string> read_config(std::string_view text, std::string_view file)
    {
        Config config;
        config.file = file;
        if (text.starts_with(BOM))
        {
            text.remove_prefix(BOM.size());
        }
        size_t line = 0;
        size_t start = 0;
        while (start <= text.size())
        {
            const size_t end = std::min(text.find('\n', start), text.size());
            std::string_view content = text.substr(start, end - start);
            if (content.ends_with('\r'))
            {
                content.remove_suffix(1);
            }
            ++line;
            start = end + 1;
            content = trim(content);
            if (content.empty() || content.starts_with('#'))
            {
                continue;
            }
            if (std::optional<std::string> error = read_line(content, line, config))
            {
                return Unexpected{ located(file, line, *error) };
            }
        }
        return config;
    }

    platform::Expected<Config, std::string> load_config(const CommandLine &line)
    {
        if (line.no_config)
        {
            return Config{};
        }
        std::optional<std::string> path = line.config;
        if (!path)
        {
            path = platform::default_config_path();
            if (!path)
            {
                return Config{};
            }
            std::error_code ignored;
            if (std::filesystem::status(platform::utf8_path(*path), ignored).type() ==
                std::filesystem::file_type::not_found)
            {
                return Config{};
            }
        }
        std::vector<uint8_t> bytes;
        if (!importer::read_file(*path, bytes))
        {
            return Unexpected{ *path + ": cannot read the config file" };
        }
        return read_config(std::string(bytes.begin(), bytes.end()), *path);
    }

    platform::Expected<Settings, std::string> resolve_settings(const Config &config, const CommandLine &line)
    {
        Settings settings;
        // The first failing assignment's message is the result, which no std algorithm returns.
        for (const ConfigAssignment &entry : config.assignments)
        {
            if (std::optional<std::string> error = apply(settings, entry.assignment))
            { // cppcheck-suppress useStlAlgorithm
                return Unexpected{ located(config.file, entry.line, *error) };
            }
        }
        for (const Assignment &assignment : line.assignments)
        {
            if (std::optional<std::string> error = apply(settings, assignment))
            { // cppcheck-suppress useStlAlgorithm
                return Unexpected{ std::move(*error) };
            }
        }
        return settings;
    }
} // namespace viewer
