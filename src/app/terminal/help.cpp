#include "src/app/terminal/help.h"

#include "src/app/terminal/bindings.h"
#include "src/viewer/actions.h"
#include "src/viewer/config.h"
#include "src/viewer/options.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace app
{
    namespace
    {
        constexpr size_t WIDTH = 80;
        // Option help starts here; a longer option name puts its help on the next line.
        constexpr size_t HELP_COLUMN = 30;

        std::string_view heading(viewer::OptionSection section)
        {
            switch (section)
            {
            case viewer::OptionSection::Files:
                return "Files and modes";
            case viewer::OptionSection::Output:
                return "Rendering backend and terminal output";
            case viewer::OptionSection::Look:
                return "Look";
            case viewer::OptionSection::Lighting:
                return "Lighting";
            case viewer::OptionSection::Camera:
                return "Camera";
            case viewer::OptionSection::Animation:
                return "Animation";
            case viewer::OptionSection::Developer:
                return "Developer options";
            }
            return {};
        }

        std::string usage(const viewer::OptionInfo &option)
        {
            std::string out = "  ";
            if (option.short_name != 0)
            {
                out += '-';
                out += option.short_name;
                out += ", ";
            }
            else
            {
                out += "    ";
            }
            out += option.kind == viewer::ValueKind::Switch ? "--[no-]" : "--";
            out += option.name;
            if (!option.value_name.empty())
            {
                out += ' ';
                out += option.value_name;
            }
            return out;
        }

        std::string description(const viewer::OptionInfo &option)
        {
            std::string out(option.help);
            if (option.kind == viewer::ValueKind::Word)
            {
                out += " Values: ";
                for (size_t i = 0; i < option.words.size(); ++i)
                {
                    out += i == 0 ? "" : ", ";
                    out += option.words[i];
                }
                out += '.';
            }
            if (!option.default_text.empty())
            {
                out += " Default: ";
                out += option.default_text;
                out += '.';
            }
            return out;
        }

        std::string_view word_at(std::string_view text, size_t start)
        {
            const size_t end = text.find(' ', start);
            return text.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start);
        }

        // Greedy word wrap of `text` into the help column, after `lead` on the first line. A word
        // ending in a colon ("Default:") stays on the line of the word after it.
        void append_entry(std::string &out, std::string_view lead, std::string_view text)
        {
            out += lead;
            size_t column = lead.size();
            if (column + 2 > HELP_COLUMN)
            {
                out += '\n';
                column = 0;
            }
            out.append(HELP_COLUMN - column, ' ');
            column = HELP_COLUMN;
            bool line_empty = true;
            size_t start = 0;
            while (start < text.size())
            {
                const std::string_view word = word_at(text, start);
                start += word.size() + 1;
                if (word.empty())
                {
                    continue;
                }
                size_t needed = word.size();
                if (word.ends_with(':') && start < text.size())
                {
                    needed += 1 + word_at(text, start).size();
                }
                if (!line_empty && column + 1 + needed > WIDTH)
                {
                    out += '\n';
                    out.append(HELP_COLUMN, ' ');
                    column = HELP_COLUMN;
                    line_empty = true;
                }
                if (!line_empty)
                {
                    out += ' ';
                    ++column;
                }
                out += word;
                column += word.size();
                line_empty = false;
            }
            out += '\n';
        }
    } // namespace

    std::string help_text()
    {
        std::string out = "Usage: rasterminal [OPTION]... FILE...\n";
        std::optional<viewer::OptionSection> section;
        for (const viewer::OptionInfo &option : viewer::options())
        {
            if (section != option.section)
            {
                section = option.section;
                out += '\n';
                out += heading(option.section);
                out += ":\n";
            }
            append_entry(out, usage(option), description(option));
        }

        const auto bindings = make_bindings(viewer::Config{});
        if (!bindings)
        {
            throw std::logic_error("the default bindings: " + bindings.error());
        }
        out += "\nKeys (key.<action> lines in the config file rebind them):\n";
        std::optional<viewer::Section> group;
        const auto start_group = [&](viewer::Section next)
        {
            if (group != next)
            {
                group = next;
                out += '\n';
                out += section_name(next);
                out += ":\n";
            }
        };
        for (const viewer::ActionInfo &action : viewer::ACTIONS)
        {
            const std::string keys = bound_keys(*bindings, action);
            if (!keys.empty())
            {
                start_group(action.section);
                append_entry(
                    out, "  " + keys, std::string(action.help) + ". Action: " + std::string(action.name) + '.'
                );
            }
        }
        start_group(viewer::Section::Interface);
        append_entry(out, "  Ctrl+C", "Quit.");
        return out;
    }
} // namespace app
