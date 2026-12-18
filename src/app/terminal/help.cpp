#include "src/app/terminal/help.h"

#include "src/app/terminal/bindings.h"
#include "src/input/bindings.h"
#include "src/viewer/actions.h"
#include "src/viewer/config.h"
#include "src/viewer/options.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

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

        // `text` as roff running text. A word that starts with a hyphen, such as an option or a
        // negative value, gets minus signs (\-) so that the rendered page pastes into a shell; a
        // hyphen inside a word stays one.
        std::string roff(std::string_view text)
        {
            std::string out;
            bool dashed_word = false;
            char previous = ' ';
            for (const char c : text)
            {
                if (c == ' ')
                {
                    dashed_word = false;
                }
                else if (c == '-' && (previous == ' ' || previous == '('))
                {
                    dashed_word = true;
                }
                if (c == '\\')
                {
                    out += "\\e";
                }
                else if (c == '-' && dashed_word)
                {
                    out += "\\-";
                }
                else
                {
                    out += c;
                }
                previous = c;
            }
            return out;
        }

        // Every hyphen of an option or action name is a minus sign, and the name never breaks
        // across lines (\%).
        std::string roff_name(std::string_view name)
        {
            std::string out = "\\%";
            for (const char c : name)
            {
                out += c == '-' ? std::string("\\-") : std::string(1, c);
            }
            return out;
        }

        std::string man_usage(const viewer::OptionInfo &option)
        {
            std::string out;
            if (option.short_name != 0)
            {
                out += "\\fB\\-";
                out += option.short_name;
                out += "\\fR, ";
            }
            out += option.kind == viewer::ValueKind::Switch ? R"(\fB\-\-\fR[\fBno\-\fR]\fB)" : R"(\fB\-\-)";
            out += roff_name(option.name);
            out += "\\fR";
            if (!option.value_name.empty())
            {
                out += " \\fI" + roff(option.value_name) + "\\fR";
            }
            return out;
        }

        // Source lines of at most 80 bytes where the words allow, as mandoc's lint asks; roff
        // joins them again. A line that would start with a control character is escaped.
        void append_wrapped(std::string &out, std::string_view text)
        {
            constexpr size_t SOURCE_WIDTH = 80;
            std::string line;
            const auto flush = [&]
            {
                if (line.starts_with('.') || line.starts_with('\''))
                {
                    out += "\\&";
                }
                out += line;
                out += '\n';
                line.clear();
            };
            size_t start = 0;
            while (start < text.size())
            {
                const std::string_view word = word_at(text, start);
                start += word.size() + 1;
                if (!line.empty() && line.size() + 1 + word.size() > SOURCE_WIDTH)
                {
                    flush();
                }
                if (!line.empty())
                {
                    line += ' ';
                }
                line += word;
            }
            if (!line.empty())
            {
                flush();
            }
        }

        void append_man_entry(std::string &out, std::string_view tag, std::string_view text)
        {
            out += ".TP\n";
            out += tag;
            out += '\n';
            append_wrapped(out, text);
        }

        input::Bindings default_bindings()
        {
            auto bindings = make_bindings(viewer::Config{});
            if (!bindings)
            {
                throw std::logic_error("the default bindings: " + bindings.error());
            }
            return std::move(*bindings);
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

        const input::Bindings bindings = default_bindings();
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
            const std::string keys = bound_keys(bindings, action);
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

    // Only the man page test calls it, to check man/rasterminal.1.
    // cppcheck-suppress unusedFunction
    std::string man_reference()
    {
        std::string out = ".SH OPTIONS\n";
        std::optional<viewer::OptionSection> section;
        for (const viewer::OptionInfo &option : viewer::options())
        {
            if (section != option.section)
            {
                section = option.section;
                out += ".SS ";
                out += heading(option.section);
                out += '\n';
            }
            append_man_entry(out, man_usage(option), roff(description(option)));
        }

        const input::Bindings bindings = default_bindings();
        out += ".SH KEYS\n"
               "Lines \\fBkey.\\fR\\fIaction\\fR \\fB=\\fR \\fIkey\\fR in the configuration file\n"
               "rebind these keys; see \\fBCONFIGURATION\\fR.\n";
        std::optional<viewer::Section> group;
        const auto start_group = [&](viewer::Section next)
        {
            if (group != next)
            {
                group = next;
                out += ".SS ";
                out += section_name(next);
                out += '\n';
            }
        };
        for (const viewer::ActionInfo &action : viewer::ACTIONS)
        {
            const std::string keys = bound_keys(bindings, action);
            if (!keys.empty())
            {
                start_group(action.section);
                append_man_entry(
                    out, "\\fB" + roff(keys) + "\\fR",
                    roff(std::string(action.help) + ". Action: ") + "\\fB" + roff_name(action.name) + "\\fR."
                );
            }
        }
        start_group(viewer::Section::Interface);
        append_man_entry(out, "\\fBCtrl+C\\fR", "Quit.");
        return out;
    }
} // namespace app
