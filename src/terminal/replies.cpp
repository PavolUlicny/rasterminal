#include "src/terminal/replies.h"

#include "src/terminal/input.h"       // the grammar both parsers share
#include "src/terminal/kitty_query.h" // the query ids

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace terminal
{
    namespace
    {
        // A string sequence (OSC, DCS, APC and the like) from its introducer at `from`.
        struct String
        {
            enum class Kind : unsigned char
            {
                Whole,
                // An ESC that is no terminator starts the next sequence at `end`. Unlike input
                // parsing, this scan dispatches no keys, so the dropped part cannot type anything.
                Cut,
                Incomplete,
            } kind = Kind::Incomplete;
            std::string_view body;
            int end = 0;
        };

        String scan_string(const char *buf, int len, int from)
        {
            const bool bel_terminates = buf[from + 1] == ']';
            for (int i = from + 2; i < len; i++)
            {
                const std::string_view body(buf + from + 2, static_cast<size_t>(i - from - 2));
                if (bel_terminates && buf[i] == '\a')
                {
                    return { String::Kind::Whole, body, i + 1 };
                }
                if (buf[i] == '\033')
                {
                    if (i + 1 >= len)
                    {
                        break;
                    }
                    return buf[i + 1] == '\\' ? String{ String::Kind::Whole, body, i + 2 }
                                              : String{ String::Kind::Cut, {}, i };
                }
            }
            return {};
        }

        bool has_key(std::string_view keys, std::string_view wanted)
        {
            while (!keys.empty())
            {
                const size_t comma = keys.find(',');
                if (keys.substr(0, comma) == wanted)
                {
                    return true;
                }
                keys = comma == std::string_view::npos ? std::string_view{} : keys.substr(comma + 1);
            }
            return false;
        }

        // "<keys>;<message>" after the APC's G. The message is OK or an error.
        void parse_kitty(std::string_view body, QueryReplies &out)
        {
            const size_t semicolon = body.find(';');
            if (semicolon == std::string_view::npos)
            {
                return;
            }
            const std::string_view keys = body.substr(0, semicolon);
            const bool ok = body.substr(semicolon + 1) == "OK";
            const auto answers = [keys](int id) { return has_key(keys, "i=" + std::to_string(id)); };
            if (answers(kitty::SHM_QUERY_ID))
            {
                out.kitty_shared_memory = ok;
            }
            else if (answers(kitty::PNG_QUERY_ID))
            {
                out.kitty_png = ok;
            }
            else if (answers(kitty::BROKEN_PNG_QUERY_ID))
            {
                out.kitty_refused_broken_png = !ok;
            }
        }

        // The number at the start of `text`, bounded, and what follows it. Empty without one.
        std::optional<int> take_parameter(std::string_view &text)
        {
            int value = 0;
            size_t i = 0;
            for (; i < text.size() && text[i] >= '0' && text[i] <= '9'; i++)
            {
                if (value <= detail::MAX_CSI_PARAM_VALUE)
                {
                    value = (value * 10) + (text[i] - '0');
                }
            }
            if (i == 0)
            {
                return std::nullopt;
            }
            text.remove_prefix(i);
            return value;
        }

        // DA1 lists sixel as a parameter that is a plain 4. A malformed parameter counts for
        // nothing and leaves the others alone.
        bool lists_sixel(std::string_view parameters)
        {
            for (;;)
            {
                const size_t semicolon = parameters.find(';');
                if (parameters.substr(0, semicolon) == "4")
                {
                    return true;
                }
                if (semicolon == std::string_view::npos)
                {
                    return false;
                }
                parameters.remove_prefix(semicolon + 1);
            }
        }

        // DECRPM, "<mode>;<value>$" before the final y.
        void parse_mode_report(std::string_view body, QueryReplies &out)
        {
            const std::optional<int> mode = take_parameter(body);
            if (!mode || !body.starts_with(';'))
            {
                return;
            }
            body.remove_prefix(1);
            const std::optional<int> value = take_parameter(body);
            if (!value || body != "$")
            {
                return;
            }
            // 1 is set and 2 is reset; 0 (unknown) and 3 or 4 (permanent) are not usable.
            const bool usable = *value == 1 || *value == 2;
            if (*mode == 2026)
            {
                out.synchronized_output = usable;
            }
            else if (*mode == 1016)
            {
                out.pixel_mouse = usable;
            }
        }

        // The CSI whose body starts at `from` and whose final byte is at `fin`.
        void parse_csi(const char *buf, int from, int fin, QueryReplies &out)
        {
            std::string_view body(buf + from, static_cast<size_t>(fin - from));
            const char marker = body.empty() ? '\0' : body.front();
            const char final_byte = buf[fin];
            int w = 0;
            int h = 0;
            int registers = 0;
            if (final_byte == 'n' && marker != '?')
            {
                out.status = true;
            }
            else if (final_byte == 't' && detail::parse_cell_size_body(buf, from, fin, w, h))
            {
                out.cell_w = w;
                out.cell_h = h;
            }
            else if (final_byte == 'S' && detail::parse_sixel_geometry_body(buf, from, fin, w, h))
            {
                out.sixel_max_w = w;
                out.sixel_max_h = h;
            }
            else if (final_byte == 'S' && detail::parse_sixel_registers_body(buf, from, fin, registers))
            {
                out.sixel_registers = registers;
            }
            else if (marker == '>' && final_byte == 'c')
            {
                body.remove_prefix(1);
                out.device_type = take_parameter(body).value_or(0);
                if (body.starts_with(';'))
                {
                    body.remove_prefix(1);
                    out.device_version = take_parameter(body).value_or(0);
                }
            }
            else if (marker == '?')
            {
                body.remove_prefix(1);
                if (final_byte == 'c')
                {
                    out.attributes = true;
                    out.plain_vt220 = body == "62";
                    out.sixel = lists_sixel(body);
                }
                else if (final_byte == 'u' && !out.attributes)
                {
                    out.kitty_keyboard = out.kitty_keyboard || (take_parameter(body) && body.empty());
                }
                else if (final_byte == 'y')
                {
                    parse_mode_report(body, out);
                }
            }
        }
    } // namespace

    int parse_replies(const char *buf, int len, QueryReplies &out)
    {
        int i = 0;
        while (i < len && !out.complete())
        {
            if (buf[i] != '\033')
            {
                i++; // a key typed meanwhile
                continue;
            }
            if (i + 1 >= len)
            {
                break;
            }
            const char kind = buf[i + 1];
            if (detail::is_string_introducer(kind))
            {
                const String string = scan_string(buf, len, i);
                if (string.kind == String::Kind::Incomplete)
                {
                    break;
                }
                constexpr std::string_view XTVERSION = ">|";
                constexpr std::string_view COLOR = "4;255;";
                if (kind == '_' && string.body.starts_with('G'))
                {
                    parse_kitty(string.body.substr(1), out);
                }
                else if (kind == 'P' && string.body.starts_with(XTVERSION))
                {
                    out.version = string.body.substr(XTVERSION.size());
                }
                else if (kind == ']' && string.body.starts_with(COLOR))
                {
                    out.color = true;
                }
                i = string.end;
            }
            else if (kind == '[')
            {
                const detail::Scan scan = detail::scan_to_csi_final(buf, len, i + 2);
                if (scan.kind == detail::Scan::Kind::Incomplete)
                {
                    break;
                }
                if (scan.kind == detail::Scan::Kind::Final)
                {
                    parse_csi(buf, i + 2, scan.index, out);
                }
                // A cut CSI ends before the ESC of the next sequence.
                i = scan.kind == detail::Scan::Kind::Final ? scan.index + 1 : scan.index;
            }
            else
            {
                // An Alt chord or SS3 fragment; a second ESC starts a new sequence.
                i += kind == '\033' ? 1 : 2;
            }
        }
        return i;
    }
} // namespace terminal
