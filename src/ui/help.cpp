#include "src/ui/hud.h"

#include "src/terminal/text.h"
#include "src/ui/cells.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ui
{
    namespace
    {
        constexpr uint32_t INDENT = 2; // blank cells before the keys
        constexpr uint32_t GAP = 2;    // blank cells between the key column and the text
        // Below this width each entry gets one line. From it up the text column keeps at least ten
        // cells, so a split word always keeps a code point per row.
        constexpr uint32_t NARROW = 20;
        constexpr std::string_view CLOSE = "? or Esc closes";

        uint32_t cells(std::string_view text)
        {
            return static_cast<uint32_t>(display_width(text));
        }

        std::string_view prefix_within(std::string_view text, uint32_t width)
        {
            size_t end = 0;
            while (end < text.size())
            {
                const size_t next = end + text_detail::decode_utf8(text.data() + end, text.size() - end).len;
                if (cells(text.substr(0, next)) > width)
                {
                    break;
                }
                end = next;
            }
            return text.substr(0, end);
        }

        // At most `width` cells, ending in "..." when cut and the width leaves room for one
        // more cell besides it.
        std::string cut(std::string_view text, uint32_t width)
        {
            constexpr std::string_view ELLIPSIS = "...";
            if (cells(text) <= width)
            {
                return std::string(text);
            }
            if (width <= ELLIPSIS.size())
            {
                return std::string(prefix_within(text, width));
            }
            std::string out(prefix_within(text, width - static_cast<uint32_t>(ELLIPSIS.size())));
            out += ELLIPSIS;
            return out;
        }

        struct Piece
        {
            uint32_t col = 0;
            std::string text;
            Role role = Role::Normal;
        };
        using Line = std::vector<Piece>;

        // Breaks at spaces into rows at most `width` cells wide; a word wider than a row is split
        // at a code point.
        std::vector<std::string> wrap(std::string_view text, uint32_t width)
        {
            std::vector<std::string> rows;
            std::string row;
            uint32_t used = 0;
            size_t pos = 0;
            while (pos < text.size())
            {
                if (text[pos] == ' ')
                {
                    ++pos;
                    continue;
                }
                const size_t end = std::min(text.find(' ', pos), text.size());
                std::string_view word = text.substr(pos, end - pos);
                pos = end;
                const uint32_t word_width = cells(word);
                if (used != 0 && used + 1 + word_width <= width)
                {
                    row += ' ';
                    row += word;
                    used += 1 + word_width;
                    continue;
                }
                if (used != 0)
                {
                    rows.push_back(std::move(row));
                    row.clear();
                }
                while (cells(word) > width)
                {
                    const std::string_view head = prefix_within(word, width);
                    rows.emplace_back(head);
                    word.remove_prefix(head.size());
                }
                row = word;
                used = cells(word);
            }
            if (!row.empty())
            {
                rows.push_back(std::move(row));
            }
            return rows;
        }

        std::vector<Line> narrow_lines(std::span<const HelpEntry> entries, uint32_t cols)
        {
            std::vector<Line> lines;
            for (const HelpEntry &entry : entries)
            {
                Line line{ { 0, cut(entry.keys, cols), Role::Accent } };
                const uint32_t text_col = cells(line.front().text) + 1;
                if (text_col < cols)
                {
                    line.push_back({ text_col, cut(entry.text, cols - text_col), Role::Normal });
                }
                lines.push_back(std::move(line));
            }
            return lines;
        }

        std::vector<Line> help_lines(std::span<const HelpEntry> entries, uint32_t cols)
        {
            if (cols < NARROW)
            {
                return narrow_lines(entries, cols);
            }
            const uint32_t key_width = std::min(
                std::accumulate(
                    entries.begin(), entries.end(), uint32_t{ 0 },
                    [](uint32_t widest, const HelpEntry &entry) { return std::max(widest, cells(entry.keys)); }
                ),
                cols / 3
            );
            const uint32_t text_col = INDENT + key_width + GAP;

            std::vector<Line> lines;
            const std::string *section = nullptr;
            for (const HelpEntry &entry : entries)
            {
                if (section == nullptr || *section != entry.section)
                {
                    if (section != nullptr)
                    {
                        lines.emplace_back();
                    }
                    lines.push_back({ { 0, cut(entry.section, cols), Role::Accent } });
                    section = &entry.section;
                }
                Line line{ { INDENT, cut(entry.keys, cols - INDENT), Role::Accent } };
                if (cells(entry.keys) > key_width)
                {
                    lines.push_back(std::move(line));
                    line.clear();
                }
                for (std::string &row : wrap(entry.text, cols - text_col))
                {
                    line.push_back({ text_col, std::move(row), Role::Normal });
                    lines.push_back(std::move(line));
                    line.clear();
                }
                if (!line.empty())
                {
                    lines.push_back(std::move(line));
                }
            }
            return lines;
        }
    } // namespace

    uint32_t help_line_count(std::span<const HelpEntry> entries, uint32_t cols)
    {
        return static_cast<uint32_t>(help_lines(entries, cols).size());
    }

    CellLayout layout_help(std::span<const HelpEntry> entries, uint32_t cols, uint32_t rows, uint32_t first_row)
    {
        CellLayout layout{ cols, rows, {} };
        if (cols == 0 || rows == 0)
        {
            return layout;
        }
        std::vector<Line> lines = help_lines(entries, cols);
        const auto total = static_cast<uint32_t>(lines.size());
        const uint32_t page = rows - 1;
        const uint32_t first = std::min(first_row, total > page ? total - page : 0);
        const uint32_t shown = std::min(page, total - first);
        for (uint32_t r = 0; r < shown; ++r)
        {
            for (Piece &piece : lines[first + r])
            {
                if (!piece.text.empty())
                {
                    layout.spans.push_back({ r, piece.col, std::move(piece.text), piece.role });
                }
            }
        }

        // The close keys always show; the range only when it fits beside them.
        const uint32_t footer = rows - 1;
        std::string close = cut(CLOSE, cols);
        const uint32_t close_width = cells(close);
        layout.spans.push_back({ footer, 0, std::move(close), Role::Dim });
        if (shown > 0 && shown < total)
        {
            std::string range =
                std::to_string(first + 1) + '-' + std::to_string(first + shown) + " of " + std::to_string(total);
            const uint32_t range_width = cells(range);
            if (close_width + GAP + range_width <= cols)
            {
                layout.spans.push_back({ footer, cols - range_width, std::move(range), Role::Dim });
            }
        }
        return layout;
    }
} // namespace ui
