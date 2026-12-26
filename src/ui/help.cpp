#include "src/ui/hud.h"

#include "src/ui/cell_text.h"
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
        constexpr std::string_view SCROLL = ", arrows and Page Up/Down scroll";

        using cell_text::cells;
        using cell_text::cut;
        using cell_text::prefix_within;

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

    CellLayout layout_help(
        std::span<const HelpEntry> entries, std::string_view help_key, uint32_t cols, uint32_t rows, uint32_t first_row
    )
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

        // The close keys always show; the scroll keys and the range only when they fit beside them.
        const uint32_t footer = rows - 1;
        std::string range;
        if (shown > 0 && shown < total)
        {
            range = std::to_string(first + 1) + '-' + std::to_string(first + shown) + " of " + std::to_string(total);
        }
        const uint32_t range_width = range.empty() ? 0 : GAP + cells(range);
        std::string close = help_key.empty() ? "Esc closes" : std::string(help_key) + " or Esc closes";
        if (!range.empty() && cells(close) + cells(SCROLL) + range_width <= cols)
        {
            close += SCROLL;
        }
        close = cut(close, cols);
        const uint32_t close_width = cells(close);
        layout.spans.push_back({ footer, 0, std::move(close), Role::Dim });
        if (!range.empty() && close_width + range_width <= cols)
        {
            layout.spans.push_back({ footer, cols - cells(range), std::move(range), Role::Dim });
        }
        return layout;
    }
} // namespace ui
