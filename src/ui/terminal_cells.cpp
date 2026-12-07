#include "src/ui/terminal_cells.h"

#include "src/terminal/color.h"
#include "src/terminal/text.h"
#include "src/ui/cells.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ui
{
    namespace
    {
        void append_number(std::string &out, uint32_t value)
        {
            char buf[10];
            const auto result = std::to_chars(buf, buf + sizeof(buf), value);
            out.append(buf, result.ptr);
        }

        // sRGB; Normal keeps the terminal's own foreground, and the background is never set.
        void append_role(std::string &out, Role role, ColorMode mode)
        {
            switch (role)
            {
            case Role::Normal:
                out += "\033[39m";
                return;
            case Role::Dim:
                append_fg_sgr(out, { 0x80, 0x80, 0x80 }, mode);
                return;
            case Role::Accent:
                append_fg_sgr(out, { 0x5f, 0xaf, 0xd7 }, mode);
                return;
            case Role::Warning:
                append_fg_sgr(out, { 0xd7, 0xaf, 0x00 }, mode);
                return;
            case Role::Error:
                append_fg_sgr(out, { 0xd7, 0x5f, 0x5f }, mode);
                return;
            }
        }

        // Blanks from cell `from` up to `to`; none when a span already reached `to`.
        void append_blanks(std::string &out, uint32_t from, uint32_t to)
        {
            if (from < to)
            {
                out += "\033[0m";
                out.append(to - from, ' ');
            }
        }
    } // namespace

    void TerminalCells::draw(const CellLayout &layout, uint32_t col, uint32_t row, std::string &out)
    {
        std::vector<const Span *> spans(layout.spans.size());
        std::ranges::transform(layout.spans, spans.begin(), [](const Span &span) { return &span; });
        std::ranges::sort(spans, {}, [](const Span *span) { return std::pair(span->row, span->col); });

        size_t next = 0;
        for (uint32_t r = 0; r < layout.rows; ++r)
        {
            out += "\033[";
            append_number(out, row + r + 1);
            out += ';';
            append_number(out, col + 1);
            out += 'H';
            uint32_t cell = 0;
            for (; next < spans.size() && spans[next]->row == r; ++next)
            {
                const Span &span = *spans[next];
                append_blanks(out, cell, span.col);
                append_role(out, span.role, m_mode);
                out += span.text;
                cell = span.col + static_cast<uint32_t>(display_width(span.text));
            }
            append_blanks(out, cell, layout.cols);
        }
        out += "\033[0m";
    }
} // namespace ui
