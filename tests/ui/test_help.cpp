#include "tests/test.h"
#include "src/terminal/text.h"
#include "src/ui/cells.h"
#include "src/ui/hud.h"
#include "src/viewer/options.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    uint32_t width_of(std::string_view text)
    {
        return static_cast<uint32_t>(display_width(text));
    }

    std::string section_name(viewer::OptionSection section)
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

    // The real table, with the flags spelled as --help spells them.
    std::vector<ui::HelpEntry> option_entries()
    {
        std::vector<ui::HelpEntry> entries;
        for (const viewer::OptionInfo &option : viewer::options())
        {
            std::string keys;
            if (option.short_name != 0)
            {
                keys += '-';
                keys += option.short_name;
                keys += ", ";
            }
            keys += option.kind == viewer::ValueKind::Switch ? "--[no-]" : "--";
            keys += option.name;
            if (!option.value_name.empty())
            {
                keys += ' ';
                keys += option.value_name;
            }
            entries.push_back({ section_name(option.section), keys, std::string(option.help) });
        }
        return entries;
    }

    // Spans inside the layout, in order and not overlapping within each row.
    void check_layout(const ui::CellLayout &layout)
    {
        std::vector<ui::Span> spans = layout.spans;
        std::ranges::stable_sort(spans, {}, [](const ui::Span &span) { return std::pair(span.row, span.col); });
        uint32_t row = 0;
        uint32_t cell = 0;
        for (const ui::Span &span : spans)
        {
            ASSERT_TRUE(span.row < layout.rows);
            if (span.row != row)
            {
                row = span.row;
                cell = 0;
            }
            ASSERT_TRUE(span.col >= cell);
            cell = span.col + width_of(span.text);
            ASSERT_TRUE(cell <= layout.cols);
        }
    }

    std::vector<const ui::Span *> row_spans(const ui::CellLayout &layout, uint32_t row)
    {
        std::vector<const ui::Span *> out;
        for (const ui::Span &span : layout.spans)
        {
            if (span.row == row)
            {
                out.push_back(&span);
            }
        }
        return out;
    }

    std::string collapse_spaces(std::string_view text)
    {
        std::string out;
        for (const char c : text)
        {
            if (c != ' ' || (!out.empty() && out.back() != ' '))
            {
                out += c;
            }
        }
        while (!out.empty() && out.back() == ' ')
        {
            out.pop_back();
        }
        return out;
    }
} // namespace

// Pages through the whole table at 80x24 and reads the entries back: headings with a blank
// line between sections, keys at the indent, text at the capped key column wrapped within the
// width, and the footer range. Some keys are wider than a third of the width.
TEST(ui_help, options_table_at_80_by_24)
{
    constexpr uint32_t COLS = 80;
    constexpr uint32_t ROWS = 24;
    constexpr uint32_t PAGE = ROWS - 1;
    constexpr uint32_t KEY_CAP = COLS / 3;
    constexpr uint32_t TEXT_COL = 2 + KEY_CAP + 2;
    const std::vector<ui::HelpEntry> entries = option_entries();
    const uint32_t total = ui::help_line_count(entries, COLS);
    ASSERT_TRUE(total > PAGE);
    ASSERT_TRUE(std::ranges::any_of(entries, [](const ui::HelpEntry &e) { return width_of(e.keys) > KEY_CAP; }));

    // Line index to its spans, gathered page by page; the last page is clamped to end full.
    std::vector<std::vector<ui::Span>> lines(total);
    for (uint32_t first = 0; first < total; first += PAGE)
    {
        const ui::CellLayout layout = ui::layout_help(entries, "?", COLS, ROWS, first);
        check_layout(layout);
        const uint32_t start = std::min(first, total - PAGE);
        for (const ui::Span &span : layout.spans)
        {
            // The clamped last page repeats lines the page before it gathered.
            if (span.row < PAGE && start + span.row >= first)
            {
                lines[start + span.row].push_back(span);
            }
        }
        const std::vector<const ui::Span *> footer = row_spans(layout, PAGE);
        ASSERT_EQ(footer.size(), size_t{ 2 });
        ASSERT_EQ(footer[0]->text, "? or Esc closes, arrows and Page Up/Down scroll");
        ASSERT_EQ(footer[0]->col, 0u);
        ASSERT_TRUE(footer[0]->role == ui::Role::Dim);
        const std::string range =
            std::to_string(start + 1) + '-' + std::to_string(start + PAGE) + " of " + std::to_string(total);
        ASSERT_EQ(footer[1]->text, range);
        ASSERT_EQ(footer[1]->col + width_of(range), COLS);
    }

    size_t at = 0;
    const std::string *section = nullptr;
    for (const ui::HelpEntry &entry : entries)
    {
        if (section == nullptr || *section != entry.section)
        {
            if (section != nullptr)
            {
                ASSERT_TRUE(lines[at++].empty());
            }
            ASSERT_EQ(lines[at].size(), size_t{ 1 });
            ASSERT_EQ(lines[at][0].text, entry.section);
            ASSERT_TRUE(lines[at][0].role == ui::Role::Accent);
            ++at;
            section = &entry.section;
        }
        const std::vector<ui::Span> &keys_line = lines[at];
        ASSERT_TRUE(!keys_line.empty());
        ASSERT_EQ(keys_line[0].text, entry.keys);
        ASSERT_EQ(keys_line[0].col, 2u);
        ASSERT_TRUE(keys_line[0].role == ui::Role::Accent);
        std::vector<ui::Span> text_spans(keys_line.begin() + 1, keys_line.end());
        if (width_of(entry.keys) > KEY_CAP)
        {
            ASSERT_TRUE(text_spans.empty());
        }
        ++at;
        while (at < lines.size() && lines[at].size() == 1 && lines[at][0].col == TEXT_COL)
        {
            text_spans.push_back(lines[at++][0]);
        }
        std::string text;
        for (const ui::Span &span : text_spans)
        {
            ASSERT_EQ(span.col, TEXT_COL);
            ASSERT_TRUE(span.role == ui::Role::Normal);
            ASSERT_TRUE(width_of(span.text) <= COLS - TEXT_COL);
            text += (text.empty() ? "" : " ") + span.text;
        }
        ASSERT_EQ(text, collapse_spaces(entry.text));
    }
    ASSERT_EQ(at, lines.size());

    // Past the end the view stays on the full last page.
    const ui::CellLayout last = ui::layout_help(entries, "?", COLS, ROWS, total - PAGE);
    const ui::CellLayout past = ui::layout_help(entries, "?", COLS, ROWS, total + 100);
    ASSERT_EQ(last.spans.size(), past.spans.size());
    for (size_t i = 0; i < last.spans.size(); ++i)
    {
        ASSERT_EQ(last.spans[i].row, past.spans[i].row);
        ASSERT_EQ(last.spans[i].col, past.spans[i].col);
        ASSERT_EQ(last.spans[i].text, past.spans[i].text);
    }
}

// The scroll keys show only when there is more than a page, and give way to the range when the
// width cannot fit both.
TEST(ui_help, footer_names_the_scroll_keys_when_they_fit)
{
    const std::vector<ui::HelpEntry> entries = option_entries();
    const ui::CellLayout tall = ui::layout_help(entries, "?", 80, ui::help_line_count(entries, 80) + 1, 0);
    ASSERT_EQ(row_spans(tall, tall.rows - 1)[0]->text, "? or Esc closes");
    const ui::CellLayout narrow = ui::layout_help(entries, "?", 50, 10, 0);
    const std::vector<const ui::Span *> footer = row_spans(narrow, 9);
    ASSERT_EQ(footer.size(), size_t{ 2 });
    ASSERT_EQ(footer[0]->text, "? or Esc closes");
}

// The footer names the key that is bound, or Esc alone.
TEST(ui_help, footer_names_the_bound_help_key)
{
    const std::vector<ui::HelpEntry> entries = option_entries();
    ASSERT_EQ(ui::layout_help(entries, "F1", 80, 1, 0).spans[0].text, "F1 or Esc closes");
    ASSERT_EQ(ui::layout_help(entries, "", 80, 1, 0).spans[0].text, "Esc closes");
}

TEST(ui_help, degenerate_sizes)
{
    const std::vector<ui::HelpEntry> entries = option_entries();

    // One row leaves the footer alone, without a range: no lines show.
    const ui::CellLayout footer_only = ui::layout_help(entries, "?", 80, 1, 0);
    check_layout(footer_only);
    ASSERT_EQ(footer_only.spans.size(), size_t{ 1 });
    ASSERT_EQ(footer_only.spans[0].text, "? or Esc closes");

    // Under 20 columns each entry is one line, keys first, both cut to the width.
    constexpr uint32_t COLS = 12;
    ASSERT_EQ(ui::help_line_count(entries, COLS), static_cast<uint32_t>(entries.size()));
    const ui::CellLayout narrow = ui::layout_help(entries, "?", COLS, 1, 0);
    check_layout(narrow);
    ASSERT_EQ(narrow.spans.size(), size_t{ 1 });
    ASSERT_EQ(narrow.spans[0].text, "? or Esc ...");

    const ui::CellLayout page = ui::layout_help(entries, "?", COLS, 4, 0);
    check_layout(page);
    for (uint32_t row = 0; row < 3; ++row)
    {
        const std::vector<const ui::Span *> spans = row_spans(page, row);
        ASSERT_TRUE(!spans.empty());
        ASSERT_EQ(spans[0]->col, 0u);
        ASSERT_TRUE(spans[0]->role == ui::Role::Accent);
        ASSERT_TRUE(width_of(spans[0]->text) <= COLS);
    }
    ASSERT_EQ(row_spans(page, 0)[0]->text, "-o, --out...");
}
