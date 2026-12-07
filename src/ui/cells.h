#pragma once

// Text laid out in character cells, independent of escape codes: the HUD and the help screen
// produce it, a renderer draws it (terminal cells now, a GUI overlay later). Widths count
// cells, so double-width characters take two.

#include <cstdint>
#include <string>
#include <vector>

namespace ui
{
    // What a piece of text means; each renderer picks its own colors for a role.
    enum class Role : uint8_t
    {
        Normal,
        Dim,
        Accent,
        Warning,
        Error,
    };

    struct Span
    {
        uint32_t row = 0;
        uint32_t col = 0;
        std::string text; // UTF-8, already cut to fit
        Role role = Role::Normal;
    };

    struct CellLayout
    {
        uint32_t cols = 0;
        uint32_t rows = 0;
        std::vector<Span> spans; // cells no span covers are blank
    };

    class CellRenderer
    {
      public:
        virtual ~CellRenderer() = default;

        CellRenderer(const CellRenderer &) = delete;
        CellRenderer &operator=(const CellRenderer &) = delete;
        CellRenderer(CellRenderer &&) = delete;
        CellRenderer &operator=(CellRenderer &&) = delete;

        // Draws `layout` with its top-left cell at (col, row) of the screen, blanking cells no
        // span covers, and appends the output to `out`.
        virtual void draw(const CellLayout &layout, uint32_t col, uint32_t row, std::string &out) = 0;

      protected:
        CellRenderer() = default;
    };
} // namespace ui
