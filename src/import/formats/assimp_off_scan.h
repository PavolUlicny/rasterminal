#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace importer::assimp
{
    // The vertex colours of an OFF file's vertex lines, read here because Assimp drops their
    // form and shifts them by one component after normals. Geomview's OFF writes 3 or 4
    // integers 0..255 or 3 or 4 floats 0..1, the fourth an alpha, or one integer indexing a
    // colormap. A file without the C keyword states no vertex colours.
    struct OffColors
    {
        enum class Form : uint8_t
        {
            Unread,    // the line has no colour components
            Rgba,      // 3 or 4 integers or 3 or 4 floats, in range
            Index,     // one integer, a colormap index
            Malformed, // any other count, mixed integers and floats, or a value out of range
        };

        struct Line
        {
            Form form = Form::Unread;
            float rgba[4] = { 0.0f, 0.0f, 0.0f, 1.0f }; // 0..1; alpha 1 unless stated
            bool translucent = false;                   // a fourth component states an alpha below opaque
        };

        std::vector<Line> lines; // one per vertex line read, in file order
    };

    // Empty when the file states no vertex colours or cannot be read.
    [[nodiscard]] OffColors off_vertex_colors(const std::string &path);
} // namespace importer::assimp
