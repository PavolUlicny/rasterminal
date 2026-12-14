#pragma once

// Filename templates for --output and --screenshot-file (OPTIONS.md): {model}, {n}, {frame},
// {frame:N} and {date}, with {{ and }} for literal braces.

#include "src/platform/expected.h"

#include <cstdint>
#include <ctime>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace viewer
{
    struct TemplateFields
    {
        std::string_view model; // the file name without its extension
        uint64_t n = 0;
        uint64_t frame = 0;
        std::string_view date; // YYYYMMDD
    };

    class FilenameTemplate
    {
      public:
        // Fails on an unknown field, an unmatched brace or a {frame:N} width outside 1 to 9,
        // naming the problem.
        [[nodiscard]] static platform::Expected<FilenameTemplate, std::string> parse(std::string_view text);

        [[nodiscard]] bool has_frame() const noexcept { return m_frame; }
        [[nodiscard]] bool has_counter() const noexcept { return m_counter; }

        [[nodiscard]] std::string expand(const TemplateFields &fields) const;

        // The smallest n from 1 for which none of the names of frames 0 to frames - 1 exists.
        [[nodiscard]] uint64_t first_unused(
            TemplateFields fields, uint64_t frames, const std::function<bool(const std::string &)> &exists
        ) const;

      private:
        enum class Kind : uint8_t
        {
            Text,
            Model,
            Counter,
            Frame,
            Date,
        };
        struct Piece
        {
            Kind kind = Kind::Text;
            std::string text;   // Text only
            uint32_t width = 0; // Frame: the zero-padded width, 0 for none
        };

        std::vector<Piece> m_pieces;
        bool m_frame = false;
        bool m_counter = false;
    };

    // `time` as local YYYYMMDD.
    [[nodiscard]] std::string template_date(std::time_t time);

    // A path's file name without its last extension, as {model} gives it.
    [[nodiscard]] std::string model_name(const std::string &path);

    // Whether `path` names something that exists, for first_unused. A path that cannot be checked
    // (a directory without search permission, a name too long) counts as free, so the search ends
    // and the write reports the error.
    [[nodiscard]] bool name_taken(const std::string &path);
} // namespace viewer
