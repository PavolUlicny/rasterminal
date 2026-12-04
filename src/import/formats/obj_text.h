#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

// The text rules OBJ and MTL share (Wavefront FILE FORMATS 4.2, appendix B1 and chapter 5).
namespace importer::obj
{
    // Space, tab, vertical tab and form feed separate tokens. Line ends are not blanks.
    [[nodiscard]] constexpr bool is_blank(char c) noexcept
    {
        return c == ' ' || c == '\t' || c == '\v' || c == '\f';
    }

    [[nodiscard]] std::string_view trim(std::string_view text) noexcept;

    // Skips a UTF-8 byte order mark. UTF-16 is not OBJ or MTL text: false, with `error` naming
    // `format`.
    [[nodiscard]] bool strip_byte_order_mark(std::string_view &text, std::string_view format, std::string &error);

    // Removes and returns the first token of `rest` (empty when only blanks remain).
    [[nodiscard]] std::string_view take_token(std::string_view &rest) noexcept;

    // The statements of OBJ or MTL text. Physical lines end at LF, CR LF or a lone CR. A line
    // whose first non-blank character is '#' is a comment. Any other line whose last
    // non-blank character is a backslash continues on the next physical line, the backslash
    // and the line break reading as one blank, unless a token starting with '#' comes before
    // the backslash and makes it part of a comment. Statements whose keyword `keeps_hash`
    // accepts read '#' as text, as names and file names do, so their backslash always
    // continues. Blank lines and comments are skipped.
    class Statements
    {
      public:
        using KeepsHash = bool (*)(std::string_view keyword) noexcept;

        // `first_line` numbers the first physical line of `text`.
        Statements(std::string_view text, uint64_t first_line, KeepsHash keeps_hash) noexcept
            : text_(text), line_(first_line), keeps_hash_(keeps_hash)
        {
        }

        // The next statement without its leading and trailing blanks, and the number of the
        // physical line it starts on. The view stays valid until the next call.
        [[nodiscard]] bool next(std::string_view &statement, uint64_t &line);

        // The number of the next physical line: `first_line` plus the lines consumed.
        [[nodiscard]] uint64_t line() const noexcept { return line_; }

      private:
        [[nodiscard]] std::string_view physical();

        std::string_view text_;
        size_t position_ = 0;
        uint64_t line_ = 1;
        KeepsHash keeps_hash_;
        std::string joined_;
    };

    // The position just past the first line end at or after `from` whose line does not end in
    // a backslash, so that no statement spans it whatever its keyword; npos when the text ends
    // first.
    // `complete` says whether `text` is the end of its file: if not, a line end at the very end
    // of `text` (a CR that may precede an LF) does not count.
    [[nodiscard]] size_t statement_boundary(std::string_view text, size_t from, bool complete) noexcept;
} // namespace importer::obj
