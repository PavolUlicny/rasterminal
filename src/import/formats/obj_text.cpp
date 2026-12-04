#include "src/import/formats/obj_text.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace importer::obj
{
    namespace
    {
        // The first CR or LF at or after `from`, or text.size(). The LF search runs in growing
        // windows: one over all the rest of the text would make a file of CR line ends quadratic.
        size_t line_end(std::string_view text, size_t from) noexcept
        {
            size_t at = from;
            size_t window = 256;
            while (at < text.size())
            {
                const char *begin = text.data() + at;
                const size_t length = std::min(window, text.size() - at);
                const void *lf = std::memchr(begin, '\n', length);
                const size_t lf_length =
                    lf != nullptr ? static_cast<size_t>(static_cast<const char *>(lf) - begin) : length;
                const void *cr = std::memchr(begin, '\r', lf_length);
                if (cr != nullptr)
                {
                    return at + static_cast<size_t>(static_cast<const char *>(cr) - begin);
                }
                if (lf != nullptr)
                {
                    return at + lf_length;
                }
                at += length;
                window = window >= text.size() / 2 ? text.size() : window * 2;
            }
            return text.size();
        }

        std::string_view trim_end(std::string_view text) noexcept
        {
            while (!text.empty() && is_blank(text.back()))
            {
                text.remove_suffix(1);
            }
            return text;
        }

        bool ends_in_backslash(std::string_view line) noexcept
        {
            const std::string_view content = trim_end(line);
            return !content.empty() && content.back() == '\\';
        }

        // A backslash inside a comment, which starts at a token beginning with '#', is part of
        // the comment and continues nothing. In a statement that keeps '#' as text there is no
        // comment.
        bool continues(std::string_view line, bool keeps_hash) noexcept
        {
            if (!ends_in_backslash(line))
            {
                return false;
            }
            if (keeps_hash)
            {
                return true;
            }
            const std::string_view content = trim_end(line);
            for (size_t i = 0; i < content.size(); i++)
            {
                if (content[i] == '#' && (i == 0 || is_blank(content[i - 1])))
                {
                    return false;
                }
            }
            return true;
        }
    } // namespace

    std::string_view trim(std::string_view text) noexcept
    {
        while (!text.empty() && is_blank(text.front()))
        {
            text.remove_prefix(1);
        }
        return trim_end(text);
    }

    bool strip_byte_order_mark(std::string_view &text, std::string_view format, std::string &error)
    {
        if (text.size() >= 3 && text.substr(0, 3) == "\xEF\xBB\xBF")
        {
            text.remove_prefix(3);
        }
        else if (text.size() >= 2 && (text.substr(0, 2) == "\xFE\xFF" || text.substr(0, 2) == "\xFF\xFE"))
        {
            error = std::string(format) + " is UTF-16 text; the format is ASCII";
            return false;
        }
        return true;
    }

    std::string_view take_token(std::string_view &rest) noexcept
    {
        size_t begin = 0;
        while (begin < rest.size() && is_blank(rest[begin]))
        {
            begin++;
        }
        size_t end = begin;
        while (end < rest.size() && !is_blank(rest[end]))
        {
            end++;
        }
        const std::string_view token = rest.substr(begin, end - begin);
        rest.remove_prefix(end);
        return token;
    }

    std::string_view Statements::physical()
    {
        const size_t end = line_end(text_, position_);
        const std::string_view content = text_.substr(position_, end - position_);
        position_ = end;
        if (position_ < text_.size())
        {
            const bool crlf = text_[position_] == '\r' && position_ + 1 < text_.size() && text_[position_ + 1] == '\n';
            position_ += crlf ? 2U : 1U;
        }
        line_++;
        return content;
    }

    bool Statements::next(std::string_view &statement, uint64_t &line)
    {
        while (position_ < text_.size())
        {
            line = line_;
            const std::string_view first = trim(physical());
            if (first.empty() || first.front() == '#')
            {
                continue;
            }
            std::string_view head = first;
            const bool keeps_hash = keeps_hash_ != nullptr && keeps_hash_(take_token(head));
            if (!continues(first, keeps_hash))
            {
                statement = first;
                return true;
            }
            joined_.assign(first.substr(0, first.size() - 1));
            bool more = true;
            while (more && position_ < text_.size())
            {
                const std::string_view part = trim_end(physical());
                more = continues(part, keeps_hash);
                joined_.push_back(' ');
                joined_.append(more ? part.substr(0, part.size() - 1) : part);
            }
            statement = trim(joined_);
            if (!statement.empty())
            {
                return true;
            }
        }
        return false;
    }

    size_t statement_boundary(std::string_view text, size_t from, bool complete) noexcept
    {
        size_t start = from;
        // The LF of a CR LF ends the line before it, not an empty line of its own.
        if (start > 0 && start < text.size() && text[start] == '\n' && text[start - 1] == '\r')
        {
            start--;
        }
        while (start > 0 && text[start - 1] != '\n' && text[start - 1] != '\r')
        {
            start--;
        }
        while (start < text.size())
        {
            const size_t end = line_end(text, start);
            if (end == text.size())
            {
                return std::string_view::npos;
            }
            size_t next = end + 1;
            if (text[end] == '\r')
            {
                if (next == text.size() && !complete)
                {
                    return std::string_view::npos;
                }
                if (next < text.size() && text[next] == '\n')
                {
                    next++;
                }
            }
            if (!ends_in_backslash(text.substr(start, end - start)))
            {
                return next;
            }
            start = next;
        }
        return std::string_view::npos;
    }
} // namespace importer::obj
