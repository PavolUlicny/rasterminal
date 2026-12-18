#include "src/viewer/filename_template.h"

#include "src/platform/expected.h"
#include "src/platform/path.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace viewer
{
    platform::Expected<FilenameTemplate, std::string> FilenameTemplate::parse(std::string_view text)
    {
        FilenameTemplate result;
        std::string literal;
        const auto flush = [&]
        {
            if (!literal.empty())
            {
                result.m_pieces.push_back({ .kind = Kind::Text, .text = std::move(literal), .width = 0 });
                literal.clear();
            }
        };
        size_t i = 0;
        while (i < text.size())
        {
            const char c = text[i];
            if (c == '}')
            {
                if (i + 1 < text.size() && text[i + 1] == '}')
                {
                    literal += '}';
                    i += 2;
                    continue;
                }
                return platform::Unexpected{ std::string("a } without its { (write }} for a brace)") };
            }
            if (c != '{')
            {
                literal += c;
                ++i;
                continue;
            }
            if (i + 1 < text.size() && text[i + 1] == '{')
            {
                literal += '{';
                i += 2;
                continue;
            }
            const size_t close = text.find('}', i + 1);
            if (close == std::string_view::npos)
            {
                return platform::Unexpected{ std::string("a { without its } (write {{ for a brace)") };
            }
            const std::string_view field = text.substr(i + 1, close - i - 1);
            Piece piece;
            if (field == "model")
            {
                piece.kind = Kind::Model;
            }
            else if (field == "n")
            {
                piece.kind = Kind::Counter;
                result.m_counter = true;
            }
            else if (field == "date")
            {
                piece.kind = Kind::Date;
            }
            else if (field == "frame")
            {
                piece.kind = Kind::Frame;
                result.m_frame = true;
            }
            else if (field.starts_with("frame:"))
            {
                const std::string_view width = field.substr(6);
                if (width.size() != 1 || width[0] < '1' || width[0] > '9')
                {
                    return platform::Unexpected{ "{" + std::string(field) + "}: the width must be 1 to 9" };
                }
                piece.kind = Kind::Frame;
                piece.width = static_cast<uint32_t>(width[0] - '0');
                result.m_frame = true;
            }
            else
            {
                return platform::Unexpected{ "{" + std::string(field) +
                                             "} is not a template; the templates are {model}, {n}, {frame}, "
                                             "{frame:N} and {date}" };
            }
            flush();
            result.m_pieces.push_back(std::move(piece));
            i = close + 1;
        }
        flush();
        return result;
    }

    std::string FilenameTemplate::expand(const TemplateFields &fields) const
    {
        std::string out;
        for (const Piece &piece : m_pieces)
        {
            switch (piece.kind)
            {
            case Kind::Text:
                out += piece.text;
                break;
            case Kind::Model:
                out += fields.model;
                break;
            case Kind::Counter:
                out += std::to_string(fields.n);
                break;
            case Kind::Date:
                out += fields.date;
                break;
            case Kind::Frame:
            {
                const std::string digits = std::to_string(fields.frame);
                if (digits.size() < piece.width)
                {
                    out.append(piece.width - digits.size(), '0');
                }
                out += digits;
                break;
            }
            }
        }
        return out;
    }

    uint64_t FilenameTemplate::first_unused(
        TemplateFields fields, uint64_t frames, const std::function<bool(const std::string &)> &exists
    ) const
    {
        for (fields.n = 1;; ++fields.n)
        {
            bool taken = false;
            for (fields.frame = 0; fields.frame < frames && !taken; ++fields.frame)
            {
                taken = exists(expand(fields));
            }
            // Without {n} every n gives the same names, so the first is as good as any.
            if (!taken || !m_counter)
            {
                return fields.n;
            }
        }
    }

    // glibc has a 64-bit time_t on 32-bit targets from 2.34, with _TIME_BITS=64. <ctime> brings
    // the version macros, which no public header declares.
    // NOLINTNEXTLINE(misc-include-cleaner)
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    static_assert(sizeof(std::time_t) == 8, "64-bit time_t required; build with -D_TIME_BITS=64");
#endif

    std::string template_date(std::time_t time)
    {
        std::tm local{};
#ifdef _WIN32
        localtime_s(&local, &time);
#else
        localtime_r(&time, &local);
#endif
        std::array<char, 16> text{};
        const size_t written = std::strftime(text.data(), text.size(), "%Y%m%d", &local);
        return { text.data(), written };
    }

    std::string model_name(const std::string &path)
    {
        return platform::path_utf8(platform::utf8_path(path).stem());
    }

    bool name_taken(const std::string &path)
    {
        std::error_code error;
        return std::filesystem::exists(platform::utf8_path(path), error);
    }
} // namespace viewer
