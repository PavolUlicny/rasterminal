#include "src/import/formats/assimp_off_scan.h"
#include "src/platform/path.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iosfwd>
#include <istream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        // True when a colour component is written as an integer: an optional sign and digits.
        bool off_integer_literal(std::string_view token)
        {
            size_t at = !token.empty() && (token[0] == '+' || token[0] == '-') ? 1 : 0;
            if (at == token.size())
            {
                return false;
            }
            for (; at < token.size(); at++)
            {
                if (token[at] < '0' || token[at] > '9')
                {
                    return false;
                }
            }
            return true;
        }

        // An OFF stream split into tokens and lines, since a vertex's colours run to the end of
        // its line.
        class OffStream
        {
          public:
            explicit OffStream(std::istream &in) : in_(in) {}

            bool token(std::string &out)
            {
                if (skip() == std::char_traits<char>::eof())
                {
                    return false;
                }
                out.clear();
                while (true)
                {
                    const int next = in_.peek();
                    if (next == std::char_traits<char>::eof() || next == '#' ||
                        std::isspace(static_cast<unsigned char>(next)) != 0)
                    {
                        return true;
                    }
                    out.push_back(static_cast<char>(in_.get()));
                }
            }

            // Positions the stream at the first character of the next non-blank, non-comment line.
            bool vertex_line_start() { return skip() != std::char_traits<char>::eof(); }

            bool line(std::string &out)
            {
                out.clear();
                int next = in_.get();
                if (next == std::char_traits<char>::eof())
                {
                    return false;
                }
                for (; next != std::char_traits<char>::eof() && next != '\n' && next != '\r'; next = in_.get())
                {
                    out.push_back(static_cast<char>(next));
                }
                // As Assimp's GetNextLine does, consume the whole run of line ends, so blank lines
                // are not vertex lines.
                while (next == '\n' || next == '\r')
                {
                    next = in_.peek();
                    if (next != '\n' && next != '\r')
                    {
                        break;
                    }
                    in_.get();
                }
                return true;
            }

          private:
            int skip()
            {
                for (;;)
                {
                    int next = in_.peek();
                    if (next == std::char_traits<char>::eof())
                    {
                        return next;
                    }
                    if (next == '#')
                    {
                        while ((next = in_.get()) != std::char_traits<char>::eof() && next != '\n' && next != '\r')
                        {
                        }
                        continue;
                    }
                    if (std::isspace(static_cast<unsigned char>(next)) == 0)
                    {
                        return next;
                    }
                    in_.get();
                }
            }

            // A view for the lifetime of the parse; the stream is never copied or stored.
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            std::istream &in_;
        };

        // The colour of one vertex line, whose tokens are `pieces`: `lead` coordinates and normal
        // components before it, `trail` texture coordinates after it.
        importer::assimp::OffColors::Line
        off_color_line(const std::vector<std::string_view> &pieces, size_t lead, size_t trail)
        {
            using importer::assimp::OffColors;
            OffColors::Line line;
            if (pieces.size() <= lead + trail)
            {
                return line;
            }
            const size_t components = pieces.size() - lead - trail;
            const auto first = pieces.begin() + static_cast<std::ptrdiff_t>(lead);
            const auto last = first + static_cast<std::ptrdiff_t>(components);
            const bool integers = std::all_of(first, last, off_integer_literal);
            const bool any_integer = std::any_of(first, last, off_integer_literal);
            if (components == 1 && integers)
            {
                line.form = OffColors::Form::Index;
                return line;
            }
            line.form = OffColors::Form::Malformed;
            if ((components != 3 && components != 4) || (any_integer && !integers))
            {
                return line;
            }
            const double top = integers ? 255.0 : 1.0;
            for (size_t c = 0; c < components; c++)
            {
                const std::string text(pieces[lead + c]);
                char *end = nullptr;
                errno = 0;
                const double value = std::strtod(text.c_str(), &end);
                // NaN fails both comparisons and is rejected with the out-of-range values.
                const bool in_range = value >= 0.0 && value <= top;
                if (errno != 0 || end != text.c_str() + text.size() || !in_range)
                {
                    return line;
                }
                line.rgba[c] = static_cast<float>(value / top);
            }
            line.translucent = components == 4 && line.rgba[3] < 1.0f;
            line.form = OffColors::Form::Rgba;
            return line;
        }

        bool off_count(std::string_view token, uint64_t &out)
        {
            if (token.empty() || token.find_first_not_of("0123456789") != std::string_view::npos)
            {
                return false;
            }
            errno = 0;
            out = std::strtoull(std::string(token).c_str(), nullptr, 10);
            return errno != ERANGE;
        }
    } // namespace

    OffColors off_vertex_colors(const std::string &path)
    {
        OffColors out;
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        if (!in)
        {
            return out;
        }
        // Assimp drops a UTF-8 byte order mark before it reads the keyword.
        char bom[3]{};
        if (!in.read(bom, sizeof(bom)) || bom[0] != '\xEF' || bom[1] != '\xBB' || bom[2] != '\xBF')
        {
            in.clear();
            in.seekg(0);
        }
        OffStream stream(in);
        std::string token;
        if (!stream.token(token))
        {
            return out;
        }
        // Assimp reads the keyword's prefixes in this order and leaves an unprefixed file
        // without them.
        const bool textured = token.compare(0, 2, "ST") == 0;
        size_t at = textured ? 2 : 0;
        const bool colors = token.size() > at && token[at] == 'C';
        at += colors ? 1 : 0;
        const bool normals = token.size() > at && token[at] == 'N';
        at += normals ? 1 : 0;
        bool homogeneous = token.size() > at && token[at] == '4';
        at += homogeneous ? 1 : 0;
        const bool dimensioned = token.size() > at && token[at] == 'n';
        at += dimensioned ? 1 : 0;
        std::string pending = token.substr(std::min(at, token.size()));
        if (pending.compare(0, 3, "OFF") == 0)
        {
            pending.erase(0, 3);
        }
        else
        {
            homogeneous = false;
        }
        const auto next = [&](std::string &piece)
        {
            if (!pending.empty())
            {
                piece = std::move(pending);
                pending.clear();
                return true;
            }
            return stream.token(piece);
        };

        uint64_t dimension = 3;
        if (dimensioned && (!next(token) || !off_count(token, dimension) || dimension > 3))
        {
            return out;
        }
        uint64_t counts[3]{};
        for (uint64_t &count : counts)
        {
            if (!next(token) || !off_count(token, count))
            {
                return out;
            }
        }
        if (!colors || counts[0] == 0 || !stream.vertex_line_start())
        {
            return out;
        }

        // The dimension is at most 3, so these are small.
        const size_t lead = static_cast<unsigned int>(dimension) + (homogeneous ? 1U : 0U) + (normals ? 3U : 0U);
        const size_t trail = textured ? 2U : 0U;
        std::vector<std::string_view> pieces;
        std::string line;
        for (uint64_t vertex = 0; vertex < counts[0]; vertex++)
        {
            if (!stream.line(line))
            {
                break;
            }
            // Assimp's colour reader stops at a comment.
            if (const size_t comment = line.find('#'); comment != std::string::npos)
            {
                line.resize(comment);
            }
            pieces.clear();
            for (size_t pos = 0; pos < line.size();)
            {
                if (std::isspace(static_cast<unsigned char>(line[pos])) != 0)
                {
                    pos++;
                    continue;
                }
                const size_t start = pos;
                while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos])) == 0)
                {
                    pos++;
                }
                pieces.emplace_back(line.data() + start, pos - start);
            }

            out.lines.push_back(off_color_line(pieces, lead, trail));
        }
        return out;
    }
} // namespace importer::assimp
