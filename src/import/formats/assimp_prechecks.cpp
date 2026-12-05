#include "src/import/formats/assimp_prechecks.h"

#include "src/import/formats/assimp_scan.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iosfwd>
#include <istream>
#include <limits>
#include <string>
#include <string_view>

namespace importer::assimp
{
    namespace
    {
        // Terragen's importer checks x * y * 2 in 32 bits. Walk the chunk layout and reject grids
        // whose declared height data exceeds the file before that multiplication can wrap.
        bool terragen_grid_fits_file(const std::string &path)
        {
            std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
            if (!in)
            {
                // Leave an unreadable file to Assimp's own open error.
                return true;
            }
            char magic[16];
            if (!in.read(magic, sizeof magic))
            {
                return false;
            }
            // Leave unrelated malformed files to the importer.
            if (std::memcmp(magic, "TERRAGEN", 8) != 0 || std::memcmp(magic + 8, "TERRAIN ", 8) != 0)
            {
                return true;
            }
            const uintmax_t size = file_bytes(path);
            uint32_t grid_x = 0;
            uint32_t grid_y = 0;
            char tag[4];
            while (in.read(tag, sizeof tag))
            {
                if (std::memcmp(tag, "EOF ", 4) == 0)
                {
                    return true;
                }
                if (std::memcmp(tag, "XPTS", 4) == 0 || std::memcmp(tag, "YPTS", 4) == 0 ||
                    std::memcmp(tag, "SIZE", 4) == 0)
                {
                    char value[2];
                    if (!in.read(value, sizeof value))
                    {
                        return false;
                    }
                    const auto raw = static_cast<uint16_t>(
                        (static_cast<unsigned>(static_cast<unsigned char>(value[0]))) |
                        ((static_cast<unsigned>(static_cast<unsigned char>(value[1]))) << 8u)
                    );
                    if (tag[0] == 'X')
                    {
                        grid_x = raw;
                    }
                    else if (tag[0] == 'Y')
                    {
                        grid_y = raw;
                    }
                    else
                    {
                        grid_x = static_cast<uint32_t>(raw) + 1u;
                        grid_y = static_cast<uint32_t>(raw) + 1u;
                    }
                }
                else if (std::memcmp(tag, "SCAL", 4) == 0)
                {
                    if (!in.seekg(12, std::ios::cur))
                    {
                        return false;
                    }
                }
                else if (std::memcmp(tag, "CRAD", 4) == 0)
                {
                    if (!in.seekg(4, std::ios::cur))
                    {
                        return false;
                    }
                }
                else if (std::memcmp(tag, "CRVM", 4) == 0)
                {
                    if (!in.seekg(1, std::ios::cur))
                    {
                        return false;
                    }
                }
                else if (std::memcmp(tag, "ALTW", 4) == 0)
                {
                    if (!in.seekg(4, std::ios::cur))
                    {
                        return false;
                    }
                    if (grid_x >= 2 && grid_y >= 2)
                    {
                        const std::streamoff pos = in.tellg();
                        if (pos < 0 || static_cast<uintmax_t>(pos) > size)
                        {
                            return false;
                        }
                        const auto remaining = size - static_cast<uintmax_t>(pos);
                        const uint64_t required = static_cast<uint64_t>(grid_x) * grid_y * 2u;
                        if (remaining < required)
                        {
                            return false;
                        }
                    }
                }
                // Chunk bodies end on four-byte boundaries.
                const std::streamoff pos = in.tellg();
                const auto aligned = ((static_cast<uintmax_t>(pos) + 3u) & ~static_cast<uintmax_t>(3));
                if (pos < 0 || !in.seekg(static_cast<std::streamoff>(aligned), std::ios::beg))
                {
                    return false;
                }
            }
            return true;
        }

        // Unreal's loader checks vertex indices against numTris instead of numVert. Validate
        // the fixed-size _d.3d records before it can rewire or overrun them.
        bool unreal_triangle_indices_in_bounds(const std::string &path)
        {
            std::string base;
            if (lower_extension(path) == ".3d")
            {
                const size_t underscore = path.find_last_of('_');
                if (underscore == std::string::npos)
                {
                    return true;
                }
                base = path.substr(0, underscore);
            }
            else
            {
                const size_t dot_pos = path.find_last_of('.');
                if (dot_pos == std::string::npos)
                {
                    return true;
                }
                base = path.substr(0, dot_pos);
            }
            std::ifstream in(std::filesystem::u8path(base + "_d.3d"), std::ios::binary);
            if (!in)
            {
                return true;
            }
            char header[48];
            if (!in.read(header, sizeof header))
            {
                return true;
            }
            const auto le16 = [](const char *bytes)
            {
                return static_cast<unsigned>(static_cast<unsigned char>(bytes[0])) |
                       (static_cast<unsigned>(static_cast<unsigned char>(bytes[1])) << 8u);
            };
            const unsigned num_tris = le16(header);
            const unsigned num_vert = le16(header + 2);
            for (unsigned i = 0; i < num_tris; i++)
            {
                char record[6];
                in.seekg(48 + (static_cast<long>(i) * 16), std::ios::beg);
                if (!in.read(record, sizeof record))
                {
                    return true;
                }
                if (le16(record) >= num_vert || le16(record + 2) >= num_vert || le16(record + 4) >= num_vert)
                {
                    return false;
                }
            }
            return true;
        }

        // Bound OFF's unchecked allocations by the minimum bytes each declared item needs.
        bool off_declared_counts_fit_file(const std::string &path)
        {
            std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
            if (!in)
            {
                return true;
            }
            auto next_token = [&](std::string &token)
            {
                token.clear();
                for (;;)
                {
                    const int next = in.peek();
                    if (next == std::char_traits<char>::eof())
                    {
                        return false;
                    }
                    if (std::isspace(static_cast<unsigned char>(next)) != 0)
                    {
                        in.get();
                        continue;
                    }
                    if (next != '#')
                    {
                        break;
                    }
                    char c = 0;
                    while (in.get(c) && c != '\n' && c != '\r')
                    {
                    }
                }
                while (token.size() <= 64)
                {
                    const int next = in.peek();
                    if (next == std::char_traits<char>::eof() || std::isspace(static_cast<unsigned char>(next)) != 0 ||
                        next == '#')
                    {
                        return !token.empty();
                    }
                    token.push_back(static_cast<char>(in.get()));
                }
                return false;
            };

            std::string token;
            if (!next_token(token))
            {
                return false;
            }
            const bool has_header = token.find_first_not_of("0123456789") != std::string::npos;
            const bool has_dimension = token.size() >= 4 && token.compare(token.size() - 4, 4, "nOFF") == 0;
            if (has_header && !next_token(token))
            {
                return false;
            }
            // Assimp reads `coordinates` numbers from each vertex line: the nOFF dimension, its
            // leading digits as strtoul10 reads them, or 3.
            uint64_t coordinates = 3;
            if (has_dimension)
            {
                if (!next_token(token))
                {
                    return false;
                }
                coordinates = 0;
                for (size_t i = 0;
                     i < token.size() && coordinates <= 3 && std::isdigit(static_cast<unsigned char>(token[i])) != 0;
                     i++)
                {
                    coordinates = (coordinates * 10u) + static_cast<uint64_t>(token[i] - '0');
                }
                // Assimp refuses the file before it allocates anything.
                if (coordinates > 3)
                {
                    return true;
                }
                if (!next_token(token))
                {
                    return false;
                }
            }
            uint64_t counts[3]{};
            for (size_t i = 0; i < 3; i++)
            {
                if (token.empty() || token.find_first_not_of("0123456789") != std::string::npos)
                {
                    return false;
                }
                errno = 0;
                counts[i] = std::strtoull(token.c_str(), nullptr, 10);
                if (errno == ERANGE)
                {
                    return false;
                }
                if (i + 1 < 3 && !next_token(token))
                {
                    return false;
                }
            }
            // A vertex line holds a digit and a separator per coordinate, and is a line of at least
            // two bytes even with none; a face line is at least two bytes.
            const uint64_t bytes_per_vertex = std::max<uint64_t>(2u, 2u * coordinates);
            const uintmax_t size = file_bytes(path);
            if (counts[0] > size / bytes_per_vertex)
            {
                return false;
            }
            const uintmax_t vertex_bytes = counts[0] * bytes_per_vertex;
            return counts[1] <= (size - vertex_bytes) / 2u;
        }

        bool parse_xml_uint(std::string_view value, uint64_t &out)
        {
            std::string decoded;
            decoded.reserve(std::min(value.size(), size_t{ 64 }));
            for (size_t pos = 0; pos < value.size();)
            {
                if (value[pos] != '&')
                {
                    if (decoded.size() == 64)
                    {
                        return false;
                    }
                    decoded.push_back(value[pos++]);
                    continue;
                }
                if (pos + 3 >= value.size() || value[pos + 1] != '#')
                {
                    return false;
                }
                size_t digit = pos + 2;
                int base = 10;
                if (value[digit] == 'x' || value[digit] == 'X')
                {
                    base = 16;
                    digit++;
                }
                const size_t semicolon = value.find(';', digit);
                if (semicolon == std::string_view::npos || semicolon == digit)
                {
                    return false;
                }
                const std::string code_digits(value.substr(digit, semicolon - digit));
                char *end = nullptr;
                errno = 0;
                const unsigned long code = std::strtoul(code_digits.c_str(), &end, base);
                if (errno == ERANGE || end == nullptr || *end != '\0' || code > 0x7F || decoded.size() == 64)
                {
                    return false;
                }
                decoded.push_back(static_cast<char>(code));
                pos = semicolon + 1;
            }

            const char *cursor = decoded.c_str();
            while (std::isspace(static_cast<unsigned char>(*cursor)) != 0)
            {
                cursor++;
            }
            if (*cursor == '+')
            {
                cursor++;
            }
            if (*cursor < '0' || *cursor > '9')
            {
                return false;
            }
            char *end = nullptr;
            errno = 0;
            out = std::strtoull(cursor, &end, 10);
            if (errno == ERANGE || end == nullptr)
            {
                return false;
            }
            while (std::isspace(static_cast<unsigned char>(*end)) != 0)
            {
                end++;
            }
            return *end == '\0';
        }

        bool amf_texture_dimensions_fit(std::string_view attributes, uintmax_t size)
        {
            uint64_t width = 0;
            uint64_t height = 0;
            uint64_t depth = 0;
            bool saw_width = false;
            bool saw_height = false;
            bool saw_depth = false;
            size_t pos = attributes.find_first_of(" \t\r\n/>", 1);
            if (pos == std::string_view::npos)
            {
                return false;
            }
            while (pos < attributes.size())
            {
                while (pos < attributes.size() && std::isspace(static_cast<unsigned char>(attributes[pos])) != 0)
                {
                    pos++;
                }
                if (pos == attributes.size() || attributes[pos] == '/' || attributes[pos] == '>')
                {
                    break;
                }
                const size_t name_start = pos;
                while (pos < attributes.size() && std::isspace(static_cast<unsigned char>(attributes[pos])) == 0 &&
                       attributes[pos] != '=' && attributes[pos] != '/' && attributes[pos] != '>')
                {
                    pos++;
                }
                const std::string_view name = attributes.substr(name_start, pos - name_start);
                while (pos < attributes.size() && std::isspace(static_cast<unsigned char>(attributes[pos])) != 0)
                {
                    pos++;
                }
                if (name.empty() || pos == attributes.size() || attributes[pos] != '=')
                {
                    return false;
                }
                pos++;
                while (pos < attributes.size() && std::isspace(static_cast<unsigned char>(attributes[pos])) != 0)
                {
                    pos++;
                }
                if (pos == attributes.size() || (attributes[pos] != '"' && attributes[pos] != '\''))
                {
                    return false;
                }
                const char quote = attributes[pos++];
                const size_t value_start = pos;
                const size_t value_end = attributes.find(quote, value_start);
                if (value_end == std::string_view::npos)
                {
                    return false;
                }
                const std::string_view value = attributes.substr(value_start, value_end - value_start);
                const auto set_dimension = [&](uint64_t &out, bool &seen)
                {
                    if (seen || !parse_xml_uint(value, out))
                    {
                        return false;
                    }
                    seen = true;
                    return true;
                };
                if ((name == "width" && !set_dimension(width, saw_width)) ||
                    (name == "height" && !set_dimension(height, saw_height)) ||
                    (name == "depth" && !set_dimension(depth, saw_depth)))
                {
                    return false;
                }
                pos = value_end + 1;
            }
            if (!saw_width || !saw_height || width == 0 || height == 0)
            {
                return true;
            }
            constexpr uint64_t u32_max = std::numeric_limits<uint32_t>::max();
            if (width > u32_max || height > u32_max || width > u32_max / height)
            {
                return false;
            }
            const uint64_t plane = width * height;
            return plane <= size && (!saw_depth || depth == 0 || (depth <= u32_max && depth <= size / plane));
        }

        // Whether pugixml, which Assimp's AMF reader uses, would read the file as UTF-16 or
        // UTF-32: a byte order mark, or '<' as a wide character. The checks below read bytes and
        // would see no tags in such a file.
        bool amf_is_wide(const std::string &path)
        {
            std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
            std::string head(4, '\0');
            if (!in.read(head.data(), static_cast<std::streamsize>(head.size())))
            {
                return false;
            }
            // pugixml's UTF-16 and UTF-32 cases; UTF-32 LE starts like UTF-16 LE.
            constexpr std::array<std::string_view, 6> kWide = {
                std::string_view("\xFE\xFF", 2), std::string_view("\xFF\xFE", 2),     std::string_view("\0<", 2),
                std::string_view("<\0", 2),      std::string_view("\0\0\xFE\xFF", 4), std::string_view("\0\0\0<", 4),
            };
            return std::any_of(
                kWide.begin(), kWide.end(), [&](std::string_view prefix) { return head.rfind(prefix, 0) == 0; }
            );
        }

        // AMF multiplies texture dimensions in 32 bits and infers a missing depth by division.
        bool amf_declared_textures_fit_file(const std::string &path)
        {
            std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
            if (!in)
            {
                return true;
            }
            const uintmax_t size = file_bytes(path);
            std::string tag;
            for (;;)
            {
                const int result = next_xml_tag(in, tag);
                if (result <= 0)
                {
                    return result == 0;
                }
                if (!opens_element(tag, "texture"))
                {
                    continue;
                }
                if (!amf_texture_dimensions_fit(tag, size))
                {
                    return false;
                }
            }
        }

        struct LineHead
        {
            std::string keyword;
            uint64_t value = 0;
            bool has_value = false;
            bool overflow = false;
        };

        // Read a line's first word and unsigned value without retaining the rest of the line.
        bool read_line_head(std::istream &in, LineHead &out, size_t chunk_limit = std::numeric_limits<size_t>::max())
        {
            out = {};
            enum class State : uint8_t
            {
                Leading,
                Keyword,
                Gap,
                Digits,
                Rest,
            };
            State state = State::Leading;
            bool read_any = false;
            size_t line_chars = 0;
            char c = 0;
            while (in.get(c))
            {
                read_any = true;
                if (c == '\n' || c == '\r')
                {
                    return true;
                }
                const bool space = std::isspace(static_cast<unsigned char>(c)) != 0;
                if (state == State::Leading)
                {
                    if (!space)
                    {
                        out.keyword.push_back(c);
                        state = State::Keyword;
                    }
                }
                else if (state == State::Keyword)
                {
                    if (space)
                    {
                        state = State::Gap;
                    }
                    else if (out.keyword.size() <= 16)
                    {
                        out.keyword.push_back(c);
                    }
                }
                else if (state == State::Gap)
                {
                    if (!space)
                    {
                        if (c >= '0' && c <= '9')
                        {
                            out.has_value = true;
                            out.value = static_cast<uint64_t>(c - '0');
                            state = State::Digits;
                        }
                        else
                        {
                            state = State::Rest;
                        }
                    }
                }
                else if (state == State::Digits)
                {
                    if (c < '0' || c > '9')
                    {
                        state = State::Rest;
                    }
                    else
                    {
                        const auto digit = static_cast<uint64_t>(c - '0');
                        if (out.value > (std::numeric_limits<uint64_t>::max() - digit) / 10u)
                        {
                            out.overflow = true;
                        }
                        else if (!out.overflow)
                        {
                            out.value = (out.value * 10u) + digit;
                        }
                    }
                }
                if (++line_chars == chunk_limit)
                {
                    return true;
                }
            }
            return read_any;
        }

        // Bound MD5's unchecked vector resizes by the minimum line length for each item.
        bool md5_declared_counts_fit_file(const std::string &path)
        {
            std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
            if (!in)
            {
                return true;
            }
            const uintmax_t size = file_bytes(path);
            LineHead line;
            while (read_line_head(in, line))
            {
                uint64_t minimum_line_bytes = 0;
                if (line.keyword == "numverts")
                {
                    minimum_line_bytes = 12;
                }
                else if (line.keyword == "numtris")
                {
                    minimum_line_bytes = 10;
                }
                else if (line.keyword == "numweights")
                {
                    minimum_line_bytes = 16;
                }
                else
                {
                    continue;
                }
                if (line.overflow || (line.has_value && line.value > size / minimum_line_bytes))
                {
                    return false;
                }
            }
            return in.eof();
        }

        // NFF tessellation and AC3D subdivision grow by 4^N with no useful upstream bound.
        bool ac_subdivision_within_bounds(const std::string &path)
        {
            std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
            if (!in)
            {
                return true;
            }
            LineHead line;
            while (read_line_head(in, line))
            {
                if (line.keyword != "subdiv")
                {
                    continue;
                }
                if (line.overflow || (line.has_value && line.value > 6))
                {
                    return false;
                }
            }
            return in.eof();
        }

        bool nff_tessellation_within_bounds(const std::string &path)
        {
            std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
            if (!in)
            {
                return true;
            }
            LineHead line;
            while (read_line_head(in, line, 4095))
            {
                if (line.keyword != "tess")
                {
                    continue;
                }
                if (line.overflow || (line.has_value && line.value > 8))
                {
                    return false;
                }
            }
            return in.eof();
        }
    } // namespace

    std::string precheck(std::string_view extension, const std::string &path)
    {
        if (extension == ".bvh" || extension == ".csm")
        {
            const std::string format = extension == ".bvh" ? "BVH" : "CSM";
            return format + " motion-capture format is unsupported because it provides no model geometry";
        }
        if (extension == ".md5anim" || extension == ".md5camera")
        {
            return "MD5 animation and camera files hold no model geometry";
        }
        // XML allows UTF-16 and UTF-32, but AMF exporters write UTF-8 and the texture check
        // reads bytes.
        if (extension == ".amf" && amf_is_wide(path))
        {
            return "'" + path + "' is AMF in UTF-16 or UTF-32, which is unsupported; save it as UTF-8";
        }
        if (extension == ".amf" && !amf_declared_textures_fit_file(path))
        {
            return "declared texture size in '" + path + "' exceeds the file size";
        }
        if (extension == ".ter" && !terragen_grid_fits_file(path))
        {
            return "declared terrain grid exceeds the size of '" + path + "'";
        }
        if (extension == ".md5mesh" && !md5_declared_counts_fit_file(path))
        {
            return "declared element counts in '" + path + "' exceed the file size";
        }
        if ((extension == ".nff" || extension == ".enff") && !nff_tessellation_within_bounds(path))
        {
            return "tessellation level in '" + path + "' exceeds the supported maximum of 8";
        }
        if (extension == ".off" && !off_declared_counts_fit_file(path))
        {
            return "declared vertex or face count in '" + path + "' exceeds the file size";
        }
        if ((extension == ".ac" || extension == ".acc" || extension == ".ac3d") && !ac_subdivision_within_bounds(path))
        {
            return "subdivision level in '" + path + "' exceeds the supported maximum of 6";
        }
        if ((extension == ".3d" || extension == ".uc") && !unreal_triangle_indices_in_bounds(path))
        {
            return "triangle vertex index in '" + path + "' exceeds the vertex count";
        }
        return {};
    }
} // namespace importer::assimp
