#include "src/import/formats/assimp_prechecks.h"

#include "src/import/formats/assimp_scan.h"
#include "src/platform/path.h"
#include "src/platform/stack_thread.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <ios>
#include <iosfwd>
#include <istream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pugixml.hpp"

namespace importer::assimp
{
    namespace
    {
        // Terragen's importer checks x * y * 2 in 32 bits. Walk the chunk layout and reject grids
        // whose declared height data exceeds the file before that multiplication can wrap.
        bool terragen_grid_fits_file(const std::string &path)
        {
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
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
            std::ifstream in(platform::utf8_path(base + "_d.3d"), std::ios::binary);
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
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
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
            const bool has_dimension = token.size() >= 4 && token.ends_with("nOFF");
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

        // Whether pugixml, which Assimp's XML readers use, would read a document that starts
        // with `head` as UTF-16 or UTF-32: a byte order mark, or '<' as a wide character.
        bool is_wide_xml(std::string_view head)
        {
            // pugixml's UTF-16 and UTF-32 cases; UTF-32 LE starts like UTF-16 LE.
            constexpr std::array<std::string_view, 6> kWide = {
                std::string_view("\xFE\xFF", 2), std::string_view("\xFF\xFE", 2),     std::string_view("\0<", 2),
                std::string_view("<\0", 2),      std::string_view("\0\0\xFE\xFF", 4), std::string_view("\0\0\0<", 4),
            };
            return std::ranges::any_of(kWide, [&](std::string_view prefix) { return head.starts_with(prefix); });
        }

        // The AMF checks below read bytes and would see no tags in a wide file.
        bool amf_is_wide(const std::string &path)
        {
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
            std::string head(4, '\0');
            if (!in.read(head.data(), static_cast<std::streamsize>(head.size())))
            {
                return false;
            }
            return is_wide_xml(head);
        }

        // AMF multiplies texture dimensions in 32 bits and infers a missing depth by division.
        bool amf_declared_textures_fit_file(const std::string &path)
        {
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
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
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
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
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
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
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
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

        // Assimp's Collada loader builds its node tree by recursion: a level for the visual scene,
        // each <node> nested in it and each node an <instance_node> brings in, and references can
        // form a cycle. A level took 1.2 KiB of stack in GCC Release builds, 32-bit and 64-bit,
        // and 2.9 KiB in a GCC Debug build with ASan; at COLLADA_LEVEL_BYTES a level, which
        // leaves room for other compilers, the deepest tree accepted fills half the load stack.
        constexpr size_t MAX_COLLADA_DEPTH = 2048;
        constexpr size_t COLLADA_LEVEL_BYTES = 4096;
        static_assert(MAX_COLLADA_DEPTH * COLLADA_LEVEL_BYTES * 2 <= platform::LOAD_STACK_BYTES);

        // One tag of a Collada document as the hierarchy walk sees it.
        struct ColladaTag
        {
            std::string_view name;
            bool closing = false;
            bool empty = false;
        };

        bool is_scene_node(const ColladaTag &tag)
        {
            return tag.name == "node" || tag.name == "visual_scene";
        }

        // next_xml_tag reads through the stream a character at a time, which on markup-heavy
        // Collada takes as long as Assimp's own parse. This skips text in bulk and reads plain
        // tags from the stream buffer, and leaves comments, CDATA, processing instructions and
        // declarations to next_xml_tag.
        int next_collada_tag(std::istream &in, std::string &tag)
        {
            if (!in.ignore(std::numeric_limits<std::streamsize>::max(), '<'))
            {
                return 0;
            }
            const int first = in.peek();
            if (first == '!' || first == '?')
            {
                in.unget();
                return next_xml_tag(in, tag);
            }
            // The stream buffer's own reads skip the per-call setup of the stream's.
            std::streambuf &buffer = *in.rdbuf();
            tag = "<";
            char quote = 0;
            for (;;)
            {
                const int next = buffer.sbumpc();
                if (next == std::char_traits<char>::eof())
                {
                    in.setstate(std::ios::eofbit);
                    return -1;
                }
                const auto c = static_cast<char>(next);
                tag.push_back(c);
                if (quote != 0)
                {
                    quote = c == quote ? 0 : quote;
                }
                else if (c == '"' || c == '\'')
                {
                    quote = c;
                }
                else if (c == '>')
                {
                    return 1;
                }
            }
        }

        // Calls `visit` with each tag after the <COLLADA> document element and the scene nodes
        // open around it, innermost last, until the document element closes. False when the
        // document is not Collada or its markup is malformed, which Assimp reports itself.
        bool walk_collada(
            std::istream &in, const std::function<void(const std::string &, const ColladaTag &, size_t)> &visit
        )
        {
            std::string tag;
            if (next_collada_tag(in, tag) != 1 || !opens_element(tag, "COLLADA") || tag[tag.size() - 2] == '/')
            {
                return false;
            }
            std::vector<bool> open; // each open element: whether it is a scene node
            size_t open_nodes = 0;
            for (;;)
            {
                const int result = next_collada_tag(in, tag);
                ColladaTag parsed;
                if (result <= 0 || !xml_tag(tag, parsed.name, parsed.closing, parsed.empty))
                {
                    return false;
                }
                if (parsed.closing)
                {
                    if (open.empty())
                    {
                        return true;
                    }
                    if (open.back())
                    {
                        open_nodes--;
                    }
                    open.pop_back();
                    continue;
                }
                visit(tag, parsed, open_nodes);
                if (!parsed.empty)
                {
                    const bool scene_node = is_scene_node(parsed);
                    open.push_back(scene_node);
                    if (scene_node)
                    {
                        open_nodes++;
                    }
                }
            }
        }

        // The key an <instance_node> inside a scene node names, which Assimp resolves to the
        // node or visual scene with that id, else to one with that name.
        std::optional<std::string> instance_key(const std::string &tag, const ColladaTag &parsed, size_t open_nodes)
        {
            if (parsed.name != "instance_node" || open_nodes == 0)
            {
                return std::nullopt;
            }
            std::optional<std::string> url = xml_attribute(tag, "url");
            if (!url || !url->starts_with('#'))
            {
                return std::nullopt;
            }
            return url->substr(1);
        }

        struct ColladaDepth
        {
            size_t levels = 0;
            bool cycle = false;
        };

        // The longest chain of recursion levels from any scene node: each scene node is a level
        // with edges to its children and to a vertex per key it references, which has edges to
        // every node the key may resolve to. Assimp leaves a missing id or name empty and names a
        // visual scene without one "Scene", and a key reaching several nodes counts each.
        ColladaDepth collada_reference_depth(std::istream &in, const std::set<std::string> &referenced)
        {
            std::map<std::string, uint32_t, std::less<>> keys;
            for (const std::string &key : referenced)
            {
                keys.emplace(key, static_cast<uint32_t>(keys.size()));
            }
            std::vector<std::pair<uint32_t, uint32_t>> children;   // parent node, child node
            std::vector<std::pair<uint32_t, uint32_t>> references; // node, key
            std::vector<std::pair<uint32_t, uint32_t>> resolves;   // key, node
            std::vector<uint32_t> open;                            // the open scene nodes' vertices
            uint32_t nodes = 0;
            const bool read = walk_collada(
                in,
                [&](const std::string &tag, const ColladaTag &parsed, size_t open_nodes)
                {
                    // Drops the scene nodes that closed since the previous tag.
                    open.resize(open_nodes);
                    if (const std::optional<std::string> key = instance_key(tag, parsed, open_nodes))
                    {
                        references.emplace_back(open.back(), keys.at(*key));
                    }
                    if (!is_scene_node(parsed))
                    {
                        return;
                    }
                    const uint32_t vertex = nodes++;
                    if (!open.empty())
                    {
                        children.emplace_back(open.back(), vertex);
                    }
                    const std::string fallback = parsed.name == "visual_scene" ? "Scene" : "";
                    for (const std::string &key :
                         { xml_attribute(tag, "id").value_or(""), xml_attribute(tag, "name").value_or(fallback) })
                    {
                        if (const auto found = keys.find(key); found != keys.end())
                        {
                            resolves.emplace_back(found->second, vertex);
                        }
                    }
                    if (!parsed.empty)
                    {
                        open.push_back(vertex);
                    }
                }
            );
            if (!read)
            {
                return {};
            }

            // Key k is vertex nodes + k; adjacency in compressed rows.
            const size_t vertices = size_t{ nodes } + keys.size();
            std::vector<uint32_t> first(vertices + 1, 0);
            std::vector<std::pair<uint32_t, uint32_t>> edges = std::move(children);
            for (const auto &[node, key] : references)
            {
                edges.emplace_back(node, nodes + key);
            }
            for (const auto &[key, node] : resolves)
            {
                edges.emplace_back(nodes + key, node);
            }
            for (const auto &edge : edges)
            {
                first[edge.first + 1]++;
            }
            for (size_t v = 0; v < vertices; ++v)
            {
                first[v + 1] += first[v];
            }
            std::vector<uint32_t> targets(edges.size());
            std::vector<uint32_t> fill(first.begin(), first.end() - 1);
            for (const auto &edge : edges)
            {
                targets[fill[edge.first]++] = edge.second;
            }

            // Depth-first, without recursion: a vertex reached again while it is on the stack
            // closes a cycle.
            enum class State : uint8_t
            {
                New,
                Open,
                Done,
            };
            std::vector<State> state(vertices, State::New);
            std::vector<size_t> depth(vertices, 0);
            std::vector<std::pair<uint32_t, uint32_t>> stack; // vertex, next edge
            ColladaDepth out;
            for (uint32_t root = 0; root < vertices; ++root)
            {
                if (state[root] != State::New)
                {
                    continue;
                }
                state[root] = State::Open;
                stack.emplace_back(root, first[root]);
                while (!stack.empty())
                {
                    auto &[vertex, edge] = stack.back();
                    if (edge < first[vertex + 1])
                    {
                        const uint32_t next = targets[edge++];
                        if (state[next] == State::Open)
                        {
                            return { .levels = 0, .cycle = true };
                        }
                        if (state[next] == State::New)
                        {
                            state[next] = State::Open;
                            stack.emplace_back(next, first[next]);
                        }
                        continue;
                    }
                    size_t below = 0;
                    for (uint32_t e = first[vertex]; e < first[vertex + 1]; ++e)
                    {
                        below = std::max(below, depth[targets[e]]);
                    }
                    depth[vertex] = below + (vertex < nodes ? 1 : 0);
                    out.levels = std::max(out.levels, depth[vertex]);
                    state[vertex] = State::Done;
                    stack.pop_back();
                }
            }
            return out;
        }

        // The deepest recursion Assimp's Collada hierarchy would take for the document in `in`,
        // which must be seekable; zero levels when it is not Collada.
        ColladaDepth collada_depth(std::istream &in)
        {
            std::set<std::string> referenced;
            size_t nesting = 0;
            const bool read = walk_collada(
                in,
                [&](const std::string &tag, const ColladaTag &parsed, size_t open_nodes)
                {
                    if (std::optional<std::string> key = instance_key(tag, parsed, open_nodes))
                    {
                        referenced.insert(std::move(*key));
                    }
                    nesting = std::max(nesting, open_nodes + (is_scene_node(parsed) ? 1 : 0));
                }
            );
            if (!read || referenced.empty())
            {
                return { .levels = read ? nesting : 0, .cycle = false };
            }
            in.clear();
            in.seekg(0);
            return collada_reference_depth(in, referenced);
        }

        std::string collada_depth_error(const ColladaDepth &depth, const std::string &path)
        {
            if (depth.cycle)
            {
                return "Collada nodes in '" + path + "' instance each other in a cycle";
            }
            if (depth.levels > MAX_COLLADA_DEPTH)
            {
                return "Collada node hierarchy in '" + path + "' is " + std::to_string(depth.levels) +
                       " levels deep, past the supported maximum of " + std::to_string(MAX_COLLADA_DEPTH);
            }
            return {};
        }

        // The walk reads bytes, so a document pugixml would read as UTF-16 or UTF-32 is rewritten
        // as UTF-8 first; pugixml parses and writes without recursion.
        void make_utf8(std::string &document)
        {
            if (!is_wide_xml(document))
            {
                return;
            }
            pugi::xml_document parsed;
            if (!parsed.load_buffer(document.data(), document.size()))
            {
                document.clear();
                return;
            }
            std::ostringstream out;
            parsed.save(out, "", pugi::format_raw, pugi::encoding_utf8);
            document = std::move(out).str();
        }

        std::string collada_file_error(const std::string &path)
        {
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
            std::string head(4, '\0');
            in.read(head.data(), static_cast<std::streamsize>(head.size()));
            head.resize(static_cast<size_t>(in.gcount()));
            in.clear();
            in.seekg(0);
            if (!is_wide_xml(head))
            {
                return collada_depth_error(collada_depth(in), path);
            }
            std::ostringstream bytes;
            bytes << in.rdbuf();
            std::string text = std::move(bytes).str();
            make_utf8(text);
            std::istringstream document(std::move(text));
            return collada_depth_error(collada_depth(document), path);
        }

        // A zip entry name as Assimp's archive reader keys it: '/' separators, no leading '.' or
        // '/', and "dir/../" folded. nullopt where Assimp's folding throws, which fails the import.
        std::optional<std::string> archive_key(std::string name)
        {
            std::ranges::replace(name, '\\', '/');
            name.erase(0, std::min(name.find_first_not_of("./"), name.size()));
            for (size_t at = name.find("/../"); at != std::string::npos; at = name.find("/../"))
            {
                const size_t previous = name.rfind('/', at - 1);
                if (previous == std::string::npos)
                {
                    return std::nullopt;
                }
                name.erase(previous, at + 3 - previous);
            }
            return name;
        }

        // The Collada document of a .zae archive as Assimp picks it: the entry its manifest's
        // first <dae_root> names, trimmed and without "file://", else the first .dae entry by
        // key. Empty when there is none to read, and nullopt for a manifest that names none,
        // where Assimp reads through a null pointer.
        std::optional<std::string> collada_archive_document(const std::string &path)
        {
            std::map<std::string, std::string> entries; // key to the first entry name with it
            (void)zip_entry_where(
                path,
                [&entries](std::string_view name)
                {
                    if (const std::optional<std::string> key = archive_key(std::string(name)))
                    {
                        entries.emplace(*key, name);
                    }
                    return false;
                }
            );
            const auto entry = [&](const std::optional<std::string> &key)
            {
                const auto found = key ? entries.find(*key) : entries.end();
                return found != entries.end() ? zip_entry(path, found->second) : std::string();
            };
            if (!entries.contains("manifest.xml"))
            {
                const auto first = std::ranges::find_if(
                    entries, [](const auto &named) { return lower_extension(named.first) == ".dae"; }
                );
                return first != entries.end() ? zip_entry(path, first->second) : std::string();
            }
            const std::string manifest = entry("manifest.xml");
            pugi::xml_document document;
            if (!document.load_buffer(manifest.data(), manifest.size()))
            {
                return std::string();
            }
            const pugi::xml_node root = document.find_node([](const pugi::xml_node &node)
                                                           { return std::string_view(node.name()) == "dae_root"; });
            if (!root)
            {
                return std::nullopt;
            }
            std::string name = root.text().as_string();
            const size_t begin = name.find_first_not_of(" \t\r\n");
            name.erase(0, begin == std::string::npos ? name.size() : begin);
            name.erase(name.find_last_not_of(" \t\r\n") + 1);
            if (name.starts_with("file://"))
            {
                name.erase(0, 7);
            }
            return entry(archive_key(name));
        }

        std::string collada_archive_error(const std::string &path)
        {
            std::optional<std::string> document = collada_archive_document(path);
            if (!document)
            {
                return "the manifest in '" + path + "' names no <dae_root> document";
            }
            make_utf8(*document);
            std::istringstream in(std::move(*document));
            return collada_depth_error(collada_depth(in), path);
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
        if (extension == ".zae")
        {
            return collada_archive_error(path);
        }
        // Assimp reads Collada from .xml too, which the check recognizes by its document element.
        if (extension == ".dae" || extension == ".xml")
        {
            return collada_file_error(path);
        }
        return {};
    }
} // namespace importer::assimp
