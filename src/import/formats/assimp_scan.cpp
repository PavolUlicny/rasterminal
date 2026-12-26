#include "src/import/formats/assimp_scan.h"

#include "src/import/numbers.h"
#include "src/platform/path.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <iosfwd>
#include <istream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "miniz.h"
#include "pugixml.hpp"

namespace importer::assimp
{
    namespace
    {
        uint32_t little_endian(const std::string &bytes, size_t at, size_t count)
        {
            uint32_t value = 0;
            for (size_t i = count; i-- > 0;)
            {
                value = (value << 8U) | static_cast<unsigned char>(bytes[at + i]);
            }
            return value;
        }

        std::string read_range(std::ifstream &in, uintmax_t offset, size_t count)
        {
            std::string bytes(count, '\0');
            if (!in.seekg(static_cast<std::streamoff>(offset), std::ios::beg) ||
                !in.read(bytes.data(), static_cast<std::streamsize>(count)))
            {
                return {};
            }
            return bytes;
        }

        // Compares the last bytes read, since a terminator that overlaps itself ("]]>" after a
        // closing ']') defeats a match counter that restarts on a mismatch.
        bool skip_through(std::istream &in, std::string_view terminator)
        {
            if (terminator.empty())
            {
                return true;
            }
            std::string recent;
            char c = 0;
            while (in.get(c))
            {
                if (recent.size() == terminator.size())
                {
                    recent.erase(recent.begin());
                }
                recent.push_back(c);
                if (recent == terminator)
                {
                    return true;
                }
            }
            return false;
        }

        // An ignore section of a DOCTYPE, its "<![" read: nested sections open with "<![" and
        // close with "]]>".
        bool skip_doctype_ignore(std::istream &in)
        {
            unsigned depth = 0;
            std::string recent;
            char c = 0;
            while (in.get(c))
            {
                if (recent.size() == 3)
                {
                    recent.erase(recent.begin());
                }
                recent.push_back(c);
                if (recent == "<![")
                {
                    depth++;
                    recent.clear();
                }
                else if (recent == "]]>")
                {
                    if (depth == 0)
                    {
                        return true;
                    }
                    depth--;
                    recent.clear();
                }
            }
            return false;
        }

        // The rest of a markup declaration such as a DOCTYPE, its "<!" read, as pugixml reads
        // it: quoted strings, comments and processing instructions are skipped whole, a nested
        // declaration opens with "<!" and closes with '>', and brackets are plain text.
        bool skip_xml_declaration(std::istream &in)
        {
            unsigned depth = 0;
            char c = 0;
            while (in.get(c))
            {
                if (c == '"' || c == '\'')
                {
                    const char quote = c;
                    while (in.get(c) && c != quote)
                    {
                    }
                    if (!in)
                    {
                        return false;
                    }
                }
                else if (c == '<')
                {
                    char next = 0;
                    if (!in.get(next))
                    {
                        return false;
                    }
                    if (next == '?')
                    {
                        if (!skip_through(in, "?>"))
                        {
                            return false;
                        }
                    }
                    else if (next != '!')
                    {
                        return false;
                    }
                    else if (in.peek() == '-')
                    {
                        in.get();
                        if (in.get() != '-' || !skip_through(in, "-->"))
                        {
                            return false;
                        }
                    }
                    else if (in.peek() == '[')
                    {
                        in.get();
                        if (!skip_doctype_ignore(in))
                        {
                            return false;
                        }
                    }
                    else
                    {
                        depth++;
                    }
                }
                else if (c == '>')
                {
                    if (depth == 0)
                    {
                        return true;
                    }
                    depth--;
                }
            }
            return false;
        }
    } // namespace

    Document::Document(std::string path)
        : path_(std::move(path)), in_(std::make_unique<std::ifstream>(platform::utf8_path(path_), std::ios::binary))
    {
    }

    Document::Document(std::string path, std::string unpacked)
        : path_(std::move(path)), in_(std::make_unique<std::istringstream>(std::move(unpacked))), unpacked_(true)
    {
    }

    std::istream &Document::text()
    {
        in_->clear();
        in_->seekg(0);
        return *in_;
    }

    bool is_wide_xml(std::string_view head)
    {
        // pugixml's UTF-16 and UTF-32 cases; UTF-32 LE starts like UTF-16 LE.
        constexpr std::array<std::string_view, 6> kWide = {
            std::string_view("\xFE\xFF", 2), std::string_view("\xFF\xFE", 2),     std::string_view("\0<", 2),
            std::string_view("<\0", 2),      std::string_view("\0\0\xFE\xFF", 4), std::string_view("\0\0\0<", 4),
        };
        return std::ranges::any_of(kWide, [&](std::string_view prefix) { return head.starts_with(prefix); });
    }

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

    std::string lower_extension(const std::string &path)
    {
        const size_t pos = path.find_last_of('.');
        if (pos == std::string::npos || pos + 1 == path.size())
        {
            return {};
        }
        std::string out = path.substr(pos);
        std::ranges::transform(out, out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return out;
    }

    uintmax_t file_bytes(const std::string &path)
    {
        std::error_code ec;
        const auto size = std::filesystem::file_size(platform::utf8_path(path), ec);
        return ec ? 0 : size;
    }

    std::string zip_entry_where(const std::string &path, const std::function<bool(std::string_view)> &wanted)
    {
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        const uintmax_t size = file_bytes(path);
        if (!in || size < 22)
        {
            return {};
        }
        // The end of central directory record closes the archive, before a comment of at most
        // 65535 bytes.
        const auto tail_size = static_cast<size_t>(std::min<uintmax_t>(size, 22 + 65535));
        const std::string tail = read_range(in, size - tail_size, tail_size);
        if (tail.size() != tail_size)
        {
            return {};
        }
        const size_t record = std::string_view(tail).rfind(std::string_view("PK\x05\x06", 4), tail_size - 22);
        if (record == std::string_view::npos)
        {
            return {};
        }
        const uint32_t entries = little_endian(tail, record + 10, 2);
        const uint32_t directory_size = little_endian(tail, record + 12, 4);
        const uint32_t directory_offset = little_endian(tail, record + 16, 4);
        if (uintmax_t{ directory_offset } + directory_size > size)
        {
            return {};
        }
        const std::string directory = read_range(in, directory_offset, directory_size);
        size_t at = 0;
        for (uint32_t entry = 0; entry < entries; entry++)
        {
            if (at + 46 > directory.size() || little_endian(directory, at, 4) != 0x02014b50U)
            {
                return {};
            }
            const uint32_t method = little_endian(directory, at + 10, 2);
            const uint32_t packed_size = little_endian(directory, at + 20, 4);
            const uint32_t name_size = little_endian(directory, at + 28, 2);
            const uint32_t extra_size = little_endian(directory, at + 30, 2);
            const uint32_t comment_size = little_endian(directory, at + 32, 2);
            const uint32_t local_offset = little_endian(directory, at + 42, 4);
            if (at + 46 + name_size > directory.size())
            {
                return {};
            }
            if (!wanted(std::string_view(directory).substr(at + 46, name_size)))
            {
                at += size_t{ 46 } + name_size + extra_size + comment_size;
                continue;
            }
            // The local header repeats the name and has an extra field of its own length.
            const std::string local = read_range(in, local_offset, 30);
            if (local.size() != 30 || little_endian(local, 0, 4) != 0x04034b50U)
            {
                return {};
            }
            const uintmax_t data =
                uintmax_t{ local_offset } + 30 + little_endian(local, 26, 2) + little_endian(local, 28, 2);
            if (data + packed_size > size)
            {
                return {};
            }
            std::string packed = read_range(in, data, packed_size);
            if (packed.size() != packed_size)
            {
                return {};
            }
            if (method == 0)
            {
                return packed;
            }
            if (method != 8)
            {
                return {};
            }
            size_t unpacked_size = 0;
            void *unpacked = tinfl_decompress_mem_to_heap(packed.data(), packed.size(), &unpacked_size, 0);
            if (unpacked == nullptr)
            {
                return {};
            }
            std::string contents(static_cast<const char *>(unpacked), unpacked_size);
            mz_free(unpacked);
            return contents;
        }
        return {};
    }

    std::string zip_entry(const std::string &path, std::string_view name)
    {
        return zip_entry_where(path, [name](std::string_view entry) { return entry == name; });
    }

    bool opens_element(const std::string &tag, std::string_view name)
    {
        if (tag.size() <= name.size() + 1 || tag[0] != '<' || tag[1] == '/')
        {
            return false;
        }
        if (std::string_view(tag).substr(1, name.size()) != name)
        {
            return false;
        }
        const char after = tag[1 + name.size()];
        return after == '>' || after == '/' || std::isspace(static_cast<unsigned char>(after)) != 0;
    }

    int next_xml_tag(std::istream &in, std::string &tag)
    {
        for (;;)
        {
            in.ignore(std::numeric_limits<std::streamsize>::max(), '<');
            if (!in.good())
            {
                return 0;
            }
            char first = 0;
            if (!in.get(first))
            {
                return -1;
            }
            if (first == '!')
            {
                char marker = 0;
                if (!in.get(marker))
                {
                    return -1;
                }
                if (marker == '-')
                {
                    char second = 0;
                    if (!in.get(second) || second != '-' || !skip_through(in, "-->"))
                    {
                        return -1;
                    }
                }
                else if (marker == '[')
                {
                    std::array<char, 6> suffix{};
                    if (!in.read(suffix.data(), static_cast<std::streamsize>(suffix.size())) ||
                        std::string_view(suffix.data(), suffix.size()) != "CDATA[" || !skip_through(in, "]]>"))
                    {
                        return -1;
                    }
                }
                else if (!skip_xml_declaration(in))
                {
                    return -1;
                }
                continue;
            }
            if (first == '?')
            {
                if (!skip_through(in, "?>"))
                {
                    return -1;
                }
                continue;
            }

            tag.clear();
            tag.push_back('<');
            tag.push_back(first);
            // Markup-heavy files are mostly tags. The stream buffer's own reads skip the setup the
            // stream does for every character.
            std::streambuf &buffer = *in.rdbuf();
            char quote = 0;
            for (;;)
            {
                const int next = buffer.sbumpc();
                if (next == std::char_traits<char>::eof())
                {
                    in.setstate(std::ios::eofbit | std::ios::failbit);
                    return -1;
                }
                const auto c = static_cast<char>(next);
                tag.push_back(c);
                if (quote != 0)
                {
                    quote = c == quote ? '\0' : quote;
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
    }

    bool read_document_element(std::istream &in, std::string_view name, pugi::xml_document &document)
    {
        std::string tag;
        if (next_xml_tag(in, tag) != 1 || !opens_element(tag, name))
        {
            return false;
        }
        if (tag[tag.size() - 2] != '/')
        {
            tag.insert(tag.size() - 1, "/");
        }
        return static_cast<bool>(document.load_buffer(tag.data(), tag.size()));
    }

    std::optional<double> xml_number(const std::string &text)
    {
        std::string trimmed = text;
        trimmed.erase(0, trimmed.find_first_not_of(" \t\r\n"));
        const size_t last = trimmed.find_last_not_of(" \t\r\n");
        trimmed.erase(last == std::string::npos ? 0 : last + 1);
        if (trimmed.empty())
        {
            return std::nullopt;
        }
        double value = 0.0;
        if (importer::parse_double(trimmed, value) != importer::Parsed::Number || !std::isfinite(value))
        {
            return std::nullopt;
        }
        return value;
    }

    bool capture_element(std::istream &in, const std::string &open, size_t limit, std::string &out)
    {
        const std::streampos tag_end = in.tellg();
        if (tag_end < std::streampos(0))
        {
            return false;
        }
        const std::streampos tag_start = tag_end - static_cast<std::streamoff>(open.size());
        size_t depth = open.size() >= 2 && open[open.size() - 2] == '/' ? 0 : 1;
        if (depth == 0)
        {
            out = open;
            return true;
        }
        std::string tag;
        while (depth > 0)
        {
            if (next_xml_tag(in, tag) != 1)
            {
                return false;
            }
            if (tag[1] == '/')
            {
                depth--;
            }
            else if (tag[tag.size() - 2] != '/')
            {
                depth++;
            }
        }
        const std::streampos end = in.tellg();
        if (end < std::streampos(0) || end < tag_start)
        {
            return false;
        }
        const auto size = static_cast<size_t>(end - tag_start);
        if (size > limit)
        {
            return false;
        }
        out.resize(size);
        in.seekg(tag_start);
        in.read(out.data(), static_cast<std::streamsize>(size));
        const bool read = static_cast<size_t>(in.gcount()) == size;
        in.clear();
        in.seekg(end);
        return read;
    }

    bool xml_tag(std::string_view tag, std::string_view &name, bool &closing, bool &empty)
    {
        if (tag.size() < 3 || tag.front() != '<')
        {
            return false;
        }
        closing = tag[1] == '/';
        const size_t start = closing ? 2 : 1;
        const size_t end = tag.find_first_of(" \t\r\n/>", start);
        if (end == std::string_view::npos || end == start)
        {
            return false;
        }
        name = tag.substr(start, end - start);
        empty = !closing && tag[tag.size() - 2] == '/';
        return true;
    }

    std::optional<std::string> xml_attribute(std::string_view tag, std::string_view name)
    {
        size_t pos = tag.find_first_of(" \t\r\n", 1);
        while (pos != std::string_view::npos)
        {
            pos = tag.find_first_not_of(" \t\r\n", pos);
            if (pos == std::string_view::npos || tag[pos] == '/' || tag[pos] == '>')
            {
                return std::nullopt;
            }
            const size_t key_end = tag.find_first_of("= \t\r\n/>", pos);
            if (key_end == std::string_view::npos)
            {
                return std::nullopt;
            }
            const std::string_view key = tag.substr(pos, key_end - pos);
            pos = tag.find_first_not_of(" \t\r\n", key_end);
            if (pos == std::string_view::npos || tag[pos] != '=')
            {
                return std::nullopt;
            }
            pos = tag.find_first_not_of(" \t\r\n", pos + 1);
            if (pos == std::string_view::npos || (tag[pos] != '"' && tag[pos] != '\''))
            {
                return std::nullopt;
            }
            const char quote = tag[pos];
            const size_t value_end = tag.find(quote, pos + 1);
            if (value_end == std::string_view::npos)
            {
                return std::nullopt;
            }
            if (key == name)
            {
                const std::string_view raw = tag.substr(pos + 1, value_end - pos - 1);
                if (raw.find_first_of("&\t\r\n") == std::string_view::npos)
                {
                    return std::string(raw);
                }
                std::string element = "<a v=";
                element.append(tag.substr(pos, value_end - pos + 1)).append("/>");
                pugi::xml_document document;
                if (!document.load_buffer(element.data(), element.size()))
                {
                    return std::string(raw);
                }
                return std::string(document.first_child().attribute("v").as_string());
            }
            pos = value_end + 1;
        }
        return std::nullopt;
    }
} // namespace importer::assimp
