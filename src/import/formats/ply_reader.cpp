#include "src/import/formats/ply_reader.h"

#include "src/import/byte_reader.h"
#include "src/import/numbers.h"
#include "src/platform/file.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace importer::ply
{
    namespace
    {
        constexpr size_t kBufferBytes = size_t{ 256 } * 1024;
        constexpr size_t kMaxHeaderLineBytes = size_t{ 64 } * 1024;
        constexpr size_t kMaxHeaderBytes = size_t{ 1024 } * 1024;
        // Offsets are uint32_t, and the final offset must stay below UINT32_MAX.
        constexpr uint64_t kMaxListValues = std::numeric_limits<uint32_t>::max() - 1;

        char ascii_lower(char c) noexcept
        {
            return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        }

        bool is_header_space(char c) noexcept
        {
            return c == ' ' || c == '\t';
        }

        bool is_body_space(char c) noexcept
        {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
        }

        bool is_integer_type(Type type) noexcept
        {
            return type == Type::Int8 || type == Type::UInt8 || type == Type::Int16 || type == Type::UInt16 ||
                   type == Type::Int32 || type == Type::UInt32;
        }

        bool is_signed_type(Type type) noexcept
        {
            return type == Type::Int8 || type == Type::Int16 || type == Type::Int32;
        }

        bool type_from_name(const std::string &name, Type &type) noexcept
        {
            if (name == "char" || name == "int8")
            {
                type = Type::Int8;
            }
            else if (name == "uchar" || name == "uint8")
            {
                type = Type::UInt8;
            }
            else if (name == "short" || name == "int16")
            {
                type = Type::Int16;
            }
            else if (name == "ushort" || name == "uint16")
            {
                type = Type::UInt16;
            }
            else if (name == "int" || name == "int32")
            {
                type = Type::Int32;
            }
            else if (name == "uint" || name == "uint32")
            {
                type = Type::UInt32;
            }
            else if (name == "float" || name == "float32")
            {
                type = Type::Float32;
            }
            else if (name == "double" || name == "float64")
            {
                type = Type::Float64;
            }
            else
            {
                return false;
            }
            return true;
        }

        std::string line_reason(size_t line, const std::string &reason)
        {
            return "line " + std::to_string(line) + ": " + reason;
        }

        std::string row_reason(const std::string &element, size_t row)
        {
            return "element " + element + " row " + std::to_string(row) + ": ";
        }

        std::string truncated_reason(const std::string &element, size_t row)
        {
            return "truncated in element " + element + " row " + std::to_string(row);
        }

        bool parse_decimal(const std::string &token, uint64_t &value) noexcept
        {
            if (token.empty())
            {
                return false;
            }
            uint64_t result = 0;
            for (const char c : token)
            {
                if (c < '0' || c > '9')
                {
                    return false;
                }
                const auto digit = static_cast<uint64_t>(c - '0');
                if (result > (std::numeric_limits<uint64_t>::max() - digit) / 10)
                {
                    return false;
                }
                result = (result * 10) + digit;
            }
            value = result;
            return true;
        }

        std::vector<std::string> split_tokens(const std::string &line)
        {
            std::vector<std::string> tokens;
            size_t position = 0;
            while (position < line.size())
            {
                while (position < line.size() && is_header_space(line[position]))
                {
                    position++;
                }
                if (position == line.size())
                {
                    break;
                }
                const size_t start = position;
                while (position < line.size() && !is_header_space(line[position]))
                {
                    position++;
                }
                tokens.emplace_back(line, start, position - start);
            }
            return tokens;
        }

        enum class LineResult : uint8_t
        {
            Ok,
            Eof,
            TooLong,
        };

        // Sequential reader over the whole file. The header consumes lines; the body then
        // continues from the unread bytes of the same buffer.
        class Stream
        {
          public:
            explicit Stream(std::FILE *file) : file_(file), buffer_(kBufferBytes) {}

            LineResult read_line(std::string &line)
            {
                line.clear();
                bool any = false;
                for (;;)
                {
                    while (begin_ < end_)
                    {
                        const char c = static_cast<char>(buffer_[begin_]);
                        begin_++;
                        consumed_++;
                        any = true;
                        // The first line settles whether a lone CR ends lines, as Rhino writes
                        // them. A binary body can start with an LF byte that is data.
                        if (c == '\r' && !line_end_known_ && (!ensure(1) || *peek() != '\n'))
                        {
                            cr_ends_lines_ = true;
                        }
                        if (c == '\n' || (c == '\r' && cr_ends_lines_))
                        {
                            line_end_known_ = true;
                            if (!line.empty() && line.back() == '\r')
                            {
                                line.pop_back();
                            }
                            return LineResult::Ok;
                        }
                        if (line.size() >= kMaxHeaderLineBytes)
                        {
                            return LineResult::TooLong;
                        }
                        line.push_back(c);
                    }
                    if (!refill())
                    {
                        return any ? LineResult::Ok : LineResult::Eof;
                    }
                }
            }

            bool next_token(std::string &token)
            {
                token.clear();
                for (;;)
                {
                    if (begin_ == end_ && !refill())
                    {
                        return false;
                    }
                    while (begin_ < end_ && is_body_space(static_cast<char>(buffer_[begin_])))
                    {
                        begin_++;
                        consumed_++;
                    }
                    if (begin_ < end_)
                    {
                        break;
                    }
                }
                for (;;)
                {
                    while (begin_ < end_ && !is_body_space(static_cast<char>(buffer_[begin_])))
                    {
                        token.push_back(static_cast<char>(buffer_[begin_]));
                        begin_++;
                        consumed_++;
                    }
                    if (begin_ < end_)
                    {
                        return true;
                    }
                    if (!refill())
                    {
                        return !token.empty();
                    }
                }
            }

            bool ensure(size_t count)
            {
                while (end_ - begin_ < count)
                {
                    if (!refill())
                    {
                        return false;
                    }
                }
                return true;
            }

            [[nodiscard]] const uint8_t *peek() const noexcept { return buffer_.data() + begin_; }

            void advance(size_t count) noexcept
            {
                begin_ += count;
                consumed_ += count;
            }

            [[nodiscard]] uint64_t consumed() const noexcept { return consumed_; }

          private:
            bool refill()
            {
                if (begin_ > 0)
                {
                    std::memmove(buffer_.data(), buffer_.data() + begin_, end_ - begin_);
                    end_ -= begin_;
                    begin_ = 0;
                }
                if (end_ == buffer_.size())
                {
                    return false;
                }
                const size_t got = std::fread(buffer_.data() + end_, 1, buffer_.size() - end_, file_);
                if (got == 0)
                {
                    return false;
                }
                end_ += got;
                return true;
            }

            std::FILE *file_ = nullptr;
            std::vector<uint8_t> buffer_;
            size_t begin_ = 0;
            size_t end_ = 0;
            uint64_t consumed_ = 0;
            bool line_end_known_ = false;
            bool cr_ends_lines_ = false;
        };

        bool parse_header(Stream &stream, Header &header, uint64_t &body_offset, std::string &error)
        {
            std::string line;
            if (stream.read_line(line) != LineResult::Ok)
            {
                error = "line 1: expected \"ply\"";
                return false;
            }
            if (line.size() >= 3 && line.starts_with("\xEF\xBB\xBF"))
            {
                line.erase(0, 3);
            }
            if (line.size() != 3 || ascii_lower(line[0]) != 'p' || ascii_lower(line[1]) != 'l' ||
                ascii_lower(line[2]) != 'y')
            {
                error = "line 1: expected \"ply\"";
                return false;
            }

            size_t line_number = 1;
            bool have_format = false;
            for (;;)
            {
                const LineResult result = stream.read_line(line);
                if (result == LineResult::TooLong)
                {
                    error = line_reason(line_number + 1, "header line is longer than 64 KB");
                    return false;
                }
                if (result == LineResult::Eof)
                {
                    error = line_reason(line_number + 1, "missing end_header");
                    return false;
                }
                line_number++;
                if (stream.consumed() > kMaxHeaderBytes)
                {
                    error = line_reason(line_number, "header is larger than 1 MB");
                    return false;
                }
                line.erase(0, std::min(line.find_first_not_of(" \t"), line.size()));
                if (line.empty())
                {
                    continue;
                }

                const size_t separator = line.find_first_of(" \t");
                const std::string keyword = line.substr(0, separator);
                if (keyword == "comment" || keyword == "obj_info")
                {
                    const std::string text =
                        separator == std::string::npos ? std::string() : line.substr(separator + 1);
                    if (keyword == "comment")
                    {
                        header.comments.push_back(text);
                    }
                    else
                    {
                        header.obj_info.push_back(text);
                    }
                    continue;
                }

                const std::vector<std::string> tokens = split_tokens(line);
                if (keyword == "format")
                {
                    if (tokens.size() != 3)
                    {
                        error = line_reason(line_number, "format takes a format name and a version");
                        return false;
                    }
                    if (have_format)
                    {
                        error = line_reason(line_number, "format appears more than once");
                        return false;
                    }
                    if (tokens[1] == "ascii")
                    {
                        header.format = Format::Ascii;
                    }
                    else if (tokens[1] == "binary_little_endian")
                    {
                        header.format = Format::BinaryLittleEndian;
                    }
                    else if (tokens[1] == "binary_big_endian")
                    {
                        header.format = Format::BinaryBigEndian;
                    }
                    else
                    {
                        error = line_reason(line_number, "unknown format \"" + tokens[1] + "\"");
                        return false;
                    }
                    if (tokens[2] != "1.0")
                    {
                        error = line_reason(line_number, "unsupported version \"" + tokens[2] + "\"");
                        return false;
                    }
                    header.version = tokens[2];
                    have_format = true;
                }
                else if (keyword == "element")
                {
                    if (tokens.size() != 3)
                    {
                        error = line_reason(line_number, "element takes a name and a count");
                        return false;
                    }
                    uint64_t count = 0;
                    if (!parse_decimal(tokens[2], count))
                    {
                        error = line_reason(
                            line_number, "element \"" + tokens[1] + "\" has an invalid count \"" + tokens[2] + "\""
                        );
                        return false;
                    }
                    header.elements.push_back(Element{ tokens[1], count, {} });
                }
                else if (keyword == "property")
                {
                    if (header.elements.empty())
                    {
                        error = line_reason(line_number, "property appears before the first element");
                        return false;
                    }
                    Element &element = header.elements.back();
                    Property property;
                    if (tokens.size() >= 2 && tokens[1] == "list")
                    {
                        if (tokens.size() != 5)
                        {
                            error =
                                line_reason(line_number, "a list property takes a count type, a value type and a name");
                            return false;
                        }
                        if (!type_from_name(tokens[2], property.count_type))
                        {
                            error = line_reason(line_number, "unknown property type \"" + tokens[2] + "\"");
                            return false;
                        }
                        if (!is_integer_type(property.count_type))
                        {
                            error = line_reason(line_number, "list count type \"" + tokens[2] + "\" is not an integer");
                            return false;
                        }
                        if (!type_from_name(tokens[3], property.type))
                        {
                            error = line_reason(line_number, "unknown property type \"" + tokens[3] + "\"");
                            return false;
                        }
                        property.name = tokens[4];
                        property.is_list = true;
                    }
                    else
                    {
                        if (tokens.size() != 3)
                        {
                            error = line_reason(line_number, "a property takes a type and a name");
                            return false;
                        }
                        if (!type_from_name(tokens[1], property.type))
                        {
                            error = line_reason(line_number, "unknown property type \"" + tokens[1] + "\"");
                            return false;
                        }
                        property.name = tokens[2];
                    }
                    const bool duplicate = std::ranges::any_of(
                        element.properties,
                        [&property](const Property &existing) { return existing.name == property.name; }
                    );
                    if (duplicate)
                    {
                        error = line_reason(
                            line_number, "element \"" + element.name + "\" repeats property \"" + property.name + "\""
                        );
                        return false;
                    }
                    element.properties.push_back(std::move(property));
                }
                else if (keyword == "end_header")
                {
                    if (tokens.size() != 1)
                    {
                        error = line_reason(line_number, "end_header takes no arguments");
                        return false;
                    }
                    if (!have_format)
                    {
                        error = line_reason(line_number, "header has no format");
                        return false;
                    }
                    body_offset = stream.consumed();
                    return true;
                }
                else
                {
                    header.ignored_lines.push_back(line);
                }
            }
        }

        bool check_sizes(const Header &header, uint64_t body, std::vector<size_t> &rows, std::string &error)
        {
            const bool binary = header.format != Format::Ascii;
            // All elements draw their rows from one budget, so many elements cannot
            // together declare more than the file holds while each one alone fits it. An
            // ASCII value costs a separator and a digit, except the file's last value, which
            // needs no separator after it.
            uint64_t budget = binary ? body : body + 1;
            for (const Element &element : header.elements)
            {
                if (element.count != 0 && element.properties.empty())
                {
                    error = "element " + element.name + " has no properties";
                    return false;
                }

                uint64_t minimum = 0;
                if (binary)
                {
                    for (const Property &property : element.properties)
                    {
                        const uint64_t add =
                            property.is_list ? type_size(property.count_type) : type_size(property.type);
                        if (minimum > std::numeric_limits<uint64_t>::max() - add)
                        {
                            minimum = std::numeric_limits<uint64_t>::max();
                            break;
                        }
                        minimum += add;
                    }
                }
                else
                {
                    size_t per_row = 0;
                    if (!checked_mul(element.properties.size(), 2, per_row))
                    {
                        error = "element " + element.name + " has too many properties";
                        return false;
                    }
                    minimum = per_row;
                }

                const std::string too_many = "element " + element.name + " declares " + std::to_string(element.count) +
                                             " rows, more than the file holds";
                if (minimum != 0 && element.count > std::numeric_limits<uint64_t>::max() / minimum)
                {
                    error = too_many;
                    return false;
                }
                const uint64_t total = element.count * minimum;
                if (total > budget)
                {
                    error = too_many;
                    return false;
                }
                budget -= total;

                size_t row_count = 0;
                if constexpr (sizeof(size_t) < sizeof(uint64_t))
                {
                    if (!to_size(element.count, row_count))
                    {
                        error = too_many;
                        return false;
                    }
                }
                else
                {
                    row_count = static_cast<size_t>(element.count);
                }
                rows.push_back(row_count);
            }
            return true;
        }

        bool prepare_columns(File &file, const std::vector<size_t> &rows, std::string &error)
        {
            file.columns.resize(file.header.elements.size());
            for (size_t e = 0; e < file.header.elements.size(); e++)
            {
                const Element &element = file.header.elements[e];
                std::vector<Column> &columns = file.columns[e];
                columns.resize(element.properties.size());
                for (size_t p = 0; p < element.properties.size(); p++)
                {
                    const Property &property = element.properties[p];
                    Column &column = columns[p];
                    column.type = property.type;
                    if (property.is_list)
                    {
                        if constexpr (sizeof(size_t) < sizeof(uint64_t))
                        {
                            if (rows[e] == std::numeric_limits<size_t>::max())
                            {
                                error = "element " + element.name + " is too large for this host";
                                return false;
                            }
                        }
                        column.offsets.assign(rows[e] + 1, 0);
                    }
                    else
                    {
                        size_t length = 0;
                        if (!checked_mul(rows[e], type_size(property.type), length))
                        {
                            error = "element " + element.name + " is too large for this host";
                            return false;
                        }
                        column.bytes.resize(length);
                    }
                }
            }
            return true;
        }

        bool read_binary_value(Stream &stream, Type type, ByteOrder order, uint8_t *destination)
        {
            const size_t size = type_size(type);
            if (!stream.ensure(size))
            {
                return false;
            }
            const uint8_t *const source = stream.peek();
            switch (type)
            {
            case Type::Int8:
            {
                const auto value = load<int8_t>(source, order);
                std::memcpy(destination, &value, sizeof(value));
                break;
            }
            case Type::UInt8:
            {
                const auto value = load<uint8_t>(source, order);
                std::memcpy(destination, &value, sizeof(value));
                break;
            }
            case Type::Int16:
            {
                const auto value = load<int16_t>(source, order);
                std::memcpy(destination, &value, sizeof(value));
                break;
            }
            case Type::UInt16:
            {
                const auto value = load<uint16_t>(source, order);
                std::memcpy(destination, &value, sizeof(value));
                break;
            }
            case Type::Int32:
            {
                const auto value = load<int32_t>(source, order);
                std::memcpy(destination, &value, sizeof(value));
                break;
            }
            case Type::UInt32:
            {
                const auto value = load<uint32_t>(source, order);
                std::memcpy(destination, &value, sizeof(value));
                break;
            }
            case Type::Float32:
            {
                const auto value = load<float>(source, order);
                std::memcpy(destination, &value, sizeof(value));
                break;
            }
            case Type::Float64:
            {
                const auto value = load<double>(source, order);
                std::memcpy(destination, &value, sizeof(value));
                break;
            }
            }
            stream.advance(size);
            return true;
        }

        bool decode_list_count(Type type, const uint8_t *bytes, uint64_t &count, std::string &error)
        {
            switch (type)
            {
            case Type::Int8:
            {
                int8_t value = 0;
                std::memcpy(&value, bytes, sizeof(value));
                if (value < 0)
                {
                    error = "negative list count";
                    return false;
                }
                count = static_cast<uint64_t>(static_cast<unsigned char>(value));
                return true;
            }
            case Type::UInt8:
            {
                uint8_t value = 0;
                std::memcpy(&value, bytes, sizeof(value));
                count = value;
                return true;
            }
            case Type::Int16:
            {
                int16_t value = 0;
                std::memcpy(&value, bytes, sizeof(value));
                if (value < 0)
                {
                    error = "negative list count";
                    return false;
                }
                count = static_cast<uint64_t>(value);
                return true;
            }
            case Type::UInt16:
            {
                uint16_t value = 0;
                std::memcpy(&value, bytes, sizeof(value));
                count = value;
                return true;
            }
            case Type::Int32:
            {
                int32_t value = 0;
                std::memcpy(&value, bytes, sizeof(value));
                if (value < 0)
                {
                    error = "negative list count";
                    return false;
                }
                count = static_cast<uint64_t>(value);
                return true;
            }
            case Type::UInt32:
            {
                uint32_t value = 0;
                std::memcpy(&value, bytes, sizeof(value));
                count = value;
                return true;
            }
            case Type::Float32:
            case Type::Float64:
                break;
            }
            error = "list count type is not an integer";
            return false;
        }

        bool store_signed(long long value, Type type, uint8_t *destination) noexcept
        {
            switch (type)
            {
            case Type::Int8:
            {
                if (value < std::numeric_limits<int8_t>::min() || value > std::numeric_limits<int8_t>::max())
                {
                    return false;
                }
                const auto narrowed = static_cast<int8_t>(value);
                std::memcpy(destination, &narrowed, sizeof(narrowed));
                return true;
            }
            case Type::Int16:
            {
                if (value < std::numeric_limits<int16_t>::min() || value > std::numeric_limits<int16_t>::max())
                {
                    return false;
                }
                const auto narrowed = static_cast<int16_t>(value);
                std::memcpy(destination, &narrowed, sizeof(narrowed));
                return true;
            }
            case Type::Int32:
            {
                if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max())
                {
                    return false;
                }
                const auto narrowed = static_cast<int32_t>(value);
                std::memcpy(destination, &narrowed, sizeof(narrowed));
                return true;
            }
            default:
                return false;
            }
        }

        bool store_unsigned(unsigned long long value, Type type, uint8_t *destination) noexcept
        {
            switch (type)
            {
            case Type::UInt8:
            {
                if (value > std::numeric_limits<uint8_t>::max())
                {
                    return false;
                }
                const auto narrowed = static_cast<uint8_t>(value);
                std::memcpy(destination, &narrowed, sizeof(narrowed));
                return true;
            }
            case Type::UInt16:
            {
                if (value > std::numeric_limits<uint16_t>::max())
                {
                    return false;
                }
                const auto narrowed = static_cast<uint16_t>(value);
                std::memcpy(destination, &narrowed, sizeof(narrowed));
                return true;
            }
            case Type::UInt32:
            {
                if (value > std::numeric_limits<uint32_t>::max())
                {
                    return false;
                }
                const auto narrowed = static_cast<uint32_t>(value);
                std::memcpy(destination, &narrowed, sizeof(narrowed));
                return true;
            }
            default:
                return false;
            }
        }

        bool parse_ascii_integer(const std::string &token, Type type, uint8_t *destination, std::string &error)
        {
            errno = 0;
            char *end = nullptr;
            if (is_signed_type(type))
            {
                const long long value = std::strtoll(token.c_str(), &end, 10);
                if (end != token.c_str() + token.size() || end == token.c_str())
                {
                    error = "value \"" + token + "\" is not an integer";
                    return false;
                }
                if (errno == ERANGE || !store_signed(value, type, destination))
                {
                    error = "value \"" + token + "\" does not fit the property type";
                    return false;
                }
                return true;
            }

            if (!token.empty() && (token.front() == '-' || token.front() == '+'))
            {
                error = "unsigned value \"" + token + "\" has a sign";
                return false;
            }
            const unsigned long long value = std::strtoull(token.c_str(), &end, 10);
            if (end != token.c_str() + token.size() || end == token.c_str())
            {
                error = "value \"" + token + "\" is not an integer";
                return false;
            }
            if (errno == ERANGE || !store_unsigned(value, type, destination))
            {
                error = "value \"" + token + "\" does not fit the property type";
                return false;
            }
            return true;
        }

        bool parse_ascii_float(const std::string &token, Type type, uint8_t *destination, std::string &error)
        {
            Parsed parsed = Parsed::Number;
            if (type == Type::Float32)
            {
                float value = 0.0f;
                parsed = parse_float(token, value);
                std::memcpy(destination, &value, sizeof(value));
            }
            else
            {
                double value = 0.0;
                parsed = parse_double(token, value);
                std::memcpy(destination, &value, sizeof(value));
            }
            if (parsed == Parsed::NotANumber)
            {
                error = "value \"" + token + "\" is not a number";
                return false;
            }
            if (parsed == Parsed::TooLarge)
            {
                error = "value \"" + token + "\" is out of range";
                return false;
            }
            return true;
        }

        bool parse_ascii_value(const std::string &token, Type type, uint8_t *destination, std::string &error)
        {
            if (is_integer_type(type))
            {
                return parse_ascii_integer(token, type, destination, error);
            }
            return parse_ascii_float(token, type, destination, error);
        }

        bool check_list_growth(
            const Element &element,
            size_t row,
            Column &column,
            uint64_t count,
            uint64_t needed,
            uint64_t remaining,
            size_t &old_size,
            std::string &error
        )
        {
            if (needed > remaining)
            {
                error = truncated_reason(element.name, row);
                return false;
            }
            const uint64_t values = column.offsets[row];
            if (count > kMaxListValues - values)
            {
                error = row_reason(element.name, row) + "list has more than 4294967294 values";
                return false;
            }
            if constexpr (sizeof(size_t) < sizeof(uint64_t))
            {
                if (count > std::numeric_limits<size_t>::max())
                {
                    error = row_reason(element.name, row) + "list has too many values for this host";
                    return false;
                }
            }
            size_t added = 0;
            size_t new_size = 0;
            old_size = column.bytes.size();
            if (!checked_mul(static_cast<size_t>(count), type_size(column.type), added) ||
                !checked_add(old_size, added, new_size))
            {
                error = row_reason(element.name, row) + "list is too large";
                return false;
            }
            column.bytes.resize(new_size);
            return true;
        }

        bool read_binary_body(
            Stream &stream, File &file, const std::vector<size_t> &rows, uint64_t total, std::string &error
        )
        {
            const ByteOrder order = file.header.format == Format::BinaryBigEndian ? ByteOrder::Big : ByteOrder::Little;
            for (size_t e = 0; e < file.header.elements.size(); e++)
            {
                const Element &element = file.header.elements[e];
                for (size_t r = 0; r < rows[e]; r++)
                {
                    for (size_t p = 0; p < element.properties.size(); p++)
                    {
                        const Property &property = element.properties[p];
                        Column &column = file.columns[e][p];
                        if (!property.is_list)
                        {
                            uint8_t *const destination = column.bytes.data() + (r * type_size(property.type));
                            if (!read_binary_value(stream, property.type, order, destination))
                            {
                                error = truncated_reason(element.name, r);
                                return false;
                            }
                            continue;
                        }

                        uint8_t count_bytes[8] = {};
                        if (!read_binary_value(stream, property.count_type, order, count_bytes))
                        {
                            error = truncated_reason(element.name, r);
                            return false;
                        }
                        uint64_t count = 0;
                        std::string reason;
                        if (!decode_list_count(property.count_type, count_bytes, count, reason))
                        {
                            error = row_reason(element.name, r) + reason;
                            return false;
                        }
                        size_t old_size = 0;
                        const uint64_t needed = count * type_size(property.type);
                        // A file that grew after it was sized reads past `total`.
                        const uint64_t remaining = stream.consumed() < total ? total - stream.consumed() : 0;
                        if (!check_list_growth(element, r, column, count, needed, remaining, old_size, error))
                        {
                            return false;
                        }
                        for (uint64_t i = 0; i < count; i++)
                        {
                            uint8_t *const destination =
                                column.bytes.data() + old_size + (static_cast<size_t>(i) * type_size(property.type));
                            if (!read_binary_value(stream, property.type, order, destination))
                            {
                                error = truncated_reason(element.name, r);
                                return false;
                            }
                        }
                        column.offsets[r + 1] = static_cast<uint32_t>(column.offsets[r] + count);
                    }
                }
            }
            return true;
        }

        bool
        read_ascii_body(Stream &stream, File &file, const std::vector<size_t> &rows, uint64_t total, std::string &error)
        {
            std::string token;
            for (size_t e = 0; e < file.header.elements.size(); e++)
            {
                const Element &element = file.header.elements[e];
                for (size_t r = 0; r < rows[e]; r++)
                {
                    for (size_t p = 0; p < element.properties.size(); p++)
                    {
                        const Property &property = element.properties[p];
                        Column &column = file.columns[e][p];
                        if (!stream.next_token(token))
                        {
                            error = truncated_reason(element.name, r);
                            return false;
                        }
                        if (!property.is_list)
                        {
                            uint8_t *const destination = column.bytes.data() + (r * type_size(property.type));
                            std::string reason;
                            if (!parse_ascii_value(token, property.type, destination, reason))
                            {
                                error = row_reason(element.name, r) + reason;
                                return false;
                            }
                            continue;
                        }

                        uint8_t count_bytes[8] = {};
                        std::string reason;
                        if (!parse_ascii_value(token, property.count_type, count_bytes, reason))
                        {
                            error = row_reason(element.name, r) + reason;
                            return false;
                        }
                        uint64_t count = 0;
                        if (!decode_list_count(property.count_type, count_bytes, count, reason))
                        {
                            error = row_reason(element.name, r) + reason;
                            return false;
                        }
                        size_t old_size = 0;
                        // One ASCII value costs at least two bytes: a digit and a separator.
                        const uint64_t needed = count * 2;
                        // A file that grew after it was sized reads past `total`.
                        const uint64_t remaining = stream.consumed() < total ? total - stream.consumed() : 0;
                        if (!check_list_growth(element, r, column, count, needed, remaining, old_size, error))
                        {
                            return false;
                        }
                        for (uint64_t i = 0; i < count; i++)
                        {
                            if (!stream.next_token(token))
                            {
                                error = truncated_reason(element.name, r);
                                return false;
                            }
                            uint8_t *const destination =
                                column.bytes.data() + old_size + (static_cast<size_t>(i) * type_size(property.type));
                            if (!parse_ascii_value(token, property.type, destination, reason))
                            {
                                error = row_reason(element.name, r) + reason;
                                return false;
                            }
                        }
                        column.offsets[r + 1] = static_cast<uint32_t>(column.offsets[r] + count);
                    }
                }
            }
            return true;
        }

        bool read_into(const std::string &path, File &file, std::string &error)
        {
            const std::unique_ptr<std::FILE, int (*)(std::FILE *)> handle(std::fopen(path.c_str(), "rb"), std::fclose);
            if (!handle)
            {
                error = "could not open the file";
                return false;
            }
            const int64_t size = platform::file_size(handle.get());
            if (size < 0)
            {
                error = "could not determine the file size";
                return false;
            }
            if (std::fseek(handle.get(), 0, SEEK_SET) != 0)
            {
                error = "could not rewind the file";
                return false;
            }

            Stream stream(handle.get());
            uint64_t body_offset = 0;
            if (!parse_header(stream, file.header, body_offset, error))
            {
                return false;
            }
            if (body_offset > static_cast<uint64_t>(size))
            {
                error = "file is shorter than its header";
                return false;
            }
            const uint64_t body = static_cast<uint64_t>(size) - body_offset;

            std::vector<size_t> rows;
            if (!check_sizes(file.header, body, rows, error))
            {
                return false;
            }
            if (!prepare_columns(file, rows, error))
            {
                return false;
            }
            if (file.header.format == Format::Ascii)
            {
                return read_ascii_body(stream, file, rows, static_cast<uint64_t>(size), error);
            }
            return read_binary_body(stream, file, rows, static_cast<uint64_t>(size), error);
        }
    } // namespace

    size_t type_size(Type type) noexcept
    {
        switch (type)
        {
        case Type::Int8:
        case Type::UInt8:
            return 1;
        case Type::Int16:
        case Type::UInt16:
            return 2;
        case Type::Int32:
        case Type::UInt32:
        case Type::Float32:
            return 4;
        case Type::Float64:
            return 8;
        }
        return 0;
    }

    size_t Column::size() const noexcept
    {
        return bytes.size() / type_size(type);
    }

    double Column::value(size_t index) const noexcept
    {
        assert(index < size());
        const uint8_t *const source = bytes.data() + (index * type_size(type));
        switch (type)
        {
        case Type::Int8:
        {
            int8_t stored = 0;
            std::memcpy(&stored, source, sizeof(stored));
            return static_cast<double>(stored);
        }
        case Type::UInt8:
        {
            uint8_t stored = 0;
            std::memcpy(&stored, source, sizeof(stored));
            return static_cast<double>(stored);
        }
        case Type::Int16:
        {
            int16_t stored = 0;
            std::memcpy(&stored, source, sizeof(stored));
            return static_cast<double>(stored);
        }
        case Type::UInt16:
        {
            uint16_t stored = 0;
            std::memcpy(&stored, source, sizeof(stored));
            return static_cast<double>(stored);
        }
        case Type::Int32:
        {
            int32_t stored = 0;
            std::memcpy(&stored, source, sizeof(stored));
            return static_cast<double>(stored);
        }
        case Type::UInt32:
        {
            uint32_t stored = 0;
            std::memcpy(&stored, source, sizeof(stored));
            return static_cast<double>(stored);
        }
        case Type::Float32:
        {
            float stored = 0.0F;
            std::memcpy(&stored, source, sizeof(stored));
            return static_cast<double>(stored);
        }
        case Type::Float64:
        {
            double stored = 0.0;
            std::memcpy(&stored, source, sizeof(stored));
            return stored;
        }
        }
        return 0.0;
    }

    bool read_file(const std::string &path, File &out, std::string &error)
    {
        out = File{};
        try
        {
            File file;
            if (!read_into(path, file, error))
            {
                out = File{};
                return false;
            }
            out = std::move(file);
            return true;
        }
        catch (const std::bad_alloc &)
        {
            out = File{};
            error = "out of memory";
            return false;
        }
        catch (const std::length_error &)
        {
            // A size that passes the checked size_t arithmetic can still exceed a
            // container's max_size, which is smaller on 32-bit hosts.
            out = File{};
            error = "the file is too large for this host";
            return false;
        }
    }
} // namespace importer::ply
