#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace importer::ply
{
    enum class Type : uint8_t
    {
        Int8,
        UInt8,
        Int16,
        UInt16,
        Int32,
        UInt32,
        Float32,
        Float64,
    };

    enum class Format : uint8_t
    {
        Ascii,
        BinaryLittleEndian,
        BinaryBigEndian,
    };

    struct Property
    {
        std::string name;
        Type type = Type::Float32; // list element type for list properties
        bool is_list = false;
        Type count_type = Type::UInt8; // list properties only
    };

    struct Element
    {
        std::string name;
        uint64_t count = 0;
        std::vector<Property> properties;
    };

    struct Header
    {
        Format format = Format::Ascii;
        std::string version;                    // "1.0"
        std::vector<std::string> comments;      // text after "comment ", as written
        std::vector<std::string> obj_info;      // text after "obj_info ", as written
        std::vector<std::string> ignored_lines; // header lines with no known keyword, whole line
        std::vector<Element> elements;
    };

    // One property's values for every row of its element, in the property's own type and in
    // host byte order. For a list property, row r's values are [offsets[r], offsets[r + 1]).
    struct Column
    {
        Type type = Type::Float32;
        std::vector<uint8_t> bytes;
        std::vector<uint32_t> offsets; // empty for scalar properties

        [[nodiscard]] size_t size() const noexcept; // number of stored values
        [[nodiscard]] double value(size_t index) const noexcept;
    };

    struct File
    {
        Header header;
        // columns[e][p] holds element e's property p.
        std::vector<std::vector<Column>> columns;
    };

    // Reads a whole PLY file. False with a reason that names the line, element or row on any
    // malformed input; `out` is then left empty.
    [[nodiscard]] bool read_file(const std::string &path, File &out, std::string &error);

    [[nodiscard]] size_t type_size(Type type) noexcept;
} // namespace importer::ply
