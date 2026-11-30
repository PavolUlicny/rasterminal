#pragma once

#include <cstdint>
#include <string>

namespace importer
{
    enum class Parsed : uint8_t
    {
        Number,
        NotANumber, // empty, or not one number in full
        TooLarge,   // finite in the text but past the type's range; a too-small value rounds to 0
    };

    // Text formats write numbers with a '.' decimal point whatever the reader's locale, so these
    // parse in the C locale even when the process has set another one. The whole token must be
    // one number as strtod spells it, "inf" and "nan" included. A float is rounded once, from
    // the text, except under MinGW's msvcrt, which rounds it through a double.
    [[nodiscard]] Parsed parse_double(const std::string &text, double &value);
    [[nodiscard]] Parsed parse_float(const std::string &text, float &value);
} // namespace importer
