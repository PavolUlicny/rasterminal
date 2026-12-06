#pragma once

#include <cstdint>
#include <string>
#include <string_view>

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

    // A plain decimal: optional sign, digits with an optional point (at least one digit on
    // either side), optional exponent; no infinity, NaN or hexadecimal. The whole of `text`
    // must be the number. The result is rounded once from the text, exactly as parse_double and
    // parse_float round, without their allocation and locale call for the usual short numbers.
    [[nodiscard]] Parsed parse_decimal(std::string_view text, double &value);
    [[nodiscard]] Parsed parse_decimal(std::string_view text, float &value);
} // namespace importer
