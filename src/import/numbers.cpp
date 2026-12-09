#include "src/import/numbers.h"

#include <cerrno>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

// The *_l parsers and locale objects are platform extensions of the C headers, which the
// <c...> forms do not name; the BSDs and macOS declare them in <xlocale.h>.
#include <locale.h> // NOLINT(hicpp-deprecated-headers,modernize-deprecated-headers)
#include <stdlib.h> // NOLINT(hicpp-deprecated-headers,modernize-deprecated-headers)
#if defined(__APPLE__) || defined(__FreeBSD__)
#include <xlocale.h>
#endif

// The decimal fast path relies on one exact IEEE operation (see CMakeLists.txt): keep /fp:fast's
// reciprocal division and contraction out of this file.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

namespace importer
{
    namespace
    {
#ifdef _WIN32
        using CLocale = _locale_t;

        CLocale c_locale()
        {
            static const CLocale locale = _create_locale(LC_ALL, "C");
            return locale;
        }

        double to_double(const char *text, char **end)
        {
            return _strtod_l(text, end, c_locale());
        }

#if defined(_MSC_VER) || defined(_UCRT)
        float to_float(const char *text, char **end)
        {
            return _strtof_l(text, end, c_locale());
        }
#else
        // MinGW's msvcrt.dll declares no _strtof_l, so the double rounds to float here. A value
        // up to halfway past FLT_MAX rounds to it; beyond is out of range, as strtof reports.
        float to_float(const char *text, char **end)
        {
            const double value = _strtod_l(text, end, c_locale());
            constexpr double kMax = std::numeric_limits<float>::max();
            const double halfway = kMax + std::ldexp(1.0, 103);
            if (std::isfinite(value) && std::fabs(value) > kMax)
            {
                if (std::fabs(value) < halfway)
                {
                    return value < 0.0 ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::max();
                }
                errno = ERANGE;
                return value < 0.0 ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
            }
            return static_cast<float>(value);
        }
#endif
#else
        // glibc declares locale_t in an internal header that <locale.h> includes.
        using CLocale = locale_t; // NOLINT(misc-include-cleaner)

        CLocale c_locale()
        {
            static const CLocale locale = newlocale(LC_ALL_MASK, "C", nullptr);
            return locale;
        }

        double to_double(const char *text, char **end)
        {
            return strtod_l(text, end, c_locale());
        }

        float to_float(const char *text, char **end)
        {
            return strtof_l(text, end, c_locale());
        }
#endif

        bool equals_ignoring_case(std::string_view text, std::string_view lower) noexcept
        {
            return text.size() == lower.size() &&
                   std::equal(
                       text.begin(), text.end(), lower.begin(),
                       [](char a, char b) { return (a >= 'A' && a <= 'Z' ? static_cast<char>(a - 'A' + 'a') : a) == b; }
                   );
        }

        template <typename T, typename Parse> Parsed parse(const std::string &text, T &value, Parse parse_with)
        {
            if (text.empty())
            {
                return Parsed::NotANumber;
            }
            // msvcrt, which MinGW links, spells no infinity or NaN, so these are read here.
            std::string_view word = text;
            const bool negative = word.front() == '-';
            if (negative || word.front() == '+')
            {
                word.remove_prefix(1);
            }
            if (equals_ignoring_case(word, "inf") || equals_ignoring_case(word, "infinity"))
            {
                value = negative ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity();
                return Parsed::Number;
            }
            if (equals_ignoring_case(word, "nan"))
            {
                value = std::numeric_limits<T>::quiet_NaN();
                return Parsed::Number;
            }
            char *end = nullptr;
            errno = 0;
            const T parsed = parse_with(text.c_str(), &end);
            if (end != text.c_str() + text.size())
            {
                return Parsed::NotANumber;
            }
            // ERANGE also marks an underflow, which rounds toward zero and is kept.
            if (errno == ERANGE && std::isinf(parsed))
            {
                return Parsed::TooLarge;
            }
            value = parsed;
            return Parsed::Number;
        }

        struct Decimal
        {
            uint64_t significand = 0;
            int64_t exponent = 0; // power of ten
            bool negative = false;
            bool exact = true; // false: more than 19 significant digits were dropped
        };

        bool is_digit(char c) noexcept
        {
            return c >= '0' && c <= '9';
        }

        bool scan_decimal(std::string_view text, Decimal &out) noexcept
        {
            const char *p = text.data();
            const char *const end = p + text.size();
            if (p != end && (*p == '+' || *p == '-'))
            {
                out.negative = *p == '-';
                ++p;
            }
            int digits = 0;
            bool any = false;
            const auto take = [&](char c, bool fraction)
            {
                any = true;
                if (digits == 0 && c == '0')
                {
                    out.exponent -= fraction ? 1 : 0;
                    return;
                }
                if (digits < 19)
                {
                    out.significand = (out.significand * 10U) + static_cast<uint64_t>(c - '0');
                    digits++;
                    out.exponent -= fraction ? 1 : 0;
                    return;
                }
                out.exact = false;
            };
            while (p != end && is_digit(*p))
            {
                take(*p++, false);
            }
            if (p != end && *p == '.')
            {
                ++p;
                while (p != end && is_digit(*p))
                {
                    take(*p++, true);
                }
            }
            if (!any)
            {
                return false;
            }
            if (p != end && (*p == 'e' || *p == 'E'))
            {
                ++p;
                bool negative_exponent = false;
                if (p != end && (*p == '+' || *p == '-'))
                {
                    negative_exponent = *p == '-';
                    ++p;
                }
                if (p == end || !is_digit(*p))
                {
                    return false;
                }
                int64_t exponent = 0;
                while (p != end && is_digit(*p))
                {
                    // Past this the value is zero or out of range, unless as many digits before
                    // it shift it back; the exact fallback reads the whole text either way.
                    if (exponent < 1000000)
                    {
                        exponent = (exponent * 10) + (*p - '0');
                    }
                    else
                    {
                        out.exact = false;
                    }
                    ++p;
                }
                out.exponent += negative_exponent ? -exponent : exponent;
            }
            return p == end;
        }

        // Clinger's fast path: a significand up to 2^53 and a power of ten up to 10^22 are both
        // exact doubles, so their one product or quotient is the correctly rounded value.
        bool fast_double(const Decimal &decimal, double &value) noexcept
        {
            // Arithmetic carried out in a wider type (x87 without SSE) rounds the result twice.
            constexpr bool kOneRounding = FLT_EVAL_METHOD == 0;
            constexpr std::array<double, 23> kPowers = { 1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
                                                         1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                                                         1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22 };
            if (!kOneRounding || !decimal.exact || decimal.significand > (uint64_t{ 1 } << 53U) ||
                decimal.exponent < -22 || decimal.exponent > 22)
            {
                return false;
            }
            auto magnitude = static_cast<double>(decimal.significand);
            if (decimal.exponent < 0)
            {
                magnitude /= kPowers.at(static_cast<size_t>(-decimal.exponent));
            }
            else
            {
                magnitude *= kPowers.at(static_cast<size_t>(decimal.exponent));
            }
            value = decimal.negative ? -magnitude : magnitude;
            return true;
        }

        // Rounding through the double rounds twice, which differs from one rounding only when the
        // double lands exactly on a point halfway between two floats; those, and results outside
        // the normal float range, take the slow path.
        bool fast_float(const Decimal &decimal, float &value) noexcept
        {
            double wide = 0.0;
            if (!fast_double(decimal, wide))
            {
                return false;
            }
            const double magnitude = std::fabs(wide);
            constexpr auto kMin = static_cast<double>(std::numeric_limits<float>::min());
            constexpr auto kMax = static_cast<double>(std::numeric_limits<float>::max());
            if (magnitude != 0.0 && (magnitude < kMin || magnitude > kMax))
            {
                return false;
            }
            uint64_t bits = 0;
            std::memcpy(&bits, &wide, sizeof(bits));
            constexpr uint64_t kBelowFloat = (uint64_t{ 1 } << 29U) - 1U;
            if ((bits & kBelowFloat) == (uint64_t{ 1 } << 28U))
            {
                return false;
            }
            value = static_cast<float>(wide);
            return true;
        }
        // A plain decimal rewritten for the libc parser. FreeBSD's clamps a long exponent before it
        // applies the shift of the digits, so `0.<10^6 zeros>1e10000000` comes back as zero. The
        // rewrite keeps the first 768 significant digits, as many as Windows' UCRT reads (it ignores
        // any after them), and folds the point and the leading zeros into the exponent, which then
        // stays within a few thousand.
        struct Normalized
        {
            std::string text; // sign, digits, 'e', exponent; no digits for a zero
            bool zero = true;
            bool negative = false;
            int64_t magnitude = 0; // the value lies in [10^(magnitude - 1), 10^magnitude)
        };

        // `text` has passed scan_decimal.
        Normalized normalize(std::string_view text)
        {
            constexpr size_t kKeptDigits = 768;
            constexpr int64_t kExponentCap = 1000000000000000; // past any text's digit count
            Normalized out;
            size_t i = 0;
            if (!text.empty() && (text[i] == '+' || text[i] == '-'))
            {
                out.negative = text[i] == '-';
                out.text += text[i];
                ++i;
            }
            int64_t point = 0; // where the point sits, counted from the first significant digit
            size_t kept = 0;
            bool fraction = false;
            bool sticky = false;
            for (; i < text.size() && (is_digit(text[i]) || text[i] == '.'); ++i)
            {
                const char c = text[i];
                if (c == '.')
                {
                    fraction = true;
                    continue;
                }
                if (out.zero && c == '0')
                {
                    point -= fraction ? 1 : 0;
                    continue;
                }
                out.zero = false;
                point += fraction ? 0 : 1;
                if (kept < kKeptDigits)
                {
                    out.text += c;
                    kept++;
                }
                else
                {
                    sticky = sticky || c != '0';
                }
            }
            if (out.zero)
            {
                return out;
            }
            // A nonzero digit past the kept ones puts the value above them. A halfway point between
            // two doubles has at most 768 significant digits, the 768th a 5 or, for a shorter one, a
            // 0, so raising a last kept 0 or 5 by one keeps the value on its side of every halfway
            // point without adding a digit.
            if (sticky && (out.text.back() == '0' || out.text.back() == '5'))
            {
                out.text.back() = static_cast<char>(out.text.back() + 1);
            }
            int64_t exponent = 0;
            bool negative_exponent = false;
            if (i < text.size())
            {
                ++i;
                if (i < text.size() && (text[i] == '+' || text[i] == '-'))
                {
                    negative_exponent = text[i] == '-';
                    ++i;
                }
                for (; i < text.size(); ++i)
                {
                    if (exponent < kExponentCap)
                    {
                        exponent = (exponent * 10) + (text[i] - '0');
                    }
                }
            }
            out.magnitude = point + (negative_exponent ? -exponent : exponent);
            out.text += 'e';
            out.text += std::to_string(out.magnitude - static_cast<int64_t>(kept));
            return out;
        }

        // Beyond these magnitudes every value overflows or rounds to zero in a double and a float.
        template <typename T, typename Parse> Parsed parse_plain(std::string_view text, T &value, Parse parse_with)
        {
            const Normalized normalized = normalize(text);
            if (normalized.zero || normalized.magnitude < -330)
            {
                value = normalized.negative ? -T{ 0 } : T{ 0 };
                return Parsed::Number;
            }
            if (normalized.magnitude > 310)
            {
                return Parsed::TooLarge;
            }
            return parse(normalized.text, value, parse_with);
        }

        template <typename T, typename Fast, typename Parse>
        Parsed parse_scanned(std::string_view text, const Decimal &decimal, T &value, Fast fast, Parse parse_with)
        {
            return fast(decimal, value) ? Parsed::Number : parse_plain(text, value, parse_with);
        }
    } // namespace

    Parsed parse_decimal(std::string_view text, double &value)
    {
        Decimal decimal;
        return scan_decimal(text, decimal) ? parse_scanned(text, decimal, value, fast_double, to_double)
                                           : Parsed::NotANumber;
    }

    Parsed parse_decimal(std::string_view text, float &value)
    {
        Decimal decimal;
        return scan_decimal(text, decimal) ? parse_scanned(text, decimal, value, fast_float, to_float)
                                           : Parsed::NotANumber;
    }

    Parsed parse_double(const std::string &text, double &value)
    {
        Decimal decimal;
        return scan_decimal(text, decimal) ? parse_scanned(text, decimal, value, fast_double, to_double)
                                           : parse(text, value, to_double);
    }

    Parsed parse_float(const std::string &text, float &value)
    {
        Decimal decimal;
        return scan_decimal(text, decimal) ? parse_scanned(text, decimal, value, fast_float, to_float)
                                           : parse(text, value, to_float);
    }
} // namespace importer
