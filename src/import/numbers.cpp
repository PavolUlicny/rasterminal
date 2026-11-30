#include "src/import/numbers.h"

#include <cerrno>
#include <algorithm>
#include <cmath>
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
    } // namespace

    Parsed parse_double(const std::string &text, double &value)
    {
        return parse(text, value, to_double);
    }

    Parsed parse_float(const std::string &text, float &value)
    {
        return parse(text, value, to_float);
    }
} // namespace importer
