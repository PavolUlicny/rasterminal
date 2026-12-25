#include "tests/test.h"

#include "src/import/numbers.h"

#include <array>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

TEST(numbers, float_rounds_once_from_the_text)
{
    // FLT_MAX as printed with nine digits lies just above FLT_MAX in double but rounds to it.
    float value = 0.0f;
    ASSERT_TRUE(importer::parse_float("3.4028235e38", value) == importer::Parsed::Number);
    ASSERT_TRUE(value == std::numeric_limits<float>::max());
    ASSERT_TRUE(importer::parse_float("-3.4028235e38", value) == importer::Parsed::Number);
    ASSERT_TRUE(value == -std::numeric_limits<float>::max());
    ASSERT_TRUE(importer::parse_float("3.5e38", value) == importer::Parsed::TooLarge);
    ASSERT_TRUE(importer::parse_float("1e-50", value) == importer::Parsed::Number);
    ASSERT_TRUE(value == 0.0f);
}

TEST(numbers, double_ranges_and_tokens)
{
    double value = 0.0;
    ASSERT_TRUE(importer::parse_double("1e400", value) == importer::Parsed::TooLarge);
    ASSERT_TRUE(importer::parse_double("1e-400", value) == importer::Parsed::Number);
    ASSERT_TRUE(value == 0.0);
    ASSERT_TRUE(importer::parse_double("inf", value) == importer::Parsed::Number);
    ASSERT_TRUE(std::isinf(value));
    ASSERT_TRUE(importer::parse_double("", value) == importer::Parsed::NotANumber);
    ASSERT_TRUE(importer::parse_double("1.5x", value) == importer::Parsed::NotANumber);
    ASSERT_TRUE(importer::parse_double("1,5", value) == importer::Parsed::NotANumber);
}

// A comma-decimal locale must not change how file text parses. The tests run on one thread, so
// setlocale races nothing.
TEST(numbers, ignore_the_process_locale)
{
    const char *current = std::setlocale(LC_NUMERIC, nullptr); // NOLINT(concurrency-mt-unsafe)
    const std::string saved = current != nullptr ? current : "C";
    bool switched = false;
    for (const char *name : { "de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "de-DE" })
    {
        if (std::setlocale(LC_NUMERIC, name) != nullptr) // NOLINT(concurrency-mt-unsafe)
        {
            switched = true;
            break;
        }
    }
    double value = 0.0;
    double ignored = 0.0;
    float single = 0.0f;
    const importer::Parsed parsed = importer::parse_double("1.5", value);
    const importer::Parsed parsed_single = importer::parse_float("2.25", single);
    const importer::Parsed comma = importer::parse_double("1,5", ignored);
    std::setlocale(LC_NUMERIC, saved.c_str()); // NOLINT(concurrency-mt-unsafe)
    if (!switched)
    {
        SKIP("no locale with a decimal comma is installed");
    }
    ASSERT_TRUE(parsed == importer::Parsed::Number);
    ASSERT_TRUE(value == 1.5);
    ASSERT_TRUE(parsed_single == importer::Parsed::Number);
    ASSERT_TRUE(single == 2.25f);
    ASSERT_TRUE(comma == importer::Parsed::NotANumber);
}

namespace
{
    // Bit comparison, because Release tests build with fast math, which drops signed zeros
    // from value comparisons.
    template <typename T> bool same_bits(T a, T b)
    {
        std::array<unsigned char, sizeof(T)> x{};
        std::array<unsigned char, sizeof(T)> y{};
        std::memcpy(x.data(), &a, sizeof(T));
        std::memcpy(y.data(), &b, sizeof(T));
        return x == y;
    }
} // namespace

TEST(numbers, decimal_grammar)
{
    double value = 0.0;
    for (const char *text : { "1", "1.", ".5", "-0", "+3", "1e5", "1E-5", "-.25e+2", "007" })
    {
        ASSERT_TRUE(importer::parse_decimal(text, value) == importer::Parsed::Number);
    }
    for (const char *text : { "", "-", ".", "+.", "e5", "1e", "1e+", "inf", "-infinity", "nan", "0x1p3", "1.5.3", " 1",
                              "1 ", "1,5", "--1" })
    {
        ASSERT_TRUE(importer::parse_decimal(text, value) == importer::Parsed::NotANumber);
    }
    ASSERT_TRUE(importer::parse_decimal("-0", value) == importer::Parsed::Number);
    ASSERT_TRUE(same_bits(value, -0.0));
    ASSERT_TRUE(importer::parse_decimal("-.25e+2", value) == importer::Parsed::Number);
    ASSERT_TRUE(value == -25.0);
    ASSERT_TRUE(importer::parse_decimal("1e400", value) == importer::Parsed::TooLarge);
    ASSERT_TRUE(importer::parse_decimal("0e999999999999", value) == importer::Parsed::Number);
    ASSERT_TRUE(value == 0.0);
    // An exponent past the scanner's cap must not cancel against as many leading fraction
    // zeros: this is 10^9000000, not 1.
    ASSERT_TRUE(
        importer::parse_decimal("0." + std::string(999999, '0') + "1e10000000", value) == importer::Parsed::TooLarge
    );
    ASSERT_TRUE(
        importer::parse_double("0." + std::string(999999, '0') + "1e10000000", value) == importer::Parsed::TooLarge
    );
    // In range once the zeros are counted: some libc parsers clamp the exponent first and read 0.
    ASSERT_TRUE(
        importer::parse_decimal("0." + std::string(999999, '0') + "1e1000300", value) == importer::Parsed::Number
    );
    ASSERT_TRUE(value == 1e300);
    // Exactly halfway between 1 and the next double rounds to even; any nonzero digit after it,
    // however far, rounds up. The far digit lies past the 768 the parser keeps.
    const std::string halfway = "1.00000000000000011102230246251565404236316680908203125";
    ASSERT_TRUE(importer::parse_decimal(halfway, value) == importer::Parsed::Number);
    ASSERT_TRUE(value == 1.0);
    ASSERT_TRUE(importer::parse_decimal(halfway + std::string(2000, '0') + "1", value) == importer::Parsed::Number);
    ASSERT_TRUE(value == std::nextafter(1.0, 2.0));
    // The halfway point between 0x0010000000000001 and the next double has 768 significant
    // digits, the most any halfway point has, so its last one is the last the parser keeps. It
    // rounds to the even neighbor, and a nonzero digit after it, inside or past the 768, rounds up.
    const std::string longest =
        "2.2250738585072021241887014792022203290724052827943903781430313383743510731924419468675440"
        "643256388185138218821850243806999994773301300564988410779192874134192929720097048195199306"
        "799329096904278406473168204156592672863293363047467012331685298342215274451726083585965456"
        "631928283524478778779989431077978383369915928859455521371418112845825114558431922307989750"
        "439508685941245723089173894616936837232119137365897797772328669884035639025104444303545739"
        "673370658398105542045669382465841374760715598117657387762674766591238719993190400631733470"
        "900301279018817520344719025002806127777791679839109057858400646471594381051148915428277504"
        "117468219413395246668250343130618158782937900420539237507208336669324158000275839111885418"
        "8641513168478436313080237596295773983001708984375"
        "e-308";
    const double low = std::nextafter(std::numeric_limits<double>::min(), 1.0);
    const double high = std::nextafter(low, 1.0);
    ASSERT_TRUE(importer::parse_decimal(longest, value) == importer::Parsed::Number);
    ASSERT_TRUE(value == high);
    const std::string above = longest.substr(0, longest.size() - 5) + "1e-308";
    ASSERT_TRUE(importer::parse_decimal(above, value) == importer::Parsed::Number);
    ASSERT_TRUE(value == high);
    const std::string far_above = longest.substr(0, longest.size() - 5) + std::string(1000, '0') + "1e-308";
    ASSERT_TRUE(importer::parse_decimal(far_above, value) == importer::Parsed::Number);
    ASSERT_TRUE(value == high);
    const std::string below = longest.substr(0, longest.size() - 6) + "4" + std::string(1000, '9') + "e-308";
    ASSERT_TRUE(importer::parse_decimal(below, value) == importer::Parsed::Number);
    ASSERT_TRUE(value == low);

    float single = 0.0f;
    ASSERT_TRUE(importer::parse_decimal("3.4028235e38", single) == importer::Parsed::Number);
    ASSERT_TRUE(single == std::numeric_limits<float>::max());
    ASSERT_TRUE(importer::parse_decimal("3.5e38", single) == importer::Parsed::TooLarge);
    ASSERT_TRUE(importer::parse_decimal("1e-50", single) == importer::Parsed::Number);
    ASSERT_TRUE(single == 0.0f);
}

// The fast path must round exactly as strtod and strtof do. The samples cover short and long
// significands, exponents around the fast path's limits, and decimals near the points halfway
// between two floats, where rounding through a double could round twice.
TEST(numbers, decimal_rounds_as_strtod)
{
#if defined(__MINGW32__) && !defined(_UCRT)
    // MinGW replaces msvcrt's strtod with its own, while the importer's fallback calls msvcrt's, and
    // msvcrt has no strtof.
    SKIP("msvcrt and MinGW round decimals differently");
#endif
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto next = [&state]()
    {
        state ^= state << 13U;
        state ^= state >> 7U;
        state ^= state << 17U;
        return state;
    };
    std::vector<std::string> samples;
    for (int i = 0; i < 20000; i++)
    {
        const int digits = 1 + static_cast<int>(next() % 22U);
        std::string text = (next() % 2U) != 0 ? "-" : "";
        const int point = static_cast<int>(next() % static_cast<uint64_t>(digits + 1));
        for (int d = 0; d < digits; d++)
        {
            if (d == point)
            {
                text += '.';
            }
            text += static_cast<char>('0' + static_cast<int>(next() % 10U));
        }
        if ((next() % 3U) == 0)
        {
            text += "e" + std::to_string(static_cast<int>(next() % 90U) - 45);
        }
        samples.push_back(text);
    }
    for (int i = 0; i < 20000; i++)
    {
        auto bits = static_cast<uint32_t>(next());
        bits &= 0x7FFFFFFFU;
        float low = 0.0f;
        std::memcpy(&low, &bits, sizeof(low));
        if (!std::isfinite(low) || low >= std::numeric_limits<float>::max())
        {
            continue;
        }
        const float high = std::nextafter(low, std::numeric_limits<float>::infinity());
        const double halfway = (static_cast<double>(low) + static_cast<double>(high)) / 2.0;
        for (const int precision : { 9, 15, 16, 17 })
        {
            std::array<char, 64> buffer{};
            const int length = std::snprintf(buffer.data(), buffer.size(), "%.*g", precision, halfway);
            samples.emplace_back(buffer.data(), static_cast<size_t>(length));
        }
    }
    for (const std::string &text : samples)
    {
        double value = 0.0;
        const double reference = std::strtod(text.c_str(), nullptr);
        const importer::Parsed parsed = importer::parse_decimal(text, value);
        ASSERT_TRUE(parsed == (std::isinf(reference) ? importer::Parsed::TooLarge : importer::Parsed::Number));
        if (parsed == importer::Parsed::Number && !same_bits(value, reference))
        {
            ASSERT_FAIL("double " + text);
        }
        float single = 0.0f;
        const float reference_single = std::strtof(text.c_str(), nullptr);
        const importer::Parsed parsed_single = importer::parse_decimal(text, single);
        ASSERT_TRUE(
            parsed_single == (std::isinf(reference_single) ? importer::Parsed::TooLarge : importer::Parsed::Number)
        );
        if (parsed_single == importer::Parsed::Number && !same_bits(single, reference_single))
        {
            ASSERT_FAIL("float " + text);
        }
    }
}
