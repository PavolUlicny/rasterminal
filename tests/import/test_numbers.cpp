#include "tests/test.h"

#include "src/import/numbers.h"

#include <clocale>
#include <cmath>
#include <limits>
#include <string>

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

// A comma-decimal locale must not change how file text parses. Hosts without such a locale
// installed skip the check. The tests run on one thread, so setlocale races nothing.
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
        return;
    }
    ASSERT_TRUE(parsed == importer::Parsed::Number);
    ASSERT_TRUE(value == 1.5);
    ASSERT_TRUE(parsed_single == importer::Parsed::Number);
    ASSERT_TRUE(single == 2.25f);
    ASSERT_TRUE(comma == importer::Parsed::NotANumber);
}
