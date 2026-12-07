#include "tests/test.h"
#include "src/platform/expected.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
    // The GPU factory's shape: a derived object returned as the base it implements.
    platform::Expected<std::unique_ptr<std::logic_error>, std::string> make(bool ok)
    {
        if (!ok)
        {
            return platform::Unexpected{ std::string("no device") };
        }
        return std::make_unique<std::invalid_argument>("derived");
    }
} // namespace

TEST(expected, holds_a_converted_value_or_an_error)
{
    auto good = make(true);
    ASSERT_TRUE(good.has_value());
    ASSERT_TRUE(std::string((*good)->what()) == "derived");
    const std::unique_ptr<std::logic_error> owned = std::move(good).value();
    ASSERT_TRUE(dynamic_cast<std::invalid_argument *>(owned.get()) != nullptr);

    auto bad = make(false);
    ASSERT_FALSE(bad);
    ASSERT_TRUE(bad.error() == "no device");
}

TEST(expected, unexpected_picks_the_error_when_both_halves_have_one_type)
{
    // Without the wrapper a string would be ambiguous between value and error.
    const platform::Expected<std::string, std::string> value = std::string("value");
    const platform::Expected<std::string, std::string> error = platform::Unexpected{ std::string("error") };
    ASSERT_TRUE(value.has_value());
    ASSERT_TRUE(value.value() == "value");
    ASSERT_FALSE(error.has_value());
    ASSERT_TRUE(error.error() == "error");
}
