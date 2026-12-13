#include "tests/test.h"
#include "src/app/terminal/supersample.h"
#include "src/render/backend.h"

#include <cstdint>
#include <optional>
#include <string>

namespace
{
    constexpr uint64_t PLENTY = uint64_t{ 1 } << 40U;

    render::Limits limits(uint32_t max_dimension, uint64_t budget, uint32_t bytes_per_pixel)
    {
        return { .max_dimension = max_dimension, .target_budget = budget, .target_bytes_per_pixel = bytes_per_pixel };
    }

    void expect_contains(const std::string &text, const std::string &part)
    {
        if (text.find(part) == std::string::npos)
        {
            ASSERT_FAIL("'" + part + "' not in: " + text);
        }
    }
} // namespace

TEST(supersample, requested_factor_fits)
{
    const auto fit = app::fit_supersample(4, 1920, 1080, limits(16384, PLENTY, 4));
    ASSERT_TRUE(fit.has_value());
    ASSERT_EQ(fit->factor, 4u);
    ASSERT_TRUE(fit->reduced_by.empty());
}

TEST(supersample, reduced_by_dimension)
{
    // 8000 * 3 = 24000 and 8000 * 2 = 16000 against a 16384 limit.
    const auto fit = app::fit_supersample(4, 8000, 100, limits(16384, PLENTY, 4));
    ASSERT_TRUE(fit.has_value());
    ASSERT_EQ(fit->factor, 2u);
    expect_contains(fit->reduced_by, "16384 pixels per axis");
    expect_contains(fit->reduced_by, "32000x400");
}

TEST(supersample, reduced_by_budget)
{
    // Exactly factor 2's targets: factor 3 needs 9/4 of the budget.
    const uint64_t budget = uint64_t{ 1920 } * 1080 * 4 * 8;
    const auto fit = app::fit_supersample(4, 1920, 1080, limits(16384, budget, 8));
    ASSERT_TRUE(fit.has_value());
    ASSERT_EQ(fit->factor, 2u);
    expect_contains(fit->reduced_by, "budget");
}

TEST(supersample, error_at_factor_one)
{
    auto fit = app::fit_supersample(1, 20000, 10, limits(16384, PLENTY, 4));
    ASSERT_FALSE(fit.has_value());
    expect_contains(fit.error(), "16384 pixels per axis");

    fit = app::fit_supersample(2, 1000, 1000, limits(16384, 1000, 4));
    ASSERT_FALSE(fit.has_value());
    expect_contains(fit.error(), "budget");
}

// --supersample auto asks for the presenter's factor and fits it as an asked one, with the note
// saying the factor was auto's.
TEST(supersample, auto_takes_the_presenters_factor)
{
    render::Limits four = limits(16384, PLENTY, 4);
    four.max_supersample = 4;
    auto choice = app::choose_supersample(std::nullopt, 3, 1920, 1080, four);
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 3u);
    ASSERT_FALSE(choice->note.has_value());

    choice = app::choose_supersample(1, 3, 1920, 1080, four);
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 1u);
    ASSERT_FALSE(choice->note.has_value());

    // 8000 * 3 = 24000 and 8000 * 2 = 16000 against a 16384 limit.
    choice = app::choose_supersample(std::nullopt, 3, 8000, 100, four);
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 2u);
    ASSERT_TRUE(choice->note.has_value());
    expect_contains(*choice->note, "--supersample auto (3) reduced to 2");
}

// A backend whose largest factor is below the asked one renders at its largest and says so.
TEST(supersample, choice_is_capped_to_the_backends_largest_factor)
{
    auto choice = app::choose_supersample(3, 1, 1920, 1080, limits(16384, PLENTY, 4));
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 1u);
    ASSERT_TRUE(choice->note.has_value());
    expect_contains(*choice->note, "--supersample 3 reduced to 1: the backend's largest factor is 1");

    choice = app::choose_supersample(1, 1, 20000, 10, limits(16384, PLENTY, 4));
    ASSERT_FALSE(choice.has_value());
}
