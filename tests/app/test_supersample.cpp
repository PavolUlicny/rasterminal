#include "tests/test.h"
#include "src/app/common/supersample.h"
#include "src/app/terminal/presentation.h"
#include "src/frame/frame_input.h"
#include "src/output/protocol.h"
#include "src/render/backend.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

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

TEST(supersample, reduced_by_pixel_count)
{
    // 1920 * 1080 * 9 is over 16 million pixels and 1920 * 1080 * 4 under.
    render::Limits capped = limits(16384, PLENTY, 4);
    capped.max_render_pixels = 16'000'000;
    const auto fit = app::fit_supersample(4, 1920, 1080, capped);
    ASSERT_TRUE(fit.has_value());
    ASSERT_EQ(fit->factor, 2u);
    expect_contains(fit->reduced_by, "16000000 pixels per frame");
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

// --supersample auto takes the largest factor its budget allows at the output size and fits it
// as an asked one, with the note saying the factor was auto's.
TEST(supersample, auto_takes_the_budgets_factor)
{
    render::Limits four = limits(16384, PLENTY, 4);
    four.max_supersample = 4;
    auto choice = app::choose_supersample(std::nullopt, app::samples(1920, 1080, 3), 1920, 1080, four);
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 3u);
    ASSERT_FALSE(choice->note.has_value());

    // 8000 * 3 = 24000 and 8000 * 2 = 16000 against a 16384 limit.
    choice = app::choose_supersample(std::nullopt, app::samples(8000, 100, 3), 8000, 100, four);
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 2u);
    ASSERT_TRUE(choice->note.has_value());
    expect_contains(*choice->note, "--supersample auto (3) reduced to 2");

    // Auto stops at the backend's largest factor without a note.
    four.max_supersample = 2;
    choice = app::choose_supersample(std::nullopt, app::PNG_SAMPLE_BUDGET, 64, 48, four);
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 2u);
    ASSERT_FALSE(choice->note.has_value());
}

// The budget binds auto only; an asked factor meets the size and memory fit alone.
TEST(supersample, asked_factor_ignores_the_budget)
{
    render::Limits four = limits(16384, PLENTY, 4);
    four.max_supersample = 4;
    auto choice = app::choose_supersample(4, 0, 1920, 1080, four);
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 4u);
    ASSERT_FALSE(choice->note.has_value());

    choice = app::choose_supersample(1, app::PNG_SAMPLE_BUDGET, 1920, 1080, four);
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 1u);
}

TEST(supersample, budget_factor_is_the_largest_that_fits)
{
    const uint64_t budget = app::samples(100, 100, 2);
    ASSERT_EQ(app::budget_factor(budget, 100, 100, 4), 2u); // exactly the budget fits
    ASSERT_EQ(app::budget_factor(budget, 101, 100, 4), 1u);
    ASSERT_EQ(app::budget_factor(budget, 50, 50, 4), 4u);
    ASSERT_EQ(app::budget_factor(budget, 50, 50, 3), 3u);
    ASSERT_EQ(app::budget_factor(0, 1, 1, 4), 1u);
    ASSERT_EQ(app::budget_factor(app::PNG_SAMPLE_BUDGET, 20000, 20000, 4), 4u);
}

namespace
{
    const render::Info CPU_BACKEND = {
        .kind = render::BackendKind::Cpu, .device = {}, .threads = 1, .software = false
    };
    const render::Info GPU_BACKEND = {
        .kind = render::BackendKind::Gpu, .device = {}, .threads = 0, .software = false
    };
    const render::Info SOFTWARE_GPU_BACKEND = {
        .kind = render::BackendKind::Gpu, .device = {}, .threads = 0, .software = true
    };

    uint32_t auto_factor(output::Protocol protocol, const render::Info &backend, uint32_t width, uint32_t height)
    {
        // Blocks take up to 4x8 samples of a cell and render 2x4 pixels of it.
        const uint32_t most = protocol == output::Protocol::Blocks ? 2 : 4;
        return app::budget_factor(app::sample_budget(app::sample_budgets(protocol), backend), width, height, most);
    }
} // namespace

// Each budget gives back the samples measured at its output's reference size: blocks 200x112 cells,
// sixel and kitty 1280x720 pixels.
TEST(supersample, budgets_reproduce_the_measured_factors)
{
    using output::Protocol;
    ASSERT_EQ(auto_factor(Protocol::Blocks, CPU_BACKEND, 400, 448), 2u);
    ASSERT_EQ(auto_factor(Protocol::Sixel, CPU_BACKEND, 1280, 720), 1u);
    ASSERT_EQ(auto_factor(Protocol::Kitty, CPU_BACKEND, 1280, 720), 1u);
    ASSERT_EQ(auto_factor(Protocol::Blocks, GPU_BACKEND, 400, 448), 2u);
    ASSERT_EQ(auto_factor(Protocol::Sixel, GPU_BACKEND, 1280, 720), 4u);
    ASSERT_EQ(auto_factor(Protocol::Kitty, GPU_BACKEND, 1280, 720), 4u);
}

// A window larger than the reference size lowers the factor and a smaller one raises it.
TEST(supersample, auto_follows_the_window_size)
{
    using output::Protocol;
    ASSERT_EQ(auto_factor(Protocol::Kitty, CPU_BACKEND, 2560, 1440), 1u);
    ASSERT_EQ(auto_factor(Protocol::Sixel, CPU_BACKEND, 640, 360), 3u);
    ASSERT_EQ(auto_factor(Protocol::Sixel, GPU_BACKEND, 1920, 1080), 3u);
    ASSERT_EQ(auto_factor(Protocol::Kitty, GPU_BACKEND, 2560, 1440), 2u);
    ASSERT_EQ(auto_factor(Protocol::Sixel, GPU_BACKEND, 640, 360), 4u);
    // 80x24, 300x80 and 500x300 cells.
    ASSERT_EQ(auto_factor(Protocol::Blocks, CPU_BACKEND, 160, 96), 2u);
    ASSERT_EQ(auto_factor(Protocol::Blocks, CPU_BACKEND, 600, 320), 2u);
    ASSERT_EQ(auto_factor(Protocol::Blocks, CPU_BACKEND, 1000, 1200), 1u);
    ASSERT_EQ(auto_factor(Protocol::Blocks, GPU_BACKEND, 1000, 1200), 2u);
}

// lavapipe renders slower than the CPU backend, so a CPU-type Vulkan device takes the CPU budget.
TEST(supersample, software_vulkan_device_takes_the_cpu_budget)
{
    for (const output::Protocol protocol :
         { output::Protocol::Blocks, output::Protocol::Sixel, output::Protocol::Kitty })
    {
        ASSERT_EQ(
            app::sample_budget(app::sample_budgets(protocol), SOFTWARE_GPU_BACKEND),
            app::sample_budget(app::sample_budgets(protocol), CPU_BACKEND)
        );
    }
    ASSERT_EQ(auto_factor(output::Protocol::Kitty, SOFTWARE_GPU_BACKEND, 1280, 720), 1u);
}

// A backend whose largest factor is below the asked one renders at its largest and says so.
TEST(supersample, choice_is_capped_to_the_backends_largest_factor)
{
    auto choice = app::choose_supersample(3, 0, 1920, 1080, limits(16384, PLENTY, 4));
    ASSERT_TRUE(choice.has_value());
    ASSERT_EQ(choice->factor, 1u);
    ASSERT_TRUE(choice->note.has_value());
    expect_contains(*choice->note, "--supersample 3 reduced to 1: the backend's largest factor is 1");

    choice = app::choose_supersample(1, 0, 20000, 10, limits(16384, PLENTY, 4));
    ASSERT_FALSE(choice.has_value());
}

// Output that averages the samples itself has its own largest factor, whatever the backend's is.
TEST(supersample, kept_samples_have_their_own_largest_factor)
{
    const render::Limits one = limits(16384, PLENTY, 4); // the backend averages none
    for (const auto &[asked, factor] : { std::pair(1U, 1U), std::pair(2U, 2U), std::pair(3U, 2U), std::pair(4U, 2U) })
    {
        const auto choice = app::choose_supersample(asked, 0, 160, 96, one, 2);
        ASSERT_TRUE(choice.has_value());
        ASSERT_EQ(choice->factor, factor);
        ASSERT_FALSE(choice->note.has_value());
    }
    ASSERT_EQ(app::choose_supersample(std::nullopt, app::samples(160, 96, 4), 160, 96, one, 2)->factor, 2u);
    ASSERT_EQ(app::choose_supersample(std::nullopt, app::samples(160, 96, 2) - 1, 160, 96, one, 2)->factor, 1u);
    // The backend's size limits still hold, and say so.
    const auto choice = app::choose_supersample(4, 0, 160, 96, limits(200, PLENTY, 4), 2);
    ASSERT_EQ(choice->factor, 1u);
    ASSERT_TRUE(choice->note.has_value());
    expect_contains(*choice->note, "--supersample 2 reduced to 1");
}

TEST(supersample, kept_samples_become_pixels)
{
    frame::FrameInput input;
    input.output_width = 160;
    input.output_height = 96;
    input.supersample = 2;
    input.look.line_width = 1.5F;
    input.look.point_size = 3.0F;
    frame::FrameInput kept = input;
    app::keep_samples(kept, app::PNG_SAMPLING);
    ASSERT_TRUE(kept == input);
    app::keep_samples(kept, { .most_kept = 2, .point_scale = 2.0F });
    ASSERT_EQ(kept.output_width, 320u);
    ASSERT_EQ(kept.output_height, 192u);
    ASSERT_EQ(kept.supersample, 1u);
    ASSERT_EQ(kept.look.line_width, 3.0F);
    ASSERT_EQ(kept.look.point_size, 12.0F);
}

// A session that draws already goes past the memory budget at factor 1 and says so, and ends only
// for a size the backend cannot draw.
TEST(supersample, a_running_session_goes_past_the_memory_budget)
{
    const uint64_t frame = app::samples(1920, 1080, 1) * 4;
    ASSERT_FALSE(app::choose_supersample(2, 0, 1920, 1080, limits(16384, frame - 1, 4)).has_value());
    for (const std::optional<uint32_t> asked : { std::optional<uint32_t>(2), std::optional<uint32_t>() })
    {
        const auto choice =
            app::rechoose_supersample(asked, app::PNG_SAMPLE_BUDGET, 1920, 1080, limits(16384, frame - 1, 4));
        ASSERT_TRUE(choice.has_value());
        ASSERT_EQ(choice->factor, 1u);
        ASSERT_TRUE(choice->note.has_value());
        expect_contains(*choice->note, "above the backend's budget");
    }
    ASSERT_FALSE(app::rechoose_supersample(2, 0, 20000, 10, limits(16384, PLENTY, 4)).has_value());
}
