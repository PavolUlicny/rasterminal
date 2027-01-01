#include "tests/output/speed_simulator.h"

#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>

namespace
{
    using speed_simulator::Motion;
    using speed_simulator::Result;
    using speed_simulator::Scenario;

    // What a run has to show, in the units of Result.
    struct Limits
    {
        double fps = 0.0;
        double smallest = 0.0;
        double largest = 101.0;
        double exact = 1e9;
        double late = 1e9;
        double first = 1e9;
        double gap = 1e9;
        double changes = 1e9;
        double slowest = 0.0;
        double fastest = 1e9;
        double opened = 1e9;
        double stopped = 1e9;
        double best = 1e9;
        double least = 0.0;
    };

    struct Case
    {
        Scenario scenario;
        Limits limits;
        // For the same link with TCP's slow start, where that makes a difference.
        std::optional<Limits> slow_start = std::nullopt;
    };

    constexpr size_t SEEDS = 5;

    // The median over runs that differ in jitter and moments. A single run can sit on a threshold.
    Result typical(const Scenario &scenario)
    {
        std::array<Result, SEEDS> runs;
        for (size_t i = 0; i < SEEDS; i++)
        {
            runs[i] = speed_simulator::run(scenario, static_cast<uint32_t>(i + 1));
        }
        Result middle;
        for (double Result::*const field : { &Result::fps, &Result::size, &Result::late, &Result::first, &Result::gap,
                                             &Result::changes, &Result::rate, &Result::exact, &Result::opened,
                                             &Result::stopped, &Result::best, &Result::begun, &Result::least })
        {
            std::array<double, SEEDS> values{};
            for (size_t i = 0; i < SEEDS; i++)
            {
                values[i] = runs[i].*field;
            }
            std::ranges::sort(values);
            middle.*field = values[SEEDS / 2];
        }
        return middle;
    }

    std::string number(double value)
    {
        std::array<char, 32> text{};
        std::snprintf(text.data(), text.size(), "%.4g", value);
        return text.data();
    }

    // The limits a scenario misses, one line each; empty when it meets all.
    std::string misses(const Case &item)
    {
        const Result result = typical(item.scenario);
        const Limits &limits = item.limits;
        std::string text;
        const auto check = [&](const char *what, double value, double least, double most)
        {
            if (value < least || value > most || std::isnan(value))
            {
                text += "\n        " + std::string(item.scenario.name) + ": " + what + " " + number(value) +
                        ", not in " + number(least) + " to " + number(most);
            }
        };
        check("pictures a second", result.fps, limits.fps, 1e9);
        check("size in percent", result.size, limits.smallest, limits.largest);
        check("ms late", result.late, 0, limits.late);
        check("ms for the first picture", result.first, 0, limits.first);
        check("ms between two pictures", result.gap, 0, limits.gap);
        check("size changes a second", result.changes, 0, limits.changes);
        check("speed against the true one", result.rate, limits.slowest, limits.fastest);
        check("s to the exact picture", result.exact, limits.exact < 1e9 ? 1e-3 : 0, limits.exact);
        check("s to the first exact picture", result.opened, limits.opened < 1e9 ? 1e-3 : 0, limits.opened);
        check("ms for 95% of first pictures", result.stopped, 0, limits.stopped);
        check("s to the best size", result.best, 0, limits.best);
        check("smallest size in percent", result.least, limits.least, 101);
        if (std::getenv("RASTERMINAL_SPEED_TABLE") != nullptr) // NOLINT(concurrency-mt-unsafe): nothing sets it
        {
            std::printf(
                "%-28s %5.1f fps %5.1f%% late %4.0f first %4.0f gap %5.0f changes %3.1f rate %4.2f exact %5.2f open "
                "%5.2f stops %4.0f begun %.2f %s\n",
                item.scenario.name, result.fps, result.size, result.late, result.first, result.gap, result.changes,
                result.rate, result.exact, result.opened, result.stopped, result.begun, text.empty() ? "" : "MISS"
            );
        }
        return text;
    }

    void expect_all(std::initializer_list<Case> cases, bool with_slow_start = false)
    {
        std::string text;
        for (const Case &item : cases)
        {
            text += misses(item);
            if (with_slow_start)
            {
                Case twin = item;
                twin.scenario.link.slow_start = true;
                twin.limits = item.slow_start.value_or(item.limits);
                text += misses(twin);
            }
        }
        if (!text.empty())
        {
            ASSERT_FAIL(text);
        }
    }
} // namespace

// Moving again while the picture sharpens has to wait for what is on its way.
TEST(speed_control, a_new_movement_is_on_screen_at_once_while_the_picture_sharpens)
{
    expect_all(
        {
            { { .name = "stops 150K",
                .link = { .rate = 150000, .round_trip = 0.15 },
                .motion = Motion::Stops,
                .end = 60 },
              { .stopped = 230 } },
            { { .name = "stops 300K",
                .link = { .rate = 300000, .round_trip = 0.1 },
                .motion = Motion::Stops,
                .end = 60 },
              { .stopped = 230 } },
            { { .name = "stops 1M", .link = { .rate = 1e6, .round_trip = 0.08 }, .motion = Motion::Stops, .end = 60 },
              { .stopped = 230 } },
            { { .name = "stops 1M jit",
                .link = { .rate = 1e6, .round_trip = 0.08, .jitter = 0.005 },
                .motion = Motion::Stops,
                .end = 60 },
              { .stopped = 300 } },
            { { .name = "stops 2M long",
                .link = { .rate = 2e6, .round_trip = 0.15 },
                .motion = Motion::Stops,
                .end = 60 },
              { .stopped = 280 },
              Limits{ .stopped = 450 } },
            { { .name = "stops 6M", .link = { .rate = 6e6, .round_trip = 0.04 }, .motion = Motion::Stops, .end = 60 },
              { .stopped = 230 } },
            { { .name = "stops 6M jit",
                .link = { .rate = 6e6, .round_trip = 0.04, .jitter = 0.005 },
                .motion = Motion::Stops,
                .end = 60 },
              { .stopped = 230 } },
            { { .name = "stops 15M", .link = { .rate = 1.5e7, .round_trip = 0.1 }, .motion = Motion::Stops, .end = 60 },
              { .stopped = 230 },
              Limits{ .stopped = 450 } },
            { { .name = "stops 40M", .link = { .rate = 4e7, .round_trip = 0.02 }, .motion = Motion::Stops, .end = 60 },
              { .stopped = 230 } },
        },
        true
    );
}

// Over ssh the first picture is a small one, and its one answer says little about the link.
TEST(speed_control, the_first_exact_picture_follows_a_small_one)
{
    expect_all(
        {
            { { .name = "open 150K 1.5",
                .link = { .rate = 150000, .round_trip = 0.15 },
                .end = 40,
                .opens = 6.1,
                .megapixels = 1.5 },
              { .opened = 4.96 },
              Limits{ .opened = 6 } },
            { { .name = "open 1M 1.5",
                .link = { .rate = 1e6, .round_trip = 0.08 },
                .end = 40,
                .opens = 2.2,
                .megapixels = 1.5 },
              { .opened = 1.23 } },
            { { .name = "open 1M jit 1.5",
                .link = { .rate = 1e6, .round_trip = 0.08, .jitter = 0.01 },
                .end = 40,
                .opens = 2.2,
                .megapixels = 1.5 },
              { .opened = 1.93 } },
            { { .name = "open 6M 1.5",
                .link = { .rate = 6e6, .round_trip = 0.04 },
                .end = 40,
                .opens = 1.6,
                .megapixels = 1.5 },
              { .opened = 0.56 } },
            { { .name = "open 6M jit 1.5",
                .link = { .rate = 6e6, .round_trip = 0.04, .jitter = 0.01 },
                .end = 40,
                .opens = 1.6,
                .megapixels = 1.5 },
              { .opened = 1.26 } },
            { { .name = "open 40M 1.5",
                .link = { .rate = 4e7, .round_trip = 0.02 },
                .end = 40,
                .opens = 1.5,
                .megapixels = 1.5 },
              { .opened = 0.4 } },
            { { .name = "open 40M lan 1.5",
                .link = { .rate = 4e7, .round_trip = 0.002 },
                .end = 40,
                .opens = 1.5,
                .megapixels = 1.5 },
              { .opened = 0.32 } },
            { { .name = "open 110M lan 1.5",
                .link = { .rate = 1.1e8, .round_trip = 0.0005 },
                .end = 40,
                .opens = 1.5,
                .megapixels = 1.5 },
              { .opened = 0.31 } },
            { { .name = "open 150K 5.7",
                .link = { .rate = 150000, .round_trip = 0.15 },
                .end = 40,
                .opens = 19.1,
                .megapixels = 5.7 },
              { .opened = 16.33 },
              Limits{ .opened = 19 } },
            { { .name = "open 1M 5.7",
                .link = { .rate = 1e6, .round_trip = 0.08 },
                .end = 40,
                .opens = 4.1,
                .megapixels = 5.7 },
              { .opened = 2.93 } },
            { { .name = "open 1M jit 5.7",
                .link = { .rate = 1e6, .round_trip = 0.08, .jitter = 0.01 },
                .end = 40,
                .opens = 4.1,
                .megapixels = 5.7 },
              { .opened = 3.63 } },
            { { .name = "open 6M 5.7",
                .link = { .rate = 6e6, .round_trip = 0.04 },
                .end = 40,
                .opens = 1.9,
                .megapixels = 5.7 },
              { .opened = 0.85 },
              Limits{ .opened = 1.1 } },
            { { .name = "open 6M jit 5.7",
                .link = { .rate = 6e6, .round_trip = 0.04, .jitter = 0.01 },
                .end = 40,
                .opens = 1.9,
                .megapixels = 5.7 },
              { .opened = 1.55 } },
            { { .name = "open 40M 5.7",
                .link = { .rate = 4e7, .round_trip = 0.02 },
                .end = 40,
                .opens = 1.6,
                .megapixels = 5.7 },
              { .opened = 0.44 },
              Limits{ .opened = 0.6 } },
            { { .name = "open 40M lan 5.7",
                .link = { .rate = 4e7, .round_trip = 0.002 },
                .end = 40,
                .opens = 1.6,
                .megapixels = 5.7 },
              { .opened = 0.37 } },
            { { .name = "open 110M lan 5.7",
                .link = { .rate = 1.1e8, .round_trip = 0.0005 },
                .end = 40,
                .opens = 1.5,
                .megapixels = 5.7 },
              { .opened = 0.32 } },
        },
        true
    );
}

TEST(speed_control, every_link_and_computer_meets_its_limits)
{
    expect_all({
        { { .name = "150K 150ms", .link = { .rate = 150000, .round_trip = 0.15 }, .end = 60, .pause = 17 },
          { .fps = 16, .exact = 17, .late = 230, .changes = 1.5, .slowest = 0.8, .fastest = 1.3 } },
        { { .name = "1M 80ms" },
          { .fps = 23, .smallest = 9, .exact = 2.5, .late = 100, .changes = 2, .slowest = 0.8, .fastest = 1.3 } },
        { { .name = "1M 80ms spin", .motion = Motion::Spin },
          { .fps = 23, .smallest = 9, .late = 100, .changes = 1.5, .slowest = 0.8, .fastest = 1.3 } },
        { { .name = "6M 40ms", .link = { .rate = 6e6, .round_trip = 0.04 } },
          { .fps = 29, .smallest = 15, .exact = 0.8, .late = 90, .changes = 2 } },
        { { .name = "40M 8ms", .link = { .rate = 4e7, .round_trip = 0.008 } },
          { .fps = 55, .smallest = 30, .exact = 0.5, .late = 60, .changes = 3 } },
        { { .name = "1M, first picture whole", .whole_first = true },
          { .fps = 23, .smallest = 9, .exact = 2.5, .slowest = 0.8 } },
        { { .name = "local 300M",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .whole_first = true },
          { .fps = 55, .smallest = 60, .exact = 0.4, .late = 40, .changes = 2 } },
        { { .name = "rtt 20 to 50", .link = { .round_trip = 0.02 }, .change = { .from = 4.9, .round_trip = 0.05 } },
          { .fps = 23, .smallest = 9, .exact = 2.6, .slowest = 0.8 } },
        { { .name = "rtt 20 to 80", .link = { .round_trip = 0.02 }, .change = { .from = 4.9, .round_trip = 0.08 } },
          { .fps = 23, .smallest = 9, .exact = 2.6, .slowest = 0.8 } },
        { { .name = "rtt 20 to 220", .link = { .round_trip = 0.02 }, .change = { .from = 4.9, .round_trip = 0.22 } },
          { .fps = 23, .smallest = 8, .exact = 2.8, .slowest = 0.8 } },
        { { .name = "rtt 20 to 220 spin",
            .link = { .round_trip = 0.02 },
            .change = { .from = 4.9, .round_trip = 0.22 },
            .motion = Motion::Spin },
          { .fps = 23, .smallest = 8, .slowest = 0.8 } },
        // A question never goes out alone on so long a way.
        { { .name = "rtt 80 to 2000 spin",
            .change = { .from = 5, .round_trip = 2 },
            .motion = Motion::Spin,
            .end = 90 },
          { .fps = 16, .smallest = 5 } },
        { { .name = "rtt 80 to 2000, then deaf",
            .change = { .from = 5, .round_trip = 2 },
            .motion = Motion::Spin,
            .end = 60,
            .silence = { .from = 30 } },
          { .fps = 8 } },
        { { .name = "1M 20ms, long spin", .link = { .round_trip = 0.02 }, .motion = Motion::Spin, .end = 100 },
          { .fps = 23, .smallest = 9, .late = 100, .gap = 60, .changes = 0.1 } },
        { { .name = "150K 150ms, long spin",
            .link = { .rate = 150000, .round_trip = 0.15 },
            .motion = Motion::Spin,
            .end = 100 },
          { .fps = 16, .smallest = 4, .late = 150, .gap = 80, .changes = 0.1 } },
        { { .name = "rtt 220 to 20", .link = { .round_trip = 0.22 }, .change = { .from = 4.9, .round_trip = 0.02 } },
          { .fps = 23, .smallest = 9, .exact = 2.5, .slowest = 0.8 } },
        { { .name = "jitter 50 on 20, 1M", .link = { .round_trip = 0.02, .jitter = 0.05 }, .end = 84, .pause = 14 },
          { .fps = 15, .smallest = 5, .exact = 11, .late = 250 } },
        { { .name = "jitter 50 on 20, 1M spin",
            .link = { .round_trip = 0.02, .jitter = 0.05 },
            .motion = Motion::Spin },
          { .fps = 13, .late = 250 } },
        { { .name = "jitter 50 on 20, 6M",
            .link = { .rate = 6e6, .round_trip = 0.02, .jitter = 0.05 },
            .end = 84,
            .pause = 14 },
          { .fps = 22, .smallest = 5, .exact = 12, .late = 250 } },
        { { .name = "jitter 30 on 150, 150K",
            .link = { .rate = 150000, .round_trip = 0.15, .jitter = 0.03 },
            .end = 90,
            .pause = 26 },
          { .fps = 11, .exact = 25, .late = 400 } },
        { { .name = "one answer lost", .lost_answer = 41 },
          { .fps = 23, .smallest = 9, .exact = 2.6, .slowest = 0.8 } },
        { { .name = "one answer lost, spin", .motion = Motion::Spin, .lost_answer = 41 },
          { .fps = 23, .smallest = 9, .late = 110, .slowest = 0.8 } },
        { { .name = "only DA1", .only_da1 = true },
          { .fps = 23, .smallest = 9, .exact = 2.5, .late = 100, .changes = 2, .slowest = 0.8, .fastest = 1.3 } },
        { { .name = "only DA1, spin", .motion = Motion::Spin, .only_da1 = true },
          { .fps = 23, .smallest = 9, .late = 100, .changes = 2, .slowest = 0.8, .fastest = 1.3 } },
        { { .name = "only DA1, this computer",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .whole_first = true,
            .only_da1 = true },
          { .fps = 55, .smallest = 60, .exact = 0.4, .late = 40, .changes = 2 } },
        { { .name = "only DA1, always the best size",
            .motion = Motion::Spin,
            .only_da1 = true,
            .bytes_per_pixel = 0.027,
            .lowest_percent = 100 },
          { .fps = 6, .smallest = 99, .late = 350 } },
        { { .name = "outage 6 s", .outage = { .from = 7, .until = 13 } },
          { .fps = 23, .smallest = 9, .exact = 2.6, .slowest = 0.8 } },
        { { .name = "outage 6 s, spin", .motion = Motion::Spin, .outage = { .from = 7, .until = 13 } },
          { .fps = 23, .smallest = 8, .late = 120, .slowest = 0.8 } },
        { { .name = "deaf from 8 s, spin", .motion = Motion::Spin, .silence = { .from = 8 } }, { .fps = 9 } },
        { { .name = "deaf from 8 s", .end = 60, .pause = 8, .silence = { .from = 8 } }, { .fps = 9, .exact = 8 } },
        { { .name = "deaf 8 to 14 s", .silence = { .from = 8, .until = 14 } },
          { .fps = 23, .smallest = 9, .exact = 2.6, .slowest = 0.8 } },
        { { .name = "6M to 600K",
            .link = { .rate = 6e6, .round_trip = 0.04 },
            .change = { .from = 8, .rate = 600000 },
            .motion = Motion::Spin },
          { .fps = 16, .largest = 12, .late = 150 } },
        { { .name = "6M to 600K and back",
            .link = { .rate = 6e6, .round_trip = 0.04 },
            .change = { .from = 8, .until = 14, .rate = 600000 },
            .motion = Motion::Spin },
          { .fps = 29, .smallest = 15 } },
        // More samples per pixel would make a full picture of 6 s, which the viewer never chooses.
        { { .name = "slow PC, 1M, 4M samples/s", .per_sample = 2.5e-7, .max_factor = 1 }, { .fps = 20, .late = 200 } },
        { { .name = "slow PC, 1M, 8M samples/s", .per_sample = 1.25e-7, .max_factor = 1 }, { .fps = 20, .late = 200 } },
        { { .name = "1M, 5 ms of work", .per_frame = 0.005 },
          { .fps = 22, .smallest = 9, .late = 135, .changes = 2, .slowest = 0.8, .fastest = 1.35 } },
        { { .name = "1M, 12 ms of work", .per_frame = 0.012 },
          { .fps = 22, .smallest = 9, .late = 142, .changes = 2, .slowest = 0.8, .fastest = 1.35 } },
        { { .name = "1M, 25 ms of work", .per_frame = 0.025 },
          { .fps = 22, .smallest = 9, .late = 155, .changes = 2, .slowest = 0.7, .fastest = 1.35 } },
        { { .name = "6M, 12 ms of work", .link = { .rate = 6e6, .round_trip = 0.04 }, .per_frame = 0.012 },
          { .fps = 29, .late = 100, .changes = 2, .slowest = 0.65, .fastest = 1.35 } },
        { { .name = "150K, 12 ms of work",
            .link = { .rate = 150000, .round_trip = 0.15 },
            .end = 60,
            .pause = 17,
            .per_frame = 0.012 },
          { .fps = 16, .late = 260, .changes = 4, .slowest = 0.75, .fastest = 1.35 } },
        { { .name = "1M, jitter 5", .link = { .rate = 1e6, .round_trip = 0.08, .jitter = 0.005 } }, { .late = 138 } },
        { { .name = "1M, jitter 10", .link = { .rate = 1e6, .round_trip = 0.08, .jitter = 0.01 } }, { .late = 160 } },
        { { .name = "1M, jitter 20", .link = { .rate = 1e6, .round_trip = 0.08, .jitter = 0.02 } }, { .late = 155 } },
        { { .name = "6M, jitter 5", .link = { .rate = 6e6, .round_trip = 0.04, .jitter = 0.005 } }, { .late = 118 } },
        { { .name = "6M, jitter 10", .link = { .rate = 6e6, .round_trip = 0.04, .jitter = 0.01 } }, { .late = 118 } },
        { { .name = "6M, jitter 20", .link = { .rate = 6e6, .round_trip = 0.04, .jitter = 0.02 } }, { .late = 125 } },
        { { .name = "40M, jitter 5", .link = { .rate = 4e7, .round_trip = 0.008, .jitter = 0.005 } }, { .late = 60 } },
        { { .name = "40M, jitter 10", .link = { .rate = 4e7, .round_trip = 0.008, .jitter = 0.01 } }, { .late = 120 } },
        { { .name = "40M, jitter 20", .link = { .rate = 4e7, .round_trip = 0.008, .jitter = 0.02 } }, { .late = 89 } },
        { { .name = "tcp 1M 80ms", .link = { .rate = 1e6, .round_trip = 0.08, .slow_start = true } },
          { .fps = 23, .first = 100 } },
        { { .name = "tcp 6M 40ms", .link = { .rate = 6e6, .round_trip = 0.04, .slow_start = true } },
          { .fps = 23, .first = 170 } },
        { { .name = "tcp 20M 150ms", .link = { .rate = 2e7, .round_trip = 0.15, .slow_start = true } },
          { .fps = 23, .first = 130 } },
        // The first round trips of a drag must not make the terminal seem slow.
        { { .name = "tcp 5M 60ms, quality 40",
            .link = { .rate = 5e6, .round_trip = 0.06, .slow_start = true },
            .per_sample = 0,
            .megapixels = 2,
            .bytes_per_pixel = 0.2,
            .lowest_percent = 40 },
          { .fps = 40, .smallest = 39, .late = 110 } },
        { { .name = "tcp 40M 8ms", .link = { .rate = 4e7, .round_trip = 0.008, .slow_start = true } },
          { .fps = 23, .first = 65 } },
        { { .name = "tcp 20M 30ms", .link = { .rate = 2e7, .round_trip = 0.03, .slow_start = true } },
          { .fps = 23, .first = 170 } },
        { { .name = "35M, rtt 170", .link = { .rate = 3.5e7, .round_trip = 0.17 }, .end = 60 },
          { .fps = 38, .smallest = 20, .exact = 1, .late = 150 } },
        { { .name = "28M, rtt 47", .link = { .rate = 2.86e7, .round_trip = 0.047 }, .end = 60 },
          { .fps = 38, .smallest = 30, .exact = 1, .late = 80 } },
        { { .name = "22M, rtt 129", .link = { .rate = 2.24e7, .round_trip = 0.129 }, .end = 60 },
          { .fps = 38, .smallest = 24, .exact = 1, .late = 125 } },
        { { .name = "terminal 15 ms",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .whole_first = true,
            .terminal_picture = 0.015 },
          { .fps = 36, .smallest = 30, .exact = 1, .late = 85 } },
        { { .name = "terminal 30 ms",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .whole_first = true,
            .terminal_picture = 0.03 },
          { .fps = 20, .smallest = 80, .exact = 1, .late = 130 } },
        { { .name = "terminal 45 ms",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .whole_first = true,
            .terminal_picture = 0.045 },
          { .fps = 13.3333, .smallest = 80, .exact = 1, .late = 175 } },
        { { .name = "terminal 60 ms",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .whole_first = true,
            .terminal_picture = 0.06 },
          { .fps = 10, .smallest = 80, .exact = 1, .late = 220 } },
        { { .name = "terminal 90 ms",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .whole_first = true,
            .terminal_picture = 0.09 },
          { .fps = 6.66667, .smallest = 80, .exact = 1, .late = 310 } },
        { { .name = "terminal 45 ms, 1M", .terminal_picture = 0.045 },
          { .fps = 15, .smallest = 3.9, .exact = 4, .late = 220 } },
        { { .name = "slow PC, local",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .whole_first = true,
            .per_sample = 4e-8,
            .per_pixel = 1e-8,
            .megapixels = 2,
            .max_factor = 1 },
          { .fps = 45, .smallest = 30 } },
        { { .name = "slower PC, local",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .per_sample = 8e-8,
            .per_pixel = 1e-8,
            .megapixels = 2,
            .max_factor = 1 },
          { .fps = 38, .smallest = 24 } },
        { { .name = "slow PC, 40M",
            .link = { .rate = 4e7, .round_trip = 0.008 },
            .per_sample = 4e-8,
            .per_pixel = 1e-8,
            .megapixels = 2,
            .max_factor = 1 },
          { .fps = 45, .smallest = 28 } },
        { { .name = "busy 10 s, local",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .motion = Motion::Spin,
            .busy = { .from = 5, .until = 15 } },
          { .fps = 55, .smallest = 60 } },
        { { .name = "busy 40 s, local",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .motion = Motion::Spin,
            .end = 75,
            .busy = { .from = 5, .until = 45 } },
          { .fps = 55, .smallest = 60 } },
        { { .name = "quality 100, 1M", .lowest_percent = 100 }, { .fps = 0.4, .smallest = 100, .late = 2600 } },
        { { .name = "quality 100, 1M spin", .motion = Motion::Spin, .lowest_percent = 100 },
          { .fps = 0.35, .smallest = 100, .late = 2600 } },
        { { .name = "quality 100, 150K spin",
            .link = { .rate = 150000, .round_trip = 0.15 },
            .motion = Motion::Spin,
            .end = 120,
            .lowest_percent = 100 },
          { .fps = 0.07, .late = 16000 } },
        { { .name = "quality 100, 40M", .link = { .rate = 4e7, .round_trip = 0.008 }, .lowest_percent = 100 },
          { .fps = 18, .smallest = 100, .late = 160 } },
        { { .name = "quality 3-20, 40M", .link = { .rate = 4e7, .round_trip = 0.008 }, .highest_percent = 20 },
          { .fps = 55, .smallest = 19 } },
        { { .name = "target 60, 1M", .target_fps = 60 }, { .fps = 50, .late = 150 } },
        { { .name = "target 5, 1M", .target_fps = 5 }, { .fps = 4.8, .smallest = 22 } },
        { { .name = "top 120, local",
            .link = { .rate = 3e8, .round_trip = 0.0002, .ssh_steps = false },
            .megapixels = 2,
            .top_fps = 120 },
          { .fps = 110, .smallest = 50 } },
        { { .name = "top 120, 1M", .top_fps = 120 }, { .fps = 23, .smallest = 9 } },
        { { .name = "top 10, 1M", .top_fps = 10 }, { .fps = 9.5, .smallest = 15 } },
        { { .name = "top 30, 150K spin",
            .link = { .rate = 150000, .round_trip = 0.15 },
            .motion = Motion::Spin,
            .top_fps = 30 },
          { .fps = 16, .smallest = 3.5, .late = 150 } },
        { { .name = "top 30, 1M spin", .motion = Motion::Spin, .top_fps = 30 },
          { .fps = 23, .smallest = 9, .late = 95 } },
        { { .name = "top 30, 40M spin",
            .link = { .rate = 4e7, .round_trip = 0.008 },
            .motion = Motion::Spin,
            .top_fps = 30 },
          { .fps = 29, .smallest = 55, .late = 70 } },
    });
}

// Small frames say little about the speed, and taken at their word they hold a fast terminal back.
// The first picture is whole there, unless something looks like ssh.
TEST(speed_control, a_fast_terminal_gets_the_best_size_soon)
{
    Scenario fast{ .name = "fast terminal",
                   .link = { .rate = 1e9, .round_trip = 0.0002, .ssh_steps = false },
                   .whole_first = true,
                   .terminal_picture = 0.001,
                   .terminal_byte = 1e-9,
                   .megapixels = 2 };
    Limits limits{ .fps = 58, .smallest = 99, .best = 0.15 };
    expect_all({ { fast, limits } });
    fast.name = "fast terminal, small first";
    fast.whole_first = false;
    limits.best = 1.5;
    expect_all({ { fast, limits } });
}

// Some terminals need long for any picture, however small, so a rougher one gains nothing there. The
// times are WezTerm's with sixel on two computers, which are uneven, and VS Code's.
TEST(speed_control, a_slow_terminal_on_this_computer_keeps_its_size)
{
    const speed_simulator::Link here{ .rate = 1e9, .round_trip = 0.0002, .ssh_steps = false };
    expect_all({
        { { .name = "168 ms a picture",
            .link = here,
            .whole_first = true,
            .per_sample = 0,
            .per_frame = 0.005,
            .terminal_picture = 0.158,
            .terminal_byte = 1e-8,
            .terminal_noise = 0.012,
            .megapixels = 6.6,
            .bytes_per_pixel = 0.05 },
          { .fps = 4.8, .smallest = 90, .late = 210, .changes = 0.3, .least = 30 } },
        { { .name = "15 to 40 ms a picture",
            .link = here,
            .whole_first = true,
            .per_sample = 0,
            .per_frame = 0.004,
            .terminal_picture = 0.0145,
            .terminal_byte = 1.4e-8,
            .terminal_noise = 0.008,
            .megapixels = 4,
            .bytes_per_pixel = 0.12 },
          { .fps = 25, .smallest = 90, .late = 60, .changes = 1, .least = 34 } },
        // Between two rates. A frame a little slower than the faster one must not cost sharpness now and then.
        { { .name = "9 ms of bytes, 120 fps",
            .link = here,
            .whole_first = true,
            .per_sample = 0,
            .per_frame = 0.006,
            .terminal_picture = 0.001,
            .terminal_byte = 1.8e-8,
            .terminal_noise = 0.002,
            .megapixels = 4,
            .bytes_per_pixel = 0.12,
            .top_fps = 120 },
          { .fps = 55, .smallest = 70, .late = 40, .changes = 1 } },
        { { .name = "30 to 45 ms a picture",
            .link = here,
            .whole_first = true,
            .per_sample = 0,
            .per_frame = 0.004,
            .terminal_picture = 0.03,
            .terminal_byte = 1.4e-8,
            .terminal_noise = 0.005,
            .megapixels = 2,
            .bytes_per_pixel = 0.12 },
          { .fps = 21, .smallest = 95, .late = 60, .changes = 0.6, .least = 40 } },
    });
}

// The same terminals at the other end of an ssh connection. The way there adds to each byte, not to the
// part that no smaller picture makes quicker.
TEST(speed_control, a_slow_terminal_over_ssh_keeps_its_size)
{
    const speed_simulator::Link lan{ .rate = 1e8, .round_trip = 0.001 };
    const speed_simulator::Link wifi{ .rate = 2e7, .round_trip = 0.005, .jitter = 0.002 };
    const speed_simulator::Link far{ .rate = 5e6, .round_trip = 0.03, .jitter = 0.003 };
    Scenario slow{ .name = "160 ms a picture, LAN",
                   .link = lan,
                   .per_sample = 0,
                   .per_frame = 0.004,
                   .terminal_picture = 0.158,
                   .terminal_byte = 1e-8,
                   .terminal_noise = 0.012,
                   .megapixels = 6.6,
                   .bytes_per_pixel = 0.05 };
    Scenario slow_wifi = slow;
    slow_wifi.name = "160 ms a picture, Wi-Fi";
    slow_wifi.link = wifi;
    Scenario slow_far = slow;
    slow_far.name = "160 ms a picture, 5M";
    slow_far.link = far;
    Scenario medium = slow;
    medium.name = "30 ms a picture, LAN";
    medium.terminal_picture = 0.03;
    medium.terminal_byte = 1.4e-8;
    medium.terminal_noise = 0.005;
    medium.megapixels = 2;
    medium.bytes_per_pixel = 0.12;
    Scenario medium_far = medium;
    medium_far.name = "30 ms a picture, 5M";
    medium_far.link = far;
    // The wait must not pass for jitter, which would hide how slow the terminal is.
    Scenario stall = slow;
    stall.name = "60 ms a picture, a stall";
    stall.link = { .rate = 3e7, .round_trip = 0.29, .ssh_steps = false };
    stall.outage = { .from = 14, .until = 15.5 };
    stall.motion = Motion::Spin;
    stall.terminal_picture = 0.057;
    stall.bytes_per_pixel = 0.5;
    expect_all({
        { slow, { .fps = 4.8, .smallest = 90, .late = 230, .changes = 1 } },
        { slow_wifi, { .fps = 4.8, .smallest = 85, .late = 250, .changes = 1 } },
        { slow_far, { .fps = 4.6, .smallest = 35, .late = 260, .changes = 2 } },
        { medium, { .fps = 21, .smallest = 80, .late = 60, .changes = 1 } },
        { medium_far, { .fps = 21, .smallest = 35, .late = 100, .changes = 1.5 } },
        { stall, { .fps = 10, .smallest = 4, .late = 450 } },
    });
}

// Where the time follows the bytes, a smaller picture does help. One size alone would not show it.
TEST(speed_control, a_terminal_slow_with_bytes_gets_smaller_pictures)
{
    const speed_simulator::Link here{ .rate = 1e9, .round_trip = 0.0002, .ssh_steps = false };
    Scenario slow{ .name = "110 ms of bytes",
                   .link = here,
                   .whole_first = true,
                   .per_sample = 0,
                   .per_frame = 0.004,
                   .terminal_picture = 0.002,
                   .terminal_byte = 2.3e-7,
                   .megapixels = 4,
                   .bytes_per_pixel = 0.12 };
    expect_all({ { slow, { .fps = 35, .smallest = 25, .late = 50 } } });
    slow.name = "50 ms of bytes";
    slow.terminal_byte = 1e-7;
    expect_all({ { slow, { .fps = 50, .smallest = 35, .late = 45 } } });
}

// What was learned about the terminal is wrong in each of these at first.
TEST(speed_control, a_terminal_on_this_computer_never_sticks_at_a_wrong_size)
{
    const Scenario bytes{ .link = { .rate = 1e9, .round_trip = 0.0002, .ssh_steps = false },
                          .whole_first = true,
                          .per_sample = 0,
                          .per_frame = 0.004,
                          .terminal_picture = 0.003,
                          .terminal_byte = 2.5e-7,
                          .megapixels = 4,
                          .bytes_per_pixel = 0.12 };
    // The first picture seems to take far longer than it does.
    Scenario late = bytes;
    late.name = "late first answer";
    late.outage = { .from = 0, .until = 0.05 };
    // The load was in the fixed part and is gone from there only.
    Scenario loaded = bytes;
    loaded.name = "load that goes away";
    loaded.motion = Motion::Spin;
    loaded.terminal_load = 0.16;
    loaded.loaded_until = 8;
    // At the best size other sizes are tried only rarely, so this takes a while.
    Scenario loaded_full = bytes;
    loaded_full.name = "load that goes away, full size";
    loaded_full.link = { .rate = 3.6e8, .round_trip = 0.0003, .ssh_steps = false };
    loaded_full.motion = Motion::Spin;
    loaded_full.end = 75;
    loaded_full.terminal_picture = 0.0028;
    loaded_full.terminal_byte = 1.13e-8;
    loaded_full.terminal_load = 0.024;
    loaded_full.loaded_until = 8;
    loaded_full.megapixels = 5.71;
    loaded_full.bytes_per_pixel = 0.47;
    // A movement that began before that was known must not stay small.
    Scenario fast = bytes;
    fast.name = "fast, very late first answer";
    fast.motion = Motion::Spin;
    fast.terminal_byte = 4e-9;
    fast.outage = { .from = 0, .until = 0.5 };
    // It was slow when the viewer started, which begins with a small picture.
    Scenario slow_start = bytes;
    slow_start.name = "slow at the start";
    slow_start.whole_first = false;
    slow_start.terminal_picture = 0.16;
    slow_start.terminal_byte = 1e-8;
    // An ssh connection that the environment does not show, as inside sudo.
    Scenario hidden = bytes;
    hidden.name = "hidden ssh";
    hidden.link = { .rate = 1e6, .round_trip = 0.008, .jitter = 0.002 };
    hidden.motion = Motion::Stops;
    hidden.terminal_byte = 1e-8;
    hidden.bytes_per_pixel = 0.2;
    // Quick at first, then over another route.
    Scenario slower = hidden;
    slower.name = "hidden ssh, longer way";
    slower.link = { .rate = 1e7, .round_trip = 0.005 };
    slower.change = { .from = 10, .rate = 3e6, .round_trip = 0.3 };
    slower.motion = Motion::Drags;
    slower.end = 60;
    expect_all({
        { late, { .fps = 35, .smallest = 25, .late = 50 } },
        { loaded, { .fps = 35, .smallest = 25, .late = 50 } },
        { loaded_full, { .fps = 55, .smallest = 45, .late = 50 } },
        { fast, { .fps = 58, .smallest = 99, .late = 30 } },
        { slow_start, { .fps = 4.8, .smallest = 95, .late = 210 } },
        { slower, { .fps = 22, .smallest = 12, .late = 260 } },
        { hidden, { .fps = 26, .smallest = 12, .late = 90 } },
    });
}

// While frames follow each other without a gap, what waits in the terminal must not count as normal.
TEST(speed_control, a_long_movement_does_not_fall_behind)
{
    Scenario spin{ .name = "two minutes",
                   .link = { .rate = 1e9, .round_trip = 0.0002, .ssh_steps = false },
                   .motion = Motion::Spin,
                   .end = 120,
                   .whole_first = true,
                   .per_sample = 0,
                   .per_frame = 0.004,
                   .terminal_picture = 0.012,
                   .terminal_byte = 1.5e-8,
                   .megapixels = 4,
                   .bytes_per_pixel = 0.12 };
    expect_all({ { spin, { .fps = 40, .smallest = 70, .late = 60 } } });
    // Its answers always wait behind a picture here, which must not count as a long way.
    spin.name = "two minutes at full size";
    spin.terminal_picture = 0.0145;
    spin.terminal_byte = 2.5e-8;
    spin.lowest_percent = 100;
    expect_all({ { spin, { .fps = 33, .smallest = 99, .late = 75 } } });
}

TEST(speed_control, a_target_holds_unless_no_picture_is_that_quick)
{
    Scenario slow{ .name = "target within reach",
                   .link = { .rate = 1e9, .round_trip = 0.0002, .ssh_steps = false },
                   .motion = Motion::Spin,
                   .whole_first = true,
                   .per_sample = 0,
                   .per_frame = 0.004,
                   .terminal_picture = 0.01,
                   .terminal_byte = 1e-7,
                   .megapixels = 4,
                   .bytes_per_pixel = 0.12,
                   .target_fps = 20 };
    expect_all({ { slow, { .fps = 19.5, .smallest = 65, .late = 70 } } });
    slow.name = "target just within reach";
    slow.terminal_picture = 0.026;
    slow.terminal_byte = 2e-8;
    slow.target_fps = 30;
    expect_all({ { slow, { .fps = 29.5, .smallest = 3, .late = 60 } } });
    slow.name = "target out of reach";
    slow.terminal_picture = 0.168;
    slow.terminal_byte = 1e-8;
    expect_all({ { slow, { .fps = 4.8, .smallest = 90, .late = 210 } } });
}

// Many terminals answer when they have read a picture and draw it then. With time in between they seem twice as
// fast as they are, and the size must not go up and down between the two.
TEST(speed_control, a_terminal_that_draws_after_its_answer_keeps_its_size)
{
    Scenario fast{ .name = "25 ms, half of it after the answer",
                   .link = { .rate = 2e9, .round_trip = 5e-5 },
                   .terminal_picture = 0.003,
                   .terminal_byte = 2.1e-8,
                   .terminal_draw = 0.015,
                   .terminal_noise = 0.003,
                   .megapixels = 4,
                   .bytes_per_pixel = 0.11 };
    Scenario lan = fast;
    lan.name = "the same over a LAN";
    lan.link = { .rate = 1e8, .round_trip = 0.001 };
    Scenario slow = fast;
    slow.name = "160 ms, half of it after the answer";
    slow.terminal_picture = 0.02;
    slow.terminal_byte = 1e-7;
    slow.terminal_draw = 0.08;
    slow.terminal_noise = 0.01;
    slow.bytes_per_pixel = 0.15;
    Scenario loaded = fast;
    loaded.name = "half after the answer, load that goes away";
    loaded.terminal_load = 0.05;
    loaded.loaded_until = 20;
    loaded.end = 50;
    expect_all({ { fast, { .fps = 35, .smallest = 40, .late = 40, .changes = 0.5 } },
                 { lan, { .fps = 35, .smallest = 34, .late = 40, .changes = 0.5 } },
                 { slow, { .fps = 5.5, .smallest = 40, .late = 180, .changes = 0.8 } },
                 { loaded, { .fps = 25, .smallest = 40 } } });
}

// What the control believes about a terminal or a line can be wrong or stop being true. In steady motion no pause
// puts that right.
TEST(speed_control, a_wrong_belief_goes_away_in_steady_motion)
{
    Scenario lan{ .name = "10M, 3 ms",
                  .link = { .rate = 1e7, .round_trip = 0.003 },
                  .motion = Motion::Spin,
                  .end = 45,
                  .per_sample = 0,
                  .terminal_picture = 0.001,
                  .terminal_byte = 6e-10,
                  .megapixels = 1.31,
                  .bytes_per_pixel = 0.49 };
    Scenario longer = lan;
    longer.name = "10M, 6 ms";
    longer.link.round_trip = 0.006;
    Scenario drew{ .name = "draws after its answer, then no longer",
                   .link = { .rate = 2e9, .round_trip = 5e-5, .ssh_steps = false },
                   .motion = Motion::Spin,
                   .end = 70,
                   .terminal_picture = 0.003,
                   .terminal_byte = 2.1e-8,
                   .terminal_draw = 0.08,
                   .draws_until = 10,
                   .terminal_noise = 0.003,
                   .megapixels = 4,
                   .bytes_per_pixel = 0.11 };
    Scenario drew_little = drew;
    drew_little.name = "draws a little after its answer, then no longer";
    drew_little.terminal_draw = 0.015;
    // So little more that it could be a queue, on a line that wobbles.
    const Scenario further{ .name = "6M, rtt 80 to 140, jitter 5",
                            .link = { .rate = 6e6, .round_trip = 0.08, .jitter = 0.005 },
                            .change = { .from = 20, .round_trip = 0.14 },
                            .motion = Motion::Spin,
                            .end = 90 };
    const Scenario far{
        .name = "rtt 80 to 300", .change = { .from = 20, .round_trip = 0.3 }, .motion = Motion::Spin, .end = 60
    };
    const Scenario lost{
        .name = "only DA1, one answer lost", .motion = Motion::Spin, .end = 60, .lost_answer = 300, .only_da1 = true
    };
    Scenario lost_near = lost;
    lost_near.name = "only DA1, one answer lost, 6M";
    lost_near.link = { .rate = 6e6, .round_trip = 0.02 };
    Scenario far_da1 = far;
    far_da1.name = "only DA1, rtt 80 to 300";
    far_da1.only_da1 = true;
    // The small first picture tells little about a large one.
    const Scenario small_first{ .name = "158 ms a picture over a LAN, 30 fps",
                                .link = { .rate = 1e8, .round_trip = 0.001 },
                                .motion = Motion::Spin,
                                .end = 90,
                                .per_sample = 0,
                                .per_frame = 0.004,
                                .terminal_picture = 0.158,
                                .terminal_byte = 1e-8,
                                .terminal_noise = 0.012,
                                .megapixels = 6.6,
                                .bytes_per_pixel = 0.05,
                                .target_fps = 30 };
    expect_all({ { lan, { .fps = 50, .smallest = 40 } },
                 { longer, { .fps = 50, .smallest = 40 } },
                 { drew, { .fps = 50, .smallest = 90 } },
                 { drew_little, { .fps = 50, .smallest = 90 } },
                 { further, { .fps = 28, .smallest = 22 } },
                 { far, { .fps = 18, .smallest = 7, .late = 300 } },
                 { far_da1, { .fps = 18, .smallest = 7, .late = 300 } },
                 { lost, { .fps = 20, .smallest = 9 } },
                 { lost_near, { .fps = 25, .smallest = 20 } },
                 { small_first, { .fps = 4.5, .smallest = 80 } } });
}

// The same where the view rests every now and then, and where a resting picture shares the way.
TEST(speed_control, a_wrong_belief_goes_away_with_pauses)
{
    const Scenario lost_drags{ .name = "only DA1, one answer lost, drags",
                               .link = { .rate = 6e6, .round_trip = 0.02 },
                               .end = 110,
                               .pause = 2,
                               .lost_answer = 300,
                               .only_da1 = true };
    Scenario lost_stops = lost_drags;
    lost_stops.name = "only DA1, one answer lost, stops";
    lost_stops.motion = Motion::Stops;
    lost_stops.lost_answer = 100;
    // The stall holds up one picture, which says nothing about those long after it.
    const Scenario stalled{ .name = "30M, rtt 250, one stall",
                            .link = { .rate = 3e7, .round_trip = 0.25 },
                            .end = 240,
                            .pause = 1.2,
                            .outage = { .from = 20, .until = 23 },
                            .terminal_picture = 0.01,
                            .megapixels = 3,
                            .bytes_per_pixel = 0.2 };
    // Over ssh's steps a pair of frames can take as long as the two of them alone.
    const Scenario drew{ .name = "draws after its answer over ssh, then no longer",
                         .link = { .rate = 1e9, .round_trip = 0.001 },
                         .motion = Motion::Spin,
                         .end = 90,
                         .terminal_picture = 0.003,
                         .terminal_byte = 2.1e-8,
                         .terminal_draw = 0.008,
                         .draws_until = 15,
                         .terminal_noise = 0.001,
                         .megapixels = 4,
                         .bytes_per_pixel = 0.11 };
    expect_all({ { lost_drags, { .fps = 27, .smallest = 22 } },
                 { lost_stops, { .fps = 27, .smallest = 22 } },
                 { stalled, { .exact = 0.6 } },
                 { drew, { .fps = 50, .smallest = 84 } } });
}

// A longer way makes the control empty the line, and the silence can begin at any moment of that.
TEST(speed_control, a_terminal_that_goes_silent_never_stops_the_motion)
{
    for (const bool only_da1 : { false, true })
    {
        for (int i = 0; i < 80; i++)
        {
            const double from = 8 + (0.05 * i);
            const Scenario scenario{ .link = { .rate = 1e6, .round_trip = 0.02 },
                                     .change = { .from = 4.9, .round_trip = 0.05 },
                                     .motion = Motion::Spin,
                                     .end = from + 30,
                                     .silence = { .from = from },
                                     .only_da1 = only_da1 };
            const double fps = speed_simulator::run(scenario, 1).fps;
            if (fps < 8)
            {
                ASSERT_FAIL(number(fps) + " pictures a second, silent from " + number(from) + " s");
            }
        }
    }
}

// A rate the user set may be missed by a little. Else the size goes up and down where the terminal needs about as
// long as the rate allows.
TEST(speed_control, a_rate_just_within_reach_keeps_the_size)
{
    expect_all({ { { .name = "26 ms a picture, 30 fps",
                     .link = { .rate = 1e9, .round_trip = 0.0002, .ssh_steps = false },
                     .terminal_picture = 0.026,
                     .terminal_noise = 0.0045,
                     .megapixels = 2,
                     .bytes_per_pixel = 0.12,
                     .target_fps = 30 },
                   { .fps = 28.5, .smallest = 90, .changes = 0.5 } } });
}
