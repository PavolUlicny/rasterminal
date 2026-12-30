#include "tests/test.h"

#include "src/output/kitty/base64.h"
#include "src/simd/levels.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

// Which levels there are and what users call them: tests/render/cpu/test_levels.cpp.

TEST(simd_levels, the_chosen_level_is_available)
{
    ASSERT_EQ(std::ranges::count(simd::levels(), simd::level()), 1);
}

// Highway holds one choice for the whole process, and the renderer and the encoders make theirs on
// different threads.
TEST(simd_levels, threads_at_different_levels_get_their_own_kernels)
{
    const std::span<const int64_t> levels = simd::levels();
    std::vector<kitty::Base64Encoder> want;
    for (const int64_t level : levels)
    {
        want.push_back(simd::at(level, kitty::dispatched_base64));
        ASSERT_EQ(std::ranges::count(want, want.back()), 1);
    }
    std::atomic<int> wrong = 0;
    constexpr size_t THREADS = 4;
    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    for (size_t t = 0; t < THREADS; ++t)
    {
        threads.emplace_back(
            [&, t]
            {
                for (size_t n = 0; n < 2000; ++n)
                {
                    const size_t k = (t + n) % levels.size();
                    wrong += simd::at(levels[k], kitty::dispatched_base64) == want[k] ? 0 : 1;
                }
            }
        );
    }
    for (std::thread &thread : threads)
    {
        thread.join();
    }
    ASSERT_EQ(wrong.load(), 0);
}
