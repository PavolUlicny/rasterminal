#include "tests/test.h"
#include "src/platform/progress.h"
#include "src/platform/scoped_threads.h"

#include <cstdint>
#include <string_view>

TEST(progress, begin_resets_the_count_for_the_new_stage)
{
    platform::Progress progress;
    progress.begin("decode", 10);
    progress.advance(4);
    progress.begin("mips", 3);
    progress.advance();
    const platform::Progress::Snapshot s = progress.snapshot();
    ASSERT_TRUE(std::string_view(s.stage) == "mips");
    ASSERT_EQ(s.done, uint64_t{ 1 });
    ASSERT_EQ(s.total, uint64_t{ 3 });
}

TEST(progress, workers_advancing_together_lose_no_counts)
{
    platform::Progress progress;
    progress.begin("normals", 40000);
    {
        platform::ScopedThreads threads(4);
        for (int t = 0; t < 4; ++t)
        {
            threads.launch(
                [&progress]
                {
                    for (int i = 0; i < 10000; ++i)
                    {
                        progress.advance();
                    }
                }
            );
        }
    }
    ASSERT_EQ(progress.snapshot().done, uint64_t{ 40000 });
}

TEST(progress, cancel_is_seen_by_workers)
{
    platform::Progress progress;
    ASSERT_FALSE(progress.cancelled());
    progress.cancel();
    ASSERT_TRUE(progress.cancelled());
}
