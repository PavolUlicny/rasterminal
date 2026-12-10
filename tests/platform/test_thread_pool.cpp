#include "src/platform/thread_pool.h"
#include "tests/test.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
    // Waits for `value` to reach `wanted` with a deadline, so a broken pool fails the test instead of hanging it.
    bool wait_for(const std::atomic<size_t> &value, size_t wanted)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (value.load() < wanted)
        {
            if (std::chrono::steady_clock::now() > deadline)
            {
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    }

    // 2 MiB of frames: over musl's 128 KiB, macOS's 512 KiB and Windows' 1 MiB default thread
    // stacks, within platform::WORKER_STACK_BYTES.
    // NOLINTNEXTLINE(misc-no-recursion): the frames are the stack the test needs, and depth bounds them
    size_t deep_frames(size_t depth)
    {
        volatile char frame[64 * 1024];
        frame[0] = static_cast<char>(depth);
        frame[sizeof(frame) - 1] = 1;
        return (depth == 0 ? 0 : deep_frames(depth - 1)) + static_cast<size_t>(frame[sizeof(frame) - 1]);
    }

    void assert_covers_once(platform::ThreadPool &pool, size_t count, size_t grain)
    {
        std::vector<std::atomic<int>> hits(count);
        std::atomic<size_t> bad_slots{ 0 };
        pool.parallel_for(
            count, grain,
            [&](size_t begin, size_t end, size_t slot)
            {
                if (slot >= pool.concurrency() || end <= begin || end - begin > std::max<size_t>(grain, 1))
                {
                    bad_slots++;
                }
                for (size_t i = begin; i < end; i++)
                {
                    hits[i]++;
                }
            }
        );
        ASSERT_EQ(bad_slots.load(), size_t{ 0 });
        for (size_t i = 0; i < count; i++)
        {
            ASSERT_EQ(hits[i].load(), 1);
        }
    }
} // namespace

TEST(thread_pool, concurrency_counts_the_caller)
{
    ASSERT_EQ(platform::ThreadPool(0).concurrency(), size_t{ 1 });
    ASSERT_EQ(platform::ThreadPool(1).concurrency(), size_t{ 1 });
    ASSERT_EQ(platform::ThreadPool(5).concurrency(), size_t{ 5 });
}

TEST(thread_pool, every_index_runs_once)
{
    for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        for (const size_t count : { size_t{ 0 }, size_t{ 1 }, size_t{ 7 }, size_t{ 64 }, size_t{ 1000 } })
        {
            for (const size_t grain : { size_t{ 0 }, size_t{ 1 }, size_t{ 3 }, size_t{ 64 }, size_t{ 5000 } })
            {
                assert_covers_once(pool, count, grain);
            }
        }
    }
}

// Each range holds its slot until every slot is taken, so with one range per slot all of them
// must run at once on distinct slots.
TEST(thread_pool, ranges_run_at_once_on_distinct_slots)
{
    platform::ThreadPool pool(4);
    std::vector<std::atomic<int>> in_use(pool.concurrency());
    std::atomic<size_t> entered{ 0 };
    std::atomic<size_t> clashes{ 0 };
    std::atomic<size_t> timeouts{ 0 };
    pool.parallel_for(
        4, 1,
        [&](size_t, size_t, size_t slot)
        {
            if (in_use[slot]++ != 0)
            {
                clashes++;
            }
            entered++;
            if (!wait_for(entered, 4))
            {
                timeouts++;
            }
            in_use[slot]--;
        }
    );
    ASSERT_EQ(clashes.load(), size_t{ 0 });
    ASSERT_EQ(timeouts.load(), size_t{ 0 });
}

// The lowest throwing range wins even when a higher one throws first.
TEST(thread_pool, lowest_exception_reaches_the_caller_after_every_range)
{
    for (const size_t threads : { size_t{ 1 }, size_t{ 4 } })
    {
        platform::ThreadPool pool(threads);
        std::atomic<size_t> ran{ 0 };
        std::atomic<size_t> high_thrown{ 0 };
        std::string caught;
        try
        {
            pool.parallel_for(
                64, 1,
                [&](size_t begin, size_t, size_t)
                {
                    ran++;
                    if (begin == 50)
                    {
                        high_thrown++;
                        throw std::runtime_error("50");
                    }
                    if (begin == 3)
                    {
                        if (threads > 1)
                        {
                            wait_for(high_thrown, 1);
                        }
                        throw std::runtime_error("3");
                    }
                }
            );
        }
        catch (const std::runtime_error &error)
        {
            caught = error.what();
        }
        ASSERT_TRUE(caught == "3");
        ASSERT_EQ(ran.load(), size_t{ 64 });
        assert_covers_once(pool, 100, 7);
    }
}

TEST(thread_pool, nested_calls_finish)
{
    platform::ThreadPool pool(4);
    std::vector<std::atomic<int>> hits(256);
    pool.parallel_for(
        16, 1, [&](size_t outer, size_t, size_t)
        { pool.parallel_for(16, 1, [&](size_t inner, size_t, size_t) { hits[(outer * 16) + inner]++; }); }
    );
    for (const std::atomic<int> &hit : hits)
    {
        ASSERT_EQ(hit.load(), 1);
    }
}

// A background load and a frame submit work at the same time.
TEST(thread_pool, callers_on_several_threads_share_the_pool)
{
    platform::ThreadPool pool(4);
    std::atomic<size_t> failures{ 0 };
    const auto submit = [&]
    {
        for (int round = 0; round < 200; round++)
        {
            std::vector<std::atomic<int>> hits(257);
            pool.parallel_for(
                hits.size(), 5,
                [&](size_t begin, size_t end, size_t)
                {
                    for (size_t i = begin; i < end; i++)
                    {
                        hits[i]++;
                    }
                }
            );
            for (const std::atomic<int> &hit : hits)
            {
                if (hit.load() != 1)
                {
                    failures++;
                }
            }
        }
    };
    std::thread first(submit);
    std::thread second(submit);
    submit();
    first.join();
    second.join();
    ASSERT_EQ(failures.load(), size_t{ 0 });
}

TEST(thread_pool, workers_have_the_worker_stack)
{
    platform::ThreadPool pool(4);
    std::atomic<size_t> on_workers{ 0 };
    pool.parallel_for(
        64, 1,
        [&](size_t, size_t, size_t slot)
        {
            if (slot == 0)
            {
                // The caller's own chunks wait, so workers run some of them.
                wait_for(on_workers, 1);
            }
            else if (deep_frames(31) == 32)
            {
                on_workers++;
            }
        }
    );
    ASSERT_TRUE(on_workers.load() > 0);
}
