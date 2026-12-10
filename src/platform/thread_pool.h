#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

namespace platform
{
    class StackThread;

    // Workers shared by everything that runs in parallel: import, preparation, the CPU backend's
    // passes. A pool of concurrency N starts N - 1 threads; the thread that calls parallel_for
    // works on its own job too. Several threads may call parallel_for at once (a background load
    // while frames render), and a body may call it again; each call is one job, and workers take
    // chunks from the oldest job that has chunks left.
    class ThreadPool
    {
      public:
        // `concurrency` below 1 means 1. Throws std::system_error when a thread cannot start.
        explicit ThreadPool(size_t concurrency);
        // No parallel_for may be running.
        ~ThreadPool();

        ThreadPool(const ThreadPool &) = delete;
        ThreadPool &operator=(const ThreadPool &) = delete;
        ThreadPool(ThreadPool &&) = delete;
        ThreadPool &operator=(ThreadPool &&) = delete;

        // The number of slots a body sees, which sizes per-slot scratch.
        [[nodiscard]] size_t concurrency() const noexcept { return m_workers.size() + 1; }

        // Calls body(begin, end, slot) for the ranges [0, grain), [grain, 2 grain) and so on up to
        // `count`, and returns when all have returned. Ranges run in any order on any thread, so
        // output must go to places named by the range, never by arrival; `slot` is below
        // concurrency() and no two ranges of one call run with the same slot at once. Every range
        // runs even when one throws; the exception of the lowest range that threw then reaches
        // the caller, so the error does not depend on the thread count.
        // NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward): every range calls the body in place.
        template <class Body> void parallel_for(size_t count, size_t grain, Body &&body)
        {
            static_assert(std::is_invocable_v<Body &, size_t, size_t, size_t>);
            if (count == 0)
            {
                return;
            }
            grain = std::max<size_t>(grain, 1);
            const size_t chunks = (count / grain) + (count % grain != 0 ? 1 : 0);
            if (chunks == 1)
            {
                body(size_t{ 0 }, count, size_t{ 0 });
                return;
            }
            if (m_workers.empty())
            {
                std::exception_ptr failure;
                for (size_t begin = 0; begin < count; begin += grain)
                {
                    try
                    {
                        body(begin, std::min(count, begin + grain), size_t{ 0 });
                    }
                    catch (...)
                    {
                        if (!failure)
                        {
                            failure = std::current_exception();
                        }
                    }
                }
                if (failure)
                {
                    std::rethrow_exception(failure);
                }
                return;
            }
            // The job points at this pointer rather than at the body, so a const body needs no cast.
            using Target = std::remove_reference_t<Body> *;
            Target target = std::addressof(body);
            Job job;
            job.count = count;
            job.grain = grain;
            job.chunks = chunks;
            job.body = static_cast<void *>(&target);
            job.invoke = [](void *erased, size_t begin, size_t end, size_t slot)
            { (**static_cast<Target *>(erased))(begin, end, slot); };
            run(job);
        }

      private:
        struct Job
        {
            size_t count = 0;
            size_t grain = 0;
            size_t chunks = 0;
            void *body = nullptr;
            void (*invoke)(void *body, size_t begin, size_t end, size_t slot) = nullptr;
            std::atomic<size_t> next{ 0 };
            // Workers inside the job. Guarded by the pool's mutex; the caller returns only when it
            // is zero, so no worker touches the job afterwards.
            size_t users = 0;
            std::mutex failure_mutex;
            size_t failure_chunk = 0;
            std::exception_ptr failure;
        };

        void run(Job &job);
        static void work(Job &job, size_t slot) noexcept;
        void worker(size_t slot) noexcept;
        [[nodiscard]] Job *pending() const noexcept;

        std::vector<std::unique_ptr<StackThread>> m_workers;
        mutable std::mutex m_mutex;
        std::condition_variable m_work;
        std::condition_variable m_done;
        std::vector<Job *> m_jobs; // oldest first
        bool m_stop = false;
    };
} // namespace platform
