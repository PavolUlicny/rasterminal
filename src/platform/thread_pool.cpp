#include "src/platform/thread_pool.h"

#include "src/platform/stack_thread.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>

namespace platform
{
    ThreadPool::ThreadPool(size_t concurrency)
    {
        const size_t workers = std::max<size_t>(concurrency, 1) - 1;
        m_workers.reserve(workers);
        // Room for a job per thread and one nested in it, so a frame does not allocate when more of
        // its jobs overlap than in the frames before it.
        m_jobs.reserve(2 * (workers + 1));
        try
        {
            for (size_t i = 0; i < workers; i++)
            {
                m_workers.push_back(std::make_unique<StackThread>(WORKER_STACK_BYTES, [this, i] { worker(i + 1); }));
            }
        }
        catch (...)
        {
            {
                const std::scoped_lock lock(m_mutex);
                m_stop = true;
            }
            m_work.notify_all();
            m_workers.clear();
            throw;
        }
    }

    ThreadPool::~ThreadPool()
    {
        {
            const std::scoped_lock lock(m_mutex);
            m_stop = true;
        }
        m_work.notify_all();
        m_workers.clear();
    }

    void ThreadPool::run(Job &job)
    {
        {
            const std::scoped_lock lock(m_mutex);
            m_jobs.push_back(&job);
        }
        m_work.notify_all();
        work(job, 0);
        {
            std::unique_lock lock(m_mutex);
            m_done.wait(lock, [&job] { return job.users == 0; });
            m_jobs.erase(std::ranges::find(m_jobs, &job));
        }
        if (job.failure)
        {
            std::rethrow_exception(job.failure);
        }
    }

    void ThreadPool::work(Job &job, size_t slot) noexcept
    {
        for (size_t chunk = job.next.fetch_add(1, std::memory_order_relaxed); chunk < job.chunks;
             chunk = job.next.fetch_add(1, std::memory_order_relaxed))
        {
            const size_t begin = chunk * job.grain;
            try
            {
                job.invoke(job.body, begin, std::min(job.count, begin + job.grain), slot);
            }
            catch (...)
            {
                const std::scoped_lock lock(job.failure_mutex);
                if (!job.failure || chunk < job.failure_chunk)
                {
                    job.failure = std::current_exception();
                    job.failure_chunk = chunk;
                }
            }
        }
    }

    ThreadPool::Job *ThreadPool::pending() const noexcept
    {
        const auto found = std::ranges::find_if(
            m_jobs, [](const Job *job) { return job->next.load(std::memory_order_relaxed) < job->chunks; }
        );
        return found == m_jobs.end() ? nullptr : *found;
    }

    void ThreadPool::worker(size_t slot) noexcept
    {
        std::unique_lock lock(m_mutex);
        for (;;)
        {
            Job *job = nullptr;
            m_work.wait(lock, [&] { return m_stop || (job = pending()) != nullptr; });
            if (m_stop)
            {
                return;
            }
            job->users++;
            lock.unlock();
            work(*job, slot);
            lock.lock();
            if (--job->users == 0)
            {
                m_done.notify_all();
            }
        }
    }
} // namespace platform
