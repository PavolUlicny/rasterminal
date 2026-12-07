#pragma once

#include <atomic>
#include <cstdint>

namespace platform
{
    // Progress of a long job (import, preparation, upload), written by the workers doing it and
    // read by whatever shows it: the stderr line at startup, the HUD during a reload. The members
    // are separate atomics, so a reader can see a new stage with the old stage's counts for one
    // poll; a display redraws on the next poll anyway.
    class Progress
    {
      public:
        struct Snapshot
        {
            const char *stage = "";
            uint64_t done = 0;
            uint64_t total = 0; // 0: the stage does not know its size
        };

        // `stage` must outlive every reader; pass a string literal.
        void begin(const char *stage, uint64_t total) noexcept
        {
            m_done.store(0, std::memory_order_relaxed);
            m_total.store(total, std::memory_order_relaxed);
            m_stage.store(stage, std::memory_order_release);
        }

        void advance(uint64_t count = 1) noexcept { m_done.fetch_add(count, std::memory_order_relaxed); }

        [[nodiscard]] Snapshot snapshot() const noexcept
        {
            Snapshot s;
            s.stage = m_stage.load(std::memory_order_acquire);
            s.done = m_done.load(std::memory_order_relaxed);
            s.total = m_total.load(std::memory_order_relaxed);
            return s;
        }

        // Asks the job to stop: a new file was chosen while this one was still loading. Workers
        // poll cancelled() between units of work and abandon the result.
        void cancel() noexcept { m_cancelled.store(true, std::memory_order_relaxed); }
        [[nodiscard]] bool cancelled() const noexcept { return m_cancelled.load(std::memory_order_relaxed); }

      private:
        std::atomic<const char *> m_stage{ "" };
        std::atomic<uint64_t> m_done{ 0 };
        std::atomic<uint64_t> m_total{ 0 };
        std::atomic<bool> m_cancelled{ false };
    };
} // namespace platform
