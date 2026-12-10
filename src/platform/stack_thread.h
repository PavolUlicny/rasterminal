#pragma once

#include <cstddef>
#include <functional>
#include <future>
#include <utility>

#ifndef _WIN32
#include <pthread.h>
#endif

namespace platform
{
    // Imports recurse as deep as a file nests its scene (Assimp's Collada reader, for one), so they
    // run on a stack of this size on every platform rather than the default of each: 512 KiB for
    // a macOS thread, 1 MiB on Windows, RLIMIT_STACK on Linux. It reserves address space; pages
    // commit as the stack reaches them.
    inline constexpr size_t LOAD_STACK_BYTES = size_t{ sizeof(void *) >= 8 ? 64U : 16U } << 20U;

    // Every other thread the program starts runs decoders, preparation, the kernels or Vulkan
    // driver calls (which may compile shaders) on a stack of this size: glibc's usual default,
    // where the tests run, instead of musl's 128 KiB or macOS's 512 KiB. It reserves address
    // space too.
    inline constexpr size_t WORKER_STACK_BYTES = size_t{ 8 } << 20U;

    // A thread running `body` on a stack of `stack_bytes`, joined on destruction. It blocks the
    // signals a WorkerSignalMask blocks, since it may outlive the installing of the handlers.
    // Throws std::system_error when the thread cannot start.
    class StackThread
    {
      public:
        StackThread(size_t stack_bytes, std::function<void()> body);
        ~StackThread();
        StackThread(const StackThread &) = delete;
        StackThread &operator=(const StackThread &) = delete;
        StackThread(StackThread &&) = delete;
        StackThread &operator=(StackThread &&) = delete;

      private:
#ifdef _WIN32
        void *m_thread = nullptr;
#else
        pthread_t m_thread{};
#endif
    };

    // Runs `work` on a StackThread. result() becomes ready with its return value, or with the
    // exception it threw, which get() rethrows on the caller's thread.
    template <class R> class StackJob
    {
      public:
        template <class F>
        StackJob(size_t stack_bytes, F &&work)
            : m_task(std::forward<F>(work)), m_result(m_task.get_future()), m_thread(stack_bytes, [this] { m_task(); })
        {
        }

        [[nodiscard]] std::future<R> &result() noexcept { return m_result; }

      private:
        std::packaged_task<R()> m_task;
        std::future<R> m_result;
        // Declared last so it joins before the task it runs is destroyed.
        StackThread m_thread;
    };
} // namespace platform
