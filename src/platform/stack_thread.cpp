#include "src/platform/stack_thread.h"

#include "src/platform/control.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cerrno>
#include <cstdint>
#include <process.h>
#else
#include <pthread.h>
#endif

namespace platform
{
    namespace
    {
        using Body = std::function<void()>;

        // The body is a StackJob's packaged task, which keeps what it throws, so nothing leaves
        // the thread's entry function.
#ifdef _WIN32
        unsigned __stdcall run(void *body) noexcept
#else
        void *run(void *body) noexcept
#endif
        {
#ifndef _WIN32
            const AlternateSignalStack signal_stack;
#endif
            const std::unique_ptr<Body> owned(static_cast<Body *>(body));
            (*owned)();
#ifdef _WIN32
            return 0;
#else
            return nullptr;
#endif
        }
    } // namespace

#ifdef _WIN32
    StackThread::StackThread(size_t stack_bytes, std::function<void()> body)
    {
        auto owned = std::make_unique<Body>(std::move(body));
        // The size reserves the stack rather than committing it.
        const uintptr_t thread = _beginthreadex(
            nullptr, static_cast<unsigned>(stack_bytes), run, owned.get(), STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr
        );
        if (thread == 0)
        {
            throw std::system_error(errno, std::generic_category(), "cannot start a thread");
        }
        owned.release();                             // NOLINT(bugprone-unused-return-value): the thread owns it now
        m_thread = reinterpret_cast<void *>(thread); // NOLINT(performance-no-int-to-ptr): a HANDLE
    }

    StackThread::~StackThread()
    {
        WaitForSingleObject(m_thread, INFINITE);
        CloseHandle(m_thread);
    }
#else
    StackThread::StackThread(size_t stack_bytes, std::function<void()> body)
    {
        auto owned = std::make_unique<Body>(std::move(body));
        // glibc declares the type in an internal header that <pthread.h> includes.
        pthread_attr_t attributes{}; // NOLINT(misc-include-cleaner)
        int error = pthread_attr_init(&attributes);
        if (error == 0)
        {
            error = pthread_attr_setstacksize(&attributes, stack_bytes);
            if (error == 0)
            {
                const WorkerSignalMask mask;
                error = pthread_create(&m_thread, &attributes, run, owned.get());
            }
            pthread_attr_destroy(&attributes);
        }
        if (error != 0)
        {
            throw std::system_error(error, std::generic_category(), "cannot start a thread");
        }
        owned.release(); // NOLINT(bugprone-unused-return-value): the thread owns it now
    }

    StackThread::~StackThread()
    {
        pthread_join(m_thread, nullptr);
    }
#endif
} // namespace platform
