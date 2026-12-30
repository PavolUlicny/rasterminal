#pragma once

#include <cstddef>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// Windows defines near and far as macros.
#undef near
#undef far
#else
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace platform
{
#ifndef _WIN32
    namespace detail
    {
        // The names of the objects this process created, for a termination signal to unlink: the
        // terminal unlinks a frame only once it reads it. Slots fill once and never change, so a
        // handler reads every slot below the count. The startup probe uses one, KeptFrames twelve and the
        // kitty presenter four.
        inline constexpr size_t SHM_NAME_SLOTS = 24;
        inline constexpr size_t SHM_NAME_SIZE = 64;
        // NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): read by signal handlers
        inline char shm_names[SHM_NAME_SLOTS][SHM_NAME_SIZE] = {};
        inline std::atomic<size_t> shm_name_count{ 0 };
        // NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

        inline void remember_shm_name(const char *name) noexcept
        {
            const size_t count = shm_name_count.load(std::memory_order_acquire);
            for (size_t i = 0; i < count; i++)
            {
                if (std::strcmp(shm_names[i], name) == 0)
                {
                    return;
                }
            }
            if (count == SHM_NAME_SLOTS || std::strlen(name) >= SHM_NAME_SIZE)
            {
                return;
            }
            std::snprintf(shm_names[count], SHM_NAME_SIZE, "%s", name);
            shm_name_count.store(count + 1, std::memory_order_release);
        }
    } // namespace detail

    // For termination handlers. shm_unlink is not on POSIX's async-signal-safe list, but glibc
    // builds the path on the stack and calls unlink, and macOS and FreeBSD make it a system call.
    inline void unlink_remembered_shm() noexcept
    {
        const size_t count = detail::shm_name_count.load(std::memory_order_acquire);
        for (size_t i = 0; i < count; i++)
        {
            shm_unlink(detail::shm_names[i]);
        }
    }

    // Linux writes to fd; other POSIX systems fill map. Copies do not duplicate handles.
    struct ShmFrame
    {
        int fd = -1;
        unsigned char *map = nullptr;
        size_t size = 0;
        size_t at = 0;

        [[nodiscard]] bool valid() const noexcept { return fd >= 0 || map != nullptr; }
    };

    inline ShmFrame shm_frame_open(const char *name, size_t size)
    {
        ShmFrame f;
        detail::remember_shm_name(name);
        shm_unlink(name);
        const int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0)
        {
            return f;
        }
        if (ftruncate(fd, static_cast<off_t>(size)) != 0)
        {
            close(fd);
            shm_unlink(name);
            return f;
        }
        f.size = size;
#ifdef __linux__
        // Linux write() reports a full /dev/shm as ENOSPC instead of SIGBUS.
        f.fd = fd;
        return f;
#else
        void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd); // the mapping keeps the object alive
        if (p == MAP_FAILED || p == nullptr)
        {
            shm_unlink(name);
            // Do not return a size without a valid sink.
            return {};
        }
        f.map = static_cast<unsigned char *>(p);
        return f;
#endif
    }

    // Return false when the caller must fall back to direct transport.
    inline bool shm_frame_append(ShmFrame &f, const unsigned char *data, size_t len)
    {
        if (len > f.size - f.at)
        {
            return false;
        }
        if (f.map != nullptr)
        {
            std::memcpy(f.map + f.at, data, len);
            f.at += len;
            return true;
        }
        while (len > 0)
        {
            const ssize_t w = write(f.fd, data, len);
            if (w <= 0)
            {
                if (w < 0 && errno == EINTR)
                {
                    continue;
                }
                return false;
            }
            len -= static_cast<size_t>(w);
            data += static_cast<size_t>(w);
            f.at += static_cast<size_t>(w);
        }
        return true;
    }

    inline void shm_frame_close(ShmFrame &f)
    {
        if (f.map != nullptr)
        {
            munmap(f.map, f.size);
            f.map = nullptr;
        }
        if (f.fd >= 0)
        {
            close(f.fd);
            f.fd = -1;
        }
    }

    inline void shm_frame_remove(const char *name)
    {
        shm_unlink(name);
    }

    inline unsigned long process_id()
    {
        // Avoid implementation-defined DWORD narrowing on LLP64.
        return static_cast<unsigned long>(getpid());
    }
#else
    // Windows uses kitty direct mode.
    struct ShmFrame
    {
        [[nodiscard]] bool valid() const noexcept { return false; }
    };

    inline ShmFrame shm_frame_open(const char * /*name*/, size_t /*size*/)
    {
        return {};
    }

    inline bool shm_frame_append(ShmFrame & /*f*/, const unsigned char * /*data*/, size_t /*len*/)
    {
        return false;
    }

    inline void shm_frame_close(ShmFrame & /*f*/) {}

    inline void shm_frame_remove(const char * /*name*/) {}

    inline unsigned long process_id()
    {
        return GetCurrentProcessId();
    }
#endif

} // namespace platform
