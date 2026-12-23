#include "tests/guarded_array.h"

#include <cstddef>
#include <new>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace
{
    size_t page_size()
    {
#ifdef _WIN32
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return info.dwPageSize;
#else
        return static_cast<size_t>(sysconf(_SC_PAGESIZE));
#endif
    }

    void unmap(std::byte *first, [[maybe_unused]] size_t bytes) noexcept
    {
#ifdef _WIN32
        VirtualFree(first, 0, MEM_RELEASE);
#else
        munmap(first, bytes);
#endif
    }
} // namespace

GuardedPages::GuardedPages(size_t bytes)
{
    const size_t page = page_size();
    const size_t inner = (bytes + page - 1) / page * page;
    const size_t total = inner + (2 * page);
#ifdef _WIN32
    auto *first = static_cast<std::byte *>(VirtualAlloc(nullptr, total, MEM_RESERVE, PAGE_NOACCESS));
    const bool open =
        first != nullptr && (inner == 0 || VirtualAlloc(first + page, inner, MEM_COMMIT, PAGE_READWRITE) != nullptr);
#else
    void *mapped = mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    auto *first = mapped == MAP_FAILED ? nullptr : static_cast<std::byte *>(mapped);
    const bool open = first != nullptr && mprotect(first + page, inner, PROT_READ | PROT_WRITE) == 0;
#endif
    if (!open)
    {
        if (first != nullptr)
        {
            unmap(first, total);
        }
        throw std::bad_alloc();
    }
    m_begin = first + page;
    m_end = m_begin + inner;
}

GuardedPages::~GuardedPages()
{
    const size_t page = page_size();
    unmap(m_begin - page, static_cast<size_t>(m_end - m_begin) + (2 * page));
}
