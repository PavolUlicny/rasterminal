#pragma once

// What the program asks of the global operator new, which allocations.cpp replaces.

#include <cstddef>
#include <memory> // IWYU pragma: keep, for _ITERATOR_DEBUG_LEVEL, which <cstddef> does not define

namespace platform
{
    class ThreadPool;
}

// Sanitizer runtimes define the global operator new and delete themselves, and Clang links them
// statically, where the replacements would be second definitions.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define RASTERMINAL_COUNTS_ALLOCATIONS 0
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer) || __has_feature(memory_sanitizer)
#define RASTERMINAL_COUNTS_ALLOCATIONS 0
#endif
#endif
#ifndef RASTERMINAL_COUNTS_ALLOCATIONS
#define RASTERMINAL_COUNTS_ALLOCATIONS 1
#endif

namespace allocations
{
    // What std::allocator asks operator new for beyond the bytes of a block of 4096 or more. On x86
    // and x64, Microsoft's STL aligns such blocks to 32 bytes by hand: it adds the alignment less one
    // and a pointer back to the allocation, plus a second pointer in debug builds.
#if defined(_MSVC_STL_VERSION) && (defined(_M_IX86) || defined(_M_X64)) && !defined(_M_ARM64EC)
#ifdef _DEBUG
    inline constexpr size_t BIG_BLOCK_EXTRA = (2 * sizeof(void *)) + 31;
#else
    inline constexpr size_t BIG_BLOCK_EXTRA = sizeof(void *) + 31;
#endif
#else
    inline constexpr size_t BIG_BLOCK_EXTRA = 0;
#endif

    // Microsoft's debug STL allocates a proxy for every container, an empty one too, so code that
    // reuses its buffers still allocates.
#if defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL > 0
    inline constexpr bool EMPTY_CONTAINERS_ALLOCATE = true;
#else
    inline constexpr bool EMPTY_CONTAINERS_ALLOCATE = false;
#endif

#if RASTERMINAL_COUNTS_ALLOCATIONS
    // While it exists, what the calling thread allocates counts, and what the pool's threads allocate
    // counts from then on. Other threads do not count: Metal's driver allocates on its own long after a
    // GPU test, and may free there what the test allocated, so the calling thread stops counting too.
    class CountedThreads
    {
      public:
        explicit CountedThreads(platform::ThreadPool &pool);
        ~CountedThreads();
        CountedThreads(const CountedThreads &) = delete;
        CountedThreads &operator=(const CountedThreads &) = delete;
        CountedThreads(CountedThreads &&) = delete;
        CountedThreads &operator=(CountedThreads &&) = delete;
    };

    // The counted threads' allocations between start and stop, which returns their number.
    void start() noexcept;
    [[nodiscard]] size_t stop() noexcept;

    // The bytes counted threads allocated that no thread has freed yet.
    [[nodiscard]] size_t live_bytes() noexcept;
#endif
} // namespace allocations
