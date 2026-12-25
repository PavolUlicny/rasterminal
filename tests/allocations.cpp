#include "tests/allocations.h"

#if RASTERMINAL_COUNTS_ALLOCATIONS

#include "src/platform/thread_pool.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>

namespace
{
    // NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): the replaced operators take no state
    std::atomic<bool> counting{ false };
    thread_local bool counted_thread = false;
    std::atomic<size_t> count{ 0 };
    std::atomic<size_t> bytes_live{ 0 };
    // NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

    // What lies before each block: the bytes a free takes off bytes_live, 0 if the thread that
    // allocated it did not count, and the start of the memory malloc returned.
    struct Header
    {
        size_t counted;
        void *start;
    };

    // Not alignof(std::max_align_t): that is 8 under Microsoft's ABI, where Clang still emits
    // 16-byte aligned stores to new blocks.
    constexpr auto DEFAULT = std::align_val_t{ __STDCPP_DEFAULT_NEW_ALIGNMENT__ };

    void *allocate(std::size_t size, std::align_val_t alignment) noexcept
    {
        if (counted_thread && counting.load(std::memory_order_relaxed))
        {
            count.fetch_add(1, std::memory_order_relaxed);
        }
        const size_t align = std::max(static_cast<size_t>(alignment), alignof(Header));
        const size_t extra = sizeof(Header) + align - 1;
        if (size > SIZE_MAX - extra)
        {
            return nullptr;
        }
        void *start = std::malloc(size + extra); // NOLINT(cppcoreguidelines-no-malloc,hicpp-no-malloc)
        if (start == nullptr)
        {
            return nullptr;
        }
        const size_t past = reinterpret_cast<uintptr_t>(start) + sizeof(Header);
        unsigned char *block =
            static_cast<unsigned char *>(start) + sizeof(Header) + ((align - (past % align)) % align);
        const size_t counted = counted_thread ? size : 0;
        const Header header{ counted, start };
        std::memcpy(block - sizeof(Header), &header, sizeof(Header));
        bytes_live.fetch_add(counted, std::memory_order_relaxed);
        return block;
    }

    void *allocate_or_throw(std::size_t size, std::align_val_t alignment)
    {
        void *p = allocate(size, alignment);
        if (p == nullptr)
        {
            throw std::bad_alloc();
        }
        return p;
    }

    void release(void *p) noexcept
    {
        if (p == nullptr)
        {
            return;
        }
        Header header{};
        std::memcpy(&header, static_cast<unsigned char *>(p) - sizeof(Header), sizeof(Header));
        bytes_live.fetch_sub(header.counted, std::memory_order_relaxed);
        std::free(header.start); // NOLINT(cppcoreguidelines-no-malloc,hicpp-no-malloc)
    }

    // Runs `body(i)` once on every thread of the pool: a range waits for all the others, so each
    // thread takes exactly one. Throws if the pool gives one thread two, which would wait forever.
    template <class Body> void on_every_thread(platform::ThreadPool &pool, const Body &body)
    {
        const size_t threads = pool.concurrency();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        std::atomic<size_t> arrived{ 0 };
        pool.parallel_for(
            threads, 1,
            [&](size_t first, size_t /*end*/, size_t /*slot*/)
            {
                body(first);
                arrived.fetch_add(1);
                while (arrived.load() < threads)
                {
                    if (std::chrono::steady_clock::now() > deadline)
                    {
                        throw std::runtime_error("some thread of the pool took no range");
                    }
                    std::this_thread::yield();
                }
            }
        );
    }
} // namespace

allocations::CountedThreads::CountedThreads(platform::ThreadPool &pool)
{
    on_every_thread(pool, [](size_t /*thread*/) { counted_thread = true; });
}

allocations::CountedThreads::~CountedThreads()
{
    counted_thread = false;
}

void allocations::start() noexcept
{
    count.store(0);
    counting.store(true);
}

size_t allocations::stop() noexcept
{
    counting.store(false);
    return count.load();
}

size_t allocations::live_bytes() noexcept
{
    return bytes_live.load();
}

// Every form is replaced, so each pairs with a delete that frees it here.
void *operator new(std::size_t size)
{
    return allocate_or_throw(size, DEFAULT);
}

void *operator new(std::size_t size, const std::nothrow_t & /*tag*/) noexcept
{
    return allocate(size, DEFAULT);
}

void operator delete(void *p) noexcept
{
    release(p);
}

void operator delete(void *p, std::size_t /*size*/) noexcept
{
    release(p);
}

void operator delete(void *p, const std::nothrow_t & /*tag*/) noexcept
{
    release(p);
}

void *operator new(std::size_t size, std::align_val_t alignment)
{
    return allocate_or_throw(size, alignment);
}

void *operator new(std::size_t size, std::align_val_t alignment, const std::nothrow_t & /*tag*/) noexcept
{
    return allocate(size, alignment);
}

void operator delete(void *p, std::align_val_t /*alignment*/) noexcept
{
    release(p);
}

void operator delete(void *p, std::size_t /*size*/, std::align_val_t /*alignment*/) noexcept
{
    release(p);
}

void operator delete(void *p, std::align_val_t /*alignment*/, const std::nothrow_t & /*tag*/) noexcept
{
    release(p);
}

void *operator new[](std::size_t size)
{
    return allocate_or_throw(size, DEFAULT);
}

void *operator new[](std::size_t size, const std::nothrow_t & /*tag*/) noexcept
{
    return allocate(size, DEFAULT);
}

void operator delete[](void *p) noexcept
{
    release(p);
}

void operator delete[](void *p, std::size_t /*size*/) noexcept
{
    release(p);
}

void operator delete[](void *p, const std::nothrow_t & /*tag*/) noexcept
{
    release(p);
}

void *operator new[](std::size_t size, std::align_val_t alignment)
{
    return allocate_or_throw(size, alignment);
}

void *operator new[](std::size_t size, std::align_val_t alignment, const std::nothrow_t & /*tag*/) noexcept
{
    return allocate(size, alignment);
}

void operator delete[](void *p, std::align_val_t /*alignment*/) noexcept
{
    release(p);
}

void operator delete[](void *p, std::size_t /*size*/, std::align_val_t /*alignment*/) noexcept
{
    release(p);
}

void operator delete[](void *p, std::align_val_t /*alignment*/, const std::nothrow_t & /*tag*/) noexcept
{
    release(p);
}

// A free takes off what the block added, whichever thread it runs on.
TEST(allocations, live_bytes_follows_the_counted_threads)
{
    constexpr size_t threads = 4;
    platform::ThreadPool pool(threads);
    const size_t before = allocations::live_bytes();
    void *late = nullptr;
    {
        const allocations::CountedThreads counted(pool);
        const size_t start = allocations::live_bytes();
        std::array<void *, threads> blocks{};
        on_every_thread(pool, [&blocks](size_t thread) { blocks.at(thread) = ::operator new(1000); });
        ASSERT_EQ(allocations::live_bytes(), start + (threads * 1000));
        void *own = ::operator new(500);
        ASSERT_EQ(allocations::live_bytes(), start + (threads * 1000) + 500);

        void *foreign = nullptr;
        std::thread(
            [own, &foreign]
            {
                ::operator delete(own);
                foreign = ::operator new(700);
            }
        ).join();
        ASSERT_EQ(allocations::live_bytes(), start + (threads * 1000));
        ::operator delete(foreign);
        ASSERT_EQ(allocations::live_bytes(), start + (threads * 1000));
        for (void *block : blocks)
        {
            ::operator delete(block);
        }
        ASSERT_EQ(allocations::live_bytes(), start);
        late = ::operator new(300);
    }
    void *uncounted = ::operator new(200);
    ASSERT_EQ(allocations::live_bytes(), before + 300);
    ::operator delete(uncounted);
    ::operator delete(late);
    ASSERT_EQ(allocations::live_bytes(), before);
}

#endif
