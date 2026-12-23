#include "tests/allocations.h"

#if RASTERMINAL_COUNTS_ALLOCATIONS

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

namespace
{
    // NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): the replaced operators take no state
    std::atomic<bool> counting{ false };
    std::atomic<size_t> count{ 0 };
    std::atomic<size_t> bytes_live{ 0 };
    // NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

    // What lies before each block: its size, and the start of the memory malloc returned.
    struct Header
    {
        size_t size;
        void *start;
    };

    // Not alignof(std::max_align_t): that is 8 under Microsoft's ABI, where Clang still emits
    // 16-byte aligned stores to new blocks.
    constexpr auto DEFAULT = std::align_val_t{ __STDCPP_DEFAULT_NEW_ALIGNMENT__ };

    void *allocate(std::size_t size, std::align_val_t alignment) noexcept
    {
        if (counting.load(std::memory_order_relaxed))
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
        const Header header{ size, start };
        std::memcpy(block - sizeof(Header), &header, sizeof(Header));
        bytes_live.fetch_add(size, std::memory_order_relaxed);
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
        bytes_live.fetch_sub(header.size, std::memory_order_relaxed);
        std::free(header.start); // NOLINT(cppcoreguidelines-no-malloc,hicpp-no-malloc)
    }
} // namespace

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

#endif
