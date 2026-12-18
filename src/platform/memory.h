#pragma once
namespace platform
{
    // Sets the C library's allocator policy for this program. Call it first in main, before any
    // other thread exists.
    void set_allocator_policy() noexcept;
} // namespace platform
