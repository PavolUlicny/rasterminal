#pragma once

// Arrays against a page no access may touch. Sanitizers do not check vector gathers and masked
// stores, so an access past an array's end shows only as a fault.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

// Memory for `bytes` between two inaccessible pages.
class GuardedPages
{
  public:
    explicit GuardedPages(size_t bytes);
    ~GuardedPages();

    GuardedPages(const GuardedPages &) = delete;
    GuardedPages &operator=(const GuardedPages &) = delete;
    GuardedPages(GuardedPages &&) = delete;
    GuardedPages &operator=(GuardedPages &&) = delete;

    // The first byte after the first guard, and the first byte of the second.
    [[nodiscard]] std::byte *begin() const noexcept { return m_begin; }
    [[nodiscard]] std::byte *end() const noexcept { return m_end; }

  private:
    std::byte *m_begin = nullptr;
    std::byte *m_end = nullptr;
};

enum class Edge : uint8_t
{
    Start, // the array starts at a guard
    End    // the array ends at a guard
};

template <class T> class GuardedArray
{
  public:
    static_assert(std::is_trivially_copyable_v<T>);

    GuardedArray(std::span<const T> values, Edge edge)
        : m_pages(values.size_bytes()),
          m_values(first(edge == Edge::Start ? m_pages.begin() : m_pages.end() - values.size_bytes()), values.size())
    {
        std::ranges::copy(values, m_values.begin());
    }

    [[nodiscard]] T *data() const noexcept { return m_values.data(); }
    [[nodiscard]] std::span<T> values() const noexcept { return m_values; }

  private:
    // Aligned for T: pages are, and an array's size is a multiple of its element's alignment.
    static T *first(void *at) noexcept { return static_cast<T *>(at); }

    GuardedPages m_pages;
    std::span<T> m_values;
};
