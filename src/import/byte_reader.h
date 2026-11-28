#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace importer
{
    enum class ByteOrder : uint8_t
    {
        Little,
        Big,
    };

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    inline constexpr ByteOrder HOST_ORDER = ByteOrder::Little;
#elif defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    inline constexpr ByteOrder HOST_ORDER = ByteOrder::Big;
#elif defined(_MSC_VER)
    // Every MSVC target (x86, x64, ARM, ARM64) is little-endian.
    inline constexpr ByteOrder HOST_ORDER = ByteOrder::Little;
#else
#error "byte_reader.h: unknown host byte order"
#endif

    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4, "float must be IEEE 754 binary32");
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8, "double must be IEEE 754 binary64");

    // True for the ten types a load or read accepts: uint8_t, int8_t, uint16_t, int16_t,
    // uint32_t, int32_t, uint64_t, int64_t, float, double.
    template <typename T>
    inline constexpr bool is_loadable_v =
        std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t> || std::is_same_v<T, uint16_t> ||
        std::is_same_v<T, int16_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t> ||
        std::is_same_v<T, uint64_t> || std::is_same_v<T, int64_t> || std::is_same_v<T, float> ||
        std::is_same_v<T, double>;

    [[nodiscard]] constexpr uint16_t byteswap(uint16_t v) noexcept
    {
        return static_cast<uint16_t>((static_cast<uint32_t>(v) << 8U) | (static_cast<uint32_t>(v) >> 8U));
    }

    [[nodiscard]] constexpr uint32_t byteswap(uint32_t v) noexcept
    {
        return ((v & UINT32_C(0x000000FF)) << 24U) | ((v & UINT32_C(0x0000FF00)) << 8U) |
               ((v & UINT32_C(0x00FF0000)) >> 8U) | ((v & UINT32_C(0xFF000000)) >> 24U);
    }

    [[nodiscard]] constexpr uint64_t byteswap(uint64_t v) noexcept
    {
        return ((v & UINT64_C(0x00000000000000FF)) << 56U) | ((v & UINT64_C(0x000000000000FF00)) << 40U) |
               ((v & UINT64_C(0x0000000000FF0000)) << 24U) | ((v & UINT64_C(0x00000000FF000000)) << 8U) |
               ((v & UINT64_C(0x000000FF00000000)) >> 8U) | ((v & UINT64_C(0x0000FF0000000000)) >> 24U) |
               ((v & UINT64_C(0x00FF000000000000)) >> 40U) | ((v & UINT64_C(0xFF00000000000000)) >> 56U);
    }

    namespace detail
    {
        template <typename T>
        using unsigned_of_size =
            std::conditional_t<sizeof(T) == 2, uint16_t, std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>;
    } // namespace detail

    // The T stored at p in `order`. p needs no alignment; the caller has checked that
    // sizeof(T) bytes are readable.
    template <typename T> [[nodiscard]] T load(const uint8_t *p, ByteOrder order) noexcept
    {
        static_assert(is_loadable_v<T>, "load<T> accepts only the ten byte_reader scalar types");
        if constexpr (sizeof(T) == 1)
        {
            T value{};
            std::memcpy(&value, p, sizeof(T));
            return value;
        }
        else
        {
            using U = detail::unsigned_of_size<T>;
            U bits = 0;
            std::memcpy(&bits, p, sizeof(T));
            if (order != HOST_ORDER)
            {
                bits = byteswap(bits);
            }
            T value{};
            std::memcpy(&value, &bits, sizeof(T));
            return value;
        }
    }

    template <typename T> [[nodiscard]] T load_le(const uint8_t *p) noexcept
    {
        return load<T>(p, ByteOrder::Little);
    }

    template <typename T> [[nodiscard]] T load_be(const uint8_t *p) noexcept
    {
        return load<T>(p, ByteOrder::Big);
    }

    // Size arithmetic for counts read from files. On overflow they return false and leave
    // `out` unchanged.
    [[nodiscard]] constexpr bool checked_add(size_t a, size_t b, size_t &out) noexcept
    {
        if (a > std::numeric_limits<size_t>::max() - b)
        {
            return false;
        }
        out = a + b;
        return true;
    }

    [[nodiscard]] constexpr bool checked_mul(size_t a, size_t b, size_t &out) noexcept
    {
        if (b != 0 && a > std::numeric_limits<size_t>::max() / b)
        {
            return false;
        }
        out = a * b;
        return true;
    }

    // A 64-bit count from a file as a size_t; false on 32-bit hosts when it does not fit.
    [[nodiscard]] constexpr bool to_size(uint64_t value, size_t &out) noexcept
    {
        if constexpr (sizeof(size_t) < sizeof(uint64_t))
        {
            if (value > std::numeric_limits<size_t>::max())
            {
                return false;
            }
        }
        out = static_cast<size_t>(value);
        return true;
    }

    // Whether [offset, offset + length) lies inside a buffer of `size` bytes, without
    // computing offset + length.
    [[nodiscard]] constexpr bool in_bounds(size_t offset, size_t length, size_t size) noexcept
    {
        return offset <= size && length <= size - offset;
    }

    // Sequential reads over a byte range in one byte order. A read, skip or seek past the end
    // fails the reader: it returns zero (bytes() returns nullptr), leaves the offset where it
    // was, and every later call fails the same way. Callers check ok() before using the values
    // of a group of reads.
    class ByteReader
    {
      public:
        ByteReader() noexcept = default;
        ByteReader(const uint8_t *data, size_t size, ByteOrder order = ByteOrder::Little) noexcept
            : data_(data), size_(size), order_(order)
        {
        }

        [[nodiscard]] size_t size() const noexcept { return size_; }
        [[nodiscard]] size_t offset() const noexcept { return offset_; }
        [[nodiscard]] size_t remaining() const noexcept { return size_ - offset_; }
        [[nodiscard]] ByteOrder order() const noexcept { return order_; }
        [[nodiscard]] bool ok() const noexcept { return ok_; }

        // Moves to an absolute offset. offset == size() is valid.
        void seek(size_t offset) noexcept
        {
            if (!ok_)
            {
                return;
            }
            if (offset > size_)
            {
                ok_ = false;
                return;
            }
            offset_ = offset;
        }

        void skip(size_t count) noexcept
        {
            if (!ok_)
            {
                return;
            }
            if (count > remaining())
            {
                ok_ = false;
                return;
            }
            offset_ += count;
        }

        template <typename T> [[nodiscard]] T read() noexcept
        {
            static_assert(is_loadable_v<T>, "ByteReader::read<T> accepts only the ten byte_reader scalar types");
            if (!ok_)
            {
                return T{};
            }
            if (data_ == nullptr || sizeof(T) > remaining())
            {
                ok_ = false;
                return T{};
            }
            const T value = load<T>(data_ + offset_, order_);
            offset_ += sizeof(T);
            return value;
        }

        // The next `count` bytes, advancing past them. The pointer aliases the reader's data.
        // A reader over no data returns nullptr even for count 0 while staying ok.
        [[nodiscard]] const uint8_t *bytes(size_t count) noexcept
        {
            if (!ok_)
            {
                return nullptr;
            }
            if (count > remaining())
            {
                ok_ = false;
                return nullptr;
            }
            if (data_ == nullptr)
            {
                return nullptr;
            }
            const uint8_t *p = data_ + offset_;
            offset_ += count;
            return p;
        }

      private:
        const uint8_t *data_ = nullptr;
        size_t size_ = 0;
        size_t offset_ = 0;
        ByteOrder order_ = ByteOrder::Little;
        bool ok_ = true;
    };
} // namespace importer
