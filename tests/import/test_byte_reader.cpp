#include "tests/test.h"
#include "src/import/byte_reader.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace
{
    uint32_t float_bits(float value)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    uint64_t double_bits(double value)
    {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    uint32_t le_u32(const uint8_t *p)
    {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    uint64_t le_u64(const uint8_t *p)
    {
        return static_cast<uint64_t>(le_u32(p)) | (static_cast<uint64_t>(le_u32(p + 4)) << 32);
    }

    void put_le_u16(uint8_t *p, uint16_t value)
    {
        p[0] = static_cast<uint8_t>(value);
        p[1] = static_cast<uint8_t>(value >> 8);
    }

    void put_le_u32(uint8_t *p, uint32_t value)
    {
        p[0] = static_cast<uint8_t>(value);
        p[1] = static_cast<uint8_t>(value >> 8);
        p[2] = static_cast<uint8_t>(value >> 16);
        p[3] = static_cast<uint8_t>(value >> 24);
    }

    void put_le_float(uint8_t *p, float value)
    {
        put_le_u32(p, float_bits(value));
    }
} // namespace

TEST(byte_reader, host_order_matches_runtime_probe)
{
    const uint16_t one = 1;
    uint8_t bytes[sizeof(one)] = {};
    std::memcpy(bytes, &one, sizeof(one));
    ASSERT_EQ(bytes[0] == 1, importer::HOST_ORDER == importer::ByteOrder::Little);
}

TEST(byte_reader, byteswap_reverses_bytes)
{
    static_assert(importer::byteswap(uint16_t{ 0x0102 }) == uint16_t{ 0x0201 });
    static_assert(importer::byteswap(uint16_t{ 0x0201 }) == uint16_t{ 0x0102 });
    static_assert(importer::byteswap(uint32_t{ 0x01020304 }) == uint32_t{ 0x04030201 });
    static_assert(importer::byteswap(uint32_t{ 0x04030201 }) == uint32_t{ 0x01020304 });
    static_assert(importer::byteswap(uint64_t{ 0x0102030405060708 }) == uint64_t{ 0x0807060504030201 });
    static_assert(importer::byteswap(uint64_t{ 0x0807060504030201 }) == uint64_t{ 0x0102030405060708 });
    static_assert(importer::byteswap(uint16_t{ 0x00FF }) == uint16_t{ 0xFF00 });
    static_assert(importer::byteswap(uint32_t{ 0xFF000000 }) == uint32_t{ 0x000000FF });

    ASSERT_EQ(importer::byteswap(uint16_t{ 0x0102 }), uint16_t{ 0x0201 });
    ASSERT_EQ(importer::byteswap(importer::byteswap(uint16_t{ 0x0102 })), uint16_t{ 0x0102 });
    ASSERT_EQ(importer::byteswap(uint32_t{ 0x01020304 }), uint32_t{ 0x04030201 });
    ASSERT_EQ(importer::byteswap(importer::byteswap(uint32_t{ 0x01020304 })), uint32_t{ 0x01020304 });
    ASSERT_EQ(importer::byteswap(uint64_t{ 0x0102030405060708 }), uint64_t{ 0x0807060504030201 });
    ASSERT_EQ(importer::byteswap(importer::byteswap(uint64_t{ 0x0102030405060708 })), uint64_t{ 0x0102030405060708 });
    ASSERT_EQ(importer::byteswap(uint16_t{ 0x00FF }), uint16_t{ 0xFF00 });
    ASSERT_EQ(importer::byteswap(uint32_t{ 0xFF000000 }), uint32_t{ 0x000000FF });
}

TEST(byte_reader, unsigned_loads_in_both_orders)
{
    const uint8_t bytes[8] = { 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08 };

    ASSERT_EQ(importer::load_le<uint8_t>(bytes), uint8_t{ 0x01 });
    ASSERT_EQ(importer::load_be<uint8_t>(bytes), uint8_t{ 0x01 });
    ASSERT_EQ(importer::load_le<uint16_t>(bytes), uint16_t{ 0x0201 });
    ASSERT_EQ(importer::load_be<uint16_t>(bytes), uint16_t{ 0x0102 });
    ASSERT_EQ(importer::load_le<uint32_t>(bytes), uint32_t{ 0x04030201 });
    ASSERT_EQ(importer::load_be<uint32_t>(bytes), uint32_t{ 0x01020304 });
    ASSERT_EQ(importer::load_le<uint64_t>(bytes), uint64_t{ 0x0807060504030201 });
    ASSERT_EQ(importer::load_be<uint64_t>(bytes), uint64_t{ 0x0102030405060708 });

    ASSERT_EQ(importer::load<uint16_t>(bytes, importer::ByteOrder::Little), importer::load_le<uint16_t>(bytes));
    ASSERT_EQ(importer::load<uint16_t>(bytes, importer::ByteOrder::Big), importer::load_be<uint16_t>(bytes));
    ASSERT_EQ(importer::load<uint32_t>(bytes, importer::ByteOrder::Little), importer::load_le<uint32_t>(bytes));
    ASSERT_EQ(importer::load<uint32_t>(bytes, importer::ByteOrder::Big), importer::load_be<uint32_t>(bytes));
    ASSERT_EQ(importer::load<uint64_t>(bytes, importer::ByteOrder::Little), importer::load_le<uint64_t>(bytes));
    ASSERT_EQ(importer::load<uint64_t>(bytes, importer::ByteOrder::Big), importer::load_be<uint64_t>(bytes));
}

TEST(byte_reader, signed_loads_sign_extend_correctly)
{
    const uint8_t ff_fe[2] = { 0xFF, 0xFE };
    ASSERT_EQ(importer::load_le<int16_t>(ff_fe), -257);
    ASSERT_EQ(importer::load_be<int16_t>(ff_fe), -2);

    const uint8_t ff_ff_ff_fe[4] = { 0xFF, 0xFF, 0xFF, 0xFE };
    ASSERT_EQ(importer::load_le<int32_t>(ff_ff_ff_fe), -16777217);
    ASSERT_EQ(importer::load_be<int32_t>(ff_ff_ff_fe), -2);

    const uint8_t minus_two_le[8] = { 0xFE, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
    ASSERT_EQ(importer::load_le<int64_t>(minus_two_le), -2);

    const uint8_t eighty[1] = { 0x80 };
    ASSERT_EQ(importer::load_le<int8_t>(eighty), -128);
    ASSERT_EQ(importer::load_be<int8_t>(eighty), -128);

    const uint8_t seven_f_ff[2] = { 0x7F, 0xFF };
    ASSERT_EQ(importer::load_be<int16_t>(seven_f_ff), 32767);
}

TEST(byte_reader, float_loads_keep_bit_patterns)
{
    const uint8_t one_le[4] = { 0x00, 0x00, 0x80, 0x3F };
    const uint8_t one_be[4] = { 0x3F, 0x80, 0x00, 0x00 };
    ASSERT_EQ(float_bits(importer::load_le<float>(one_le)), UINT32_C(0x3F800000));
    ASSERT_EQ(float_bits(importer::load_be<float>(one_be)), UINT32_C(0x3F800000));
    ASSERT_TRUE(importer::load_le<float>(one_le) == 1.0f);

    const uint8_t negative_zero_le[4] = { 0x00, 0x00, 0x00, 0x80 };
    ASSERT_EQ(float_bits(importer::load_le<float>(negative_zero_le)), UINT32_C(0x80000000));

    const uint8_t nan_be[4] = { 0x7F, 0xC0, 0x00, 0x01 };
    ASSERT_EQ(float_bits(importer::load_be<float>(nan_be)), UINT32_C(0x7FC00001));

    const uint8_t double_one_le[8] = { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x3F };
    const uint8_t double_one_be[8] = { 0x3F, 0xF0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
    ASSERT_EQ(double_bits(importer::load_le<double>(double_one_le)), UINT64_C(0x3FF0000000000000));
    ASSERT_EQ(double_bits(importer::load_be<double>(double_one_be)), UINT64_C(0x3FF0000000000000));

    const uint8_t double_minus_two_and_a_half_le[8] = { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0xC0 };
    ASSERT_EQ(double_bits(importer::load_le<double>(double_minus_two_and_a_half_le)), UINT64_C(0xC004000000000000));
}

TEST(byte_reader, loads_ignore_alignment)
{
    // A pointer cast would fault here on a target that requires natural alignment.
    const uint8_t bytes[16] = { 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                                0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x00 };
    constexpr size_t offsets[] = { 1, 2, 3, 5 };
    for (const size_t offset : offsets)
    {
        ASSERT_EQ(importer::load_le<uint32_t>(bytes + offset), le_u32(bytes + offset));
        ASSERT_EQ(importer::load_le<uint64_t>(bytes + offset), le_u64(bytes + offset));
        ASSERT_EQ(double_bits(importer::load_le<double>(bytes + offset)), le_u64(bytes + offset));
    }
}

TEST(byte_reader, host_order_load_matches_memcpy)
{
    const importer::ByteOrder other =
        importer::HOST_ORDER == importer::ByteOrder::Little ? importer::ByteOrder::Big : importer::ByteOrder::Little;

    const uint32_t words[] = { 0, UINT32_C(0x01020304), UINT32_MAX };
    for (const uint32_t value : words)
    {
        uint8_t bytes[sizeof(value)] = {};
        std::memcpy(bytes, &value, sizeof(value));
        ASSERT_EQ(importer::load<uint32_t>(bytes, importer::HOST_ORDER), value);
        ASSERT_EQ(importer::load<uint32_t>(bytes, other), importer::byteswap(value));
    }

    const double doubles[] = { 0.0, -2.5, 1.0 };
    for (const double value : doubles)
    {
        uint8_t bytes[sizeof(value)] = {};
        std::memcpy(bytes, &value, sizeof(value));
        ASSERT_EQ(double_bits(importer::load<double>(bytes, importer::HOST_ORDER)), double_bits(value));
        ASSERT_EQ(double_bits(importer::load<double>(bytes, other)), importer::byteswap(double_bits(value)));
    }
}

TEST(byte_reader, is_loadable_accepts_exactly_the_ten_types)
{
    static_assert(importer::is_loadable_v<uint8_t>);
    static_assert(importer::is_loadable_v<int8_t>);
    static_assert(importer::is_loadable_v<uint16_t>);
    static_assert(importer::is_loadable_v<int16_t>);
    static_assert(importer::is_loadable_v<uint32_t>);
    static_assert(importer::is_loadable_v<int32_t>);
    static_assert(importer::is_loadable_v<uint64_t>);
    static_assert(importer::is_loadable_v<int64_t>);
    static_assert(importer::is_loadable_v<float>);
    static_assert(importer::is_loadable_v<double>);

    static_assert(!importer::is_loadable_v<char>);
    static_assert(!importer::is_loadable_v<bool>);
    static_assert(!importer::is_loadable_v<long long> || std::is_same_v<long long, int64_t>);
    static_assert(!importer::is_loadable_v<size_t> || std::is_same_v<size_t, uint32_t> || std::is_same_v<size_t, uint64_t>);
    // The test names long double to prove it is rejected; no project code uses it.
    // NOLINTNEXTLINE(google-runtime-float)
    static_assert(!importer::is_loadable_v<long double>);

    enum class Sample : uint8_t
    {
        Value,
    };
    static_assert(!importer::is_loadable_v<Sample>);

    ASSERT_TRUE(true);
}

TEST(byte_reader, checked_add_detects_overflow)
{
    constexpr size_t size_max = std::numeric_limits<size_t>::max();
    size_t out = 0;

    ASSERT_TRUE(importer::checked_add(0, 0, out));
    ASSERT_EQ(out, size_t{ 0 });
    ASSERT_TRUE(importer::checked_add(size_max, 0, out));
    ASSERT_EQ(out, size_max);
    ASSERT_TRUE(importer::checked_add(size_max - 1, 1, out));
    ASSERT_EQ(out, size_max);

    out = 12345;
    ASSERT_FALSE(importer::checked_add(size_max, 1, out));
    ASSERT_EQ(out, size_t{ 12345 });
    ASSERT_FALSE(importer::checked_add(1, size_max, out));
    ASSERT_EQ(out, size_t{ 12345 });
}

TEST(byte_reader, checked_mul_detects_overflow)
{
    // 50 is the size of one binary STL triangle record.
    constexpr size_t record = 50;
    constexpr size_t size_max = std::numeric_limits<size_t>::max();
    size_t out = 0;

    ASSERT_TRUE(importer::checked_mul(0, size_max, out));
    ASSERT_EQ(out, size_t{ 0 });
    ASSERT_TRUE(importer::checked_mul(size_max, 1, out));
    ASSERT_EQ(out, size_max);
    ASSERT_TRUE(importer::checked_mul(size_max / record, record, out));
    ASSERT_EQ(out, (size_max / record) * record);

    out = 12345;
    ASSERT_FALSE(importer::checked_mul((size_max / record) + 1, record, out));
    ASSERT_EQ(out, size_t{ 12345 });
    ASSERT_FALSE(importer::checked_mul(size_max, 2, out));
    ASSERT_EQ(out, size_t{ 12345 });
}

TEST(byte_reader, to_size_rejects_counts_a_32_bit_host_cannot_hold)
{
    size_t out = 0;

    ASSERT_TRUE(importer::to_size(0, out));
    ASSERT_EQ(out, size_t{ 0 });
    ASSERT_TRUE(importer::to_size(UINT32_MAX, out));
    ASSERT_EQ(out, static_cast<size_t>(UINT32_MAX));

    if constexpr (sizeof(size_t) < sizeof(uint64_t))
    {
        out = 12345;
        ASSERT_FALSE(importer::to_size(uint64_t{ UINT32_MAX } + 1, out));
        ASSERT_EQ(out, size_t{ 12345 });
        ASSERT_FALSE(importer::to_size(UINT64_MAX, out));
        ASSERT_EQ(out, size_t{ 12345 });
    }
    else
    {
        ASSERT_TRUE(importer::to_size(uint64_t{ UINT32_MAX } + 1, out));
        ASSERT_EQ(uint64_t{ out }, uint64_t{ UINT32_MAX } + 1);
        ASSERT_TRUE(importer::to_size(UINT64_MAX, out));
        ASSERT_EQ(out, std::numeric_limits<size_t>::max());
    }
}

TEST(byte_reader, in_bounds_edges)
{
    constexpr size_t size_max = std::numeric_limits<size_t>::max();

    ASSERT_TRUE(importer::in_bounds(0, 0, 0));
    ASSERT_TRUE(importer::in_bounds(4, 0, 4));
    ASSERT_FALSE(importer::in_bounds(5, 0, 4));
    ASSERT_TRUE(importer::in_bounds(0, 4, 4));
    ASSERT_FALSE(importer::in_bounds(1, 4, 4));
    ASSERT_FALSE(importer::in_bounds(1, size_max, 4));
    ASSERT_FALSE(importer::in_bounds(size_max, 1, size_max));
    ASSERT_TRUE(importer::in_bounds(size_max, 0, size_max));
}

TEST(byte_reader, reader_reads_a_little_endian_record)
{
    constexpr size_t header_bytes = 80;
    constexpr float corners[12] = { 1.0f, -2.5f, 3.25f, 0.5f, -0.0f, 4.75f, 5.5f, -6.75f, 7.0f, 8.125f, -9.0f, 10.0f };
    uint8_t record[header_bytes + 4 + sizeof(corners) + 2] = {};

    put_le_u32(record + header_bytes, 1);
    uint8_t *packed = record + header_bytes + 4;
    for (const float corner : corners)
    {
        put_le_float(packed, corner);
        packed += 4;
    }
    put_le_u16(record + header_bytes + 4 + sizeof(corners), uint16_t{ 0x1234 });

    importer::ByteReader reader(record, sizeof(record));
    ASSERT_TRUE(reader.ok());
    reader.skip(header_bytes);
    ASSERT_TRUE(reader.ok());
    ASSERT_EQ(reader.read<uint32_t>(), uint32_t{ 1 });
    for (const float expected : corners)
    {
        ASSERT_EQ(float_bits(reader.read<float>()), float_bits(expected));
    }
    ASSERT_EQ(reader.read<uint16_t>(), uint16_t{ 0x1234 });
    ASSERT_TRUE(reader.ok());
    ASSERT_EQ(reader.offset(), reader.size());
    ASSERT_EQ(reader.remaining(), size_t{ 0 });
}

TEST(byte_reader, reader_reads_big_endian)
{
    const uint8_t bytes[10] = { 0x00, 0x00, 0x00, 0x2A, 0xFF, 0xFE, 0x3F, 0x80, 0x00, 0x00 };
    importer::ByteReader reader(bytes, sizeof(bytes), importer::ByteOrder::Big);

    ASSERT_EQ(reader.order(), importer::ByteOrder::Big);
    ASSERT_EQ(reader.read<uint32_t>(), uint32_t{ 42 });
    ASSERT_EQ(reader.read<int16_t>(), int16_t{ -2 });
    ASSERT_EQ(float_bits(reader.read<float>()), UINT32_C(0x3F800000));
    ASSERT_TRUE(reader.ok());
    ASSERT_EQ(reader.remaining(), size_t{ 0 });
}

TEST(byte_reader, read_past_end_fails_and_sticks)
{
    const uint8_t bytes[6] = { 0x01, 0x02, 0x03, 0x04, 0x05, 0x06 };
    importer::ByteReader reader(bytes, sizeof(bytes));

    ASSERT_EQ(reader.read<uint32_t>(), uint32_t{ 0x04030201 });
    ASSERT_TRUE(reader.ok());
    ASSERT_EQ(reader.offset(), size_t{ 4 });

    ASSERT_EQ(reader.read<uint32_t>(), uint32_t{ 0 });
    ASSERT_FALSE(reader.ok());
    ASSERT_EQ(reader.offset(), size_t{ 4 });
    ASSERT_EQ(reader.read<uint8_t>(), uint8_t{ 0 });
    ASSERT_EQ(reader.offset(), size_t{ 4 });
    ASSERT_TRUE(reader.bytes(1) == nullptr);
    reader.seek(0);
    reader.skip(0);
    ASSERT_EQ(reader.offset(), size_t{ 4 });
    ASSERT_FALSE(reader.ok());
}

TEST(byte_reader, exact_fit_read_succeeds)
{
    const uint8_t bytes[4] = { 0x78, 0x56, 0x34, 0x12 };
    importer::ByteReader reader(bytes, sizeof(bytes));

    ASSERT_EQ(reader.read<uint32_t>(), uint32_t{ 0x12345678 });
    ASSERT_TRUE(reader.ok());
    ASSERT_EQ(reader.offset(), size_t{ 4 });
    ASSERT_EQ(reader.remaining(), size_t{ 0 });
    ASSERT_EQ(reader.read<uint8_t>(), uint8_t{ 0 });
    ASSERT_FALSE(reader.ok());
}

TEST(byte_reader, bytes_returns_views_into_the_buffer)
{
    const uint8_t bytes[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    importer::ByteReader reader(bytes, sizeof(bytes));

    const uint8_t *first = reader.bytes(3);
    ASSERT_TRUE(first == bytes);
    ASSERT_EQ(reader.offset(), size_t{ 3 });

    const uint8_t *second = reader.bytes(0);
    ASSERT_TRUE(second == bytes + 3);
    ASSERT_EQ(reader.offset(), size_t{ 3 });

    ASSERT_TRUE(reader.bytes(reader.remaining() + 1) == nullptr);
    ASSERT_FALSE(reader.ok());
    ASSERT_EQ(reader.offset(), size_t{ 3 });
}

TEST(byte_reader, skip_and_seek_bounds)
{
    const uint8_t bytes[4] = { 0xAA, 0xBB, 0xCC, 0xDD };

    {
        importer::ByteReader reader(bytes, sizeof(bytes));
        reader.skip(reader.size());
        ASSERT_TRUE(reader.ok());
        ASSERT_EQ(reader.offset(), size_t{ 4 });
    }

    {
        importer::ByteReader reader(bytes, sizeof(bytes));
        reader.seek(reader.size());
        ASSERT_TRUE(reader.ok());
        reader.seek(reader.size() + 1);
        ASSERT_FALSE(reader.ok());
        ASSERT_EQ(reader.offset(), size_t{ 4 });
    }

    {
        importer::ByteReader reader(bytes, sizeof(bytes));
        reader.seek(2);
        ASSERT_TRUE(reader.ok());
        reader.skip(std::numeric_limits<size_t>::max());
        ASSERT_FALSE(reader.ok());
        ASSERT_EQ(reader.offset(), size_t{ 2 });
    }

    {
        importer::ByteReader reader(bytes, sizeof(bytes));
        ASSERT_EQ(reader.read<uint16_t>(), uint16_t{ 0xBBAA });
        reader.seek(0);
        ASSERT_TRUE(reader.ok());
        ASSERT_EQ(reader.read<uint16_t>(), uint16_t{ 0xBBAA });
    }
}

TEST(byte_reader, empty_reader)
{
    importer::ByteReader defaulted;
    ASSERT_EQ(defaulted.size(), size_t{ 0 });
    ASSERT_EQ(defaulted.offset(), size_t{ 0 });
    ASSERT_EQ(defaulted.remaining(), size_t{ 0 });
    ASSERT_TRUE(defaulted.ok());
    ASSERT_TRUE(defaulted.bytes(0) == nullptr);
    ASSERT_TRUE(defaulted.ok());
    defaulted.seek(0);
    ASSERT_TRUE(defaulted.ok());
    ASSERT_EQ(defaulted.read<uint8_t>(), uint8_t{ 0 });
    ASSERT_FALSE(defaulted.ok());

    importer::ByteReader empty(nullptr, 0);
    ASSERT_EQ(empty.size(), size_t{ 0 });
    ASSERT_EQ(empty.offset(), size_t{ 0 });
    ASSERT_EQ(empty.remaining(), size_t{ 0 });
    ASSERT_TRUE(empty.ok());
    ASSERT_TRUE(empty.bytes(0) == nullptr);
    ASSERT_TRUE(empty.ok());
    empty.seek(0);
    ASSERT_TRUE(empty.ok());
    ASSERT_EQ(empty.read<uint8_t>(), uint8_t{ 0 });
    ASSERT_FALSE(empty.ok());
}
