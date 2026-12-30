#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Raw deflate, inflated by the letter of RFC 1951. It refuses what some decoders let pass: codes that
// are not complete, distances past the first byte, lengths and distances whose codes are reserved.
struct Inflated
{
    bool valid = false;
    bool last = false;       // the last block was marked as such, and nothing follows it
    size_t stored = 0;       // blocks with bytes in them
    size_t compressed = 0;   // blocks
    size_t longest_code = 0; // of literals, lengths and distances
    std::vector<size_t> distances;
    std::vector<uint8_t> bytes;
};

class Inflater
{
  public:
    explicit Inflater(std::span<const uint8_t> from) : m_from(from) {}

    // `from` has to end with a block that ends on a byte boundary.
    Inflated run()
    {
        while (m_ok && !m_out.last && m_at < 8 * m_from.size())
        {
            m_out.last = bits(1) != 0;
            const uint32_t type = bits(2);
            if (type == 0)
            {
                stored();
            }
            else if (type == 2)
            {
                compressed();
            }
            else
            {
                m_ok = false; // the encoder has no use for fixed codes
            }
        }
        while (m_at % 8 != 0)
        {
            m_ok = bits(1) == 0 && m_ok;
        }
        m_out.valid = m_ok && m_at == 8 * m_from.size();
        return m_out;
    }

  private:
    struct Code
    {
        std::array<uint32_t, 16> count{};
        std::vector<uint32_t> symbols;
    };

    uint32_t bits(uint32_t count)
    {
        uint32_t value = 0;
        for (uint32_t i = 0; i < count; i++, m_at++)
        {
            if (m_at >= 8 * m_from.size())
            {
                m_ok = false;
                return 0;
            }
            value |= ((uint32_t{ m_from[m_at / 8] } >> (m_at % 8)) & 1u) << i;
        }
        return value;
    }

    Code code(std::span<const uint8_t> lengths)
    {
        Code made;
        size_t space = 0;
        for (size_t length = 1; length <= 15; length++)
        {
            for (uint32_t symbol = 0; symbol < lengths.size(); symbol++)
            {
                if (lengths[symbol] == length)
                {
                    made.count[length]++;
                    made.symbols.push_back(symbol);
                    space += size_t{ 1 } << (15 - length);
                }
            }
        }
        m_ok = m_ok && space == size_t{ 1 } << 15u;
        return made;
    }

    uint32_t symbol(const Code &from)
    {
        uint32_t value = 0;
        uint32_t first = 0;
        uint32_t index = 0;
        for (size_t length = 1; length <= 15 && m_ok; length++)
        {
            value = (value << 1u) | bits(1);
            if (value - first < from.count[length])
            {
                return from.symbols[index + value - first];
            }
            index += from.count[length];
            first = (first + from.count[length]) << 1u;
        }
        m_ok = false;
        return 0;
    }

    void stored()
    {
        while (m_at % 8 != 0)
        {
            m_ok = bits(1) == 0 && m_ok;
        }
        const uint32_t size = bits(16);
        m_ok = bits(16) == (size ^ 0xFFFFu) && m_ok;
        for (uint32_t i = 0; i < size && m_ok; i++)
        {
            m_out.bytes.push_back(static_cast<uint8_t>(bits(8)));
        }
        m_out.stored += size > 0 ? 1u : 0u;
    }

    void compressed()
    {
        constexpr std::array<uint8_t, 19> ORDER = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
        constexpr std::array<uint32_t, 29> LENGTH = { 3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                                      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
        constexpr std::array<uint32_t, 29> LENGTH_BITS = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                                           2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
        m_out.compressed++;
        const size_t literal_count = bits(5) + 257;
        const size_t distance_count = bits(5) + 1;
        const size_t head_count = bits(4) + 4;
        m_ok = m_ok && literal_count <= 286 && distance_count <= 30;
        std::array<uint8_t, 19> head{};
        for (size_t i = 0; i < head_count; i++)
        {
            head[ORDER[i]] = static_cast<uint8_t>(bits(3));
        }
        const Code head_code = code(head);
        std::vector<uint8_t> lengths;
        while (m_ok && lengths.size() < literal_count + distance_count)
        {
            const uint32_t read = symbol(head_code);
            if (read < 16)
            {
                lengths.push_back(static_cast<uint8_t>(read));
                continue;
            }
            m_ok = m_ok && (read != 16 || !lengths.empty());
            const uint8_t value = read == 16 && m_ok ? lengths.back() : uint8_t{ 0 };
            const size_t times = read == 16 ? 3 + bits(2) : read == 17 ? 3 + bits(3) : 11 + bits(7);
            lengths.insert(lengths.end(), times, value);
        }
        if (!m_ok || lengths.size() != literal_count + distance_count)
        {
            m_ok = false;
            return;
        }
        for (const uint8_t length : lengths)
        {
            m_out.longest_code = length > m_out.longest_code ? length : m_out.longest_code;
        }
        const Code literals = code(std::span(lengths).first(literal_count));
        const Code distances = code(std::span(lengths).subspan(literal_count));
        while (m_ok)
        {
            const uint32_t read = symbol(literals);
            if (read == 256)
            {
                return;
            }
            if (read < 256)
            {
                m_out.bytes.push_back(static_cast<uint8_t>(read));
                continue;
            }
            const uint32_t length = LENGTH[read - 257] + bits(LENGTH_BITS[read - 257]);
            const uint32_t distance_code = symbol(distances);
            const uint32_t extra = distance_code < 4 ? 0 : (distance_code / 2) - 1;
            const size_t distance =
                1 + (distance_code < 4 ? distance_code : (2 + (distance_code % 2)) << extra) + bits(extra);
            // 284 with all its extra bits would be 258, which has a symbol of its own.
            m_ok = m_ok && distance <= m_out.bytes.size() && (read != 284 || length != 258);
            for (uint32_t i = 0; i < length && m_ok; i++)
            {
                m_out.bytes.push_back(m_out.bytes[m_out.bytes.size() - distance]);
            }
            m_out.distances.push_back(distance);
        }
    }

    std::span<const uint8_t> m_from;
    size_t m_at = 0; // in bits
    bool m_ok = true;
    Inflated m_out;
};
