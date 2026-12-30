#include "src/output/kitty/deflate.h"

#include "src/output/kitty/little_endian.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace
{
    // Deflate allows 15 bits. With 12, four literals and what is left of a byte fit one 64-bit word.
    constexpr size_t CODE_LIMIT = 12;
    constexpr size_t HEAD_CODE_LIMIT = 7; // deflate's own

    constexpr size_t END_OF_BLOCK = 256;
    constexpr size_t FIRST_LENGTH = 257;
    constexpr size_t LONGEST_MATCH = 258;
    constexpr size_t SHORTEST_MATCH = 3;
    constexpr size_t LONGEST_STORED = 65535;
    constexpr size_t STORED_HEAD = 5; // three bits and the rest of their byte, the size twice

    constexpr uint32_t DYNAMIC_BLOCK = 2; // the block type of plan() and write()

    // The head of a block repeats code lengths with these.
    constexpr uint8_t REPEAT_LAST = 16;  // 3 to 6 times
    constexpr uint8_t REPEAT_ZERO = 17;  // 3 to 10 times
    constexpr uint8_t REPEAT_ZEROS = 18; // 11 to 138 times
    constexpr std::array<uint8_t, 19> HEAD_EXTRA = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 7 };
    constexpr std::array<uint8_t, 19> HEAD_ORDER = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };

    constexpr std::array<uint8_t, 29> LENGTH_EXTRA = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                                       2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };

    struct LengthTable
    {
        std::array<uint8_t, LONGEST_MATCH + 1> symbol{}; // counted from FIRST_LENGTH
        std::array<uint8_t, LONGEST_MATCH + 1> extra{};  // the value of the extra bits
    };

    constexpr LengthTable make_length_table()
    {
        LengthTable table;
        size_t length = SHORTEST_MATCH;
        for (size_t symbol = 0; symbol + 1 < LENGTH_EXTRA.size(); symbol++)
        {
            const size_t count = size_t{ 1 } << LENGTH_EXTRA[symbol];
            for (size_t i = 0; i < count && length < LONGEST_MATCH; i++, length++)
            {
                table.symbol[length] = static_cast<uint8_t>(symbol);
                table.extra[length] = static_cast<uint8_t>(i);
            }
        }
        table.symbol[LONGEST_MATCH] = LENGTH_EXTRA.size() - 1;
        return table;
    }

    constexpr LengthTable LENGTHS = make_length_table();

    constexpr uint32_t distance_extra_bits(size_t symbol) noexcept
    {
        return symbol < 4 ? 0u : static_cast<uint32_t>((symbol / 2) - 1);
    }

    constexpr size_t distance_symbol(size_t distance) noexcept
    {
        const size_t value = distance - 1;
        if (value < 4)
        {
            return value;
        }
        const auto top = static_cast<size_t>(std::bit_width(value)) - 1;
        return (2 * top) + ((value >> (top - 1)) & 1u);
    }

    // Moffat and Katajainen's algorithm: turns the frequencies of the symbols, in rising order, into
    // the lengths of an optimal code in the same place. At least two.
    void frequencies_to_lengths(std::span<uint32_t> values) noexcept
    {
        const size_t count = values.size();
        // Joins the two smallest of the leaves and the inner nodes made so far. A node that has been
        // joined holds the index of its parent.
        size_t leaf = 0;
        size_t node = 0;
        for (uint32_t next = 0; next + 1 < count; next++)
        {
            uint32_t sum = 0;
            for (int child = 0; child < 2; child++)
            {
                if (leaf >= count || (node < next && values[node] < values[leaf]))
                {
                    sum += values[node];
                    values[node++] = next;
                }
                else
                {
                    sum += values[leaf++];
                }
            }
            values[next] = sum;
        }
        // The depths of the inner nodes, from the root down.
        values[count - 2] = 0;
        for (size_t i = count - 2; i-- > 0;)
        {
            values[i] = values[values[i]] + 1;
        }
        // At each depth, what inner nodes leave free are leaves.
        size_t free = 1;
        size_t inner = count - 1; // the inner nodes not yet passed
        size_t left = count;
        for (uint32_t depth = 0; free > 0; depth++)
        {
            size_t used = 0;
            while (inner > 0 && values[inner - 1] == depth)
            {
                used++;
                inner--;
            }
            for (; free > used; free--)
            {
                values[--left] = depth;
            }
            free = 2 * used;
        }
    }

    // The lengths of a complete prefix code of at most `limit` bits. Symbols that do not occur get 0,
    // but at least two get a length: decoders disagree on codes with fewer.
    template <size_t N>
    void make_lengths(const std::array<uint32_t, N> &counts, size_t limit, std::array<uint8_t, N> &lengths)
    {
        constexpr uint32_t SYMBOL_BITS = 9;
        static_assert(N <= size_t{ 1 } << SYMBOL_BITS);
        std::array<uint64_t, N> order{}; // the frequency above the symbol
        size_t used = 0;
        for (size_t symbol = 0; symbol < N; symbol++)
        {
            if (counts[symbol] != 0)
            {
                order[used++] = (uint64_t{ counts[symbol] } << SYMBOL_BITS) | symbol;
            }
        }
        for (size_t symbol = 0; used < 2; symbol++)
        {
            if (counts[symbol] == 0)
            {
                order[used++] = (uint64_t{ 1 } << SYMBOL_BITS) | symbol;
            }
        }
        std::sort(order.data(), order.data() + used);

        std::array<uint32_t, N> values{};
        for (size_t i = 0; i < used; i++)
        {
            values[i] = static_cast<uint32_t>(order[i] >> SYMBOL_BITS);
        }
        frequencies_to_lengths(std::span(values).first(used));

        std::array<size_t, 16> of_length{};
        for (size_t i = 0; i < used; i++)
        {
            of_length[std::min<size_t>(values[i], limit)]++;
        }
        // Cutting codes to the limit uses more than there is. Each step gives one of the longest codes
        // the place beside a shorter one, which grows by a bit.
        size_t space = 0; // in codes of `limit` bits
        for (size_t length = 1; length <= limit; length++)
        {
            space += of_length[length] << (limit - length);
        }
        for (; space > size_t{ 1 } << limit; space--)
        {
            size_t length = limit - 1;
            while (of_length[length] == 0)
            {
                length--;
            }
            of_length[length]--;
            of_length[length + 1] += 2;
            of_length[limit]--;
        }

        lengths.fill(0);
        size_t next = 0;
        for (size_t length = limit; length > 0; length--)
        {
            for (size_t i = 0; i < of_length[length]; i++)
            {
                lengths[order[next++] & ((1u << SYMBOL_BITS) - 1u)] = static_cast<uint8_t>(length);
            }
        }
    }

    struct Code
    {
        uint16_t bits = 0; // the first bit lowest, as deflate wants it
        uint16_t length = 0;
    };

    template <size_t N> std::array<Code, N> make_codes(const std::array<uint8_t, N> &lengths) noexcept
    {
        std::array<uint32_t, 16> of_length{};
        for (const uint8_t length : lengths)
        {
            of_length[length]++;
        }
        of_length[0] = 0;
        std::array<uint32_t, 16> next{};
        for (size_t length = 1; length < next.size(); length++)
        {
            next[length] = (next[length - 1] + of_length[length - 1]) << 1u;
        }
        std::array<Code, N> codes;
        for (size_t symbol = 0; symbol < N; symbol++)
        {
            const uint8_t length = lengths[symbol];
            uint32_t value = length != 0 ? next[length]++ : 0;
            uint32_t reversed = 0;
            for (uint8_t bit = 0; bit < length; bit++, value >>= 1u)
            {
                reversed = (reversed << 1u) | (value & 1u);
            }
            codes[symbol] = { static_cast<uint16_t>(reversed), length };
        }
        return codes;
    }

    // Collects bits, lowest first. Up to 56 may be put between two flushes.
    class BitWriter
    {
      public:
        explicit BitWriter(uint8_t *to) noexcept : m_to(to) {}

        void put(uint64_t bits, uint32_t count) noexcept
        {
            m_bits |= bits << m_count;
            m_count += count;
        }

        void put(Code code) noexcept { put(code.bits, code.length); }

        // Stores the whole bytes.
        void flush() noexcept
        {
            kitty::store_little_endian(m_to, m_bits);
            m_to += m_count / 8;
            m_bits >>= m_count & ~7u;
            m_count %= 8;
        }

        // Fills the last byte with zeros and returns the end.
        uint8_t *finish() noexcept
        {
            m_count = (m_count + 7) & ~7u;
            flush();
            return m_to;
        }

      private:
        uint8_t *m_to;
        uint64_t m_bits = 0;
        uint32_t m_count = 0;
    };

    void put_literals(BitWriter &writer, const std::array<Code, 286> &codes, const uint8_t *bytes, size_t count)
    {
        static_assert(4 * CODE_LIMIT <= 56);
        BitWriter local = writer; // in registers: stores through a byte pointer may change `writer`
        for (; count >= 4; count -= 4, bytes += 4)
        {
            // Joined in pairs, so that no more than two additions wait for each other.
            const Code a = codes[bytes[0]];
            const Code b = codes[bytes[1]];
            const Code c = codes[bytes[2]];
            const Code d = codes[bytes[3]];
            const uint32_t first = uint32_t{ a.length } + b.length;
            const uint64_t ab = a.bits | (uint64_t{ b.bits } << a.length);
            const uint64_t cd = c.bits | (uint64_t{ d.bits } << c.length);
            local.put(ab | (cd << first), first + c.length + d.length);
            local.flush();
        }
        for (; count > 0; count--, bytes++)
        {
            local.put(codes[*bytes]);
        }
        local.flush();
        writer = local;
    }

    template <size_t N> size_t used_codes(const std::array<uint8_t, N> &lengths, size_t least) noexcept
    {
        size_t count = N;
        while (count > least && lengths[count - 1] == 0)
        {
            count--;
        }
        return count;
    }
} // namespace

namespace kitty
{
    size_t stored_size(size_t size) noexcept
    {
        return size + (STORED_HEAD * ((size + LONGEST_STORED - 1) / LONGEST_STORED));
    }

    uint8_t *write_stored(std::span<const uint8_t> bytes, bool last, uint8_t *to) noexcept
    {
        while (!bytes.empty())
        {
            const size_t size = std::min(bytes.size(), LONGEST_STORED);
            to[0] = last && size == bytes.size() ? 1 : 0;
            to[1] = static_cast<uint8_t>(size);
            to[2] = static_cast<uint8_t>(size >> 8u);
            to[3] = static_cast<uint8_t>(~size);
            to[4] = static_cast<uint8_t>(~size >> 8u);
            to = std::ranges::copy(bytes.first(size), to + STORED_HEAD).out;
            bytes = bytes.subspan(size);
        }
        return to;
    }

    void DeflateBlock::clear() noexcept
    {
        m_matches.clear();
        m_literal_counts.fill(0);
        m_distance_counts.fill(0);
    }

    void DeflateBlock::add_match(size_t literals, size_t length, size_t distance)
    {
        uint32_t &distances = m_distance_counts[distance_symbol(distance)];
        while (length > 0)
        {
            size_t part = std::min(length, LONGEST_MATCH);
            if (length > part && length - part < SHORTEST_MATCH)
            {
                part -= SHORTEST_MATCH;
            }
            m_matches.push_back({ static_cast<uint32_t>(literals), static_cast<uint16_t>(part),
                                  static_cast<uint16_t>(distance) });
            m_literal_counts[FIRST_LENGTH + LENGTHS.symbol[part]]++;
            distances++;
            literals = 0;
            length -= part;
        }
    }

    void DeflateBlock::count_literals(std::span<const uint8_t> bytes)
    {
        // Counting equal bytes in a row in one table would wait for the store before each time.
        std::array<std::array<uint32_t, 256>, 4> counts{};
        const auto count = [&counts](const uint8_t *from, size_t size)
        {
            for (; size >= 8; size -= 8, from += 8)
            {
                const uint64_t word = load_little_endian(from);
                counts[0][word & 0xFFu]++;
                counts[1][(word >> 8u) & 0xFFu]++;
                counts[2][(word >> 16u) & 0xFFu]++;
                counts[3][(word >> 24u) & 0xFFu]++;
                counts[0][(word >> 32u) & 0xFFu]++;
                counts[1][(word >> 40u) & 0xFFu]++;
                counts[2][(word >> 48u) & 0xFFu]++;
                counts[3][static_cast<uint8_t>(word >> 56u)]++;
            }
            for (; size > 0; size--, from++)
            {
                counts[0][*from]++;
            }
        };
        const uint8_t *from = bytes.data();
        for (const Match &match : m_matches)
        {
            count(from, match.literals);
            from += match.literals + match.length;
        }
        count(from, static_cast<size_t>(bytes.data() + bytes.size() - from));
        for (size_t byte = 0; byte < 256; byte++)
        {
            m_literal_counts[byte] = counts[0][byte] + counts[1][byte] + counts[2][byte] + counts[3][byte];
        }
    }

    size_t DeflateBlock::plan(std::span<const uint8_t> bytes, bool last)
    {
        m_last = last;
        count_literals(bytes);
        m_literal_counts[END_OF_BLOCK] = 1;
        make_lengths(m_literal_counts, CODE_LIMIT, m_literal_lengths);
        make_lengths(m_distance_counts, CODE_LIMIT, m_distance_lengths);

        size_t bits = plan_head();
        for (size_t symbol = 0; symbol < LITERAL_SYMBOLS; symbol++)
        {
            const size_t extra = symbol >= FIRST_LENGTH ? LENGTH_EXTRA[symbol - FIRST_LENGTH] : 0u;
            bits += m_literal_counts[symbol] * (m_literal_lengths[symbol] + extra);
        }
        for (size_t symbol = 0; symbol < DISTANCE_SYMBOLS; symbol++)
        {
            bits += size_t{ m_distance_counts[symbol] } * (m_distance_lengths[symbol] + distance_extra_bits(symbol));
        }
        return last ? (bits + 7) / 8 : ((bits + 3 + 7) / 8) + (STORED_HEAD - 1);
    }

    size_t DeflateBlock::plan_head()
    {
        m_literal_codes = used_codes(m_literal_lengths, FIRST_LENGTH);
        m_distance_codes = used_codes(m_distance_lengths, 1);
        // Both lists of lengths in one, since a repeat may cross from one to the other.
        std::array<uint8_t, LITERAL_SYMBOLS + DISTANCE_SYMBOLS> lengths{};
        std::copy_n(m_literal_lengths.data(), m_literal_codes, lengths.data());
        std::copy_n(m_distance_lengths.data(), m_distance_codes, lengths.data() + m_literal_codes);
        const size_t size = m_literal_codes + m_distance_codes;

        std::array<uint32_t, HEAD_SYMBOLS> counts{};
        m_head_size = 0;
        const auto add = [&](uint8_t symbol, size_t extra)
        {
            m_head[m_head_size++] = { symbol, static_cast<uint8_t>(extra) };
            counts[symbol]++;
        };
        for (size_t begin = 0; begin < size;)
        {
            const uint8_t length = lengths[begin];
            size_t left = 1;
            while (begin + left < size && lengths[begin + left] == length)
            {
                left++;
            }
            begin += left;
            if (length != 0)
            {
                add(length, 0);
                left--;
            }
            while (left >= 3)
            {
                const size_t most = length != 0 ? 6 : left < 11 ? 10 : 138;
                const size_t part = std::min(left, most);
                const uint8_t symbol = length != 0 ? REPEAT_LAST : left < 11 ? REPEAT_ZERO : REPEAT_ZEROS;
                add(symbol, part - (symbol == REPEAT_ZEROS ? 11 : 3));
                left -= part;
            }
            for (; left > 0; left--)
            {
                add(length, 0);
            }
        }
        make_lengths(counts, HEAD_CODE_LIMIT, m_head_lengths);
        m_head_codes = HEAD_SYMBOLS;
        while (m_head_codes > 4 && m_head_lengths[HEAD_ORDER[m_head_codes - 1]] == 0)
        {
            m_head_codes--;
        }

        size_t bits = 3 + 5 + 5 + 4 + (3 * m_head_codes);
        for (size_t symbol = 0; symbol < HEAD_SYMBOLS; symbol++)
        {
            bits += size_t{ counts[symbol] } * (size_t{ m_head_lengths[symbol] } + HEAD_EXTRA[symbol]);
        }
        return bits;
    }

    uint8_t *DeflateBlock::write(std::span<const uint8_t> bytes, uint8_t *to) const
    {
        const std::array<Code, LITERAL_SYMBOLS> literals = make_codes(m_literal_lengths);
        const std::array<Code, DISTANCE_SYMBOLS> distances = make_codes(m_distance_lengths);
        const std::array<Code, HEAD_SYMBOLS> head = make_codes(m_head_lengths);

        BitWriter writer(to);
        writer.put(m_last ? 1 : 0, 1);
        writer.put(DYNAMIC_BLOCK, 2);
        writer.put(m_literal_codes - FIRST_LENGTH, 5);
        writer.put(m_distance_codes - 1, 5);
        writer.put(m_head_codes - 4, 4);
        for (size_t i = 0; i < m_head_codes; i++)
        {
            writer.flush();
            writer.put(m_head_lengths[HEAD_ORDER[i]], 3);
        }
        for (const HeadSymbol &symbol : std::span(m_head).first(m_head_size))
        {
            writer.flush();
            writer.put(head[symbol.symbol]);
            writer.put(symbol.extra, HEAD_EXTRA[symbol.symbol]);
        }
        writer.flush();

        const uint8_t *from = bytes.data();
        for (const Match &match : m_matches)
        {
            put_literals(writer, literals, from, match.literals);
            from += match.literals + match.length;
            const size_t length = LENGTHS.symbol[match.length];
            writer.put(literals[FIRST_LENGTH + length]);
            writer.put(LENGTHS.extra[match.length], LENGTH_EXTRA[length]);
            const size_t distance = distance_symbol(match.distance);
            const uint32_t extra = distance_extra_bits(distance);
            writer.put(distances[distance]);
            writer.put((match.distance - 1u) & ((1u << extra) - 1u), extra);
            writer.flush();
        }
        put_literals(writer, literals, from, static_cast<size_t>(bytes.data() + bytes.size() - from));
        writer.put(literals[END_OF_BLOCK]);
        if (m_last)
        {
            return writer.finish();
        }
        writer.put(0, 3); // an empty stored block
        to = writer.finish();
        constexpr std::array<uint8_t, 4> NO_BYTES = { 0x00, 0x00, 0xFF, 0xFF };
        return std::ranges::copy(NO_BYTES, to).out;
    }
} // namespace kitty
