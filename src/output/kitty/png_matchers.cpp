#include "src/output/kitty/png_matchers.h"

#include "src/output/kitty/deflate.h"
#include "src/output/kitty/little_endian.h"
#include "src/render/image.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace
{
    // A shorter run costs about as much as its zeros, whose code is among the shortest.
    constexpr size_t SHORTEST_RUN = 8;

    // A match this long is taken without looking for a longer one.
    constexpr size_t LONG_ENOUGH = 24;

    // Scatters the bits of a color over the top ones of the product.
    constexpr uint64_t HASH_FACTOR = 0x9E3779B97F4A7C15u;

    constexpr uint32_t hash(uint64_t value, unsigned bits) noexcept
    {
        return static_cast<uint32_t>((value * HASH_FACTOR) >> (64 - bits));
    }

    // The bytes from `at` on that equal those `distance` before, at most `most`.
    size_t equal_bytes(const uint8_t *at, size_t distance, size_t most) noexcept
    {
        size_t length = 0;
        for (; length + 8 <= most; length += 8)
        {
            const uint64_t differ =
                kitty::load_little_endian(at + length) ^ kitty::load_little_endian(at + length - distance);
            if (differ != 0)
            {
                return length + (static_cast<size_t>(std::countr_zero(differ)) / 8);
            }
        }
        while (length < most && at[length] == *(at + length - distance))
        {
            length++;
        }
        return length;
    }
} // namespace

namespace kitty
{
    void match_zero_runs(std::span<const uint64_t> zeros, size_t size, DeflateBlock &block)
    {
        size_t literals = 0; // where the bytes start that no match has covered
        const auto add_run = [&](size_t begin, size_t end)
        {
            if (end - begin >= SHORTEST_RUN)
            {
                block.add_match(begin + 1 - literals, end - begin - 1, 1);
                literals = end;
            }
        };
        bool open = false; // a run reaches the end of the last word
        size_t open_begin = 0;
        for (size_t i = 0; i < zeros.size(); i++)
        {
            uint64_t word = zeros[i];
            if (open)
            {
                if (word == ~uint64_t{ 0 })
                {
                    continue;
                }
                const auto length = static_cast<unsigned>(std::countr_one(word));
                add_run(open_begin, (i * 64) + length);
                word = (word >> length) << length;
            }
            const auto tail = static_cast<unsigned>(std::countl_one(word));
            open = tail > 0;
            if (open)
            {
                open_begin = ((i + 1) * 64) - tail;
                word = tail < 64 ? (word << tail) >> tail : 0;
            }
            // The places where SHORTEST_RUN zeros begin.
            static_assert(SHORTEST_RUN == 8);
            uint64_t runs = word & (word >> 1u);
            runs &= runs >> 2u;
            runs &= runs >> 4u;
            while (runs != 0)
            {
                const auto begin = static_cast<unsigned>(std::countr_zero(runs));
                const unsigned end = begin + static_cast<unsigned>(std::countr_one(word >> begin));
                add_run((i * 64) + begin, (i * 64) + end);
                runs = (runs >> end) << end;
            }
        }
        if (open)
        {
            add_run(open_begin, size);
        }
    }

    template <size_t PixelBytes> void PixelMatcher::match_pixels(const PngRows &rows, DeflateBlock &block)
    {
        constexpr size_t PAIR_BYTES = 2 * PixelBytes;
        constexpr uint64_t PIXEL = (uint64_t{ 1 } << (8 * PixelBytes)) - 1;
        constexpr uint64_t PAIR = ~uint64_t{ 0 } >> (64 - (8 * PAIR_BYTES));
        // Byte 0 is a filter type, so 0 stands for no place.
        m_pairs.fill(0);
        m_singles.fill(0);

        const uint8_t *const bytes = rows.bytes;
        const size_t row_bytes = rows.row_bytes();
        const size_t size = rows.size();
        size_t literals = 0;
        for (size_t row = 0; row < rows.rows; row++)
        {
            const size_t end = row_bytes * (row + 1);
            size_t at = (row_bytes * row) + 1;
            const size_t first = at;
            // A lone last pixel stays as it is, and so do the last of all, which a load would pass.
            while (at + PAIR_BYTES <= end && at + 8 <= size)
            {
                const uint64_t pair = load_little_endian(bytes + at) & PAIR;
                const uint64_t pixel = pair & PIXEL;
                const auto reach = [&](size_t distance)
                { return equal_bytes(bytes + at, distance, end - at) / PixelBytes * PixelBytes; };
                const auto same = [&](size_t distance, uint64_t mask)
                { return ((load_little_endian(bytes + at - distance) ^ pair) & mask) == 0; };

                size_t length = 0;
                size_t distance = 0;
                if (at > first && same(PixelBytes, PIXEL))
                {
                    distance = PixelBytes;
                    length = reach(distance);
                }
                if (length < LONG_ENOUGH)
                {
                    // A farther match has to save more than its longer distance costs.
                    if (row > 0 && row_bytes <= DEFLATE_WINDOW && same(row_bytes, PIXEL))
                    {
                        const size_t found = reach(row_bytes);
                        if (found > length + PixelBytes)
                        {
                            length = found;
                            distance = row_bytes;
                        }
                    }
                    uint32_t &pair_place = m_pairs[hash(pair, HASH_BITS)];
                    const size_t to_pair = at - pair_place;
                    if (pair_place != 0 && to_pair <= DEFLATE_WINDOW && same(to_pair, PAIR))
                    {
                        const size_t found = reach(to_pair);
                        if (found > length + PixelBytes || (found > length && to_pair < distance))
                        {
                            length = found;
                            distance = to_pair;
                        }
                    }
                    pair_place = static_cast<uint32_t>(at);
                    uint32_t &single_place = m_singles[hash(pixel, HASH_BITS)];
                    const size_t to_single = at - single_place;
                    // Deflate has no matches shorter than 3.
                    if (PixelBytes >= 3 && length == 0 && single_place != 0 && to_single <= DEFLATE_WINDOW &&
                        same(to_single, PIXEL))
                    {
                        length = PixelBytes;
                        distance = to_single;
                    }
                    single_place = static_cast<uint32_t>(at);
                }
                if (length == 0)
                {
                    at += PixelBytes;
                    continue;
                }
                block.add_match(at - literals, length, distance);
                at += length;
                literals = at;
            }
        }
    }

    void PixelMatcher::match(const PngRows &rows, DeflateBlock &block)
    {
        if (rows.pixel_bytes == 3)
        {
            match_pixels<3>(rows, block);
        }
        else
        {
            match_pixels<4>(rows, block);
        }
    }

    namespace
    {
        constexpr unsigned INDEX_HASH_BITS = 15;
        constexpr size_t INDEX_BYTES = 4; // that places have in common
        // Over rendered frames 8 took a tenth longer for 0.5% fewer bytes.
        constexpr int MOST_TRIED = 4;
        // The places inside a longer match are not remembered, since runs would fill the lists.
        constexpr size_t LONGEST_REMEMBERED = 256;

        uint32_t load_four(const uint8_t *from) noexcept
        {
            return static_cast<uint32_t>(load_little_endian(from));
        }
    } // namespace

    void IndexMatcher::remember(const uint8_t *bytes, size_t at) noexcept
    {
        uint32_t &last = m_last[hash(load_four(bytes + at), INDEX_HASH_BITS)];
        m_before[at % DEFLATE_WINDOW] = last;
        last = static_cast<uint32_t>(at) + 1;
    }

    IndexMatcher::Found IndexMatcher::longest(const PngRows &rows, size_t at) const noexcept
    {
        const uint8_t *const here = rows.bytes + at;
        const size_t most = rows.size() - at;
        Found best{ .length = INDEX_BYTES - 1 };
        const auto consider = [&](size_t distance)
        {
            const size_t length = equal_bytes(here, distance, most);
            if (length > best.length)
            {
                best = { .length = length, .distance = distance };
            }
        };
        const size_t row_bytes = rows.row_bytes();
        if (at >= row_bytes && row_bytes <= DEFLATE_WINDOW)
        {
            consider(row_bytes);
        }
        uint32_t place = m_last[hash(load_four(here), INDEX_HASH_BITS)];
        for (int tried = 0; place != 0 && tried < MOST_TRIED && best.length < LONG_ENOUGH; tried++)
        {
            const size_t distance = at + 1 - place;
            if (distance > DEFLATE_WINDOW)
            {
                break;
            }
            consider(distance);
            // A list goes on into places that later ones have taken over.
            const uint32_t before = m_before[(place - 1) % DEFLATE_WINDOW];
            place = before < place ? before : 0;
        }
        return best.distance == 0 ? Found{} : best;
    }

    void IndexMatcher::match(const PngRows &rows, DeflateBlock &block)
    {
        m_last.assign(size_t{ 1 } << INDEX_HASH_BITS, 0);
        m_before.resize(DEFLATE_WINDOW);
        // The last bytes of all stay as they are, since a load would pass them.
        constexpr size_t LOAD = 8;
        const size_t size = rows.size();
        size_t literals = 0;
        size_t at = 0;
        while (at + LOAD <= size)
        {
            Found found = longest(rows, at);
            remember(rows.bytes, at);
            if (found.length == 0)
            {
                at++;
                continue;
            }
            // A longer match one byte further on is worth a literal.
            while (found.length < LONG_ENOUGH && at + 1 + LOAD <= size)
            {
                const Found next = longest(rows, at + 1);
                if (next.length <= found.length)
                {
                    break;
                }
                found = next;
                at++;
                remember(rows.bytes, at);
            }
            block.add_match(at - literals, found.length, found.distance);
            const size_t end = at + found.length;
            if (found.length <= LONGEST_REMEMBERED)
            {
                for (at++; at < end && at + LOAD <= size; at++)
                {
                    remember(rows.bytes, at);
                }
            }
            at = end;
            literals = end;
        }
    }

    bool repeats_colors(const render::Image &image, uint32_t begin, uint32_t end)
    {
        constexpr uint32_t ROW_STEP = 6;
        constexpr unsigned HASH_BITS = 10;
        constexpr uint32_t COLOR_FACTOR = 0x9E3779B1u;
        std::array<uint32_t, size_t{ 1 } << HASH_BITS> colors{};
        size_t seen = 0;
        size_t all = 1;
        const auto load = [](const uint8_t *from)
        {
            uint32_t color = 0;
            std::memcpy(&color, from, sizeof color);
            return color;
        };
        for (uint32_t y = begin + 1; y < end; y += ROW_STEP)
        {
            const uint8_t *row = image.row(y);
            const uint8_t *above = image.row(y - 1);
            uint32_t left = load(row);
            for (size_t x = 1; x < image.width; x++)
            {
                const uint32_t color = load(row + (4 * x));
                if (color != left && color != load(above + (4 * x)))
                {
                    uint32_t &place = colors[(color * COLOR_FACTOR) >> (32 - HASH_BITS)];
                    all++;
                    seen += place == color ? 1u : 0u;
                    place = color;
                }
                left = color;
            }
        }
        return 2 * seen >= all;
    }
} // namespace kitty
