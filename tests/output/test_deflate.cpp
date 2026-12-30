#include "src/output/kitty/checksums.h"
#include "src/output/kitty/deflate.h"
#include "tests/inflate_test_util.h"
#include "tests/png_test_util.h"
#include "tests/test.h"

#include "miniz.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using Bytes = std::vector<uint8_t>;

    struct Match
    {
        size_t literals;
        size_t length;
        size_t distance;
    };

    // Writes `bytes` into a buffer of just the size plan() promises and inflates it again.
    Inflated round_trip(const Bytes &bytes, const std::vector<Match> &matches, bool last)
    {
        kitty::DeflateBlock block;
        block.clear();
        for (const Match &match : matches)
        {
            block.add_match(match.literals, match.length, match.distance);
        }
        const size_t size = block.plan(bytes, last);
        Bytes out(size + kitty::DEFLATE_SLACK);
        const auto written = static_cast<size_t>(block.write(bytes, out.data()) - out.data());
        ASSERT_EQ(written, size);
        const Inflated inflated = Inflater(std::span(out).first(size)).run();
        ASSERT_TRUE(inflated.valid);
        ASSERT_EQ(inflated.last, last);
        ASSERT_TRUE(inflated.bytes == bytes);
        return inflated;
    }

    // `repeats` of a phrase after `distance` bytes that begin with it.
    Bytes repeated(size_t distance, size_t length)
    {
        // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
        std::mt19937 random(static_cast<uint32_t>(distance));
        Bytes bytes(distance);
        std::ranges::generate(bytes, [&random] { return static_cast<uint8_t>(random()); });
        for (size_t i = 0; i < length; i++)
        {
            bytes.push_back(bytes[bytes.size() - distance]);
        }
        return bytes;
    }
} // namespace

TEST(deflate, literals_alone_and_nothing_at_all)
{
    for (const bool last : { false, true })
    {
        round_trip({}, {}, last);
        round_trip({ 7 }, {}, last);
        round_trip(Bytes(1000, 0), {}, last);
        Bytes all(size_t{ 256 } * 5);
        for (size_t i = 0; i < all.size(); i++)
        {
            all[i] = static_cast<uint8_t>(i * 7);
        }
        round_trip(all, {}, last);
    }
}

TEST(deflate, matches_of_every_length)
{
    for (size_t length = 3; length <= 1100; length++)
    {
        const Inflated inflated = round_trip(repeated(5, length), { { 5, length, 5 } }, length % 2 == 0);
        ASSERT_EQ(inflated.distances.size(), (length + 257) / 258);
    }
}

TEST(deflate, matches_at_every_distance_where_a_code_begins_or_ends)
{
    std::vector<size_t> distances = { 1, 2, 3, 4 };
    for (size_t power = 4; power < kitty::DEFLATE_WINDOW; power *= 2)
    {
        for (const size_t edge : { power, power + (power / 2), 2 * power })
        {
            distances.insert(distances.end(), { edge, edge + 1 });
        }
    }
    for (const size_t distance : distances)
    {
        if (distance <= kitty::DEFLATE_WINDOW)
        {
            const Inflated inflated = round_trip(repeated(distance, 9), { { distance, 9, distance } }, true);
            ASSERT_TRUE(inflated.distances == std::vector<size_t>{ distance });
        }
    }
}

TEST(deflate, matches_with_literals_before_between_and_behind)
{
    Bytes bytes = repeated(11, 20);
    bytes.insert(bytes.end(), { 1, 2, 3 });
    bytes.insert(bytes.end(), 300, uint8_t{ 3 });
    bytes.insert(bytes.end(), { 9, 8 });
    round_trip(bytes, { { 11, 20, 11 }, { 3, 300, 1 } }, false);
}

// Frequencies like Fibonacci's numbers make the deepest codes. Without a limit these need 24 bits.
TEST(deflate, code_lengths_stay_within_the_limit)
{
    Bytes bytes;
    size_t a = 1;
    size_t b = 1;
    for (uint8_t symbol = 0; symbol < 25; symbol++)
    {
        bytes.insert(bytes.end(), a, static_cast<uint8_t>(symbol * 9));
        a = std::exchange(b, a + b);
    }
    ASSERT_EQ(round_trip(bytes, {}, true).longest_code, 12u);
}

TEST(deflate, code_lengths_of_random_frequencies)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
    std::mt19937 random(3);
    for (int run = 0; run < 300; run++)
    {
        Bytes bytes;
        const size_t symbols = 1 + (random() % 256);
        for (size_t i = 0; i < symbols; i++)
        {
            bytes.insert(bytes.end(), size_t{ 1 } << (random() % 12), static_cast<uint8_t>(random()));
        }
        round_trip(bytes, {}, run % 2 == 0);
    }
}

TEST(deflate, stored_blocks)
{
    for (const size_t size : std::initializer_list<size_t>{ 1, 2, 65534, 65535, 65536, 131070, 131071 })
    {
        for (const bool last : { false, true })
        {
            const Bytes bytes = repeated(size, 0);
            Bytes out(kitty::stored_size(size));
            ASSERT_EQ(static_cast<size_t>(kitty::write_stored(bytes, last, out.data()) - out.data()), out.size());
            const Inflated inflated = Inflater(out).run();
            ASSERT_TRUE(inflated.valid && inflated.last == last && inflated.bytes == bytes);
        }
    }
}

TEST(checksums, crc_of_every_length_and_in_parts)
{
    const Bytes bytes = repeated(200, 0);
    for (size_t size = 0; size <= bytes.size(); size++)
    {
        const Bytes part(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(size));
        ASSERT_EQ(kitty::crc32(0, part.data(), size), png_crc(part.data(), size));
        const size_t half = size / 3;
        const uint32_t begun = kitty::crc32(0, part.data(), half);
        ASSERT_EQ(kitty::crc32(begun, part.data() + half, size - half), png_crc(part.data(), size));
    }
}

TEST(checksums, adler_of_two_parts)
{
    // 0xFF makes the largest sums, and the sizes go round the modulus.
    for (const uint8_t value : std::initializer_list<uint8_t>{ 0x00, 0x5A, 0xFF })
    {
        const Bytes bytes(150000, value);
        for (const size_t first :
             std::initializer_list<size_t>{ 0, 1, 65520, 65521, 65522, 84479, 84480, 131042, 149999, 150000 })
        {
            const auto adler = [&bytes](size_t begin, size_t size)
            { return static_cast<uint32_t>(mz_adler32(MZ_ADLER32_INIT, bytes.data() + begin, size)); };
            const size_t second = bytes.size() - first;
            ASSERT_EQ(kitty::adler_combine(adler(0, first), adler(first, second), second), adler(0, bytes.size()));
        }
    }
}
