#include "tests/test.h"

#include "src/output/kitty/base64.h"
#include "src/simd/levels.h"
#include "src/terminal/kitty_query.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace
{
    constexpr char UNTOUCHED = '\x7F'; // no base64 character

    void check_every_level(const std::vector<uint8_t> &bytes)
    {
        std::string want;
        kitty::append_base64(want, bytes.data(), bytes.size());
        ASSERT_EQ(want.size(), kitty::base64_length(bytes.size()));
        for (const int64_t level : simd::levels())
        {
            std::string got(want.size() + 1, UNTOUCHED);
            simd::at(level, kitty::dispatched_base64)(bytes.data(), bytes.size(), got.data());
            if (got != want + UNTOUCHED)
            {
                ASSERT_FAIL(std::string(simd::name(level)) + " differs for " + std::to_string(bytes.size()) + " bytes");
            }
        }
    }
} // namespace

TEST(base64, every_level_matches_the_plain_encoder)
{
    std::mt19937 random(1); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp) repeatable
    for (size_t size = 0; size < 200; ++size)
    {
        // Exactly sized, so that the address sanitizer sees a read past the end.
        std::vector<uint8_t> bytes(size);
        for (uint8_t &b : bytes)
        {
            b = static_cast<uint8_t>(random());
        }
        check_every_level(bytes);
    }
}

TEST(base64, every_value_in_every_place)
{
    std::vector<uint8_t> bytes;
    for (uint32_t value = 0; value < 64; ++value)
    {
        for (uint32_t place = 0; place < 4; ++place)
        {
            const uint32_t bits = value << (6 * place);
            for (const uint32_t shift : { 16u, 8u, 0u })
            {
                bytes.push_back(static_cast<uint8_t>(bits >> shift));
            }
        }
    }
    check_every_level(bytes);
}
