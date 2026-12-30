#pragma once

// Deflate (RFC 1951) for the PNG encoder. It has no matcher: callers know where a picture repeats
// itself and say so. Every run of bytes compressed here starts and ends on a byte boundary and refers
// to nothing before itself, so runs can be compressed apart and put one behind the other.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kitty
{
    inline constexpr size_t DEFLATE_WINDOW = 32768; // the farthest a match reaches back

    // Writers may store a whole word where fewer bytes are left, so their targets need this much more.
    inline constexpr size_t DEFLATE_SLACK = 8;

    // The size of `size` bytes in stored blocks.
    [[nodiscard]] size_t stored_size(size_t size) noexcept;
    // Writes them and returns the end. `last` ends the deflate stream.
    uint8_t *write_stored(std::span<const uint8_t> bytes, bool last, uint8_t *to) noexcept;

    // One block with Huffman codes made for it: clear, add the matches in order, plan, write.
    class DeflateBlock
    {
      public:
        void clear() noexcept;

        // `literals` bytes that stand for themselves, then `length` that repeat those `distance` before
        // them. At least 3, however long.
        void add_match(size_t literals, size_t length, size_t distance);

        // Makes the codes for `bytes`, whose end the matches need not reach, and returns the size of
        // what write() writes for them. Unless the block is the last of the stream, that includes the
        // empty stored block that leads to the next byte boundary.
        [[nodiscard]] size_t plan(std::span<const uint8_t> bytes, bool last);
        uint8_t *write(std::span<const uint8_t> bytes, uint8_t *to) const;

      private:
        struct Match
        {
            uint32_t literals;
            uint16_t length;
            uint16_t distance;
        };
        // How the block's head writes the code lengths: a length, or a repeat with its extra bits.
        struct HeadSymbol
        {
            uint8_t symbol;
            uint8_t extra;
        };

        static constexpr size_t LITERAL_SYMBOLS = 286; // with the end of the block and the lengths
        static constexpr size_t DISTANCE_SYMBOLS = 30;
        static constexpr size_t HEAD_SYMBOLS = 19;

        void count_literals(std::span<const uint8_t> bytes);
        // Fills in the head and returns its bits.
        size_t plan_head();

        std::vector<Match> m_matches;
        std::array<uint32_t, LITERAL_SYMBOLS> m_literal_counts{};
        std::array<uint32_t, DISTANCE_SYMBOLS> m_distance_counts{};
        std::array<uint8_t, LITERAL_SYMBOLS> m_literal_lengths{};
        std::array<uint8_t, DISTANCE_SYMBOLS> m_distance_lengths{};
        std::array<uint8_t, HEAD_SYMBOLS> m_head_lengths{};
        std::array<HeadSymbol, LITERAL_SYMBOLS + DISTANCE_SYMBOLS> m_head{};
        size_t m_head_size = 0;
        size_t m_literal_codes = 0;
        size_t m_distance_codes = 0;
        size_t m_head_codes = 0;
        bool m_last = false;
    };
} // namespace kitty
