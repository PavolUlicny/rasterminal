#include "src/output/sixel/flat_areas.h"

#include "src/output/palette/pixel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace sixel
{
    namespace
    {
        constexpr uint32_t SIZES[] = { 6, 4, 3, 2 };
        constexpr uint32_t MOST_SIDE = 12;
        constexpr size_t MOST_PIXELS = size_t{ MOST_SIDE } * MOST_SIDE;

        using Rgb = std::array<float, 3>;

        float lightness(const Rgb &color) noexcept
        {
            return (0.3f * color[0]) + (0.6f * color[1]) + (0.1f * color[2]);
        }

        class Square
        {
          public:
            explicit Square(Pixels pixels) : m_pixels(pixels) {}

            void move_to(uint32_t x, uint32_t y, uint32_t side) noexcept
            {
                m_x = x;
                m_y = y;
                m_width = std::min(side, m_pixels.width - x);
                m_height = std::min(side, m_pixels.height - y);
            }

            [[nodiscard]] bool one_color() const noexcept
            {
                const uint32_t first = palette::pixel_at(m_pixels.at(m_x, m_y), 0);
                uint32_t differs = 0;
                for (uint32_t y = 0; y < m_height && differs == 0; y++)
                {
                    const uint8_t *row = m_pixels.at(m_x, m_y + y);
                    for (uint32_t x = 0; x < m_width; x++)
                    {
                        differs |= palette::pixel_at(row, x) ^ first;
                    }
                }
                return differs == 0;
            }

            void read() noexcept
            {
                for (uint32_t y = 0; y < m_height; y++)
                {
                    const uint8_t *row = m_pixels.at(m_x, m_y + y);
                    for (uint32_t x = 0; x < m_width; x++)
                    {
                        const uint8_t *p = row + (size_t{ x } * 4);
                        const Rgb color = { static_cast<float>(p[0]), static_cast<float>(p[1]),
                                            static_cast<float>(p[2]) };
                        const size_t i = index(x, y);
                        m_lightness[i] = lightness(color);
                        m_squares[i] = { color[0] * color[0], color[1] * color[1], color[2] * color[2] };
                    }
                }
            }

            // Whether pixels of this size stay within the limit. If so they are ready to be written.
            [[nodiscard]] bool fits(uint32_t size, float limit) noexcept
            {
                float error = 0;
                size_t block = 0;
                for (uint32_t y = 0; y < m_height; y += size)
                {
                    for (uint32_t x = 0; x < m_width; x += size)
                    {
                        const uint32_t right = std::min(m_width, x + size);
                        const uint32_t bottom = std::min(m_height, y + size);
                        const Rgb color = average(x, y, right, bottom);
                        const float light = lightness(color);
                        for (uint32_t j = y; j < bottom; j++)
                        {
                            for (uint32_t i = x; i < right; i++)
                            {
                                const float difference = m_lightness[index(i, j)] - light;
                                error += difference * difference;
                            }
                        }
                        m_blocks[block++] = color;
                    }
                }
                return error <= limit * limit * static_cast<float>(m_width * m_height);
            }

            void write(uint32_t size) const noexcept
            {
                size_t block = 0;
                for (uint32_t y = 0; y < m_height; y += size)
                {
                    for (uint32_t x = 0; x < m_width; x += size)
                    {
                        const Rgb &color = m_blocks[block++];
                        const std::array<uint8_t, 4> pixel = { code(color[0]), code(color[1]), code(color[2]), 255 };
                        for (uint32_t j = y; j < std::min(m_height, y + size); j++)
                        {
                            for (uint32_t i = x; i < std::min(m_width, x + size); i++)
                            {
                                std::memcpy(m_pixels.at(m_x + i, m_y + j), pixel.data(), pixel.size());
                            }
                        }
                    }
                }
            }

          private:
            static size_t index(uint32_t x, uint32_t y) noexcept { return (size_t{ y } * MOST_SIDE) + x; }
            // NOLINTNEXTLINE(bugprone-incorrect-roundings): from 0 to 255
            static uint8_t code(float value) noexcept { return static_cast<uint8_t>(value + 0.5f); }

            // The root of the mean square is close to the mean of the light.
            [[nodiscard]] Rgb average(uint32_t x, uint32_t y, uint32_t right, uint32_t bottom) const noexcept
            {
                Rgb sum{};
                for (uint32_t j = y; j < bottom; j++)
                {
                    for (uint32_t i = x; i < right; i++)
                    {
                        for (size_t channel = 0; channel < sum.size(); channel++)
                        {
                            sum[channel] += m_squares[index(i, j)][channel];
                        }
                    }
                }
                const float share = 1.0f / static_cast<float>((right - x) * (bottom - y));
                return { std::sqrt(sum[0] * share), std::sqrt(sum[1] * share), std::sqrt(sum[2] * share) };
            }

            Pixels m_pixels;
            uint32_t m_x = 0;
            uint32_t m_y = 0;
            uint32_t m_width = 0;
            uint32_t m_height = 0;
            std::array<float, MOST_PIXELS> m_lightness{};
            std::array<Rgb, MOST_PIXELS> m_squares{};
            std::array<Rgb, size_t{ MOST_SIDE / 2 } * (MOST_SIDE / 2)> m_blocks{};
        };
    } // namespace

    void flatten(Pixels pixels, const Flattening &how, uint32_t begin, uint32_t end)
    {
        const uint32_t side = flat_square(how);
        Square square(pixels); // one for all, since clearing it takes as long as a flat square
        for (uint32_t y = begin * side; y < std::min(pixels.height, end * side); y += side)
        {
            for (uint32_t x = 0; x < pixels.width; x += side)
            {
                square.move_to(x, y, side);
                if (square.one_color())
                {
                    continue;
                }
                square.read();
                for (const uint32_t units : SIZES)
                {
                    const uint32_t size = units * how.unit / how.pixel;
                    if (size * how.pixel == units * how.unit && size > 1 && square.fits(size, how.limit))
                    {
                        square.write(size);
                        break;
                    }
                }
            }
        }
    }
} // namespace sixel
