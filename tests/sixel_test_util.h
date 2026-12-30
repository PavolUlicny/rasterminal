#pragma once

#include "src/output/sixel/sixel.h"
#include "src/terminal/color.h"
#include "tests/test.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Independent sixel decoder. Execute raster attributes, register definitions,
// repeats, motion, and data into a register plane while validating the wire grammar.
// A pixel painted twice takes the last register, as in a terminal.

struct SixelRgb
{
    int r = -1;
    int g = -1;
    int b = -1;
};

struct SixelFrame
{
    int p1 = -1;
    int p2 = -1;
    int p3 = -1;
    int pan = 0;
    int pad = 0;
    int w = 0;
    int h = 0;
    std::array<SixelRgb, 256> palette{};
    std::array<bool, 256> defined{};
    // Register painted per pixel, -1 where no pass painted.
    std::vector<int> plane;
};

inline SixelFrame sixel_decode(const std::string &s)
{
    SixelFrame f;
    size_t i = 0;
    const auto read_int = [&s, &i]() -> int
    {
        if (i >= s.size() || s[i] < '0' || s[i] > '9')
        {
            ASSERT_FAIL("expected a number in the sixel stream");
        }
        long v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9')
        {
            v = (v * 10) + (s[i] - '0');
            ASSERT_TRUE(v <= 1000000000L);
            i++;
        }
        return static_cast<int>(v);
    };

    ASSERT_TRUE(s.size() > 4 && s[0] == '\033' && s[1] == 'P');
    i = 2;
    f.p1 = read_int();
    ASSERT_TRUE(i < s.size() && s[i] == ';');
    i++;
    f.p2 = read_int();
    ASSERT_TRUE(i < s.size() && s[i] == ';');
    i++;
    f.p3 = read_int();
    ASSERT_TRUE(i < s.size() && s[i] == 'q');
    i++;

    ASSERT_TRUE(i < s.size() && s[i] == '"'); // raster attributes are mandatory here
    i++;
    f.pan = read_int();
    for (int *dim : { &f.pad, &f.w, &f.h })
    {
        ASSERT_TRUE(i < s.size() && s[i] == ';');
        i++;
        *dim = read_int();
    }
    ASSERT_TRUE(f.w > 0 && f.h > 0);
    f.plane.assign(static_cast<size_t>(f.w) * static_cast<size_t>(f.h), -1);

    int reg = -1;
    int x = 0;
    int band = 0;
    const auto paint = [&](char ch, int count)
    {
        ASSERT_TRUE(ch >= 0x3F && ch <= 0x7E);
        const int bits = ch - 0x3F;
        for (int n = 0; n < count; n++)
        {
            ASSERT_TRUE(x < f.w); // painting past the declared width
            if (bits != 0)
            {
                ASSERT_TRUE(reg >= 0); // data before any register selection
                for (int dy = 0; dy < 6; dy++)
                {
                    if ((bits & (1 << dy)) != 0)
                    {
                        const int y = (band * 6) + dy;
                        ASSERT_TRUE(y < f.h); // painting past the declared height
                        f.plane[(static_cast<size_t>(y) * static_cast<size_t>(f.w)) + static_cast<size_t>(x)] = reg;
                    }
                }
            }
            x++;
        }
    };

    bool terminated = false;
    while (i < s.size())
    {
        const char c = s[i];
        if (c == '\033')
        {
            ASSERT_TRUE(i + 1 < s.size() && s[i + 1] == '\\');
            i += 2;
            terminated = true;
            break;
        }
        if (c == '#')
        {
            i++;
            const int n = read_int();
            ASSERT_TRUE(n >= 0 && n < 256);
            if (i < s.size() && s[i] == ';')
            {
                i++;
                const int model = read_int();
                ASSERT_EQ(model, 2); // RGB; the encoder never uses HLS
                SixelRgb c3;
                for (int *ch : { &c3.r, &c3.g, &c3.b })
                {
                    ASSERT_TRUE(i < s.size() && s[i] == ';');
                    i++;
                    *ch = read_int();
                    ASSERT_TRUE(*ch >= 0 && *ch <= 100);
                }
                f.palette[static_cast<size_t>(n)] = c3;
                f.defined[static_cast<size_t>(n)] = true;
            }
            else
            {
                reg = n;
            }
            continue;
        }
        if (c == '!')
        {
            i++;
            const int count = read_int();
            ASSERT_TRUE(count > 0 && i < s.size());
            paint(s[i], count);
            i++;
            continue;
        }
        if (c == '$')
        {
            x = 0;
            i++;
            continue;
        }
        if (c == '-')
        {
            x = 0;
            band++;
            i++;
            continue;
        }
        paint(c, 1);
        i++;
    }
    ASSERT_TRUE(terminated);
    ASSERT_EQ(i, s.size()); // nothing after ST
    return f;
}

// The pixels of a terminal that shows images over each other, each with the color it got and the
// number of the output that painted it last.
class SixelScreen
{
  public:
    struct Image
    {
        uint32_t x = 0;
        uint32_t y = 0;
        size_t bytes = 0;
        SixelFrame frame;
    };

    SixelScreen(uint32_t width, uint32_t height, uint32_t cell_width, uint32_t cell_height)
        : m_width(width), m_height(height), m_cell_width(cell_width), m_cell_height(cell_height),
          m_pixels(size_t{ width } * height)
    {
    }

    // Reads cursor positions, clears and images, and accepts nothing else.
    void take(const std::string &out)
    {
        m_images.clear();
        m_clears = 0;
        m_time++;
        size_t at = 0;
        while (at < out.size())
        {
            if (out.compare(at, 2, "\033[") == 0)
            {
                at = control(out, at + 2);
                continue;
            }
            const size_t end = out.find("\033\\", at);
            ASSERT_TRUE(end != std::string::npos);
            const std::string bytes = out.substr(at, end + 2 - at);
            m_images.push_back({ m_x, m_y, bytes.size(), sixel_decode(bytes) });
            show(m_images.back());
            at = end + 2;
        }
    }

    [[nodiscard]] Color at(uint32_t x, uint32_t y) const { return pixel(x, y).color; }
    [[nodiscard]] bool painted_now(uint32_t x, uint32_t y) const { return pixel(x, y).time == m_time; }
    // Of the last output.
    [[nodiscard]] const std::vector<Image> &images() const { return m_images; }
    [[nodiscard]] int clears() const { return m_clears; }

  private:
    struct Pixel
    {
        Color color;
        int time = 0;
    };

    [[nodiscard]] const Pixel &pixel(uint32_t x, uint32_t y) const { return m_pixels[(size_t{ y } * m_width) + x]; }

    size_t control(const std::string &out, size_t at)
    {
        if (out.compare(at, 2, "2J") == 0)
        {
            ASSERT_TRUE(m_images.empty());
            m_clears++;
            m_pixels.assign(m_pixels.size(), {});
            return at + 2;
        }
        const size_t split = out.find(';', at);
        const size_t end = out.find('H', at);
        ASSERT_TRUE(split < end && end != std::string::npos);
        m_y = (static_cast<uint32_t>(std::stoul(out.substr(at, split - at))) - 1) * m_cell_height;
        m_x = (static_cast<uint32_t>(std::stoul(out.substr(split + 1, end - split - 1))) - 1) * m_cell_width;
        return end + 1;
    }

    void show(const Image &image)
    {
        const SixelFrame &frame = image.frame;
        const auto width = static_cast<uint32_t>(frame.w);
        const auto height = static_cast<uint32_t>(frame.h);
        ASSERT_EQ(frame.p2, 0);
        ASSERT_EQ(frame.pan, 1);
        ASSERT_EQ(frame.pad, 1);
        // A terminal scrolls or cuts what does not fit.
        ASSERT_TRUE(image.x + width <= m_width && image.y + height <= m_height);
        for (uint32_t y = 0; y < height; y++)
        {
            for (uint32_t x = 0; x < width; x++)
            {
                const int painted = frame.plane[(size_t{ y } * width) + x];
                const auto reg = static_cast<size_t>(painted < 0 ? 0 : painted);
                ASSERT_TRUE(frame.defined[reg]);
                const SixelRgb c = frame.palette[reg];
                m_pixels[(size_t{ image.y + y } * m_width) + image.x + x] = {
                    { sixel::channel_from_pct(static_cast<uint32_t>(c.r)),
                      sixel::channel_from_pct(static_cast<uint32_t>(c.g)),
                      sixel::channel_from_pct(static_cast<uint32_t>(c.b)) },
                    m_time
                };
            }
        }
    }

    uint32_t m_width;
    uint32_t m_height;
    uint32_t m_cell_width;
    uint32_t m_cell_height;
    std::vector<Pixel> m_pixels;
    std::vector<Image> m_images;
    uint32_t m_x = 0;
    uint32_t m_y = 0;
    int m_clears = 0;
    int m_time = 0;
};
