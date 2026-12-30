#pragma once

#include "src/output/presenter.h"
#include "src/output/sixel/sixel_presenter.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/cells.h"
#include "src/terminal/cielab.h"
#include "src/terminal/color.h"
#include "tests/output_test_util.h"
#include "tests/sixel_test_util.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

inline constexpr Color SIXEL_BACKGROUND = { 24, 26, 33 };

// A ball on a flat background: smooth shading on its left half, stripes on its right one, and a
// highlight. Lengths are shares of the picture's height, so it looks the same at every size.
struct SixelBall
{
    float x = 0.7f;
    float y = 0.5f;
    float radius = 0.35f;
    Color color = { 214, 120, 52 };
    Color background = SIXEL_BACKGROUND;
};

inline TestImage draw_ball(output::PixelSize size, output::PixelSize full, const SixelBall &ball)
{
    TestImage image(size.width, size.height);
    image.fill(ball.background.r, ball.background.g, ball.background.b);
    const auto height = static_cast<float>(full.height);
    const float step_x = static_cast<float>(full.width) / height / static_cast<float>(size.width);
    const float step_y = 1.0f / static_cast<float>(size.height);
    for (uint32_t y = 0; y < size.height; y++)
    {
        for (uint32_t x = 0; x < size.width; x++)
        {
            const float dx = (((static_cast<float>(x) + 0.5f) * step_x) - ball.x) / ball.radius;
            const float dy = (((static_cast<float>(y) + 0.5f) * step_y) - ball.y) / ball.radius;
            const float inside = 1.0f - (dx * dx) - (dy * dy);
            if (inside <= 0)
            {
                continue;
            }
            const float light = std::max(0.0f, (-0.4f * dx) - (0.6f * dy) + (0.69f * std::sqrt(inside)));
            const float stripes = dx > 0 ? 0.75f + (0.25f * std::sin(40.0f * dx) * std::cos(23.0f * dy)) : 1.0f;
            const float shine = 120.0f * std::pow(light, 30.0f);
            const auto code = [&](uint8_t base)
            {
                return static_cast<uint8_t>(
                    std::min(255.0f, (static_cast<float>(base) * stripes * (0.12f + (0.88f * light))) + shine)
                );
            };
            image.set(x, y, code(ball.color.r), code(ball.color.g), code(ball.color.b));
        }
    }
    return image;
}

inline float sixel_delta_e(Color x, Color y)
{
    const Lab a = cielab_from_srgb8(x);
    const Lab b = cielab_from_srgb8(y);
    return std::sqrt(((a.L - b.L) * (a.L - b.L)) + ((a.a - b.a) * (a.a - b.a)) + ((a.b - b.b) * (a.b - b.b)));
}

// A presenter and the terminal it draws on.
class SixelStage
{
  public:
    struct Setup
    {
        terminal::CellRect area{ .col = 2, .row = 1, .cols = 60, .rows = 20 };
        terminal::CellMetrics cell{ .width = 8, .height = 16 };
        uint32_t registers = 256;
        uint32_t max_bytes = 0;
        uint32_t clear_every = 0;
        uint32_t most_images = 12;
        bool over = true;
        platform::ThreadPool *pool = nullptr;
    };

    explicit SixelStage(const Setup &setup)
        : m_setup(setup), m_screen(
                              (setup.area.col + setup.area.cols) * setup.cell.width,
                              (setup.area.row + setup.area.rows + 1) * setup.cell.height,
                              setup.cell.width,
                              setup.cell.height
                          )
    {
        terminal::Capabilities caps;
        caps.sixel = true;
        caps.sixel_registers = setup.registers;
        caps.quirks.sixel_max_bytes = setup.max_bytes;
        caps.quirks.sixel_clear_every = setup.clear_every;
        caps.quirks.most_sixel_images = setup.most_images;
        caps.quirks.sixel_over_sixel = setup.over;
        m_presenter = output::make_sixel_presenter(caps, setup.pool);
        m_full = m_presenter->render_size(setup.area, setup.cell);
    }

    [[nodiscard]] output::Presenter &presenter() { return *m_presenter; }
    [[nodiscard]] SixelScreen &screen() { return m_screen; }
    [[nodiscard]] output::PixelSize full() const { return m_full; }
    [[nodiscard]] uint32_t left() const { return m_setup.area.col * m_setup.cell.width; }
    [[nodiscard]] uint32_t top() const { return m_setup.area.row * m_setup.cell.height; }
    [[nodiscard]] int best() const { return static_cast<int>(m_presenter->rungs(m_full).size()) - 1; }

    // How many pixels of the screen one of the image covers along a side.
    [[nodiscard]] uint32_t pixel(int rung) const
    {
        const double share = m_presenter->rungs(m_full)[static_cast<size_t>(rung)].pixels;
        return static_cast<uint32_t>(std::lround(1.0 / std::sqrt(share)));
    }

    [[nodiscard]] TestImage draw(const SixelBall &ball, int rung) const
    {
        return draw_ball(m_presenter->motion_size(rung, m_setup.area, m_setup.cell), m_full, ball);
    }

    // The bytes of a frame, which the screen has not taken yet.
    [[nodiscard]] std::string encode(const TestImage &image, int rung, bool resting)
    {
        std::string out;
        m_presenter->set_rung(rung, resting);
        m_presenter->encode(image.view(), m_setup.area, m_setup.cell, out);
        return out;
    }

    TestImage show(const SixelBall &ball, int rung, bool resting)
    {
        TestImage image = draw(ball, rung);
        m_screen.take(encode(image, rung, resting));
        return image;
    }

    [[nodiscard]] Color shown(uint32_t x, uint32_t y) const { return m_screen.at(left() + x, top() + y); }

    // The mean distance of the screen to the image the frame was made from, in dE.
    [[nodiscard]] double error(const TestImage &image, int rung) const
    {
        constexpr uint32_t STEP = 3; // odd, for the rows that take turns
        const uint32_t size = pixel(rung);
        double sum = 0;
        size_t count = 0;
        for (uint32_t y = 0; y < m_full.height; y += STEP)
        {
            for (uint32_t x = 0; x < m_full.width; x += STEP)
            {
                const uint8_t *p = image.at(x / size, y / size);
                sum += static_cast<double>(sixel_delta_e(shown(x, y), { p[0], p[1], p[2] }));
                count++;
            }
        }
        return sum / static_cast<double>(count);
    }

  private:
    Setup m_setup;
    std::unique_ptr<output::Presenter> m_presenter;
    output::PixelSize m_full;
    SixelScreen m_screen;
};
