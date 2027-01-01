#pragma once

#include "src/output/palette/fit.h"
#include "src/output/palette/palette.h"
#include "src/output/palette/sample.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace palette
{
    // The color of a flat background: the first pixel's, when more than half of the first row has it.
    [[nodiscard]] std::optional<uint32_t> find_background(const render::Image &picture) noexcept;

    // The palettes of pictures that follow each other. A fit takes about as long as mapping a picture
    // on all threads, so a moving one is shown with the palette fitted to the picture before it, and
    // the next palette is fitted meanwhile. The first picture and one after a cut wait for their own.
    class Tracker
    {
      public:
        // `round` gives the color the output shows for a point.
        explicit Tracker(Round round) : m_round(round) {}

        // The palette for a moving picture, of at most `count` colors with the background. It stays
        // the same until the next call. Uses the pool for a fit that cannot wait.
        const Palette &follow(
            const render::Image &picture, std::optional<uint32_t> background, size_t count, platform::ThreadPool *pool
        );
        // Whether fit_next has to run before the next call of follow. It may do so beside readers of
        // the palette.
        [[nodiscard]] bool fits_next() const noexcept { return m_late; }
        void fit_next(const render::Image &picture);

        // The palette for a picture that is shown for long. The moving ones go on from where they were.
        const Palette &still(
            const render::Image &picture, std::optional<uint32_t> background, size_t count, platform::ThreadPool *pool
        );

        // The next moving picture gets a palette of its own that starts from nothing.
        void restart() noexcept
        {
            m_follower.forget();
            m_fresh = true;
        }

      private:
        [[nodiscard]] bool is_cut(const render::Image &picture, platform::ThreadPool *pool);
        void fit_moving(const render::Image &picture, platform::ThreadPool *pool);
        [[nodiscard]] Palette build(const std::vector<Lab> &points, platform::ThreadPool *pool);

        Round m_round;
        Sample m_sample;
        Follower m_follower;
        Palette m_palette;
        Palette m_next;
        size_t m_count = 0;
        std::optional<uint32_t> m_background; // of the last picture
        std::optional<float> m_error;         // of the last moving picture, in dE
        bool m_fresh = true;                  // m_palette is not one a moving picture can go on with
        bool m_late = false;                  // m_next is due
        // Rounding takes many conversions, and most points stay where they were.
        std::vector<Lab> m_points;
        std::vector<Color> m_rounded;
    };
} // namespace palette
