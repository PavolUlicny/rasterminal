#include "tests/parity/image_diff.h"

#include "src/terminal/cielab.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace parity
{
    namespace
    {
        using LinearTable = std::array<float, 256>;

        LinearTable make_linear_table()
        {
            LinearTable table{};
            for (size_t i = 0; i < table.size(); ++i)
            {
                table[i] = srgb_to_linear(static_cast<float>(i) / 255.0f);
            }
            return table;
        }

        float delta_e(const Lab &p, const Lab &q)
        {
            const float dl = p.L - q.L;
            const float da = p.a - q.a;
            const float db = p.b - q.b;
            return std::sqrt((dl * dl) + (da * da) + (db * db));
        }

        // Pixels per unit of work. Partial sums are added in chunk order, so the mean does not
        // depend on the thread count.
        constexpr size_t CHUNK = size_t{ 1 } << 16;

        struct Partial
        {
            double sum = 0.0;
            size_t above = 0;
            float largest = 0.0f;
        };

        bool has_translucency(const Rgba8View &image, size_t count)
        {
            for (size_t i = 0; i < count; ++i)
            {
                if (image.pixels[(i * 4) + 3] != 255)
                {
                    return true;
                }
            }
            return false;
        }

        float opaque_difference(const LinearTable &lin, const uint8_t *p, const uint8_t *q)
        {
            if (p[0] == q[0] && p[1] == q[1] && p[2] == q[2])
            {
                return 0.0f;
            }
            return delta_e(
                cielab_from_linear(lin[p[0]], lin[p[1]], lin[p[2]]), cielab_from_linear(lin[q[0]], lin[q[1]], lin[q[2]])
            );
        }

        // Straight alpha composited in linear light: over black the color is scaled by alpha,
        // over white the uncovered share of white is added to that.
        float translucent_difference(const LinearTable &lin, const uint8_t *p, const uint8_t *q)
        {
            if (std::memcmp(p, q, 4) == 0)
            {
                return 0.0f;
            }
            const float ap = static_cast<float>(p[3]) / 255.0f;
            const float aq = static_cast<float>(q[3]) / 255.0f;
            const std::array<float, 3> cp = { lin[p[0]] * ap, lin[p[1]] * ap, lin[p[2]] * ap };
            const std::array<float, 3> cq = { lin[q[0]] * aq, lin[q[1]] * aq, lin[q[2]] * aq };
            const float over_black =
                delta_e(cielab_from_linear(cp[0], cp[1], cp[2]), cielab_from_linear(cq[0], cq[1], cq[2]));
            const float wp = 1.0f - ap;
            const float wq = 1.0f - aq;
            const float over_white = delta_e(
                cielab_from_linear(cp[0] + wp, cp[1] + wp, cp[2] + wp),
                cielab_from_linear(cq[0] + wq, cq[1] + wq, cq[2] + wq)
            );
            return std::max(over_black, over_white);
        }
    } // namespace

    DiffStats compare(const Rgba8View &a, const Rgba8View &b, std::vector<float> *per_pixel)
    {
        DiffStats stats;
        const size_t count = static_cast<size_t>(a.width) * a.height;
        stats.identical = count == 0 || std::memcmp(a.pixels, b.pixels, count * 4) == 0;
        if (stats.identical)
        {
            if (per_pixel != nullptr)
            {
                per_pixel->assign(count, 0.0f);
            }
            return stats;
        }

        static const LinearTable lin = make_linear_table();
        const bool translucent = has_translucency(a, count) || has_translucency(b, count);
        std::vector<float> diffs(count);
        std::vector<Partial> partials((count + CHUNK - 1) / CHUNK);
        const auto measure = [&](size_t chunk)
        {
            Partial part;
            const size_t end = std::min(count, (chunk + 1) * CHUNK);
            for (size_t i = chunk * CHUNK; i < end; ++i)
            {
                const uint8_t *p = a.pixels + (i * 4);
                const uint8_t *q = b.pixels + (i * 4);
                const float d = translucent ? translucent_difference(lin, p, q) : opaque_difference(lin, p, q);
                diffs[i] = d;
                part.sum += static_cast<double>(d);
                part.above += d > 20.0f ? 1 : 0;
                part.largest = std::max(part.largest, d);
            }
            partials[chunk] = part;
        };
        const size_t workers = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), partials.size());
        const auto work = [&](size_t first)
        {
            for (size_t chunk = first; chunk < partials.size(); chunk += workers)
            {
                measure(chunk);
            }
        };
        std::vector<std::thread> threads;
        for (size_t w = 1; w < workers; ++w)
        {
            threads.emplace_back(work, w);
        }
        work(0);
        for (std::thread &t : threads)
        {
            t.join();
        }

        double sum = 0.0;
        size_t above = 0;
        float largest = 0.0f;
        for (const Partial &part : partials)
        {
            sum += part.sum;
            above += part.above;
            largest = std::max(largest, part.largest);
        }
        stats.mean = sum / static_cast<double>(count);
        stats.max = static_cast<double>(largest);
        stats.share = static_cast<double>(above) / static_cast<double>(count);
        if (per_pixel != nullptr)
        {
            *per_pixel = diffs;
        }

        // ceil(0.99 n) - 1, as n - floor(n / 100) - 1 so 99 n cannot overflow a 32-bit size_t.
        const size_t rank = count - (count / 100) - 1;
        const auto nth = diffs.begin() + static_cast<std::ptrdiff_t>(rank);
        std::nth_element(diffs.begin(), nth, diffs.end());
        stats.p99 = static_cast<double>(*nth);
        return stats;
    }

    bool within(const DiffStats &stats, const Limits &limits)
    {
        return stats.mean <= limits.mean && stats.p99 <= limits.p99 && stats.share <= limits.share;
    }
} // namespace parity
