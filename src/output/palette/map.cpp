#include "src/output/palette/map.h"

#include "src/output/palette/candidates.h"
#include "src/render/image.h"
#include "src/simd/levels.h"

#include "rasterminal_output_assets.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace palette
{
    namespace
    {
        constexpr size_t NOISE_CHANNELS = 4;
        constexpr size_t NOISE_PIXELS = size_t{ detail::NOISE_SIDE } * detail::NOISE_SIDE;
        static_assert(sizeof output_assets::blue_noise_rgba == NOISE_PIXELS * NOISE_CHANNELS);

        const uint8_t *noise() noexcept
        {
            static const std::array<uint8_t, NOISE_PIXELS> table = []
            {
                std::array<uint8_t, NOISE_PIXELS> values{};
                for (size_t i = 0; i < values.size(); i++)
                {
                    values[i] = output_assets::blue_noise_rgba[i * NOISE_CHANNELS];
                }
                return values;
            }();
            return table.data();
        }

        detail::MapKernel kernel()
        {
            static const detail::MapKernel map = simd::at(simd::level(), detail::dispatched_map);
            return map;
        }
    } // namespace

    Mapper::Mapper(size_t slots) : m_scratch(slots)
    {
        for (Scratch &scratch : m_scratch)
        {
            scratch.pairs.resize(detail::KNOWN_PAIRS);
        }
    }

    void Mapper::map(
        const render::Image &picture, Area area, const MapStyle &style, uint8_t *to, uint8_t *second, size_t slot
    )
    {
        const auto price = std::lround(style.run_price * static_cast<float>(Candidates::COST_SCALE));
        const detail::MapJob job{ .picture = picture,
                                  .area = area,
                                  .noise = style.mix == Mix::Noise ? noise() : nullptr,
                                  .run_price = static_cast<int16_t>(price),
                                  .to = to,
                                  .second = second };
        kernel()(job, m_candidates, m_scratch[slot]);
    }
} // namespace palette
