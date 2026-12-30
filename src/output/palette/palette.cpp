#include "src/output/palette/palette.h"

#include "src/output/palette/pixel.h"
#include "src/terminal/cielab.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace palette
{
    const std::array<float, 256> &linear_light() noexcept
    {
        static const std::array<float, 256> table = []
        {
            std::array<float, 256> values{};
            for (size_t code = 0; code < values.size(); code++)
            {
                values[code] = srgb_to_linear(static_cast<float>(code) / 255.0f);
            }
            return values;
        }();
        return table;
    }

    Lab lab_of_pixel(uint32_t pixel) noexcept
    {
        const std::array<float, 256> &light = linear_light();
        return cielab_from_linear(light[red(pixel)], light[green(pixel)], light[blue(pixel)]);
    }
} // namespace palette
