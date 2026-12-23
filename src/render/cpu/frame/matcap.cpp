#include "src/render/cpu/frame/matcap.h"

#include "src/prep/texture_mips.h"
#include "src/render/cpu/kernels.h"
#include "src/render/styles.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace render::cpu
{
    std::vector<float> matcap_image(const Kernels &kernels)
    {
        std::vector<float> texels(size_t{ MATCAP_SIZE } * MATCAP_SIZE * 2);
        kernels.fill_matcap(texels.data());
        std::ranges::transform(
            texels, texels.begin(), [](float t) { return prep::half_to_float(prep::float_to_half(t)); }
        );
        return texels;
    }
} // namespace render::cpu
