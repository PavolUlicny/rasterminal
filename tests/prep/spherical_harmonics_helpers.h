#pragma once

#include "src/math/linalg.h"
#include "src/prep/spherical_harmonics.h"

#include <array>
#include <cstddef>

namespace prep_test
{
    // Irradiance at the unit normal `n` from radiance SH.
    inline vec3 irradiance_at(const prep::Sh9 &radiance, const vec3 &n)
    {
        const std::array<float, 9> basis = prep::sh_basis(n);
        vec3 out;
        for (size_t k = 0; k < basis.size(); ++k)
        {
            const size_t band = k == 0 ? 0 : (k < 4 ? 1 : 2);
            out += radiance[k] * (prep::COSINE_LOBE[band] * basis[k]);
        }
        return out;
    }

    // Radiance SH of a directional light of `color` arriving from the unit vector `direction`.
    inline prep::Sh9 directional_sh(const vec3 &direction, const vec3 &color)
    {
        const std::array<float, 9> basis = prep::sh_basis(direction);
        prep::Sh9 out;
        for (size_t k = 0; k < out.size(); ++k)
        {
            out[k] = color * basis[k];
        }
        return out;
    }
} // namespace prep_test
