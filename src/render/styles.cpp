#include "src/render/styles.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace render
{
    namespace
    {
        // A view-space direction in the camera-relative world: the view matrix's rotation is
        // orthonormal, so its transpose takes camera space back.
        vec3 to_world(const mat4 &view, const vec3 &d) noexcept
        {
            const auto row = [&](int i) { return (view.m[i][0] * d.x) + (view.m[i][1] * d.y) + (view.m[i][2] * d.z); };
            return { row(0), row(1), row(2) };
        }

        float srgb_decode(float c) noexcept
        {
            return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
    } // namespace

    StudioRig studio_rig(const frame::View &view) noexcept
    {
        return { .key = to_world(view.view, STUDIO_KEY),
                 .fill = to_world(view.view, STUDIO_FILL),
                 .rim = to_world(view.view, STUDIO_RIM),
                 .up = to_world(view.view, { 0.0f, 1.0f, 0.0f }) };
    }

    vec3 node_color(uint32_t node) noexcept
    {
        // Chris Wellons' lowbias32: every input bit reaches every output bit.
        uint32_t x = node;
        x ^= x >> 16U;
        x *= 0x7feb352dU;
        x ^= x >> 15U;
        x *= 0x846ca68bU;
        x ^= x >> 16U;
        constexpr float saturation = 0.55f;
        constexpr float value = 0.85f;
        const float h = static_cast<float>(x >> 8U) * 0x1p-24f * 6.0f;
        const float sector = std::floor(h);
        const float f = h - sector;
        const float p = value * (1.0f - saturation);
        const float q = value * (1.0f - (saturation * f));
        const float t = value * (1.0f - (saturation * (1.0f - f)));
        const std::array<vec3, 6> sectors = { vec3{ value, t, p }, vec3{ q, value, p }, vec3{ p, value, t },
                                              vec3{ p, q, value }, vec3{ t, p, value }, vec3{ value, p, q } };
        const vec3 c = sectors[static_cast<size_t>(sector) % sectors.size()];
        return { srgb_decode(c.x), srgb_decode(c.y), srgb_decode(c.z) };
    }
} // namespace render
