#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/render/styles.h"

#include "tests/test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace
{
    float length(const vec3 &v)
    {
        return std::sqrt((v.x * v.x) + (v.y * v.y) + (v.z * v.z));
    }

    bool same(const vec3 &a, const vec3 &b)
    {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    float srgb_encode(float c)
    {
        return c <= 0.0031308f ? c * 12.92f : (1.055f * std::pow(c, 1.0f / 2.4f)) - 0.055f;
    }
} // namespace

TEST(styles, the_rig_directions_are_unit)
{
    for (const vec3 &d : { render::STUDIO_KEY, render::STUDIO_FILL, render::STUDIO_RIM })
    {
        ASSERT_NEAR(length(d), 1.0f, 1e-6f);
    }
}

// With the camera turned a quarter turn to the left (looking down -X), view-space x points to
// world -Z and view-space z to world +X; up stays up.
TEST(styles, the_rig_turns_with_the_view)
{
    frame::View view;
    view.view = mat4::identity();
    ASSERT_TRUE(same(render::studio_rig(view).key, render::STUDIO_KEY));
    // World to camera: world -X becomes camera -Z, world -Z camera +X.
    view.view.m[0][0] = 0.0f;
    view.view.m[0][2] = 1.0f;
    view.view.m[2][0] = -1.0f;
    view.view.m[2][2] = 0.0f;
    const render::StudioRig rig = render::studio_rig(view);
    ASSERT_NEAR(rig.key.x, render::STUDIO_KEY.z, 1e-6f);
    ASSERT_NEAR(rig.key.y, render::STUDIO_KEY.y, 1e-6f);
    ASSERT_NEAR(rig.key.z, -render::STUDIO_KEY.x, 1e-6f);
    ASSERT_NEAR(rig.up.y, 1.0f, 1e-6f);
    ASSERT_NEAR(length(rig.rim), 1.0f, 1e-6f);
}

// Each color has the stated value and saturation in sRGB, and the first 64 nodes get 64 colors.
TEST(styles, node_colors_are_distinct_at_one_saturation_and_value)
{
    std::vector<vec3> seen;
    for (uint32_t node = 0; node < 64; ++node)
    {
        const vec3 c = render::node_color(node);
        ASSERT_TRUE(same(c, render::node_color(node)));
        const float r = srgb_encode(c.x);
        const float g = srgb_encode(c.y);
        const float b = srgb_encode(c.z);
        const float hi = std::max({ r, g, b });
        const float lo = std::min({ r, g, b });
        ASSERT_NEAR(hi, 0.85f, 1e-4f);
        ASSERT_NEAR((hi - lo) / hi, 0.55f, 1e-4f);
        ASSERT_TRUE(std::ranges::none_of(seen, [&](const vec3 &o) { return same(o, c); }));
        seen.push_back(c);
    }
}
