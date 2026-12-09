#include "src/render/queries.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/render/backend.h"
#include "src/scene/scene.h"
#include "tests/test.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace
{
    void expect_hit(const std::optional<render::Hit> &hit, const render::Hit &expected)
    {
        ASSERT_TRUE(hit.has_value());
        ASSERT_EQ(hit->draw, expected.draw);
        ASSERT_EQ(hit->instance, expected.instance);
        ASSERT_EQ(hit->primitive, expected.primitive);
        ASSERT_EQ(hit->node, expected.node);
        ASSERT_EQ(hit->material, expected.material);
    }
} // namespace

// Draws list their instances in order and may leave instances to no draw: draw 1 is empty, so
// instance 2, which no draw covers, has no hit.
TEST(frame_queries, a_hit_names_the_draw_that_holds_the_instance)
{
    frame::FrameDesc frame;
    frame.draws = { { .material = 5, .first_instance = 0, .instance_count = 2 },
                    { .material = 6, .first_instance = 2, .instance_count = 0 },
                    { .material = 7, .first_instance = 3, .instance_count = 1 } };
    frame.instance_nodes = { 10, 11, 12, 13 };
    render::FrameQueries queries;
    queries.keep(frame, 4, 4);

    expect_hit(queries.hit(0, 4), { .draw = 0, .instance = 0, .primitive = 4, .node = 10, .material = 5 });
    expect_hit(queries.hit(1, 0), { .draw = 0, .instance = 1, .primitive = 0, .node = 11, .material = 5 });
    ASSERT_FALSE(queries.hit(2, 0).has_value());
    expect_hit(queries.hit(3, 9), { .draw = 2, .instance = 3, .primitive = 9, .node = 13, .material = 7 });
    ASSERT_FALSE(queries.hit(4, 0).has_value());
    ASSERT_FALSE(queries.hit(std::numeric_limits<uint32_t>::max(), 0).has_value());

    queries.clear();
    ASSERT_EQ(queries.width(), 0u);
    ASSERT_FALSE(queries.hit(0, 0).has_value());
}

// Reverse-Z orthographic depth runs from 1 at the near plane to 0 at the far one, so halfway
// between planes 1 and 3 units away is 2 units from the eye plane.
TEST(frame_queries, distance_unprojects_the_stored_depth)
{
    frame::FrameDesc frame;
    frame.view.projection_kind = scene::Projection::Orthographic;
    const std::optional<mat4> inverse_projection = inverse(orthographic_reverse_z(1.0f, 1.0f, 1.0f, 3.0f));
    ASSERT_TRUE(inverse_projection.has_value());
    frame.view.inverse_projection = *inverse_projection;
    render::FrameQueries queries;
    queries.keep(frame, 8, 8);
    ASSERT_NEAR(queries.distance(0, 7, 0.5f), 2.0, 1e-5);
    ASSERT_TRUE(std::isinf(queries.distance(0, 0, 0.0f)));
}
