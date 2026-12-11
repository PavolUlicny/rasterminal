#include "tests/test.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/output/presenter.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/terminal/session.h"
#include "src/ui/hud.h"
#include "src/viewer/options.h"

#include <type_traits>

// The interfaces exist before their implementations (phase 1), so this file is where every one
// of them first compiles. Each stays a pure interface or a non-copyable owner.
static_assert(std::is_abstract_v<render::Backend> && !std::is_copy_constructible_v<render::Backend>);
static_assert(std::is_abstract_v<render::gpu::Device> && std::is_abstract_v<render::gpu::Commands>);
static_assert(std::is_abstract_v<output::Presenter> && std::is_abstract_v<ui::CellRenderer>);
static_assert(!std::is_copy_constructible_v<terminal::Session> && !std::is_move_constructible_v<terminal::Session>);
static_assert(std::is_aggregate_v<frame::FrameInput> && std::is_aggregate_v<viewer::OptionInfo>);
static_assert(std::is_aggregate_v<ui::Field>);

TEST(interfaces, instance_transform_is_three_rows_of_four_floats)
{
    // Uploaded as is into a structured buffer of 48-byte records (PLAN 5.1).
    ASSERT_EQ(sizeof(frame::InstanceTransform), size_t{ 48 });
    ASSERT_TRUE(std::is_trivially_copyable_v<frame::InstanceTransform>);
}

// A variant switch can change a masked caster's coverage; lights, the environment and --up reach
// a shadow map only through its matrices.
TEST(interfaces, shadow_casters_change_with_geometry_transforms_and_materials)
{
    for (bool frame::Dirty::*flag : { &frame::Dirty::geometry, &frame::Dirty::transforms, &frame::Dirty::materials })
    {
        frame::Dirty d;
        d.*flag = true;
        ASSERT_TRUE(d.shadow_casters_changed());
    }
    for (bool frame::Dirty::*flag : { &frame::Dirty::lights, &frame::Dirty::environment, &frame::Dirty::up_axis })
    {
        frame::Dirty d;
        d.*flag = true;
        ASSERT_FALSE(d.shadow_casters_changed());
    }
}
