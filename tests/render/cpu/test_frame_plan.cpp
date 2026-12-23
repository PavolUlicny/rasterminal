#include "tests/test.h"

#include "src/frame/look.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/frame/frame_plan.h"

#include <array>
#include <cstdint>
#include <vector>

namespace
{
    using render::cpu::BinSummary;
    using render::cpu::FrameInputs;
    using render::cpu::FramePlan;
    using render::cpu::Plane;
    using render::cpu::plane_set;
    using render::cpu::PlaneSet;
    using render::cpu::Purpose;
    using render::cpu::SceneFacts;
    using render::cpu::ShadeStyle;
    using render::cpu::Step;

    constexpr std::array STYLES = { ShadeStyle::Pbr, ShadeStyle::SolidStudio, ShadeStyle::SolidMatcap,
                                    ShadeStyle::Unlit };
    constexpr std::array VIEWS = { frame::Inspect::None, frame::Inspect::BaseColor, frame::Inspect::Normals,
                                   frame::Inspect::UvChecker };
    constexpr BinSummary OPAQUE = { .any = true, .blended = false };
    constexpr BinSummary BLENDED = { .any = true, .blended = true };
    constexpr SceneFacts GLASS = { .refracts = true };

    constexpr PlaneSet BASE = plane_set(Plane::Red, Plane::Green, Plane::Blue, Plane::TransmittanceR);
    constexpr PlaneSet TINT = plane_set(Plane::TransmittanceG, Plane::TransmittanceB);
    constexpr PlaneSet REFRACTION = plane_set(Plane::BackdropDepth, Plane::RefractingDepth, Plane::DepthFloor);
    constexpr PlaneSet OVERLAY = plane_set(Plane::OverlayR, Plane::OverlayG, Plane::OverlayB, Plane::OverlayCoverage);

    FrameInputs styled(ShadeStyle style, frame::Inspect view = frame::Inspect::None)
    {
        FrameInputs inputs;
        inputs.style.shading = style;
        inputs.overlay.inspect = view;
        inputs.overlay.on = view != frame::Inspect::None;
        return inputs;
    }

    frame::Look with_ao(bool on)
    {
        frame::Look look;
        look.ao = on;
        return look;
    }

    std::vector<Step> steps_of(const FramePlan &plan)
    {
        const auto steps = plan.sequence();
        return { steps.begin(), steps.end() };
    }

    FramePlan plan_of(const FrameInputs &inputs, const BinSummary &bins, bool ao = false)
    {
        return render::cpu::plan_frame(inputs, with_ao(ao), bins, GLASS);
    }
} // namespace

// A view shows a material as PBR reads it whatever the style; fragments keep the style's reading.
TEST(cpu_frame_plan, purposes)
{
    const auto purpose_of = [](ShadeStyle style)
    {
        switch (style)
        {
        case ShadeStyle::SolidStudio:
        case ShadeStyle::SolidMatcap:
            return Purpose::Solid;
        case ShadeStyle::Unlit:
            return Purpose::Unlit;
        case ShadeStyle::Pbr:
            break;
        }
        return Purpose::Lit;
    };
    for (const ShadeStyle style : STYLES)
    {
        for (const frame::Inspect view : VIEWS)
        {
            const FramePlan plan = plan_of(styled(style, view), BLENDED);
            ASSERT_TRUE(plan.surfaces == (view == frame::Inspect::None ? purpose_of(style) : Purpose::Lit));
            ASSERT_TRUE(plan.fragments == purpose_of(style));
        }
    }
}

// PBR alone refracts, and only outside a view, with blend draws, in a scene that can.
TEST(cpu_frame_plan, refraction)
{
    for (const ShadeStyle style : STYLES)
    {
        for (const frame::Inspect view : VIEWS)
        {
            const FrameInputs inputs = styled(style, view);
            const PlaneSet overlay = view != frame::Inspect::None ? OVERLAY : 0;
            const bool refracts = style == ShadeStyle::Pbr && view == frame::Inspect::None;
            const FramePlan plan = plan_of(inputs, BLENDED);
            ASSERT_TRUE(plan.blended);
            ASSERT_EQ(plan.refracts, refracts);
            ASSERT_EQ(plan.planes, BASE | TINT | overlay | (refracts ? REFRACTION : 0));
            ASSERT_TRUE(
                steps_of(plan) == (refracts ? std::vector{ Step::Tiles, Step::BackdropMips, Step::RefractingTiles }
                                            : std::vector{ Step::Tiles })
            );
            ASSERT_FALSE(plan_of(inputs, OPAQUE).refracts);
            const FramePlan thin = render::cpu::plan_frame(inputs, with_ao(false), BLENDED, SceneFacts{});
            ASSERT_FALSE(thin.refracts);
            ASSERT_EQ(thin.planes, BASE | TINT | overlay);
        }
    }
}

// AO darkens lit surfaces and the ground, and runs only with a surface to darken.
TEST(cpu_frame_plan, occlusion)
{
    const std::vector occluded = { Step::OcclusionDepth, Step::Occlusion, Step::Tiles };
    const render::cpu::ShadeInstance ground;
    for (const ShadeStyle style : STYLES)
    {
        const bool lit = style == ShadeStyle::Pbr || style == ShadeStyle::SolidStudio;
        for (const frame::Inspect view : VIEWS)
        {
            FrameInputs inputs = styled(style, view);
            const bool reads = lit && view == frame::Inspect::None;
            ASSERT_EQ(render::cpu::reads_ao(inputs, with_ao(true)), reads);
            ASSERT_TRUE(steps_of(plan_of(inputs, OPAQUE, true)) == (reads ? occluded : std::vector{ Step::Tiles }));
            ASSERT_EQ(plan_of(inputs, OPAQUE, true).occluded, reads);
            ASSERT_FALSE(plan_of(inputs, OPAQUE, false).occluded);

            inputs.lights.ground = &ground;
            ASSERT_TRUE(render::cpu::reads_ao(inputs, with_ao(true)));
            ASSERT_TRUE(plan_of(inputs, OPAQUE, true).occluded);
            ASSERT_FALSE(plan_of(inputs, BinSummary{}, true).occluded);
            ASSERT_FALSE(plan_of(inputs, OPAQUE, false).occluded);
        }
    }
}

// The caller renders the shadow maps for PBR surfaces, for PBR fragments even under a view, and for
// the ground.
TEST(cpu_frame_plan, shadows)
{
    const render::cpu::ShadeInstance ground;
    for (const ShadeStyle style : STYLES)
    {
        for (const frame::Inspect view : VIEWS)
        {
            FrameInputs inputs = styled(style, view);
            const bool pbr = style == ShadeStyle::Pbr;
            ASSERT_EQ(render::cpu::reads_shadows(inputs, false), pbr && view == frame::Inspect::None);
            ASSERT_EQ(render::cpu::reads_shadows(inputs, true), pbr);
            inputs.lights.ground = &ground;
            ASSERT_TRUE(render::cpu::reads_shadows(inputs, false));
        }
    }
}

// The composite writes the output itself at factor 1, unless FXAA needs the alpha beside its word.
TEST(cpu_frame_plan, output)
{
    std::array<int32_t, 1> encoded{};
    std::array<uint8_t, 1> alpha{};
    std::array<float, 1> seams{};
    FrameInputs inputs = styled(ShadeStyle::Unlit);
    ASSERT_TRUE(plan_of(inputs, OPAQUE).direct);
    inputs.output.encoded = encoded.data();
    ASSERT_TRUE(plan_of(inputs, OPAQUE).direct);
    ASSERT_TRUE(steps_of(plan_of(inputs, OPAQUE)) == (std::vector{ Step::Tiles, Step::Fxaa }));
    inputs.output.alpha = alpha.data();
    ASSERT_FALSE(plan_of(inputs, OPAQUE).direct);
    inputs.output.alpha = nullptr;
    inputs.output.supersample = render::cpu::SEAM_FACTOR;
    ASSERT_FALSE(plan_of(inputs, OPAQUE).direct);
    inputs.output.seam_columns = seams.data();
    ASSERT_TRUE(steps_of(plan_of(inputs, OPAQUE)) == (std::vector{ Step::Tiles, Step::Seams, Step::Fxaa }));
}

// Everything at once, in the order the passes need each other's results.
TEST(cpu_frame_plan, full_sequence)
{
    std::array<int32_t, 1> encoded{};
    std::array<float, 1> seams{};
    FrameInputs inputs = styled(ShadeStyle::Pbr);
    inputs.overlay.on = true;
    inputs.output.supersample = render::cpu::SEAM_FACTOR;
    inputs.output.encoded = encoded.data();
    inputs.output.seam_columns = seams.data();
    const FramePlan plan = plan_of(inputs, BLENDED, true);
    ASSERT_TRUE(
        steps_of(plan) == (std::vector{ Step::OcclusionDepth, Step::Occlusion, Step::Tiles, Step::BackdropMips,
                                        Step::RefractingTiles, Step::Seams, Step::Fxaa })
    );
    ASSERT_EQ(plan.planes, (PlaneSet{ 1 } << render::cpu::PLANES) - 1);
}
