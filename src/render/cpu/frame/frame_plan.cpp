#include "src/render/cpu/frame/frame_plan.h"

#include "src/frame/look.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/tile.h"

namespace render::cpu
{
    namespace
    {
        // What a style's surfaces read when no inspection view replaces them.
        struct StyleFacts
        {
            Purpose purpose;
            bool shadows;
            bool ao;
            bool refracts;
        };

        constexpr StyleFacts facts_of(ShadeStyle style) noexcept
        {
            switch (style)
            {
            case ShadeStyle::SolidStudio:
                return { .purpose = Purpose::Solid, .shadows = false, .ao = true, .refracts = false };
            case ShadeStyle::SolidMatcap:
                return { .purpose = Purpose::Solid, .shadows = false, .ao = false, .refracts = false };
            case ShadeStyle::Unlit:
                return { .purpose = Purpose::Unlit, .shadows = false, .ao = false, .refracts = false };
            case ShadeStyle::Pbr:
                break;
            }
            return { .purpose = Purpose::Lit, .shadows = true, .ao = true, .refracts = true };
        }

        bool viewed(const FrameInputs &inputs) noexcept
        {
            return inputs.overlay.inspect != frame::Inspect::None;
        }
    } // namespace

    // Transparent fragments shade in the frame's style even under a view.
    bool reads_shadows(const FrameInputs &inputs, bool blended) noexcept
    {
        return inputs.lights.ground != nullptr ||
               (facts_of(inputs.style.shading).shadows && (!viewed(inputs) || blended));
    }

    // Transparent fragments read no AO.
    bool reads_ao(const FrameInputs &inputs, const frame::Look &look) noexcept
    {
        return look.ao && (inputs.lights.ground != nullptr || (facts_of(inputs.style.shading).ao && !viewed(inputs)));
    }

    FramePlan plan_frame(
        const FrameInputs &inputs, const frame::Look &look, const BinSummary &bins, const SceneFacts &scene
    ) noexcept
    {
        const StyleFacts style = facts_of(inputs.style.shading);
        const Output &output = inputs.output;
        FramePlan plan;
        // A view shows what PBR shading would read, in every style.
        plan.surfaces = viewed(inputs) ? Purpose::Lit : style.purpose;
        plan.fragments = style.purpose;
        plan.blended = bins.blended;
        // Where the style does not shade glass, every transmission fragment composites as a layer.
        plan.refracts = bins.blended && scene.refracts && style.refracts && !viewed(inputs);
        plan.occluded = bins.any && reads_ao(inputs, look);
        plan.direct = output.supersample == 1 && output.alpha == nullptr;

        plan.planes = plane_set(Plane::Red, Plane::Green, Plane::Blue, Plane::TransmittanceR);
        if (plan.blended)
        {
            plan.planes |= plane_set(Plane::TransmittanceG, Plane::TransmittanceB);
        }
        if (plan.refracts)
        {
            plan.planes |= plane_set(Plane::BackdropDepth, Plane::RefractingDepth, Plane::DepthFloor);
        }
        if (inputs.overlay.on)
        {
            plan.planes |= plane_set(Plane::OverlayR, Plane::OverlayG, Plane::OverlayB, Plane::OverlayCoverage);
        }

        const auto add = [&plan](Step step) { plan.steps.at(plan.step_count++) = step; };
        if (plan.occluded)
        {
            add(Step::OcclusionDepth);
            add(Step::Occlusion);
        }
        add(Step::Tiles);
        if (plan.refracts)
        {
            add(Step::BackdropMips);
            add(Step::RefractingTiles);
        }
        if (output.seam_columns != nullptr)
        {
            add(Step::Seams);
        }
        if (output.encoded != nullptr)
        {
            add(Step::Fxaa);
        }
        return plan;
    }
} // namespace render::cpu
