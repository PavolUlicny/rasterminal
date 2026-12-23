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

        bool viewed(const ShadeFrame &shade) noexcept
        {
            return shade.inspect != frame::Inspect::None;
        }
    } // namespace

    // Transparent fragments shade in the frame's style even under a view.
    bool reads_shadows(const ShadeFrame &shade, bool blended) noexcept
    {
        return shade.ground != nullptr || (facts_of(shade.style).shadows && (!viewed(shade) || blended));
    }

    // Transparent fragments read no AO.
    bool reads_ao(const ShadeFrame &shade, const frame::Look &look) noexcept
    {
        return look.ao && (shade.ground != nullptr || (facts_of(shade.style).ao && !viewed(shade)));
    }

    FramePlan plan_frame(
        const ShadeFrame &shade, const frame::Look &look, const BinSummary &bins, const SceneFacts &scene
    ) noexcept
    {
        const StyleFacts style = facts_of(shade.style);
        const Output &output = shade.output;
        FramePlan plan;
        // A view shows what PBR shading would read, in every style.
        plan.surfaces = viewed(shade) ? Purpose::Lit : style.purpose;
        plan.fragments = style.purpose;
        plan.blended = bins.blended;
        // Where the style does not shade glass, every transmission fragment composites as a layer.
        plan.refracts = bins.blended && scene.refracts && style.refracts && !viewed(shade);
        plan.occluded = bins.any && reads_ao(shade, look);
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
        if (shade.overlay)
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
