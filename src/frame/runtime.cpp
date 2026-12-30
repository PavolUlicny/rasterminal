#include "src/frame/runtime.h"

#include "src/frame/animation.h"
#include "src/frame/deform.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/hierarchy.h"
#include "src/frame/look.h"
#include "src/frame/shadows.h"
#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/math/projection.h"
#include "src/prep/animated_materials.h"
#include "src/prep/material.h"
#include "src/prep/material_conversion.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace frame
{
    namespace
    {
        constexpr double INF = std::numeric_limits<double>::infinity();
        constexpr double AO_RADIUS_SHARE = 0.02;

        double decay_power(scene::LightDecay decay)
        {
            switch (decay)
            {
            case scene::LightDecay::None:
                return 0.0;
            case scene::LightDecay::Linear:
                return 1.0;
            case scene::LightDecay::Quadratic:
                return 2.0;
            case scene::LightDecay::Cubic:
                return 3.0;
            }
            return 2.0;
        }

        // Lumens per watt of 555 nm light, the factor Blender's glTF exporter converts with.
        constexpr double LUMENS_PER_WATT = 683.0;

        // The factor from a light's intensity to the renderer's photometric units, in which
        // distances are world units. Relative intensities keep the file's scale. Watts convert as
        // Blender's glTF exporter converts them, so its FBX and glTF exports of a scene light it
        // alike: a point or spot light spreads its power over the sphere, and an area light,
        // which renders as a hemisphere spot, gets the on-axis intensity of a Lambertian emitter,
        // power / pi. Falloff in physical units runs in metres, so a file in other units divides
        // by meters_per_unit once per power of distance; attenuation terms the file states are
        // in its own units already.
        double unit_scale(const scene::Light &light, double meters_per_unit)
        {
            if (light.unit == scene::LightUnit::Relative)
            {
                return 1.0;
            }
            const bool distant = light.type == scene::LightType::Directional || light.type == scene::LightType::Ambient;
            double scale = 1.0;
            if (light.unit == scene::LightUnit::Watts)
            {
                if (distant)
                {
                    scale = LUMENS_PER_WATT;
                }
                else if (light.type == scene::LightType::Area)
                {
                    scale = LUMENS_PER_WATT / std::numbers::pi;
                }
                else
                {
                    scale = LUMENS_PER_WATT / (4.0 * std::numbers::pi);
                }
            }
            if (!distant && !light.attenuation.has_value() && meters_per_unit > 0.0)
            {
                scale /= std::pow(meters_per_unit, decay_power(light.decay));
            }
            return scale;
        }

        prep::WorldBounds world_bounds_of(const dbox &box)
        {
            prep::WorldBounds bounds;
            if (box.empty)
            {
                return bounds;
            }
            bounds.min = box.min;
            bounds.max = box.max;
            bounds.center = box.center();
            bounds.radius = box.radius();
            return bounds;
        }

        dvec3 translation(const dmat4 &m) noexcept
        {
            return { m.m[12], m.m[13], m.m[14] };
        }

        uint32_t material_of(const prep::PreparedPrimitive &primitive, uint32_t variant) noexcept
        {
            if (variant < primitive.variant_materials.size() && primitive.variant_materials[variant] != scene::NONE)
            {
                return primitive.variant_materials[variant];
            }
            return primitive.material;
        }

        // How a frame draws a primitive with some material.
        struct DrawState
        {
            DrawClass draw_class = DrawClass::Opaque;
            bool cull_back = false;
            CasterFaces casters = CasterFaces::Both;
        };

        DrawClass draw_class_of(scene::Topology topology, const prep::DrawTraits &material) noexcept
        {
            if (topology == scene::Topology::Points)
            {
                return DrawClass::Points;
            }
            if (topology == scene::Topology::Lines)
            {
                return DrawClass::Lines;
            }
            switch (material.alpha_class)
            {
            case prep::AlphaClass::Mask:
                return DrawClass::Mask;
            case prep::AlphaClass::Blend:
                return DrawClass::Blend;
            case prep::AlphaClass::Opaque:
                break;
            }
            return DrawClass::Opaque;
        }

        // Of a primitive that `draw_class` (draw_class_of) sorts.
        DrawState draw_state_of(
            DrawClass draw_class, prep::Closure closure, const prep::DrawTraits &material, const Look &look
        ) noexcept
        {
            DrawState state{ .draw_class = draw_class };
            if (draw_class == DrawClass::Points || draw_class == DrawClass::Lines)
            {
                return state;
            }
            // A volume's back faces are the far side of its medium, which its thickness stands
            // for, so no look shows them (KHR_materials_volume ignores doubleSided).
            state.cull_back = !material.double_sided && (look.back_faces == BackFaces::Culled || material.volume);
            // Inspection views never mix in lit glass: blend draws join the visibility raster, and
            // masked glass keeps its cutout there.
            if (draw_class == DrawClass::Blend && look.inspect != Inspect::None)
            {
                const bool masked =
                    material.blend_mode == prep::BlendMode::Transmission && material.coverage == prep::AlphaClass::Mask;
                state.draw_class = masked ? DrawClass::Mask : DrawClass::Opaque;
            }
            // The mesh decides, not the material's double_sided, which exporters set on closed meshes too.
            if (material.diffuse_transmission && state.draw_class != DrawClass::Blend && closure != prep::Closure::Open)
            {
                state.casters = closure == prep::Closure::InsideOut ? CasterFaces::Fronts : CasterFaces::Backs;
            }
            return state;
        }

        // What of a material the shadow maps show of a cutout.
        bool same_cutout(const prep::Material &a, const prep::Material &b)
        {
            const prep::TextureSlot *p = prep::opacity_slot(a);
            const prep::TextureSlot *q = prep::opacity_slot(b);
            return a.alpha_cutoff == b.alpha_cutoff && a.base_color.w == b.base_color.w &&
                   (p == nullptr) == (q == nullptr) && (p == nullptr || *p == *q);
        }

        // The defaults for a material that the scene does not have.
        prep::DrawTraits traits_in(const FrameDesc &frame, std::span<const prep::Material> materials, uint32_t index)
        {
            return index < materials.size() ? prep::draw_traits(material_in(frame, materials, index))
                                            : prep::DrawTraits{};
        }

        // What a frame holds that pipelines depend on, apart from what they take from each draw.
        constexpr uint32_t GLASS = 1U << 0U;
        constexpr uint32_t SURFACES = 1U << 1U;
        constexpr uint32_t IMPOSTORS = 1U << 2U;
        constexpr uint32_t SHADOW_MAPS = 1U << 3U;

        uint32_t content_of(DrawClass draw_class) noexcept
        {
            switch (draw_class)
            {
            case DrawClass::Blend:
                return GLASS;
            case DrawClass::Points:
            case DrawClass::Lines:
                return IMPOSTORS;
            case DrawClass::Opaque:
            case DrawClass::Mask:
                break;
            }
            return SURFACES;
        }

        // Sets of contents, bit c for the content c. The result has each of `contents` with each of
        // `states` added.
        uint32_t joined(uint32_t contents, uint32_t states) noexcept
        {
            uint32_t out = 0;
            for (uint32_t rest = states; rest != 0; rest &= rest - 1)
            {
                const auto state = static_cast<uint32_t>(std::countr_zero(rest));
                for (uint32_t from = contents; from != 0; from &= from - 1)
                {
                    out |= 1U << (static_cast<uint32_t>(std::countr_zero(from)) | state);
                }
            }
            return out;
        }

        bool casts_shadows(const scene::Light &light) noexcept
        {
            return light.casts_shadows && light.type != scene::LightType::Ambient;
        }

        // Whether the environment's derived light, which stands in for a file's casting lights, does.
        bool casts_shadows(std::span<const prep::Environment> environments, uint32_t chosen) noexcept
        {
            if (chosen >= environments.size())
            {
                return false;
            }
            const vec3 &color = environments[chosen].light_color;
            return (0.2126f * color.x) + (0.7152f * color.y) + (0.0722f * color.z) > 0.0f;
        }

        bool cuts_out(const prep::DrawTraits &material) noexcept
        {
            return material.alpha_class == prep::AlphaClass::Mask || material.coverage == prep::AlphaClass::Mask;
        }

        // Matches the draw order, then generation order: the order is total, so std::sort is
        // deterministic without the buffer std::stable_sort allocates.
        template <class Item> auto sort_key(const Item &item)
        {
            return std::tie(
                item.draw_class, item.mesh, item.primitive, item.material, item.flip, item.deformed, item.sequence
            );
        }

        template <class Item> bool same_draw(const Item &a, const Item &b) noexcept
        {
            return a.draw_class == b.draw_class && a.mesh == b.mesh && a.primitive == b.primitive &&
                   a.material == b.material && a.flip == b.flip && a.deformed == b.deformed;
        }

        bool same_matrices(const std::vector<dmat4> &a, const std::vector<dmat4> &b) noexcept
        {
            return std::ranges::equal(a, b, [](const dmat4 &x, const dmat4 &y) { return x.m == y.m; });
        }

        mat4 rotation_matrix(const std::array<dvec3, 3> &axes) noexcept
        {
            mat4 m;
            for (size_t c = 0; c < 3; ++c)
            {
                m.m[c][0] = static_cast<float>(axes[c].x);
                m.m[c][1] = static_cast<float>(axes[c].y);
                m.m[c][2] = static_cast<float>(axes[c].z);
            }
            m.m[3][3] = 1.0f;
            return m;
        }

        mat4 transposed(const mat4 &a) noexcept
        {
            mat4 m;
            for (size_t c = 0; c < 4; ++c)
            {
                for (size_t r = 0; r < 4; ++r)
                {
                    m.m[c][r] = a.m[r][c];
                }
            }
            return m;
        }

        double viewport_aspect(const FrameInput &input) noexcept
        {
            if (input.aspect > 0.0)
            {
                return input.aspect;
            }
            if (input.output_width == 0 || input.output_height == 0)
            {
                return 1.0;
            }
            return static_cast<double>(input.output_width) / static_cast<double>(input.output_height);
        }
    } // namespace

    Runtime::Runtime(const prep::PreparedScene &scene, platform::ThreadPool *pool)
        : m_scene(&scene), m_pool(pool), m_animator(scene.metadata, scene.meshes)
    {
    }

    void Runtime::start()
    {
        const scene::Scene &meta = m_scene->metadata;
        m_hierarchy = detail::build_hierarchy(meta);
        m_local = m_hierarchy.local;
        find_deformed();
        m_camera_nodes.assign(meta.cameras.size(), scene::NONE);
        for (size_t i = 0; i < meta.nodes.size(); ++i)
        {
            const uint32_t camera = meta.nodes[i].camera;
            if (camera < m_camera_nodes.size() && m_camera_nodes[camera] == scene::NONE)
            {
                m_camera_nodes[camera] = static_cast<uint32_t>(i);
            }
        }
        const size_t groups = m_hierarchy.groups.size();
        m_group_centers.resize(groups);
        m_group_radii.resize(groups);
        m_group_origins.resize(groups);
        m_levels.assign(groups, scene::NONE);
        if (std::ranges::any_of(meta.lights, [](const scene::Light &l) { return l.type == scene::LightType::Area; }))
        {
            m_notes.emplace_back("area lights are drawn as spot lights with a 90 degree cone");
        }
        if (std::ranges::any_of(
                m_skins, [&](const SkinState &s) { return meta.skins[s.skin].method == scene::SkinningMethod::Blended; }
            ))
        {
            m_notes.emplace_back("blended skins are skinned linearly: preparation does not keep skin:dq_weight");
        }
    }

    // Every primitive that deforms gets an entry: those with morph targets, and those with
    // joint sets under a skinned node. A skinned node's primitives without joint sets and
    // targets draw through the node's world transform, which is where scene.h places them.
    void Runtime::find_deformed()
    {
        const scene::Scene &meta = m_scene->metadata;
        m_skin_of.assign(meta.nodes.size(), scene::NONE);
        m_entry_first.assign(meta.nodes.size(), scene::NONE);
        for (size_t n = 0; n < meta.nodes.size(); ++n)
        {
            const scene::Node &node = meta.nodes[n];
            if (node.mesh >= m_scene->meshes.size())
            {
                continue;
            }
            const std::vector<prep::PreparedPrimitive> &primitives = m_scene->meshes[node.mesh].primitives;
            const auto index = static_cast<uint32_t>(n);
            const bool any_skinned = std::ranges::any_of(
                primitives, [&](const prep::PreparedPrimitive &p) { return detail::skinned(meta, node, p); }
            );
            if (any_skinned)
            {
                m_skin_of[n] = static_cast<uint32_t>(m_skins.size());
                SkinState state;
                state.node = index;
                state.skin = node.skin;
                state.method = detail::skinning_method(meta.skins[node.skin]);
                m_skins.push_back(std::move(state));
            }
            for (size_t p = 0; p < primitives.size(); ++p)
            {
                const prep::PreparedPrimitive &primitive = primitives[p];
                if (primitive.vertex_count == 0 || !deformable(primitive))
                {
                    continue;
                }
                const bool skin = detail::skinned(meta, node, primitive);
                if (!skin && primitive.targets.empty())
                {
                    continue;
                }
                if (m_entry_first[n] == scene::NONE)
                {
                    m_entry_first[n] = static_cast<uint32_t>(m_entries.size());
                }
                Entry entry;
                entry.node = index;
                entry.mesh = node.mesh;
                entry.primitive = static_cast<uint32_t>(p);
                entry.skin = skin ? m_skin_of[n] : scene::NONE;
                m_entries.push_back(entry);
            }
        }
    }

    // The rest pose's world transforms and bounds for the up axis.
    void Runtime::place_rest(scene::Axis up)
    {
        m_up = detail::up_rotation(up);
        detail::compute_worlds(m_hierarchy, m_hierarchy.local, m_up, m_world);
        detail::RestShapes rest(*m_scene, m_pool);
        dbox box;
        detail::add_drawn_bounds(
            *m_scene, m_hierarchy, m_world, m_hierarchy.roots, m_hierarchy.ever_visible, m_stack, box, &rest
        );
        m_bounds = world_bounds_of(box);
    }

    // Poses the nodes for the input's animation and time. Returns whether any world transform
    // changed; skins are posed again when one did.
    bool Runtime::pose_nodes(const FrameInput &input, bool up_changed)
    {
        const bool sampled = m_animator.update(input.animation, input.time, m_hierarchy.local, m_local);
        bool moved = up_changed;
        if (up_changed || sampled)
        {
            std::swap(m_world, m_previous_world);
            detail::compute_worlds(m_hierarchy, m_local, m_up, m_world);
            moved = up_changed || !same_matrices(m_world, m_previous_world);
        }
        const scene::Scene &meta = m_scene->metadata;
        for (SkinState &state : m_skins)
        {
            state.changed =
                moved && detail::pose_skin(meta.skins[state.skin], m_world, state.node, state.method, state.pose);
        }
        return moved;
    }

    // The LOD groups' spheres and owner origins follow animated nodes.
    void Runtime::place_groups()
    {
        for (size_t g = 0; g < m_hierarchy.groups.size(); ++g)
        {
            const uint32_t owner = m_hierarchy.groups[g].owner;
            const std::vector<uint32_t> &levels = m_hierarchy.groups[g].lod->levels;
            m_group_origins[g] = translation(m_world[owner]);
            dbox group;
            if (!levels.empty())
            {
                detail::add_drawn_bounds(
                    *m_scene, m_hierarchy, m_world, std::span(levels).first(1), visible(), m_stack, group
                );
            }
            m_group_centers[g] = group.empty ? m_group_origins[g] : group.center();
            m_group_radii[g] = group.radius();
        }
    }

    Runtime::Eye Runtime::eye_for(const FrameInput &input) const
    {
        Eye eye;
        const scene::Scene &meta = m_scene->metadata;
        const uint32_t index = input.scene_camera;
        if (index < meta.cameras.size() && m_camera_nodes[index] != scene::NONE)
        {
            // The node's scale moves and turns the camera but does not scale it (scene.h,
            // Camera), so the axes are orthonormalized: back from +Z, up from +Y.
            const scene::Camera &camera = m_animator.cameras()[index];
            const dmat4 &world = m_world[m_camera_nodes[index]];
            dvec3 back = normalize(dvec3{ world.m[8], world.m[9], world.m[10] });
            const dvec3 y{ world.m[4], world.m[5], world.m[6] };
            dvec3 up = normalize(y - (back * dot(y, back)));
            if (dot(back, back) == 0.0 || dot(up, up) == 0.0)
            {
                back = { 0.0, 0.0, 1.0 };
                up = { 0.0, 1.0, 0.0 };
            }
            eye.position = translation(world);
            eye.axes = { cross(up, back), up, back };
            eye.projection = camera.projection;
            eye.yfov = camera.yfov;
            eye.ymag = camera.ymag;
            // glTF allows a zero znear, which a reverse-Z perspective cannot use.
            const bool usable =
                std::isfinite(camera.znear) &&
                (camera.projection == scene::Projection::Orthographic ? camera.znear >= 0.0 : camera.znear > 0.0);
            eye.znear = usable ? camera.znear : input.camera.znear;
            eye.zfar = std::isfinite(camera.zfar) && camera.zfar > eye.znear ? camera.zfar : INF;
        }
        else
        {
            const dquat q = normalize(input.camera.orientation);
            eye.position = input.camera.position;
            eye.axes = { rotate(q, { 1.0, 0.0, 0.0 }), rotate(q, { 0.0, 1.0, 0.0 }), rotate(q, { 0.0, 0.0, 1.0 }) };
            eye.projection = input.camera.projection;
            eye.yfov = input.camera.yfov;
            eye.ymag = input.camera.ymag;
            eye.znear = input.camera.znear;
            eye.zfar = INF;
        }

        // An orthographic view without a far plane keeps the whole scene, in front of the eye
        // and behind it, since the eye's position along the view axis changes nothing else.
        if (eye.projection == scene::Projection::Orthographic && !std::isfinite(eye.zfar))
        {
            double extent = length(eye.position - m_bounds.center) + m_bounds.radius;
            extent = extent > 0.0 ? extent : 1.0;
            if (index < meta.cameras.size() && m_camera_nodes[index] != scene::NONE)
            {
                eye.zfar = eye.znear + (2.0 * extent);
            }
            else
            {
                eye.znear = -extent;
                eye.zfar = extent;
            }
        }
        return eye;
    }

    void Runtime::fill_view(const FrameInput &input, const Eye &eye, View &view)
    {
        const auto aspect = static_cast<float>(viewport_aspect(input));
        const auto znear = static_cast<float>(eye.znear);
        view.view = transposed(rotation_matrix(eye.axes));
        view.inverse_view = rotation_matrix(eye.axes);
        if (eye.projection == scene::Projection::Orthographic)
        {
            view.projection =
                orthographic_reverse_z(static_cast<float>(eye.ymag), aspect, znear, static_cast<float>(eye.zfar));
        }
        else if (!std::isfinite(eye.zfar))
        {
            view.projection = perspective_reverse_z(static_cast<float>(eye.yfov), aspect, znear);
        }
        else
        {
            view.projection =
                perspective_reverse_z(static_cast<float>(eye.yfov), aspect, znear, static_cast<float>(eye.zfar));
        }
        view.inverse_projection = inverse(view.projection).value_or(mat4::identity());
        view.eye = eye.position;
        view.projection_kind = eye.projection;
        view.znear = znear;
        view.supersample = std::max(input.supersample, 1u);
        view.output_width = input.output_width;
        view.output_height = input.output_height;
        view.render_width = input.output_width * view.supersample;
        view.render_height = input.output_height * view.supersample;
    }

    // scene.h, LodMetric: distance from the eye to the owner's world origin, or the fraction of
    // the viewport the group's bounding sphere covers. The sphere is measured as if it sat on
    // the view axis at its distance, so turning the camera never switches a level.
    bool Runtime::select_levels(const Eye &eye, double aspect)
    {
        bool changed = false;
        for (size_t g = 0; g < m_hierarchy.groups.size(); ++g)
        {
            const scene::LodGroup &lod = *m_hierarchy.groups[g].lod;
            const bool by_distance = lod.metric == scene::LodMetric::Distance;
            double value = 0.0;
            if (by_distance)
            {
                value = length(m_group_origins[g] - eye.position);
            }
            else
            {
                const double r = m_group_radii[g];
                const double d = length(m_group_centers[g] - eye.position);
                // Areas in the image plane at distance 1 for perspective, in world units for
                // orthographic. The perspective silhouette's radius there is tan(asin(r / d)),
                // and the viewport's half height tan(yfov / 2).
                double covered = std::numbers::pi * r * r;
                double viewport = 4.0 * aspect * eye.ymag * eye.ymag;
                if (eye.projection == scene::Projection::Perspective)
                {
                    const double h = std::tan(eye.yfov * 0.5);
                    covered = d > r ? std::numbers::pi * (r * r) / ((d * d) - (r * r)) : 0.0;
                    viewport = d > r ? 4.0 * aspect * h * h : 0.0;
                }
                // The eye inside the sphere, or an empty viewport, counts as full coverage.
                value = viewport > 0.0 ? std::min(1.0, covered / viewport) : 1.0;
            }
            const auto past = [&](double threshold) { return by_distance ? value > threshold : value < threshold; };

            uint32_t level = scene::NONE;
            // Validation rejects an infinite cull, so finite means stated.
            if (!lod.levels.empty() && !(std::isfinite(lod.cull) && past(lod.cull)))
            {
                level = 0;
                while (level < lod.thresholds.size() && level + 1 < lod.levels.size() && past(lod.thresholds[level]))
                {
                    ++level;
                }
            }
            changed = changed || level != m_levels[g];
            m_levels[g] = level;
        }
        return changed;
    }

    Runtime::Placement Runtime::placement_of(const Item &item, bool &flip) const
    {
        Placement placement;
        // Skinned streams are in world orientation relative to the skin's anchor.
        if (item.deformed != scene::NONE && m_entries[item.deformed].skin != scene::NONE)
        {
            const detail::SkinPose &pose = m_skins[m_entries[item.deformed].skin].pose;
            placement.linear = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f };
            placement.translation = pose.anchor;
            flip = pose.flip;
            return placement;
        }
        const dmat4 model = detail::model_matrix(*m_scene, m_world, item.node, item.instance);
        for (size_t r = 0; r < 3; ++r)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                placement.linear[(r * 3) + c] = static_cast<float>(model.m[(c * 4) + r]);
            }
        }
        placement.translation = translation(model);
        flip = determinant3(model) < 0.0;
        return placement;
    }

    // Converts what the animator gives. Before the draws are built, which go by the result.
    Runtime::MaterialChanges Runtime::fill_materials(FrameDesc &out, bool all, bool keep_changes)
    {
        const std::vector<prep::AnimatedMaterial> &animated = m_scene->animated_materials;
        all = all || out.materials.size() != animated.size();
        MaterialChanges changes;
        if (!all && !m_animator.materials_changed())
        {
            for (MaterialValues &material : out.materials)
            {
                material.changed = keep_changes && material.changed;
            }
            return changes;
        }
        out.materials.resize(animated.size());
        for (size_t i = 0; i < animated.size(); ++i)
        {
            const uint32_t index = animated[i].material;
            m_converted.material = index;
            m_converted.values = prep::convert_animated(
                m_scene->metadata, animated[i], m_scene->materials[index].layer_mask, m_animator.material(index - 1),
                m_converted.layers
            );
            MaterialValues &last = out.materials[i];
            if (!all && m_converted.values == last.values && m_converted.layers == last.layers)
            {
                last.changed = keep_changes && last.changed;
                continue;
            }
            const prep::DrawTraits now = prep::draw_traits(m_converted.values);
            const prep::DrawTraits before = prep::draw_traits(last.values);
            changes.classes = changes.classes || all || now.alpha_class != before.alpha_class;
            changes.casters = changes.casters || all || now != before ||
                              (cuts_out(now) && !same_cutout(m_converted.values, last.values));
            m_converted.changed = true;
            std::swap(last, m_converted);
        }
        return changes;
    }

    void Runtime::build_draws(uint32_t variant, const FrameDesc &out)
    {
        const scene::Scene &meta = m_scene->metadata;
        const std::vector<prep::Material> &materials = m_scene->materials;
        m_items.clear();
        m_item_placements.clear();
        m_lights.clear();
        for (Entry &entry : m_entries)
        {
            entry.drawn = false;
        }

        const auto level_of = [this](uint32_t group) { return m_levels[group]; };
        const auto add = [&](uint32_t index)
        {
            const scene::Node &node = meta.nodes[index];
            if (node.light < meta.lights.size())
            {
                const dmat4 &world = m_world[index];
                m_lights.push_back({ index, node.light, translation(world),
                                     normalize(transform_direction(world, { 0.0, 0.0, -1.0 })) });
            }
            if (node.mesh >= m_scene->meshes.size())
            {
                return;
            }
            const bool many = detail::instanced(node);
            const size_t count = many ? node.instances.size() : 1;
            const std::vector<prep::PreparedPrimitive> &primitives = m_scene->meshes[node.mesh].primitives;
            for (size_t j = 0; j < count; ++j)
            {
                uint32_t entry = m_entry_first[index];
                for (size_t p = 0; p < primitives.size(); ++p)
                {
                    const prep::PreparedPrimitive &primitive = primitives[p];
                    const bool deformed =
                        entry < m_entries.size() && m_entries[entry].node == index && m_entries[entry].primitive == p;
                    if (primitive.vertex_count == 0)
                    {
                        continue;
                    }
                    const uint32_t material = material_of(primitive, variant);
                    Item item;
                    item.draw_class = draw_class_of(primitive.topology, traits_in(out, materials, material));
                    item.mesh = node.mesh;
                    item.primitive = static_cast<uint32_t>(p);
                    item.material = material;
                    item.node = index;
                    item.instance = many ? static_cast<uint32_t>(j) : scene::NONE;
                    item.deformed = deformed ? entry : scene::NONE;
                    item.sequence = static_cast<uint32_t>(m_items.size());
                    m_item_placements.push_back(placement_of(item, item.flip));
                    m_items.push_back(item);
                    if (deformed)
                    {
                        m_entries[entry++].drawn = true;
                    }
                }
            }
        };
        detail::walk(meta, m_hierarchy, m_hierarchy.roots, visible(), m_stack, level_of, add);

        std::ranges::sort(m_items, [](const Item &a, const Item &b) { return sort_key(a) < sort_key(b); });
        m_draws.clear();
        m_placements.resize(m_items.size());
        m_instance_nodes.resize(m_items.size());
        for (size_t i = 0; i < m_items.size(); ++i)
        {
            const Item &item = m_items[i];
            if (i == 0 || !same_draw(m_items[i - 1], item))
            {
                Draw draw;
                draw.mesh = item.mesh;
                draw.primitive = item.primitive;
                draw.material = item.material;
                draw.first_instance = static_cast<uint32_t>(i);
                draw.deformed = item.deformed;
                draw.draw_class = item.draw_class;
                draw.flip_winding = item.flip;
                m_draws.push_back(draw);
            }
            m_draws.back().instance_count++;
            m_placements[i] = m_item_placements[item.sequence];
            m_instance_nodes[i] = item.node;
        }
        for (Entry &entry : m_entries)
        {
            entry.valid = entry.valid && entry.drawn;
        }
    }

    // Placements again after nodes moved. Returns false when a determinant sign changed, which
    // moves instances between draws: the draw list must be built again.
    bool Runtime::place_items()
    {
        for (size_t i = 0; i < m_items.size(); ++i)
        {
            bool flip = false;
            m_placements[i] = placement_of(m_items[i], flip);
            if (flip != m_items[i].flip)
            {
                return false;
            }
        }
        return true;
    }

    void Runtime::place_lights()
    {
        for (LightNode &light : m_lights)
        {
            const dmat4 &world = m_world[light.node];
            light.position = translation(world);
            light.direction = normalize(transform_direction(world, { 0.0, 0.0, -1.0 }));
        }
    }

    // Valid after pose computed new world transforms.
    bool Runtime::lights_moved() const
    {
        return std::ranges::any_of(
            m_lights, [&](const LightNode &light) { return m_world[light.node].m != m_previous_world[light.node].m; }
        );
    }

    // Recomputes the drawn entries whose inputs changed: the node's morph weights, its skin's
    // joint matrices, or the entry was not drawn last frame. Returns whether any did.
    bool Runtime::deform_entries(FrameDesc &out, bool keep_changes)
    {
        if (out.deformed.size() != m_entries.size())
        {
            out.deformed.resize(m_entries.size());
            for (Entry &entry : m_entries)
            {
                entry.valid = false;
            }
        }
        bool any = false;
        for (size_t e = 0; e < m_entries.size(); ++e)
        {
            Entry &entry = m_entries[e];
            Deformed &streams = out.deformed[e];
            const prep::PreparedMesh &mesh = m_scene->meshes[entry.mesh];
            const prep::PreparedPrimitive &primitive = mesh.primitives[entry.primitive];
            const bool stale = !entry.valid || (entry.skin != scene::NONE && m_skins[entry.skin].changed) ||
                               (!primitive.targets.empty() && m_animator.weights_changed(entry.node));
            const bool deforms = entry.drawn && stale;
            streams.changed = deforms || (keep_changes && streams.changed);
            if (!deforms)
            {
                continue;
            }
            m_terms.clear();
            const std::span<const float> weights = m_animator.weights(entry.node);
            for (size_t t = 0; t < std::min(weights.size(), primitive.targets.size()); ++t)
            {
                detail::add_morph_terms(primitive.targets[t], weights[t], m_terms);
            }
            detail::DeformSource source;
            source.primitive = &primitive;
            source.terms = m_terms;
            source.origin = mesh.origin;
            source.skin = entry.skin != scene::NONE ? &m_skins[entry.skin].pose : nullptr;
            detail::deform(source, streams, m_pool);
            const dvec3 offset = source.skin != nullptr ? source.skin->anchor : dvec3{};
            entry.box = {};
            for (const vec3 &p : streams.positions)
            {
                entry.box.extend(to_dvec3(p) + offset);
            }
            entry.valid = true;
            any = true;
        }
        return any;
    }

    // Animation can carry geometry out of the rest box, and a shadow map fitted to the rest box
    // would cut off what left it. The center and radius stay the rest pose's, so the shadow
    // anchor does not move, and a scene at rest gets the rest bounds.
    void Runtime::fit_posed_bounds()
    {
        dbox box{ m_bounds.min, m_bounds.max, false };
        for (const Item &item : m_items)
        {
            if (item.deformed != scene::NONE && m_entries[item.deformed].skin != scene::NONE)
            {
                box.merge(m_entries[item.deformed].box);
                continue;
            }
            const prep::Bounds &stored = m_scene->meshes[item.mesh].primitives[item.primitive].bounds;
            const dbox local = item.deformed != scene::NONE ? m_entries[item.deformed].box
                                                            : dbox{ to_dvec3(stored.min), to_dvec3(stored.max), false };
            box.merge(transformed(local, detail::model_matrix(*m_scene, m_world, item.node, item.instance)));
        }
        m_posed_bounds = m_bounds;
        m_posed_bounds.min = box.min;
        m_posed_bounds.max = box.max;
    }

    void Runtime::fill_draws(const FrameInput &input, const dvec3 &eye, FrameDesc &out) const
    {
        const Look &look = input.look;
        out.draws.assign(m_draws.begin(), m_draws.end());
        for (Draw &draw : out.draws)
        {
            const DrawState state = draw_state_of(
                draw.draw_class, m_scene->meshes[draw.mesh].primitives[draw.primitive].closure,
                traits_in(out, m_scene->materials, draw.material), look
            );
            draw.draw_class = state.draw_class;
            draw.cull_back = state.cull_back;
            draw.casters = state.casters;
            draw.point_shape = look.point_shape;
            draw.size = draw.draw_class == DrawClass::Points  ? look.point_size
                        : draw.draw_class == DrawClass::Lines ? look.line_width
                                                              : 1.0f;
        }

        // Subtracting the eye in double keeps float precision near the eye for a scene far from
        // the origin.
        out.instances.resize(m_placements.size());
        for (size_t i = 0; i < m_placements.size(); ++i)
        {
            const Placement &p = m_placements[i];
            const std::array<float, 3> t = { static_cast<float>(p.translation.x - eye.x),
                                             static_cast<float>(p.translation.y - eye.y),
                                             static_cast<float>(p.translation.z - eye.z) };
            for (size_t r = 0; r < 3; ++r)
            {
                out.instances[i].rows[r] = { p.linear[r * 3], p.linear[(r * 3) + 1], p.linear[(r * 3) + 2], t[r] };
            }
        }
        out.instance_nodes.assign(m_instance_nodes.begin(), m_instance_nodes.end());
    }

    void Runtime::fill_lights(const FrameInput &input, const Eye &eye, FrameDesc &out) const
    {
        const scene::Scene &meta = m_scene->metadata;
        out.lights.clear();
        if (input.scene_lights)
        {
            for (const LightNode &node : m_lights)
            {
                const scene::Light &source = m_animator.lights()[node.light];
                Light light;
                // A file in very small units can scale past float; the cap keeps a zero channel 0.
                const double intensity =
                    static_cast<double>(source.intensity) * unit_scale(source, meta.source.meters_per_unit);
                light.radiance =
                    source.color *
                    static_cast<float>(std::min(intensity, static_cast<double>(std::numeric_limits<float>::max())));
                light.position = to_vec3(node.position - eye.position);
                light.direction = to_vec3(node.direction);
                light.range = source.range;
                light.decay = source.decay;
                light.has_attenuation = source.attenuation.has_value();
                light.attenuation = source.attenuation.value_or(vec3{ 1.0f, 0.0f, 0.0f });
                switch (source.type)
                {
                case scene::LightType::Directional:
                    light.type = LightType::Directional;
                    break;
                case scene::LightType::Point:
                    light.type = LightType::Point;
                    break;
                case scene::LightType::Spot:
                    light.type = LightType::Spot;
                    light.inner_cone = source.inner_cone;
                    light.outer_cone = source.outer_cone;
                    break;
                case scene::LightType::Area:
                    // Area lights are not modeled: a point at the center lights only its front
                    // hemisphere.
                    light.type = LightType::Spot;
                    light.inner_cone = 0.0f;
                    light.outer_cone = std::numbers::pi_v<float> * 0.5f;
                    break;
                case scene::LightType::Ambient:
                    light.type = LightType::Ambient;
                    break;
                }
                out.lights.push_back(light);
            }
        }
        if (input.headlight)
        {
            Light headlight;
            headlight.type = LightType::Directional;
            headlight.direction = to_vec3(-eye.axes[2]);
            headlight.range = std::numeric_limits<float>::infinity();
            out.lights.push_back(headlight);
        }
    }

    // One note when more file lights cast than get a map, whether or not shadows are on now.
    void Runtime::note_casters()
    {
        const scene::Scene &meta = m_scene->metadata;
        const auto casting = static_cast<size_t>(std::ranges::count_if(
            m_lights, [&](const LightNode &node) { return casts_shadows(meta.lights[node.light]); }
        ));
        if (casting > MAX_SHADOW_CASTERS)
        {
            m_notes.push_back(
                std::to_string(casting) + " lights cast shadows; the " + std::to_string(MAX_SHADOW_CASTERS) +
                " brightest at the scene's center do"
            );
        }
    }

    // Placed from world positions in double less the anchor, so the maps do not change while only
    // the camera moves.
    void Runtime::fill_shadows(const FrameInput &input, const dmat4 &environment_rotation, FrameDesc &out)
    {
        out.shadow_maps.clear();
        out.derived_light = false;
        if (!input.look.shadows)
        {
            return;
        }
        const scene::Scene &meta = m_scene->metadata;
        m_shadow_lights.clear();
        m_casters.clear();
        if (input.scene_lights)
        {
            for (size_t i = 0; i < m_lights.size(); ++i)
            {
                const LightNode &node = m_lights[i];
                const Light &light = out.lights[i];
                m_shadow_lights.push_back({ light.type, node.position - m_bounds.center, node.direction,
                                            static_cast<double>(light.outer_cone) });
                if (casts_shadows(meta.lights[node.light]))
                {
                    m_casters.push_back(static_cast<uint32_t>(i));
                }
            }
        }
        const bool lifted =
            std::ranges::any_of(out.draws, [](const Draw &draw) { return draw.casters != CasterFaces::Both; });
        rank_casters(std::span(out.lights).first(m_shadow_lights.size()), m_shadow_lights, m_casters);
        const size_t kept = std::min<size_t>(m_casters.size(), MAX_SHADOW_CASTERS);
        for (size_t c = 0; c < kept; ++c)
        {
            const uint32_t index = m_casters[c];
            ShadowMap map = fit_shadow_map(m_shadow_lights[index], m_posed_bounds, lifted);
            map.light = index;
            out.lights[index].shadow_map = static_cast<uint32_t>(out.shadow_maps.size());
            out.shadow_maps.push_back(map);
        }
        if (kept > 0)
        {
            return;
        }

        const std::vector<prep::Environment> &environments = m_scene->environments;
        const uint32_t chosen = input.look.environment;
        if (!casts_shadows(environments, chosen))
        {
            return;
        }
        // light_direction points toward the light, which travels the other way.
        const vec3 &toward = environments[chosen].light_direction;
        const dvec3 travel = -normalize(transform_direction(
            environment_rotation,
            { static_cast<double>(toward.x), static_cast<double>(toward.y), static_cast<double>(toward.z) }
        ));
        out.shadow_maps.push_back(fit_shadow_map({ LightType::Directional, {}, travel, 0.0 }, m_posed_bounds, lifted));
        out.derived_light = true;
    }

    void Runtime::fill_ground(const FrameInput &input, const dvec3 &eye, FrameDesc &out) const
    {
        GroundPlane &ground = out.ground;
        ground.on = input.look.ground;
        // Below the bounds, or a floor at the model's lowest point would share the plane's depth. A
        // third of the gap already separates the two depths, zoomed in or out, on every backend.
        const double gap = 5e-4 * m_bounds.radius;
        const dvec3 center{ m_bounds.center.x, m_bounds.min.y - gap, m_bounds.center.z };
        ground.center = to_vec3(center - eye);
        ground.half_extent = static_cast<float>(4.0 * m_bounds.radius);
    }

    void Runtime::fill(const FrameInput &input, FrameDesc &out, bool keep_changes)
    {
        const bool fresh = !m_started;
        if (fresh)
        {
            start();
        }
        const FrameInput &previous = m_previous;
        const bool up_changed = fresh || input.up != previous.up;
        const bool variant_changed = fresh || input.variant != previous.variant;
        if (up_changed)
        {
            place_rest(input.up);
        }
        const bool moved = pose_nodes(input, up_changed);
        const bool visible_changed = m_animator.visible_changed();
        if (moved || visible_changed)
        {
            place_groups();
        }

        const MaterialChanges materials = fill_materials(out, fresh, keep_changes);

        const Eye eye = eye_for(input);
        fill_view(input, eye, out.view);
        const bool levels_changed = select_levels(eye, viewport_aspect(input));
        bool rebuild = up_changed || variant_changed || levels_changed || visible_changed || materials.classes;
        if (!rebuild && moved && !place_items())
        {
            rebuild = true;
        }
        if (rebuild)
        {
            build_draws(input.variant, out);
        }
        else if (moved)
        {
            place_lights();
        }
        const bool lights_changed =
            up_changed || visible_changed || m_animator.lights_changed() || (moved && lights_moved());
        if (fresh)
        {
            note_casters();
        }
        fill_draws(input, eye.position, out);
        const bool deformed = deform_entries(out, keep_changes);
        fill_lights(input, eye, out);
        out.shadow_anchor = m_bounds.center;
        out.eye_from_anchor = to_vec3(eye.position - m_bounds.center);
        out.look = input.look;

        // The file's own environment rotation first, then --environment-rotation about +Y,
        // which is up after --up. A file's environments (every index after 0) belong to the
        // scene and turn with it under --up; environment 0 is the viewer's and does not.
        const std::vector<prep::Environment> &environments = m_scene->environments;
        const uint32_t chosen = input.look.environment;
        const dmat4 own = chosen < environments.size() ? to_dmat4(normalize(environments[chosen].rotation)) : dmat4{};
        const dmat4 up = chosen > 0 ? detail::up_rotation(input.up) : dmat4{};
        const dquat turn = from_axis_angle({ 0.0, 1.0, 0.0 }, static_cast<double>(input.look.environment_rotation));
        const dmat4 environment_rotation = to_dmat4(turn) * up * own;
        out.environment_rotation = to_mat4(environment_rotation);
        m_posed_stale = m_posed_stale || moved || deformed || rebuild;
        if (input.look.shadows && m_posed_stale)
        {
            fit_posed_bounds();
            m_posed_stale = false;
        }
        fill_shadows(input, environment_rotation, out);
        fill_ground(input, eye.position, out);
        out.scene_diameter = static_cast<float>(2.0 * m_bounds.radius);
        out.ao_radius = static_cast<float>(AO_RADIUS_SHARE * 2.0 * m_bounds.radius);

        Dirty dirty;
        dirty.geometry = fresh || levels_changed || visible_changed || deformed;
        dirty.transforms = moved;
        // An inspection view draws blend materials as opaque (fill_draws), which changes the casters.
        const bool inspecting_changed =
            (input.look.inspect != Inspect::None) != (previous.look.inspect != Inspect::None);
        dirty.caster_materials = variant_changed || inspecting_changed || materials.casters;
        dirty.lights = lights_changed || levels_changed || input.scene_lights != previous.scene_lights ||
                       input.headlight != previous.headlight;
        dirty.environment = fresh || (up_changed && chosen > 0) ||
                            input.look.environment != previous.look.environment ||
                            input.look.environment_rotation != previous.look.environment_rotation;
        dirty.up_axis = up_changed;
        out.dirty = keep_changes ? dirty | out.dirty : dirty;

        m_previous = input;
        m_started = true;
    }

    void Runtime::ahead(const FrameDesc &now, std::vector<FrameDesc> &out) const
    {
        out.clear();
        const std::vector<prep::AnimatedMaterial> &animated = m_scene->animated_materials;
        if (m_hierarchy.ever_visible == m_hierarchy.always_visible &&
            std::ranges::all_of(animated, [](const prep::AnimatedMaterial &m) { return m.traits.size() == 1; }))
        {
            return;
        }
        const scene::Scene &meta = m_scene->metadata;
        const bool maps = now.look.shadows;
        const bool derived = maps && casts_shadows(m_scene->environments, now.look.environment);
        uint32_t contents = 1U << (derived ? SHADOW_MAPS : 0U);
        std::vector<Draw> draws; // each that differs in what pipelines take from a draw

        std::vector<uint32_t> stack;
        const auto level_of = [this](uint32_t group) { return m_levels[group]; };
        std::vector<uint8_t> stays(meta.nodes.size(), 0);
        detail::walk(
            meta, m_hierarchy, m_hierarchy.roots, m_hierarchy.always_visible, stack, level_of,
            [&](uint32_t index) { stays[index] = 1; }
        );
        // The set of what a primitive with one of `traits` can be drawn as.
        const auto add_draws = [&](const Item &item, std::span<const prep::DrawTraits> traits)
        {
            const prep::PreparedPrimitive &primitive = m_scene->meshes[item.mesh].primitives[item.primitive];
            uint32_t states = 0;
            for (const prep::DrawTraits &material : traits)
            {
                const DrawState state =
                    draw_state_of(draw_class_of(primitive.topology, material), primitive.closure, material, now.look);
                states |= 1U << content_of(state.draw_class);
                const auto same = [&](const Draw &draw)
                {
                    return draw.draw_class == state.draw_class && draw.cull_back == state.cull_back &&
                           draw.casters == state.casters && draw.flip_winding == item.flip;
                };
                if (std::ranges::none_of(draws, same))
                {
                    draws.push_back({ .mesh = item.mesh,
                                      .primitive = item.primitive,
                                      .material = item.material,
                                      .instance_count = 1,
                                      .draw_class = state.draw_class,
                                      .cull_back = state.cull_back,
                                      .flip_winding = item.flip,
                                      .casters = state.casters,
                                      .point_shape = now.look.point_shape });
                }
            }
            return states;
        };
        const auto add = [&](uint32_t index)
        {
            const scene::Node &node = meta.nodes[index];
            const uint32_t hidden = stays[index] != 0 ? 0U : 1U; // the set of the empty content
            if (maps && m_previous.scene_lights && node.light < meta.lights.size() &&
                casts_shadows(meta.lights[node.light]))
            {
                contents = joined(contents, hidden | (1U << SHADOW_MAPS));
            }
            if (node.mesh >= m_scene->meshes.size())
            {
                return;
            }
            const bool many = detail::instanced(node);
            const size_t count = many ? node.instances.size() : 1;
            const std::vector<prep::PreparedPrimitive> &primitives = m_scene->meshes[node.mesh].primitives;
            uint32_t entry = m_entry_first[index];
            for (size_t p = 0; p < primitives.size(); ++p)
            {
                if (primitives[p].vertex_count == 0)
                {
                    continue;
                }
                const bool deformed =
                    entry < m_entries.size() && m_entries[entry].node == index && m_entries[entry].primitive == p;
                Item item;
                item.mesh = node.mesh;
                item.primitive = static_cast<uint32_t>(p);
                item.material = material_of(primitives[p], m_previous.variant);
                item.node = index;
                item.deformed = deformed ? entry++ : scene::NONE;
                const auto found =
                    std::ranges::lower_bound(animated, item.material, {}, &prep::AnimatedMaterial::material);
                const prep::DrawTraits own = traits_in(now, m_scene->materials, item.material);
                const std::span<const prep::DrawTraits> traits =
                    found != animated.end() && found->material == item.material ? std::span(found->traits)
                                                                                : std::span(&own, 1);
                std::array<bool, 2> added = {};
                uint32_t states = hidden;
                for (size_t j = 0; j < count && !(added[0] && added[1]); ++j)
                {
                    item.instance = many ? static_cast<uint32_t>(j) : scene::NONE;
                    static_cast<void>(placement_of(item, item.flip));
                    if (!added.at(item.flip ? 1 : 0))
                    {
                        added.at(item.flip ? 1 : 0) = true;
                        states |= add_draws(item, traits);
                    }
                }
                contents = joined(contents, states);
            }
        };
        detail::walk(meta, m_hierarchy, m_hierarchy.roots, m_hierarchy.ever_visible, stack, level_of, add);

        for (uint32_t rest = contents; rest != 0; rest &= rest - 1)
        {
            const auto content = static_cast<uint32_t>(std::countr_zero(rest));
            FrameDesc &frame = out.emplace_back();
            frame.view = now.view;
            frame.look = now.look;
            frame.ground = now.ground;
            frame.ao_radius = now.ao_radius;
            std::ranges::copy_if(
                draws, std::back_inserter(frame.draws),
                [&](const Draw &draw) { return (content_of(draw.draw_class) & content) != 0; }
            );
            if ((content & SHADOW_MAPS) != 0)
            {
                frame.shadow_maps.emplace_back();
            }
        }
    }

    prep::WorldBounds world_bounds(const prep::PreparedScene &scene, scene::Axis up)
    {
        const detail::Hierarchy hierarchy = detail::build_hierarchy(scene.metadata);
        std::vector<dmat4> world;
        detail::compute_worlds(hierarchy, hierarchy.local, detail::up_rotation(up), world);
        std::vector<uint32_t> stack;
        detail::RestShapes rest(scene, nullptr);
        dbox box;
        detail::add_drawn_bounds(scene, hierarchy, world, hierarchy.roots, hierarchy.ever_visible, stack, box, &rest);
        return world_bounds_of(box);
    }

    bool has_direct_light(const scene::Scene &scene)
    {
        const detail::Hierarchy hierarchy = detail::build_hierarchy(scene);
        std::vector<uint32_t> stack;
        bool found = false;
        detail::walk(
            scene, hierarchy, hierarchy.roots, hierarchy.visible, stack, [](uint32_t) { return 0u; },
            [&](uint32_t index)
            {
                const uint32_t light = scene.nodes[index].light;
                found = found || (light < scene.lights.size() && scene.lights[light].type != scene::LightType::Ambient);
            }
        );
        return found;
    }
} // namespace frame
