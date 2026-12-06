#include "src/import/formats/formats.h"

#include "src/import/context.h"
#include "src/import/formats/fbx_animation.h"
#include "src/import/formats/fbx_deformers.h"
#include "src/import/formats/fbx_geometry.h"
#include "src/import/formats/fbx_materials.h"
#include "src/import/formats/fbx_objects.h"
#include "src/import/formats/fbx_props.h"
#include "src/import/resources.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "ufbx.h"

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) ufbx public structs store fields in anonymous unions

namespace importer
{
    namespace
    {
        using ScenePtr = std::unique_ptr<ufbx_scene, void (*)(ufbx_scene *)>;
        using MeshPtr = std::unique_ptr<ufbx_mesh, void (*)(ufbx_mesh *)>;
        using LineCurvePtr = std::unique_ptr<ufbx_line_curve, void (*)(ufbx_line_curve *)>;

        std::string color_text(const ufbx_vec3 &color)
        {
            return fbx::number_text(color.x) + " " + fbx::number_text(color.y) + " " + fbx::number_text(color.z);
        }

        scene::Axis read_axis(ufbx_coordinate_axis axis) noexcept
        {
            switch (axis)
            {
            case UFBX_COORDINATE_AXIS_POSITIVE_X:
                return scene::Axis::PosX;
            case UFBX_COORDINATE_AXIS_NEGATIVE_X:
                return scene::Axis::NegX;
            case UFBX_COORDINATE_AXIS_POSITIVE_Y:
                return scene::Axis::PosY;
            case UFBX_COORDINATE_AXIS_NEGATIVE_Y:
                return scene::Axis::NegY;
            case UFBX_COORDINATE_AXIS_POSITIVE_Z:
                return scene::Axis::PosZ;
            case UFBX_COORDINATE_AXIS_NEGATIVE_Z:
                return scene::Axis::NegZ;
            case UFBX_COORDINATE_AXIS_UNKNOWN:
            case UFBX_COORDINATE_AXIS_FORCE_32BIT:
                return scene::Axis::Unknown;
            }
            return scene::Axis::Unknown;
        }

        bool known(scene::Axis axis) noexcept
        {
            return axis != scene::Axis::Unknown;
        }

        scene::dvec3 axis_vector(scene::Axis axis) noexcept
        {
            switch (axis)
            {
            case scene::Axis::PosX:
                return { 1.0, 0.0, 0.0 };
            case scene::Axis::NegX:
                return { -1.0, 0.0, 0.0 };
            case scene::Axis::PosY:
                return { 0.0, 1.0, 0.0 };
            case scene::Axis::NegY:
                return { 0.0, -1.0, 0.0 };
            case scene::Axis::PosZ:
                return { 0.0, 0.0, 1.0 };
            case scene::Axis::NegZ:
                return { 0.0, 0.0, -1.0 };
            case scene::Axis::Unknown:
                return {};
            }
            return {};
        }

        scene::Handedness read_handedness(ufbx_coordinate_axes axes) noexcept
        {
            const scene::Axis right = read_axis(axes.right);
            const scene::Axis up = read_axis(axes.up);
            const scene::Axis front = read_axis(axes.front);
            if (!known(right) || !known(up) || !known(front))
            {
                return scene::Handedness::Unknown;
            }
            const scene::dvec3 r = axis_vector(right);
            const scene::dvec3 u = axis_vector(up);
            const scene::dvec3 f = axis_vector(front);
            const scene::dvec3 normal{ (r.y * u.z) - (r.z * u.y), (r.z * u.x) - (r.x * u.z),
                                       (r.x * u.y) - (r.y * u.x) };
            const bool right_handed = normal.x == f.x && normal.y == f.y && normal.z == f.z;
            return right_handed ? scene::Handedness::Right : scene::Handedness::Left;
        }

        fbx::MaterialSlots material_slots(const ufbx_node &node)
        {
            fbx::MaterialSlots slots;
            slots.reserve(node.materials.count);
            for (size_t i = 0; i < node.materials.count; i++)
            {
                const ufbx_material *material = node.materials.data[i];
                slots.push_back(material != nullptr ? material->typed_id : scene::NONE);
            }
            return slots;
        }

        void note_tessellation_failure(const ufbx_node &node, const ufbx_error &error, ImportContext &ctx)
        {
            ctx.diagnostics.note(
                "node '" + fbx::text(node.name) + "': NURBS tessellation failed (" + fbx::text(error.description) +
                "), skipped"
            );
        }

        // Tessellation sums every control point of a span into each sample, so the samples
        // cannot say which point was not finite; this names it before tessellating.
        bool control_points_finite(
            const ufbx_vec4_list &points, const char *kind, const std::string &label, ImportContext &ctx
        )
        {
            for (size_t i = 0; i < points.count; i++)
            {
                const ufbx_vec4 &p = points.data[i];
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || !std::isfinite(p.w))
                {
                    ctx.fail(
                        std::string("FBX ") + kind + " " + label + " control point " + std::to_string(i) +
                        " is not finite"
                    );
                    return false;
                }
            }
            return true;
        }

        // A scene node holds one skin index, so a mesh with several skin deformers that bind
        // joints uses only the first, noted once per mesh.
        void read_node_skin(const ufbx_mesh &mesh, scene::Node &node, std::set<uint32_t> &noted, ImportContext &ctx)
        {
            const ufbx_skin_deformer *skin = fbx::bound_skin(mesh);
            if (skin == nullptr)
            {
                return;
            }
            node.skin = skin->typed_id;
            const auto binding = static_cast<size_t>(std::count_if(
                mesh.skin_deformers.data, mesh.skin_deformers.data + mesh.skin_deformers.count,
                [](const ufbx_skin_deformer *deformer) { return fbx::binds_joints(*deformer); }
            ));
            if (binding > 1 && noted.insert(mesh.element_id).second)
            {
                ctx.diagnostics.note(
                    "mesh '" + fbx::text(mesh.name) + "': " + std::to_string(binding) +
                    " skin deformers bind joints, only the first is used"
                );
            }
        }

        // ufbx folds pivots, offsets and pre- and post-rotations into a node's transform, so a
        // non-finite one would be reported as a component it was folded into. It also moves the
        // geometric transform to a helper child as that child's Lcl properties, and the scale
        // and geometric properties to a scale helper under their own names, leaving neutral
        // values on the node. A non-finite transform with no such property, as from overflow,
        // stays for validation.
        bool transform_properties_finite(const ufbx_scene &file, ImportContext &ctx)
        {
            struct Property
            {
                const char *read;
                const char *authored;
            };
            static constexpr std::array<Property, 12> kProperties = { {
                { "Lcl Translation", "Lcl Translation" },
                { "Lcl Rotation", "Lcl Rotation" },
                { "Lcl Scaling", "Lcl Scaling" },
                { "PreRotation", "PreRotation" },
                { "PostRotation", "PostRotation" },
                { "RotationOffset", "RotationOffset" },
                { "RotationPivot", "RotationPivot" },
                { "ScalingOffset", "ScalingOffset" },
                { "ScalingPivot", "ScalingPivot" },
                { "GeometricTranslation", "GeometricTranslation" },
                { "GeometricRotation", "GeometricRotation" },
                { "GeometricScaling", "GeometricScaling" },
            } };
            static constexpr std::array<Property, 3> kGeometryHelper = { {
                { "Lcl Translation", "GeometricTranslation" },
                { "Lcl Rotation", "GeometricRotation" },
                { "Lcl Scaling", "GeometricScaling" },
            } };
            for (const ufbx_node *node : file.nodes)
            {
                const ufbx_transform &local = node->local_transform;
                const std::array<ufbx_real, 10> values = {
                    local.translation.x, local.translation.y, local.translation.z, local.rotation.x, local.rotation.y,
                    local.rotation.z,    local.rotation.w,    local.scale.x,       local.scale.y,    local.scale.z
                };
                if (std::all_of(values.begin(), values.end(), [](ufbx_real v) { return std::isfinite(v); }))
                {
                    continue;
                }
                const ufbx_node &authored = fbx::authored_node(*node);
                const auto finite_in = [&](const ufbx_props &props, const auto &properties)
                {
                    for (const Property &property : properties)
                    {
                        const ufbx_prop *prop = ufbx_find_prop(&props, property.read);
                        if (prop != nullptr &&
                            !(std::isfinite(prop->value_vec3.x) && std::isfinite(prop->value_vec3.y) &&
                              std::isfinite(prop->value_vec3.z)))
                        {
                            ctx.fail(
                                "FBX node '" + fbx::text(authored.name) + "' " + property.authored + " is not finite"
                            );
                            return false;
                        }
                    }
                    return true;
                };
                const bool own = node->is_geometry_transform_helper ? finite_in(node->props, kGeometryHelper)
                                                                    : finite_in(node->props, kProperties);
                if (!own || (&authored != node && !finite_in(authored.props, kProperties)))
                {
                    return false;
                }
            }
            return true;
        }

        void read_nodes(const ufbx_scene &file, scene::Scene &out, ImportContext &ctx)
        {
            out.nodes.resize(file.nodes.count);
            for (size_t i = 0; i < file.nodes.count; i++)
            {
                const ufbx_node &node = *file.nodes.data[i];
                scene::Node &target = out.nodes[i];
                target.name = fbx::text(node.name);
                target.parent = node.parent != nullptr ? node.parent->typed_id : scene::NONE;
                target.children.reserve(node.children.count);
                for (size_t k = 0; k < node.children.count; k++)
                {
                    target.children.push_back(node.children.data[k]->typed_id);
                }
                const ufbx_transform &local = node.local_transform;
                target.local.trs.translation = { local.translation.x, local.translation.y, local.translation.z };
                target.local.trs.rotation = { local.rotation.x, local.rotation.y, local.rotation.z, local.rotation.w };
                target.local.trs.scale = { local.scale.x, local.scale.y, local.scale.z };
                // Visibility is a double, which ufbx reads as an integer, truncating a value
                // between 0 and 1 to hidden; only 0 hides.
                target.visible = ufbx_find_real(&node.props, "Visibility", 1.0) != 0.0;
                target.extras.properties = fbx::properties(node.props, true);

                if (node.all_attribs.count > 1)
                {
                    ctx.diagnostics.note(
                        "node '" + target.name + "': " + std::to_string(node.all_attribs.count) +
                        " attributes, only the first is loaded"
                    );
                }
            }

            // VisibilityInheritance 0 shows a node under a hidden parent, which Node::visible,
            // hiding the subtree, cannot express.
            for (size_t i = 0; i < file.nodes.count; i++)
            {
                if (!out.nodes[i].visible || ufbx_find_int(&file.nodes.data[i]->props, "VisibilityInheritance", 1) != 0)
                {
                    continue;
                }
                for (uint32_t parent = out.nodes[i].parent; parent != scene::NONE; parent = out.nodes[parent].parent)
                {
                    if (!out.nodes[parent].visible)
                    {
                        ctx.diagnostics.note(
                            "node '" + out.nodes[i].name +
                            "': does not inherit its parent's visibility, hidden with its hidden ancestor"
                        );
                        break;
                    }
                }
            }
        }

        // FBX materials belong to the node, so the same geometry with different material
        // lists becomes one scene mesh per list.
        using MeshKey = std::pair<uint32_t, fbx::MaterialSlots>;

        bool read_attachments(
            const ufbx_scene &file, scene::Scene &out, ImportContext &ctx, std::vector<const ufbx_mesh *> &mesh_sources
        )
        {
            std::map<MeshKey, uint32_t> meshes;
            std::set<uint32_t> multi_skin_noted;
            for (size_t i = 0; i < file.nodes.count; i++)
            {
                const ufbx_node &node = *file.nodes.data[i];
                const ufbx_element *attrib = node.attrib;
                if (attrib == nullptr)
                {
                    continue;
                }

                fbx::MaterialSlots slots;
                switch (node.attrib_type)
                {
                case UFBX_ELEMENT_MESH:
                    slots = material_slots(node);
                    read_node_skin(*node.mesh, out.nodes[i], multi_skin_noted, ctx);
                    break;
                case UFBX_ELEMENT_NURBS_SURFACE:
                {
                    const ufbx_nurbs_surface *surface = ufbx_as_nurbs_surface(attrib);
                    slots = material_slots(node);
                    if (node.materials.count == 0 && surface->material != nullptr)
                    {
                        slots.push_back(surface->material->typed_id);
                    }
                    break;
                }
                case UFBX_ELEMENT_LINE_CURVE:
                case UFBX_ELEMENT_NURBS_CURVE:
                    break;
                default:
                    continue;
                }

                MeshKey key{ attrib->element_id, slots };
                const auto found = meshes.find(key);
                if (found != meshes.end())
                {
                    out.nodes[i].mesh = found->second;
                    continue;
                }

                bool converted = false;
                scene::Mesh mesh;
                const fbx::GeometryName names = fbx::geometry_name(attrib->name, node);
                switch (node.attrib_type)
                {
                case UFBX_ELEMENT_MESH:
                    converted = fbx::read_mesh(*node.mesh, names, slots, ctx, mesh) &&
                                fbx::read_deformers(*node.mesh, ctx, mesh);
                    break;
                case UFBX_ELEMENT_LINE_CURVE:
                    converted = fbx::read_line_curve(*ufbx_as_line_curve(attrib), names, ctx, mesh);
                    break;
                case UFBX_ELEMENT_NURBS_CURVE:
                {
                    const ufbx_nurbs_curve &nurbs = *ufbx_as_nurbs_curve(attrib);
                    if (!control_points_finite(nurbs.control_points, "curve", names.label, ctx))
                    {
                        return false;
                    }
                    ufbx_error error{};
                    const LineCurvePtr curve(
                        ufbx_tessellate_nurbs_curve(&nurbs, nullptr, &error), ufbx_free_line_curve
                    );
                    if (curve == nullptr)
                    {
                        note_tessellation_failure(node, error, ctx);
                        meshes.emplace(std::move(key), scene::NONE);
                        continue;
                    }
                    converted = fbx::read_line_curve(*curve, names, ctx, mesh);
                    break;
                }
                case UFBX_ELEMENT_NURBS_SURFACE:
                {
                    const ufbx_nurbs_surface &nurbs = *ufbx_as_nurbs_surface(attrib);
                    if (!control_points_finite(nurbs.control_points, "surface", names.label, ctx))
                    {
                        return false;
                    }
                    ufbx_error error{};
                    const MeshPtr surface(ufbx_tessellate_nurbs_surface(&nurbs, nullptr, &error), ufbx_free_mesh);
                    if (surface == nullptr)
                    {
                        note_tessellation_failure(node, error, ctx);
                        meshes.emplace(std::move(key), scene::NONE);
                        continue;
                    }
                    converted = fbx::read_mesh(*surface, names, slots, ctx, mesh);
                    break;
                }
                default:
                    continue;
                }
                if (!converted)
                {
                    return false;
                }

                if (mesh.primitives.empty())
                {
                    meshes.emplace(std::move(key), scene::NONE);
                    continue;
                }
                const auto index = static_cast<uint32_t>(out.meshes.size());
                mesh_sources.push_back(node.attrib_type == UFBX_ELEMENT_MESH ? node.mesh : nullptr);
                out.meshes.push_back(std::move(mesh));
                meshes.emplace(std::move(key), index);
                out.nodes[i].mesh = index;
            }
            return true;
        }
    } // namespace

    bool load_fbx(ImportContext &ctx, scene::Scene &out)
    {
        std::vector<uint8_t> bytes;
        if (!read_file(ctx.path, bytes))
        {
            ctx.fail("cannot read " + ctx.path);
            return false;
        }

        ufbx_load_opts opts{};
        opts.file_format = UFBX_FILE_FORMAT_FBX;
        opts.target_axes = ufbx_axes_right_handed_y_up;
        // The axis conversion lands in the root node's transform, which is how the scene wants
        // a frame conversion expressed. target_unit_meters stays 0: units stay as authored and
        // SourceInfo::meters_per_unit records them.
        opts.space_conversion = UFBX_SPACE_CONVERSION_TRANSFORM_ROOT;
        // Only applies to left-handed files: mirror them into the right-handed frame.
        opts.handedness_conversion_axis = UFBX_MIRROR_AXIS_Z;
        // FBX geometric transforms move a node's attachment but not its children, which the
        // scene cannot express; ufbx inserts a child node carrying them.
        opts.geometry_transform_handling = UFBX_GEOMETRY_TRANSFORM_HANDLING_HELPER_NODES;
        // FBX "ignore parent scale" inheritance becomes plain transforms; ufbx adds helper
        // nodes where compensation cannot be exact.
        opts.inherit_mode_handling = UFBX_INHERIT_MODE_HANDLING_COMPENSATE;
        opts.pivot_handling = UFBX_PIVOT_HANDLING_RETAIN;
        // FBX smoothing can be per edge, which the scene's per-face smoothing groups cannot
        // express, so ufbx generates missing normals under FBX's rules.
        opts.generate_missing_normals = true;
        // An out-of-range index rejects the file instead of being clamped.
        opts.index_error_handling = UFBX_INDEX_ERROR_HANDLING_ABORT_LOADING;
        // ufbx drops zero, negative and NaN weights, which leaves each vertex's real influences.
        opts.clean_skin_weights = true;
        // Blender writes its Principled BSDF as FBX Phong values in a fixed way, which ufbx can
        // turn back into roughness and metallic.
        opts.use_blender_pbr_material = true;
        // target_camera_axes and target_light_axes stay unset: ufbx would bake their rotation
        // into the camera or light node's local transform, turning that node's children too.

        ufbx_error error{};
        const ScenePtr file(ufbx_load_memory(bytes.data(), bytes.size(), &opts, &error), ufbx_free_scene);
        if (file == nullptr)
        {
            const std::string description = fbx::text(error.description);
            if (error.info_length == 0)
            {
                ctx.fail("ufbx: " + description);
                return false;
            }
            ctx.fail("ufbx: " + description + ": " + std::string(error.info, error.info_length));
            return false;
        }

        for (size_t i = 0; i < file->metadata.warnings.count; i++)
        {
            const ufbx_warning &warning = file->metadata.warnings.data[i];
            std::string message = "ufbx: " + fbx::text(warning.description);
            if (warning.count > 1)
            {
                message += " (" + std::to_string(warning.count) + " times)";
            }
            ctx.diagnostics.note(std::move(message));
        }

        out.source.format = "FBX";
        out.source.version = std::to_string(file->metadata.version);
        out.source.generator = fbx::text(file->metadata.creator);
        out.source.up = read_axis(file->settings.axes.up);
        out.source.front = read_axis(file->settings.axes.front);
        out.source.handedness = read_handedness(file->settings.axes);
        // ufbx reports centimetres when the file states no UnitScaleFactor.
        const double meters = file->settings.unit_meters;
        const bool stated = ufbx_find_prop(&file->settings.props, "UnitScaleFactor") != nullptr;
        out.source.meters_per_unit = stated && std::isfinite(meters) && meters > 0.0 ? meters : 0.0;

        out.extras.properties.push_back(scene::Property{ "ambient_color", color_text(file->settings.ambient_color) });
        for (scene::Property &property : fbx::properties(file->metadata.scene_props, false))
        {
            out.extras.properties.push_back(std::move(property));
        }

        if (!transform_properties_finite(*file, ctx) || !fbx::read_skins(*file, ctx, out))
        {
            return false;
        }
        fbx::note_cache_deformers(*file, ctx);
        read_nodes(*file, out, ctx);
        std::vector<const ufbx_mesh *> mesh_sources;
        if (!read_attachments(*file, out, ctx, mesh_sources))
        {
            return false;
        }
        fbx::read_cameras_and_lights(*file, ctx, out);
        fbx::attach_objects(*file, ctx, out);
        fbx::read_animations(*file, mesh_sources, ctx, out);
        fbx::read_materials(*file, ctx, out);

        out.scenes.emplace_back();
        if (file->root_node != nullptr)
        {
            out.scenes.back().nodes.push_back(file->root_node->typed_id);
        }
        out.default_scene = 0;
        return true;
    }
} // namespace importer

// NOLINTEND(cppcoreguidelines-pro-type-union-access)
