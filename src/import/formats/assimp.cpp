#include "src/import/formats/formats.h"

#include "src/import/context.h"
#include "src/import/formats/assimp_3mf_scan.h"
#include "src/import/formats/assimp_ac3d_scan.h"
#include "src/import/formats/assimp_amf_scan.h"
#include "src/import/formats/assimp_animation.h"
#include "src/import/formats/assimp_collada_scan.h"
#include "src/import/formats/assimp_geometry.h"
#include "src/import/formats/assimp_ifc_scan.h"
#include "src/import/formats/assimp_materials.h"
#include "src/import/formats/assimp_objects.h"
#include "src/import/formats/assimp_off_scan.h"
#include "src/import/formats/assimp_ogex_scan.h"
#include "src/import/formats/assimp_prechecks.h"
#include "src/import/formats/assimp_scan.h"
#include "src/import/formats/assimp_x3d_scan.h"
#include "src/import/numbers.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/AssertHandler.h>
#include <assimp/Importer.hpp>
#include <assimp/anim.h>
#include <assimp/color4.h>
#include <assimp/commonMetaData.h>
#include <assimp/config.h>
#include <assimp/importerdesc.h>
#include <assimp/matrix4x4.h>
#include <assimp/mesh.h>
#include <assimp/postprocess.h>
#include <assimp/scene.h>
#include <assimp/types.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace importer
{
    namespace
    {
        // Assimp stores its assert handler as a plain pointer, so the handler feeds the
        // thread that called ReadFile.
        std::vector<std::string> &assertion_log()
        {
            static thread_local std::vector<std::string> log;
            return log;
        }

        void record_assertion(const char *expression, const char *file, int line)
        {
            assertion_log().push_back(
                "Assimp assertion ignored: " + std::string(expression != nullptr ? expression : "") + " (" +
                std::string(file != nullptr ? file : "") + ":" + std::to_string(line) + ")"
            );
        }

        void install_assert_handler()
        {
            static const bool installed = []
            {
                Assimp::setAiAssertHandler(&record_assertion);
                return true;
            }();
            (void)installed;
        }

        std::string normalized_directory(const std::string &path)
        {
            const size_t slash = path.find_last_of("/\\");
            std::string out = slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
            std::replace(out.begin(), out.end(), '\\', '/');
            return out;
        }

        bool ifc_format(const std::string &extension)
        {
            return extension == ".ifc" || extension == ".ifczip" || extension == ".step" || extension == ".stp";
        }

        // AC3D is Y-up, and Assimp's reader keeps the authored coordinates and object
        // rotations without changing axes.
        bool ac3d_format(const std::string &extension)
        {
            return extension == ".ac" || extension == ".acc" || extension == ".ac3d";
        }

        // The fixed Z-up formats; OpenGEX and Collada decide from their own declarations. IFC
        // is Z-up once undo_ifc_root_conversion removes Assimp's rotation.
        bool z_up_format(const std::string &extension)
        {
            return extension == ".blend" || extension == ".smd" || extension == ".hmp" || extension == ".ter" ||
                   extension == ".bsp" || extension == ".pk3" || extension == ".3d" || extension == ".cob" ||
                   extension == ".scn" || extension == ".amf" || extension == ".3mf" || ifc_format(extension);
        }

        constexpr scene::dquat kZUpRotation = { -0.70710678118654752, 0.0, 0.0, 0.70710678118654752 };
        // Collada X-up: +90 degrees about Z puts +X on +Y.
        constexpr scene::dquat kXUpRotation = { 0.0, 0.0, 0.70710678118654752, 0.70710678118654752 };

        scene::dmat4 compose_trs(const scene::Trs &trs)
        {
            const double x = trs.rotation.x;
            const double y = trs.rotation.y;
            const double z = trs.rotation.z;
            const double w = trs.rotation.w;
            const double sx = trs.scale.x;
            const double sy = trs.scale.y;
            const double sz = trs.scale.z;

            scene::dmat4 out;
            out.m[0] = (1.0 - (2.0 * ((y * y) + (z * z)))) * sx;
            out.m[1] = (2.0 * ((x * y) + (z * w))) * sx;
            out.m[2] = (2.0 * ((x * z) - (y * w))) * sx;
            out.m[3] = 0.0;
            out.m[4] = (2.0 * ((x * y) - (z * w))) * sy;
            out.m[5] = (1.0 - (2.0 * ((x * x) + (z * z)))) * sy;
            out.m[6] = (2.0 * ((y * z) + (x * w))) * sy;
            out.m[7] = 0.0;
            out.m[8] = (2.0 * ((x * z) + (y * w))) * sz;
            out.m[9] = (2.0 * ((y * z) - (x * w))) * sz;
            out.m[10] = (1.0 - (2.0 * ((x * x) + (y * y)))) * sz;
            out.m[11] = 0.0;
            out.m[12] = trs.translation.x;
            out.m[13] = trs.translation.y;
            out.m[14] = trs.translation.z;
            out.m[15] = 1.0;
            return out;
        }

        scene::dmat4 rotation_matrix(const scene::dquat &rotation)
        {
            scene::Trs trs;
            trs.rotation = rotation;
            return compose_trs(trs);
        }

        scene::dmat4 multiply(const scene::dmat4 &a, const scene::dmat4 &b)
        {
            scene::dmat4 out;
            for (size_t column = 0; column < 4; column++)
            {
                for (size_t row = 0; row < 4; row++)
                {
                    double sum = 0.0;
                    for (size_t k = 0; k < 4; k++)
                    {
                        sum += a.m[(k * 4) + row] * b.m[(column * 4) + k];
                    }
                    out.m[(column * 4) + row] = sum;
                }
            }
            return out;
        }

        scene::dquat multiply(const scene::dquat &a, const scene::dquat &b)
        {
            return { (a.w * b.x) + (a.x * b.w) + (a.y * b.z) - (a.z * b.y),
                     (a.w * b.y) - (a.x * b.z) + (a.y * b.w) + (a.z * b.x),
                     (a.w * b.z) + (a.x * b.y) - (a.y * b.x) + (a.z * b.w),
                     (a.w * b.w) - (a.x * b.x) - (a.y * b.y) - (a.z * b.z) };
        }

        scene::dvec3 rotate(const scene::dquat &rotation, const scene::dvec3 &value)
        {
            const double tx = 2.0 * ((rotation.y * value.z) - (rotation.z * value.y));
            const double ty = 2.0 * ((rotation.z * value.x) - (rotation.x * value.z));
            const double tz = 2.0 * ((rotation.x * value.y) - (rotation.y * value.x));
            return { value.x + (rotation.w * tx) + ((rotation.y * tz) - (rotation.z * ty)),
                     value.y + (rotation.w * ty) + ((rotation.z * tx) - (rotation.x * tz)),
                     value.z + (rotation.w * tz) + ((rotation.x * ty) - (rotation.y * tx)) };
        }

        scene::dvec3 cross(const scene::dvec3 &a, const scene::dvec3 &b)
        {
            return { (a.y * b.z) - (a.z * b.y), (a.z * b.x) - (a.x * b.z), (a.x * b.y) - (a.y * b.x) };
        }

        double dot(const scene::dvec3 &a, const scene::dvec3 &b)
        {
            return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
        }

        scene::dvec3 scaled(const scene::dvec3 &value, double factor)
        {
            return { value.x * factor, value.y * factor, value.z * factor };
        }

        // `axis` is a unit vector.
        scene::dvec3 unit_perpendicular(const scene::dvec3 &axis)
        {
            const scene::dvec3 other =
                std::fabs(axis.x) < 0.9 ? scene::dvec3{ 1.0, 0.0, 0.0 } : scene::dvec3{ 0.0, 1.0, 0.0 };
            const scene::dvec3 perpendicular = cross(axis, other);
            return scaled(perpendicular, 1.0 / std::sqrt(dot(perpendicular, perpendicular)));
        }

        // The rotation whose matrix has `axes` as its columns. When they are not orthonormal the
        // result is some unit quaternion, and the caller's comparison rejects it.
        scene::dquat rotation_of(const std::array<scene::dvec3, 3> &axes)
        {
            const double m00 = axes[0].x;
            const double m10 = axes[0].y;
            const double m20 = axes[0].z;
            const double m01 = axes[1].x;
            const double m11 = axes[1].y;
            const double m21 = axes[1].z;
            const double m02 = axes[2].x;
            const double m12 = axes[2].y;
            const double m22 = axes[2].z;
            // Shepperd: divide by the largest of the four candidates for 4|w|, 4|x|, 4|y|, 4|z|.
            scene::dquat q;
            const double trace = m00 + m11 + m22;
            if (trace > 0.0)
            {
                const double s = 2.0 * std::sqrt(trace + 1.0);
                q = { (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s };
            }
            else if (m00 > m11 && m00 > m22)
            {
                const double s = 2.0 * std::sqrt(1.0 + m00 - m11 - m22);
                q = { 0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s };
            }
            else if (m11 > m22)
            {
                const double s = 2.0 * std::sqrt(1.0 + m11 - m00 - m22);
                q = { (m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s };
            }
            else
            {
                const double s = 2.0 * std::sqrt(1.0 + m22 - m00 - m11);
                q = { (m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s };
            }
            const double length = std::sqrt((q.x * q.x) + (q.y * q.y) + (q.z * q.z) + (q.w * q.w));
            return { q.x / length, q.y / length, q.z / length, q.w / length };
        }

        bool finite(const scene::Trs &trs)
        {
            const std::array<double, 10> values = { trs.translation.x, trs.translation.y, trs.translation.z,
                                                    trs.rotation.x,    trs.rotation.y,    trs.rotation.z,
                                                    trs.rotation.w,    trs.scale.x,       trs.scale.y,
                                                    trs.scale.z };
            return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
        }

        // Fills `out` with a translation, rotation and scale close to the matrix. False when
        // they do not reproduce it: a projective bottom row, shear, columns that are not
        // otherwise orthogonal, or a value that is not finite.
        bool decompose(const scene::dmat4 &matrix, scene::Trs &out)
        {
            const std::array<double, 16> &m = matrix.m;
            // MSVC's /fp:fast lets NaN pass the tolerance tests below, so std::isfinite decides.
            if (!std::all_of(m.begin(), m.end(), [](double value) { return std::isfinite(value); }))
            {
                return false;
            }
            const std::array<scene::dvec3, 3> columns = {
                { { m[0], m[1], m[2] }, { m[4], m[5], m[6] }, { m[8], m[9], m[10] } }
            };
            // A mirroring matrix negates all three scales, as Assimp's Decompose does.
            const double sign = dot(columns[0], cross(columns[1], columns[2])) < 0.0 ? -1.0 : 1.0;
            std::array<double, 3> scale{};
            std::array<scene::dvec3, 3> axes{};
            size_t zero_count = 0;
            size_t nonzero = 0;
            for (size_t i = 0; i < 3; i++)
            {
                scale[i] = sign * std::sqrt(dot(columns[i], columns[i]));
                if (scale[i] == 0.0)
                {
                    zero_count++;
                    continue;
                }
                axes[i] = scaled(columns[i], 1.0 / scale[i]);
                nonzero = i;
            }
            // A zero scale leaves its axis free; any choice that completes a rotation rebuilds
            // the same matrix.
            if (zero_count == 3)
            {
                axes = { { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } } };
            }
            else if (zero_count == 2)
            {
                axes[(nonzero + 1) % 3] = unit_perpendicular(axes[nonzero]);
                axes[(nonzero + 2) % 3] = cross(axes[nonzero], axes[(nonzero + 1) % 3]);
            }
            else if (zero_count == 1)
            {
                const size_t free = scale[0] == 0.0 ? 0 : scale[1] == 0.0 ? 1 : 2;
                const scene::dvec3 completed = cross(axes[(free + 1) % 3], axes[(free + 2) % 3]);
                const double length = std::sqrt(dot(completed, completed));
                // Parallel columns are no rotation; the perpendicular only keeps `out` finite.
                axes[free] = length > 0.0 ? scaled(completed, 1.0 / length) : unit_perpendicular(axes[(free + 1) % 3]);
            }

            out.translation = { m[12], m[13], m[14] };
            out.rotation = rotation_of(axes);
            out.scale = { scale[0], scale[1], scale[2] };
            if (!finite(out))
            {
                return false;
            }
            // Assimp's own matrix products leave float rounding in the bottom row.
            const auto within = [](double value, double target) { return std::fabs(value - target) <= 1e-5; };
            if (!within(m[3], 0.0) || !within(m[7], 0.0) || !within(m[11], 0.0) || !within(m[15], 1.0))
            {
                return false;
            }
            // Each column against its own length, so neither a large translation nor a large
            // scale on another axis hides shear.
            const scene::dmat4 rebuilt = compose_trs(out);
            for (size_t column = 0; column < 3; column++)
            {
                const double tolerance = 1e-5 * std::fabs(scale[column]);
                for (size_t row = 0; row < 3; row++)
                {
                    const size_t at = (column * 4) + row;
                    if (!(std::fabs(m[at] - rebuilt.m[at]) <= tolerance))
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        // A TRS when one reproduces the matrix, since animation can only target a TRS; see
        // fit_animated_nodes for the nodes an animation moves.
        void read_transform(const aiMatrix4x4 &source, scene::Transform &out)
        {
            scene::dmat4 matrix;
            for (unsigned int row = 0; row < 4; row++)
            {
                for (unsigned int column = 0; column < 4; column++)
                {
                    matrix.m[(column * 4) + row] = static_cast<double>(source[row][column]);
                }
            }
            scene::Trs trs;
            if (decompose(matrix, trs))
            {
                out.trs = trs;
                return;
            }
            out.matrix = matrix;
        }

        // Z-up geometry maps every vertex (x, y, z) to (x, z, -y): -90 degrees about X on the
        // left of the root's own transform. X-up rotates +90 degrees about Z instead.
        void fix_root_transform(scene::Node &root, scene::Axis up)
        {
            const scene::dquat rotation = up == scene::Axis::PosX ? kXUpRotation : kZUpRotation;
            if (root.local.matrix.has_value())
            {
                root.local.matrix = multiply(rotation_matrix(rotation), *root.local.matrix);
                return;
            }
            root.local.trs.translation = rotate(rotation, root.local.trs.translation);
            root.local.trs.rotation = multiply(rotation, root.local.trs.rotation);
        }

        // Assimp's IFC importer puts -90 degrees about X and the SI length unit's scale to
        // meters on the left of the root's own transform. Removing both leaves the authored
        // Z-up frame and units. IFC placements are rigid, so the scale is the cube root of the
        // determinant. False when the root is degenerate.
        bool undo_ifc_root_conversion(scene::Node &root)
        {
            const scene::dquat to_z_up = { -kZUpRotation.x, 0.0, 0.0, kZUpRotation.w };
            scene::dmat4 matrix = multiply(
                rotation_matrix(to_z_up), root.local.matrix ? *root.local.matrix : compose_trs(root.local.trs)
            );
            const std::array<double, 16> &m = matrix.m;
            const double determinant = (m[0] * ((m[5] * m[10]) - (m[9] * m[6]))) -
                                       (m[4] * ((m[1] * m[10]) - (m[9] * m[2]))) +
                                       (m[8] * ((m[1] * m[6]) - (m[5] * m[2])));
            if (!std::isfinite(determinant) || determinant <= 0.0)
            {
                return false;
            }
            const double scale = std::cbrt(determinant);
            for (size_t column = 0; column < 4; column++)
            {
                for (size_t row = 0; row < 3; row++)
                {
                    matrix.m[(column * 4) + row] /= scale;
                }
            }
            root.local = {};
            if (scene::Trs trs; decompose(matrix, trs))
            {
                root.local.trs = trs;
            }
            else
            {
                root.local.matrix = matrix;
            }
            return true;
        }

        // An animation channel replaces its node's translation, rotation and scale, so a node
        // a channel moves takes the TRS closest to its matrix rather than losing the channel.
        void fit_animated_nodes(
            const aiScene &source, const assimp::NodeLookup &nodes, ImportContext &ctx, scene::Scene &out
        )
        {
            for (unsigned int a = 0; a < source.mNumAnimations; a++)
            {
                const aiAnimation &animation = *source.mAnimations[a];
                for (unsigned int c = 0; c < animation.mNumChannels; c++)
                {
                    const auto found = nodes.find(animation.mChannels[c]->mNodeName.C_Str());
                    if (found == nodes.end())
                    {
                        continue;
                    }
                    scene::Node &node = out.nodes[found->second];
                    if (!node.local.matrix.has_value())
                    {
                        continue;
                    }
                    // A non-finite matrix stays for validation to reject. Its bottom row never
                    // reaches the TRS, so the TRS alone cannot show it.
                    const std::array<double, 16> &m = node.local.matrix->m;
                    if (!std::all_of(m.begin(), m.end(), [](double value) { return std::isfinite(value); }))
                    {
                        continue;
                    }
                    scene::Trs trs;
                    const bool exact = decompose(*node.local.matrix, trs);
                    // A finite matrix can still overflow into its scale; that matrix stays too.
                    if (!finite(trs))
                    {
                        continue;
                    }
                    node.local.trs = trs;
                    node.local.matrix.reset();
                    if (!exact)
                    {
                        ctx.diagnostics.note(
                            "node '" + node.name +
                            "': animated, so its matrix became the closest translation, rotation and scale"
                        );
                    }
                }
            }
        }

        scene::dmat4 world_matrix(const scene::Scene &scene, uint32_t node)
        {
            scene::dmat4 world;
            for (uint32_t at = node; at != scene::NONE; at = scene.nodes[at].parent)
            {
                const scene::Transform &local = scene.nodes[at].local;
                world = multiply(local.matrix.has_value() ? *local.matrix : compose_trs(local.trs), world);
            }
            return world;
        }

        // Assimp's X3D reader drops radius and shadows. X3D defaults them to 100 and false, and
        // measures radius in the light's own coordinates, where the scene's range is in world
        // units.
        void apply_x3d_light_fields(const assimp::X3dLights &fields, ImportContext &ctx, scene::Scene &out)
        {
            if (fields.unnamed_authored)
            {
                ctx.diagnostics.note("X3D lights without DEF: radius and shadows read as X3D's defaults");
            }
            for (uint32_t n = 0; n < out.nodes.size(); n++)
            {
                if (out.nodes[n].light == scene::NONE)
                {
                    continue;
                }
                scene::Light &light = out.lights[out.nodes[n].light];
                const auto found = fields.named.find(light.name);
                const assimp::X3dLightFields authored =
                    found != fields.named.end() ? found->second : assimp::X3dLightFields{};
                light.casts_shadows = authored.shadows.value_or(false);
                if (light.type != scene::LightType::Point && light.type != scene::LightType::Spot)
                {
                    continue;
                }
                float radius = 100.0f;
                if (authored.radius.has_value())
                {
                    std::string text = *authored.radius;
                    text.erase(0, text.find_first_not_of(" \t\r\n"));
                    text.erase(text.find_last_not_of(" \t\r\n") + 1);
                    float value = 0.0f;
                    if (parse_float(text, value) == Parsed::Number && std::isfinite(value) && value >= 0.0f)
                    {
                        radius = value;
                    }
                    else
                    {
                        ctx.diagnostics.note(
                            "light '" + light.name + "': radius '" + *authored.radius +
                            "' is not a non-negative number, X3D's 100 used"
                        );
                    }
                }
                const scene::dmat4 world = world_matrix(out, n);
                std::array<double, 3> scales{};
                for (size_t c = 0; c < 3; c++)
                {
                    const double x = world.m[c * 4];
                    const double y = world.m[(c * 4) + 1];
                    const double z = world.m[(c * 4) + 2];
                    scales[c] = std::sqrt((x * x) + (y * y) + (z * z));
                }
                const double largest = std::max({ scales[0], scales[1], scales[2] });
                const double smallest = std::min({ scales[0], scales[1], scales[2] });
                if (largest - smallest > 1e-6 * largest)
                {
                    ctx.diagnostics.note(
                        "light '" + light.name + "': scaled unevenly, its range follows the mean scale"
                    );
                }
                light.range =
                    static_cast<float>(static_cast<double>(radius) * std::cbrt(scales[0] * scales[1] * scales[2]));
            }
        }

        // Assimp adds an AC3D object's loc to the vertices of its polygons and keeps only the
        // rotation on its node, so the object turns about its parent's origin and its
        // children lose the loc. The node takes T(loc) R back, and a mesh origin of -loc
        // cancels the baked offset exactly; AC3D objects own their meshes. Line surfaces are
        // copied without loc, so they take it here as Assimp's polygons did, in float. Assimp
        // adds loc in float, so a loc past float's integer precision has already rounded the
        // vertices together; the origin cannot recover them.
        bool
        restore_ac3d_locations(const std::vector<assimp::Ac3dObject> &objects, ImportContext &ctx, scene::Scene &out)
        {
            const auto unusable = std::find_if(
                objects.begin(), objects.end(),
                [](const assimp::Ac3dObject &object) { return object.loc_range != assimp::Ac3dLoc::Fits; }
            );
            if (unusable != objects.end())
            {
                // Objects count from 0 in file order, the world included.
                const std::string object =
                    unusable->name.empty() ? std::to_string(unusable - objects.begin()) : "'" + unusable->name + "'";
                ctx.fail(
                    "AC3D object " + object + " loc is " +
                    (unusable->loc_range == assimp::Ac3dLoc::NotFinite ? "not finite" : "past float range")
                );
                return false;
            }
            const auto baked = [](const assimp::Ac3dObject &object)
            {
                return !object.group && object.references &&
                       (object.loc[0] != 0.0 || object.loc[1] != 0.0 || object.loc[2] != 0.0);
            };
            if (objects.size() != out.nodes.size())
            {
                if (std::any_of(objects.begin(), objects.end(), baked))
                {
                    ctx.diagnostics.note(
                        "AC3D objects could not be matched to Assimp's nodes, located as Assimp reads them"
                    );
                }
                return true;
            }
            for (size_t i = 0; i < objects.size(); i++)
            {
                if (!baked(objects[i]))
                {
                    continue;
                }
                const auto &[x, y, z] = objects[i].loc;
                scene::Node &node = out.nodes[i];
                if (node.local.matrix)
                {
                    node.local.matrix->m[12] += x;
                    node.local.matrix->m[13] += y;
                    node.local.matrix->m[14] += z;
                }
                else
                {
                    node.local.trs.translation = { node.local.trs.translation.x + x, node.local.trs.translation.y + y,
                                                   node.local.trs.translation.z + z };
                }
                if (node.mesh != scene::NONE)
                {
                    scene::Mesh &mesh = out.meshes[node.mesh];
                    mesh.origin = { mesh.origin.x - x, mesh.origin.y - y, mesh.origin.z - z };
                    const vec3 loc{ static_cast<float>(x), static_cast<float>(y), static_cast<float>(z) };
                    for (scene::Primitive &primitive : mesh.primitives)
                    {
                        if (primitive.topology != scene::Topology::Lines)
                        {
                            continue;
                        }
                        std::vector<vec3> &positions = primitive.vertices.positions;
                        std::transform(
                            positions.begin(), positions.end(), positions.begin(),
                            [&loc](const vec3 &position) { return position + loc; }
                        );
                    }
                }
            }
            return true;
        }

        // X3D defines default texture coordinates for each geometry node. Assimp's X3D importer
        // asks for its generic projections instead: a box for Box, a cylinder for Cone and
        // Cylinder, a sphere for Sphere and a plane for everything else. `mesh` is the mesh's
        // node, nullptr when the file's meshes could not be matched to Assimp's.
        void use_x3d_default_coordinates(
            const assimp::X3dMesh *mesh, std::vector<assimp::UvProjection> &projections, ImportContext &ctx
        )
        {
            const std::string geometry = mesh != nullptr ? mesh->geometry : std::string();
            using Kind = assimp::ProjectionKind;
            static constexpr std::array<std::string_view, 7> kComposed = {
                "IndexedFaceSet", "IndexedTriangleFanSet", "IndexedTriangleSet", "IndexedTriangleStripSet",
                "TriangleFanSet", "TriangleSet",           "TriangleStripSet",
            };
            const bool composed = std::find(kComposed.begin(), kComposed.end(), geometry) != kComposed.end();
            for (assimp::UvProjection &projection : projections)
            {
                if (projection.kind == Kind::Box && geometry == "Box")
                {
                    projection.kind = Kind::X3dBox;
                }
                else if (projection.kind == Kind::Cylinder && (geometry == "Cylinder" || geometry == "Cone"))
                {
                    projection.kind = Kind::X3dCylinder;
                    projection.top_cap = mesh->top_cap;
                }
                else if (projection.kind == Kind::Sphere && geometry == "Sphere")
                {
                    projection.kind = Kind::X3dSphere;
                }
                else if (projection.kind == Kind::Plane && composed)
                {
                    projection.kind = Kind::X3dBounds;
                }
                else
                {
                    ctx.diagnostics.note(
                        "X3D " + (geometry.empty() ? std::string("geometry") : geometry) +
                        ": default texture coordinates read as Assimp's projection"
                    );
                }
            }
        }

        // A Collada skin's root is the node its instancing nodes name. A skin keeps none when
        // they name different roots, or when one of them names none or cannot be matched.
        void set_skeleton_roots(
            const std::map<std::string, std::optional<std::string>> &roots,
            const assimp::NodeLookup &nodes,
            scene::Scene &out
        )
        {
            std::vector<std::set<uint32_t>> named(out.skins.size());
            for (const scene::Node &node : out.nodes)
            {
                if (node.skin == scene::NONE)
                {
                    continue;
                }
                const auto root = roots.find(node.name);
                const auto found = root != roots.end() && root->second ? nodes.find(*root->second) : nodes.end();
                named[node.skin].insert(found != nodes.end() ? found->second : scene::NONE);
            }
            for (size_t s = 0; s < out.skins.size(); s++)
            {
                if (named[s].size() == 1)
                {
                    out.skins[s].skeleton = *named[s].begin();
                }
            }
        }

        // Writes the colours an OFF file's vertex lines state into its one mesh, in place of
        // Assimp's, which lose their form and shift by one component after normals. Assimp's
        // reader keeps the vertices in file order until SortByPType splits points or lines from
        // polygons. A colormap index or a line without colours drops the mesh's colours. A file
        // whose lines do not match the mesh keeps Assimp's (GeometryFixes::off_byte_colors).
        // False with ctx.fail(reason) on a malformed colour.
        bool use_off_colors(aiScene &source, ImportContext &ctx)
        {
            const std::vector<assimp::OffColors::Line> lines = assimp::off_vertex_colors(ctx.path).lines;
            if (lines.empty() || source.mNumMeshes != 1 || source.mMeshes[0]->mNumVertices != lines.size())
            {
                return true;
            }
            aiMesh &mesh = *source.mMeshes[0];
            const std::vector<char> used = assimp::referenced_vertices(mesh);
            bool rgba = true;
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                if (used[v] == 0)
                {
                    continue;
                }
                if (lines[v].form == assimp::OffColors::Form::Malformed)
                {
                    ctx.fail(
                        "OFF vertex " + std::to_string(v) + ": a colour is 3 or 4 integers 0..255 or 3 or 4 floats 0..1"
                    );
                    return false;
                }
                rgba = rgba && lines[v].form == assimp::OffColors::Form::Rgba;
            }
            // aiMesh owns its colour sets and frees them with delete[].
            for (aiColor4D *&set : mesh.mColors)
            {
                delete[] set; // NOLINT(cppcoreguidelines-owning-memory)
                set = nullptr;
            }
            if (!rgba)
            {
                ctx.diagnostics.note("OFF: colormap-indexed or missing vertex colours dropped");
                return true;
            }
            mesh.mColors[0] = new aiColor4D[mesh.mNumVertices]; // NOLINT(cppcoreguidelines-owning-memory)
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const float *rgba_values = lines[v].rgba;
                mesh.mColors[0][v] = aiColor4D(rgba_values[0], rgba_values[1], rgba_values[2], rgba_values[3]);
            }
            return true;
        }

        assimp::GeometryFixes
        geometry_fixes(const aiScene &source, const std::string &extension, bool three_mf_zero_alpha_opaque)
        {
            assimp::GeometryFixes fixes;
            fixes.extension = extension;
            fixes.reverse_winding =
                extension == ".ter" || extension == ".hmp" || extension == ".bsp" || extension == ".pk3";
            fixes.flip_v = extension == ".hmp" || extension == ".bsp" || extension == ".pk3";
            fixes.amf_default_white = extension == ".amf";
            fixes.zero_alpha_opaque =
                extension == ".irr" || extension == ".irrmesh" || (extension == ".3mf" && three_mf_zero_alpha_opaque);
            fixes.synthetic_alpha = extension == ".dxf";
            if (extension != ".blend" && extension != ".off")
            {
                return fixes;
            }
            for (unsigned int i = 0; i < source.mNumMeshes; i++)
            {
                const aiMesh *mesh = source.mMeshes[i];
                const std::vector<char> used = assimp::referenced_vertices(*mesh);
                for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_COLOR_SETS; k++)
                {
                    if (!mesh->HasVertexColors(k))
                    {
                        continue;
                    }
                    for (unsigned int v = 0; v < mesh->mNumVertices; v++)
                    {
                        if (used[v] == 0)
                        {
                            continue;
                        }
                        const aiColor4D &color = mesh->mColors[k][v];
                        fixes.drop_colors = fixes.drop_colors ||
                                            (extension == ".blend" &&
                                             (color.r < 0.0f || color.g < 0.0f || color.b < 0.0f || color.a < 0.0f));
                        // Alpha alone does not select 0..255: COFF writes 255 for opaque in both ranges.
                        fixes.off_byte_colors =
                            fixes.off_byte_colors ||
                            (extension == ".off" && (color.r > 1.0f || color.g > 1.0f || color.b > 1.0f));
                    }
                }
            }
            return fixes;
        }

        // Converts each aiMesh once. A node's mesh list, after dropping placeholders and
        // meshes without a primitive, selects one scene mesh; later nodes listing the same
        // set reuse it. The aiMesh indices behind each scene mesh are kept for the skin and
        // morph target readers, which work per scene mesh.
        struct MeshTable
        {
            const aiScene *source = nullptr;
            std::string extension;
            assimp::GeometryFixes fixes;
            const assimp::MaterialMap *materials = nullptr;
            std::vector<scene::Primitive> converted;
            std::vector<char> converted_flags;
            std::map<std::vector<uint32_t>, uint32_t> by_list;
            std::unordered_set<std::string> normal_notes;
            std::vector<std::vector<uint32_t>> *mesh_lists = nullptr;
            std::vector<scene::Mesh> *meshes = nullptr;
            ImportContext *ctx = nullptr;

            bool assign(const aiNode &node, uint32_t &mesh_index)
            {
                std::vector<uint32_t> list;
                list.reserve(node.mNumMeshes);
                for (unsigned int i = 0; i < node.mNumMeshes; i++)
                {
                    const uint32_t index = node.mMeshes[i];
                    const aiMesh &mesh = *source->mMeshes[index];
                    if (assimp::is_weapon_placeholder(*source, extension, mesh))
                    {
                        continue;
                    }
                    if (converted_flags[index] == 0)
                    {
                        if (!assimp::read_primitive(
                                mesh, materials->by_mesh[index], fixes, normal_notes, *ctx, converted[index]
                            ))
                        {
                            return false;
                        }
                        converted_flags[index] = 1;
                    }
                    if (!converted[index].vertices.positions.empty())
                    {
                        list.push_back(index);
                    }
                }
                if (list.empty())
                {
                    mesh_index = scene::NONE;
                    return true;
                }
                const auto found = by_list.find(list);
                if (found != by_list.end())
                {
                    mesh_index = found->second;
                    return true;
                }
                if (meshes->size() >= scene::NONE)
                {
                    ctx->fail("Assimp scene is too large");
                    return false;
                }

                scene::Mesh mesh;
                mesh.name = source->mMeshes[list.front()]->mName.C_Str();
                mesh.primitives.reserve(list.size());
                for (const uint32_t index : list)
                {
                    mesh.primitives.push_back(converted[index]);
                }
                mesh_index = static_cast<uint32_t>(meshes->size());
                meshes->push_back(std::move(mesh));
                by_list.emplace(list, mesh_index);
                mesh_lists->push_back(std::move(list));
                return true;
            }
        };

        struct PendingNode
        {
            const aiNode *node = nullptr;
            uint32_t parent = scene::NONE;
        };

        bool read_nodes(const aiScene &source, MeshTable &table, scene::Scene &out, ImportContext &ctx)
        {
            std::vector<PendingNode> stack;
            stack.push_back({ source.mRootNode, scene::NONE });
            while (!stack.empty())
            {
                const PendingNode pending = stack.back();
                stack.pop_back();
                if (out.nodes.size() >= scene::NONE)
                {
                    ctx.fail("Assimp scene is too large");
                    return false;
                }

                const auto index = static_cast<uint32_t>(out.nodes.size());
                out.nodes.emplace_back();
                scene::Node &node = out.nodes.back();
                node.name = pending.node->mName.C_Str();
                node.parent = pending.parent;
                if (pending.parent != scene::NONE)
                {
                    out.nodes[pending.parent].children.push_back(index);
                }
                read_transform(pending.node->mTransformation, node.local);
                if (!table.assign(*pending.node, node.mesh))
                {
                    return false;
                }
                for (unsigned int i = pending.node->mNumChildren; i-- > 0;)
                {
                    stack.push_back({ pending.node->mChildren[i], index });
                }
            }
            return true;
        }

        void read_source(scene::Scene &out, const aiScene &source, scene::Axis up, double meters_per_unit)
        {
            out.source.format = "Assimp";
            if (source.mMetaData != nullptr)
            {
                aiString value;
                if (source.mMetaData->Get(AI_METADATA_SOURCE_FORMAT_VERSION, value))
                {
                    out.source.version = value.C_Str();
                }
                if (source.mMetaData->Get(AI_METADATA_SOURCE_GENERATOR, value))
                {
                    out.source.generator = value.C_Str();
                }
                if (source.mMetaData->Get(AI_METADATA_SOURCE_COPYRIGHT, value))
                {
                    out.source.copyright = value.C_Str();
                }
                if (source.mMetaData->Get(AI_METADATA_SOURCE_FORMAT, value))
                {
                    out.extras.properties.push_back({ "assimp_format", value.C_Str() });
                }
            }
            out.source.up = up;
            if (meters_per_unit > 0.0)
            {
                out.source.meters_per_unit = meters_per_unit;
            }
        }

        // What a file declares that Assimp drops or misreads.
        struct Declared
        {
            double meters_per_unit = 0.0; // 0: not stated
            double radians_per_angle_unit = 1.0;
            bool ogex_y_up = false;
            assimp::ThreeMfZeroAlpha three_mf_zero_alpha = assimp::ThreeMfZeroAlpha::Opaque;
            std::map<std::string, assimp::ThreeMfTexture> three_mf_textures;
        };

        double named_unit_meters(const std::string &name, const std::vector<std::pair<std::string, double>> &units)
        {
            const auto found =
                std::find_if(units.begin(), units.end(), [&name](const auto &unit) { return unit.first == name; });
            return found != units.end() ? found->second : 0.0;
        }

        bool read_declared(const std::string &extension, ImportContext &ctx, Declared &out)
        {
            if (extension == ".amf")
            {
                // Assimp compares the name in lowercase and rejects the file for any other.
                std::string unit = assimp::amf_declared_unit(ctx.path).value_or("");
                std::transform(
                    unit.begin(), unit.end(), unit.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); }
                );
                out.meters_per_unit = named_unit_meters(
                    unit, { { "micron", 1e-6 },
                            { "millimeter", 1e-3 },
                            { "millimeters", 1e-3 },
                            { "inch", 0.0254 },
                            { "feet", 0.3048 },
                            { "meter", 1.0 } }
                );
            }
            else if (extension == ".3mf")
            {
                assimp::ThreeMfModel model = assimp::three_mf_model(ctx.path);
                out.three_mf_zero_alpha = model.zero_alpha;
                const auto defined = [&ctx](
                                         const std::string &id, const char *field, const std::string &value,
                                         std::initializer_list<std::string_view> values
                                     )
                {
                    if (std::find(values.begin(), values.end(), value) != values.end())
                    {
                        return true;
                    }
                    std::string message = "3MF texture " + id;
                    message += ": ";
                    message += field;
                    message += " '";
                    message += value;
                    message += "' is not one the 3MF specification defines";
                    ctx.fail(message);
                    return false;
                };
                for (const auto &[id, texture] : model.textures)
                {
                    if (!defined(id, "tile style", texture.tile_u, { "wrap", "mirror", "clamp", "none" }) ||
                        !defined(id, "tile style", texture.tile_v, { "wrap", "mirror", "clamp", "none" }) ||
                        !defined(id, "filter", texture.filter, { "auto", "linear", "nearest" }))
                    {
                        return false;
                    }
                }
                out.three_mf_textures = std::move(model.textures);
                if (model.unit)
                {
                    out.meters_per_unit = named_unit_meters(
                        *model.unit, { { "micron", 1e-6 },
                                       { "millimeter", 1e-3 },
                                       { "centimeter", 1e-2 },
                                       { "inch", 0.0254 },
                                       { "foot", 0.3048 },
                                       { "meter", 1.0 } }
                    );
                    if (out.meters_per_unit == 0.0)
                    {
                        ctx.fail("3MF unit '" + *model.unit + "' is not one the 3MF specification defines");
                        return false;
                    }
                }
            }
            else if (extension == ".ogex")
            {
                const std::map<std::string, std::vector<std::string>> metrics = assimp::ogex_declared_metrics(ctx.path);
                if (const auto up = metrics.find("up"); up != metrics.end())
                {
                    if (up->second.size() != 1 || (up->second[0] != R"("y")" && up->second[0] != R"("z")"))
                    {
                        ctx.fail(R"(OpenGEX up axis must be a single "y" or "z")");
                        return false;
                    }
                    out.ogex_y_up = up->second[0] == R"("y")";
                }
                for (const auto &[key, value] :
                     { std::pair<const char *, double *>{ "distance", &out.meters_per_unit },
                       std::pair<const char *, double *>{ "angle", &out.radians_per_angle_unit } })
                {
                    const auto found = metrics.find(key);
                    if (found == metrics.end())
                    {
                        continue;
                    }
                    const std::optional<double> number =
                        found->second.size() == 1 ? assimp::ogex_float(found->second[0]) : std::nullopt;
                    if (!number || !std::isfinite(*number) || *number <= 0.0)
                    {
                        ctx.fail(std::string("OpenGEX ") + key + " metric must be a single positive number");
                        return false;
                    }
                    *value = *number;
                }
            }
            else if (ifc_format(extension))
            {
                out.meters_per_unit = assimp::ifc_meters_per_unit(ctx.path);
            }
            return true;
        }
    } // namespace

    bool load_assimp(ImportContext &ctx, scene::Scene &out)
    {
        Assimp::Importer importer;
        const size_t slash = ctx.path.find_last_of("/\\");
        const std::string name = slash == std::string::npos ? ctx.path : ctx.path.substr(slash + 1);
        std::string extension = assimp::lower_extension(name);
        // Ogre registers the two-part .mesh.xml, which names its importer where .xml alone
        // does not.
        if (const size_t last_dot = name.find_last_of('.'); last_dot != std::string::npos && last_dot > 0)
        {
            const std::string inner = assimp::lower_extension(name.substr(0, last_dot));
            if (!inner.empty() && importer.IsExtensionSupported(inner + extension))
            {
                extension = inner + extension;
            }
        }
        if (!importer.IsExtensionSupported(extension))
        {
            ctx.fail("Assimp does not read '" + extension + "' files");
            return false;
        }

        const std::string reason = assimp::precheck(extension, ctx.path);
        if (!reason.empty())
        {
            ctx.fail(reason);
            return false;
        }

        Declared declared;
        if (!read_declared(extension, ctx, declared))
        {
            return false;
        }
        // Collada keeps its unit and up axis as authored when its <asset> block can be read:
        // SourceInfo records them and the conversion below rotates the root. Otherwise
        // Assimp's own conversion to meters and Y up stays on. The check reads the content,
        // so .xml files that hold Collada are treated alike.
        const assimp::ColladaAsset collada_asset = assimp::collada_declared_asset(ctx.path);
        if (collada_asset.read)
        {
            importer.SetPropertyBool(AI_CONFIG_IMPORT_COLLADA_IGNORE_UNIT_SIZE, true);
            importer.SetPropertyBool(AI_CONFIG_IMPORT_COLLADA_IGNORE_UP_DIRECTION, true);
        }
        // Assimp drops a Collada camera's orthographic extents and misreads one that states
        // both angles, so the scene reads the optics the node instances. It also drops the
        // skeleton root a controller instance names.
        assimp::ColladaNodes collada_nodes;
        if (collada_asset.read)
        {
            collada_nodes = assimp::collada_nodes(ctx.path);
        }

        install_assert_handler();

        // Reject motion-only files instead of synthesizing stick figures.
        importer.SetPropertyBool(AI_CONFIG_IMPORT_NO_SKELETON_MESHES, true);
        // Animation sidecars are unused and can make an otherwise valid mesh fail.
        importer.SetPropertyBool(AI_CONFIG_IMPORT_MD5_NO_ANIM_AUTOLOAD, true);
        // Resolve an MDL colormap beside the model before Assimp's built-in fallback.
        if (extension == ".mdl")
        {
            importer.SetPropertyString(AI_CONFIG_IMPORT_MDL_COLORMAP, normalized_directory(ctx.path) + "colormap.lmp");
        }
        // Preserve Unreal's authored two-sided and translucent face flags.
        if (extension == ".3d" || extension == ".uc")
        {
            importer.SetPropertyBool(AI_CONFIG_IMPORT_UNREAL_HANDLE_FLAGS, false);
        }
        // Prefer ASE's authored normals.
        if (extension == ".ase" || extension == ".ask")
        {
            importer.SetPropertyInteger(AI_CONFIG_IMPORT_ASE_RECONSTRUCT_NORMALS, 0);
        }

        // Triangulate stays on: without it SortByPType splits a mesh that mixes triangles and
        // polygons, dropping UV channels above the first gap and the morph targets' names and
        // weights. Assimp formats therefore record no polygon sizes. The node hierarchy stays
        // as authored and missing normals are left to the renderer. After conversion,
        // project_uvs turns texture projections into UV sets (Assimp's GenUVCoords leaves box
        // projections uninitialized) and join_identical_vertices joins vertices.
        const unsigned int flags = aiProcess_Triangulate | aiProcess_SortByPType | aiProcess_ValidateDataStructure;
        // OFF vertex colours go into the mesh before SortByPType renumbers its vertices.
        const bool off = extension == ".off";

        std::vector<std::string> &assertions = assertion_log();
        assertions.clear();
        const aiScene *source = importer.ReadFile(ctx.path, off ? aiProcess_ValidateDataStructure : flags);
        bool off_colors_read = true;
        if (off && source != nullptr && source->mRootNode != nullptr)
        {
            // The importer owns the scene, which it hands out const and post-processes in place.
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
            off_colors_read = use_off_colors(*const_cast<aiScene *>(source), ctx);
            source = off_colors_read ? importer.ApplyPostProcessing(flags) : nullptr;
        }
        for (const std::string &assertion : assertions)
        {
            ctx.diagnostics.note(assertion);
        }
        assertions.clear();
        if (!off_colors_read)
        {
            return false;
        }

        if (source == nullptr || source->mRootNode == nullptr)
        {
            const char *error = importer.GetErrorString();
            ctx.fail(
                error != nullptr && *error != '\0' ? std::string("Assimp could not load the file: ") + error
                                                   : std::string("Assimp could not load the file")
            );
            return false;
        }
        if (source->mNumMeshes == 0)
        {
            ctx.fail("Assimp found no meshes");
            return false;
        }
        if (source->mNumMaterials >= std::numeric_limits<uint32_t>::max() || source->mNumMeshes >= scene::NONE)
        {
            ctx.fail("Assimp scene is too large");
            return false;
        }

        scene::Axis up = scene::Axis::Unknown;
        bool rotate_root = false;
        if (extension == ".ogex")
        {
            up = declared.ogex_y_up ? scene::Axis::PosY : scene::Axis::PosZ;
            rotate_root = up == scene::Axis::PosZ;
        }
        else if (collada_asset.read)
        {
            up = collada_asset.up == 'x'   ? scene::Axis::PosX
                 : collada_asset.up == 'z' ? scene::Axis::PosZ
                                           : scene::Axis::PosY;
            rotate_root = up != scene::Axis::PosY;
        }
        else if (ac3d_format(extension))
        {
            up = scene::Axis::PosY;
        }
        else if (z_up_format(extension))
        {
            up = scene::Axis::PosZ;
            rotate_root = true;
        }
        read_source(out, *source, up, collada_asset.read ? collada_asset.meters_per_unit : declared.meters_per_unit);
        if (const aiImporterDesc *description = importer.GetImporterInfo(importer.GetImporterIndex(extension.c_str()));
            description != nullptr && description->mName != nullptr)
        {
            out.extras.properties.push_back({ "assimp_importer", description->mName });
        }
        bool three_mf_zero_alpha_opaque = true;
        if (extension == ".3mf")
        {
            const assimp::ThreeMfZeroAlpha zero_alpha = declared.three_mf_zero_alpha;
            three_mf_zero_alpha_opaque = zero_alpha != assimp::ThreeMfZeroAlpha::Transparent;
            if (zero_alpha == assimp::ThreeMfZeroAlpha::Ambiguous)
            {
                ctx.diagnostics.note(
                    "3MF colors with alpha 00 read as opaque: Assimp gives colors without alpha the same zero alpha"
                );
            }
        }
        const bool material_zero_alpha_opaque = extension == ".dxf" || extension == ".irr" || extension == ".irrmesh" ||
                                                (extension == ".3mf" && three_mf_zero_alpha_opaque);
        // Assimp reads Collada from .xml too; collada_asset recognizes it by its content.
        const bool collada = extension == ".dae" || collada_asset.read;
        const assimp::MaterialMap materials = assimp::read_materials(
            *source, extension, collada, ctx, out, material_zero_alpha_opaque, declared.three_mf_textures
        );

        MeshTable table;
        table.source = source;
        table.extension = extension;
        table.fixes = geometry_fixes(*source, extension, three_mf_zero_alpha_opaque);
        table.materials = &materials;
        table.converted.resize(source->mNumMeshes);
        table.converted_flags.resize(source->mNumMeshes, 0);
        table.meshes = &out.meshes;
        table.ctx = &ctx;
        std::vector<std::vector<uint32_t>> mesh_lists;
        table.mesh_lists = &mesh_lists;
        if (!read_nodes(*source, table, out, ctx))
        {
            return false;
        }

        if (ac3d_format(extension) && !restore_ac3d_locations(assimp::ac3d_objects(ctx.path), ctx, out))
        {
            return false;
        }
        if (ifc_format(extension) && !undo_ifc_root_conversion(out.nodes.front()))
        {
            ctx.fail("IFC root placement is degenerate");
            return false;
        }
        if (rotate_root)
        {
            fix_root_transform(out.nodes.front(), up);
        }

        // The lookup covers the authored nodes only, so the camera and light helpers appended
        // below never satisfy a name another item references.
        const assimp::NodeLookup nodes = assimp::nodes_by_name(out);
        if (!assimp::read_skins(*source, mesh_lists, nodes, ctx, out))
        {
            return false;
        }
        if (collada)
        {
            set_skeleton_roots(collada_nodes.skeletons, nodes, out);
        }
        assimp::read_morph_targets(*source, mesh_lists, ctx, out);
        const std::vector<uint32_t> uv_set_counts = assimp::material_uv_set_counts(*source, extension);
        std::optional<assimp::X3dGeometries> x3d_geometries; // read when a projection needs it
        for (size_t m = 0; m < out.meshes.size(); m++)
        {
            for (size_t p = 0; p < out.meshes[m].primitives.size(); p++)
            {
                scene::Primitive &primitive = out.meshes[m].primitives[p];
                const uint32_t source_mesh = mesh_lists[m][p];
                const unsigned int material = source->mMeshes[source_mesh]->mMaterialIndex;
                if (material < source->mNumMaterials && materials.by_material[material] != scene::NONE)
                {
                    std::vector<assimp::UvProjection> projections =
                        assimp::material_projections(*source->mMaterials[material]).projections;
                    if (!projections.empty() && (extension == ".x3d" || extension == ".x3db"))
                    {
                        if (!x3d_geometries)
                        {
                            x3d_geometries = assimp::x3d_geometries(ctx.path);
                        }
                        const bool matched = x3d_geometries->meshes.size() == source->mNumMeshes;
                        if (matched && !x3d_geometries->meshes[source_mesh].appearance)
                        {
                            // Material 0 is another Shape's; this one draws untextured.
                            projections.clear();
                        }
                        else
                        {
                            use_x3d_default_coordinates(
                                matched ? &x3d_geometries->meshes[source_mesh] : nullptr, projections, ctx
                            );
                        }
                    }
                    if (!projections.empty() && primitive.vertices.uvs.size() != uv_set_counts[material])
                    {
                        ctx.diagnostics.note(
                            "mesh '" + out.meshes[m].name + "': its projected UV sets start at " +
                            std::to_string(primitive.vertices.uvs.size()) + ", its material reads them from " +
                            std::to_string(uv_set_counts[material])
                        );
                    }
                    assimp::project_uvs(primitive, projections);
                }
                assimp::join_identical_vertices(primitive);
            }
        }
        const std::map<std::string, assimp::OgexCamera> ogex_cameras =
            extension == ".ogex" ? assimp::ogex_cameras(ctx.path) : std::map<std::string, assimp::OgexCamera>();
        if (!assimp::read_cameras_and_lights(
                *source, extension, declared.radians_per_angle_unit, collada_nodes.cameras, ogex_cameras, nodes, ctx,
                out
            ))
        {
            return false;
        }
        if (extension == ".x3d" || extension == ".x3db")
        {
            apply_x3d_light_fields(assimp::x3d_light_fields(ctx.path), ctx, out);
        }
        // Weights channels address the morph targets, so animations come last.
        fit_animated_nodes(*source, nodes, ctx, out);
        assimp::read_animations(*source, extension, nodes, ctx, out);

        scene::SceneRoot root;
        root.nodes.push_back(0);
        out.scenes.push_back(std::move(root));
        out.default_scene = 0;
        return true;
    }
} // namespace importer
