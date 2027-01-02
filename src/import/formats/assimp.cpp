#include "src/import/formats/formats.h"

#include "src/import/context.h"
#include "src/import/formats/assimp_animation.h"
#include "src/import/formats/assimp_geometry.h"
#include "src/import/formats/assimp_materials.h"
#include "src/import/formats/assimp_objects.h"
#include "src/import/registry.h"
#include "src/math/dlinalg.h"
#include "src/platform/path.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/AssertHandler.h>
#include <assimp/Importer.hpp>
#include <assimp/anim.h>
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
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "miniz.h"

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
            std::ranges::replace(out, '\\', '/');
            return out;
        }

        std::string lower_extension(const std::string &name)
        {
            const size_t start = name.find_last_of('.');
            std::string out = start == std::string::npos ? std::string() : name.substr(start);
            std::ranges::transform(
                out, out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); }
            );
            return out;
        }

        // Z-up formats whose importers keep the authored axes. OpenGEX can declare another up axis,
        // which Assimp parses and drops; Z is its default.
        bool z_up_format(const std::string &extension)
        {
            return extension == ".blend" || extension == ".smd" || extension == ".hmp" || extension == ".ter" ||
                   extension == ".bsp" || extension == ".pk3" || extension == ".3d" || extension == ".cob" ||
                   extension == ".scn" || extension == ".amf" || extension == ".3mf" || extension == ".ogex";
        }

        constexpr scene::dquat kZUpRotation = { -0.70710678118654752, 0.0, 0.0, 0.70710678118654752 };

        scene::dmat4 to_matrix(const scene::Trs &trs)
        {
            return from_trs(trs.translation, trs.rotation, trs.scale);
        }

        // `axis` is a unit vector.
        scene::dvec3 unit_perpendicular(const scene::dvec3 &axis)
        {
            const scene::dvec3 other =
                std::fabs(axis.x) < 0.9 ? scene::dvec3{ 1.0, 0.0, 0.0 } : scene::dvec3{ 0.0, 1.0, 0.0 };
            const scene::dvec3 perpendicular = cross(axis, other);
            return perpendicular / std::sqrt(dot(perpendicular, perpendicular));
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
            return normalize(q);
        }

        bool finite(const scene::Trs &trs)
        {
            const std::array<double, 10> values = { trs.translation.x, trs.translation.y, trs.translation.z,
                                                    trs.rotation.x,    trs.rotation.y,    trs.rotation.z,
                                                    trs.rotation.w,    trs.scale.x,       trs.scale.y,
                                                    trs.scale.z };
            return std::ranges::all_of(values, [](double value) { return std::isfinite(value); });
        }

        // Fills `out` with a translation, rotation and scale close to the matrix. False when
        // they do not reproduce it: a projective bottom row, shear, columns that are not
        // otherwise orthogonal, or a value that is not finite.
        bool decompose(const scene::dmat4 &matrix, scene::Trs &out)
        {
            const std::array<double, 16> &m = matrix.m;
            if (!std::ranges::all_of(m, [](double value) { return std::isfinite(value); }))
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
                axes[i] = columns[i] / scale[i];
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
                const double magnitude = std::sqrt(dot(completed, completed));
                // Parallel columns are no rotation; the perpendicular only keeps `out` finite.
                axes[free] = magnitude > 0.0 ? completed / magnitude : unit_perpendicular(axes[(free + 1) % 3]);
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
            const scene::dmat4 rebuilt = to_matrix(out);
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

        // Maps every vertex (x, y, z) to (x, z, -y).
        void turn_z_up(scene::Node &root)
        {
            if (root.local.matrix.has_value())
            {
                root.local.matrix = to_dmat4(kZUpRotation) * *root.local.matrix;
                return;
            }
            root.local.trs.translation = rotate(kZUpRotation, root.local.trs.translation);
            root.local.trs.rotation = kZUpRotation * root.local.trs.rotation;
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
                    if (!std::ranges::all_of(m, [](double value) { return std::isfinite(value); }))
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

        assimp::GeometryFixes geometry_fixes(const std::string &extension)
        {
            assimp::GeometryFixes fixes;
            fixes.extension = extension;
            fixes.reverse_winding =
                extension == ".ter" || extension == ".hmp" || extension == ".bsp" || extension == ".pk3";
            fixes.flip_v = extension == ".hmp" || extension == ".bsp" || extension == ".pk3";
            fixes.amf_default_white = extension == ".amf";
            fixes.zero_alpha_opaque = extension == ".irr" || extension == ".irrmesh" || extension == ".3mf";
            fixes.synthetic_alpha = extension == ".dxf";
            return fixes;
        }

        // Converts each aiMesh once. A node's mesh list, after dropping meshes without a
        // primitive, selects one scene mesh; later nodes listing the same set reuse it. The
        // aiMesh indices behind each scene mesh are kept for the skin and morph target readers,
        // which work per scene mesh.
        struct MeshTable
        {
            const aiScene *source = nullptr;
            assimp::GeometryFixes fixes;
            const std::vector<uint32_t> *materials = nullptr;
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
                    if (converted_flags[index] == 0)
                    {
                        const uint32_t material =
                            mesh.mMaterialIndex < materials->size() ? (*materials)[mesh.mMaterialIndex] : scene::NONE;
                        if (!assimp::read_primitive(mesh, material, fixes, normal_notes, *ctx, converted[index]))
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

        void read_source(scene::Scene &out, const aiScene &source)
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
        }

        // The XML of an AMF file inside a zip archive, as the format allows and slicers write it,
        // which Assimp does not open. Empty for a plain AMF file.
        std::string unzipped_amf(const std::string &path)
        {
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
            std::string text;
            if (in.peek() != 'P')
            {
                return text;
            }
            const std::string packed{ std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
            mz_zip_archive archive{};
            if (mz_zip_reader_init_mem(&archive, packed.data(), packed.size(), 0) == MZ_FALSE)
            {
                return text;
            }
            for (mz_uint i = 0; i < mz_zip_reader_get_num_files(&archive) && text.empty(); i++)
            {
                std::array<char, MZ_ZIP_MAX_ARCHIVE_FILENAME_SIZE> name{};
                mz_zip_reader_get_filename(&archive, i, name.data(), static_cast<mz_uint>(name.size()));
                size_t size = 0;
                if (void *const entry = lower_extension(name.data()) == ".amf"
                                            ? mz_zip_reader_extract_to_heap(&archive, i, &size, 0)
                                            : nullptr)
                {
                    text.assign(static_cast<const char *>(entry), size);
                    mz_free(entry);
                }
            }
            mz_zip_reader_end(&archive);
            return text;
        }
    } // namespace

    bool load_assimp(ImportContext &ctx, scene::Scene &out)
    {
        Assimp::Importer importer;
        const size_t slash = ctx.path.find_last_of("/\\");
        const std::string name = slash == std::string::npos ? ctx.path : ctx.path.substr(slash + 1);
        std::string extension = lower_extension(name);
        // Ogre registers the two-part .mesh.xml, which names its importer where .xml alone
        // does not.
        if (const size_t last_dot = name.find_last_of('.'); last_dot != std::string::npos && last_dot > 0)
        {
            const std::string inner = lower_extension(name.substr(0, last_dot));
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
        // Prefer ASE's authored normals.
        if (extension == ".ase" || extension == ".ask")
        {
            importer.SetPropertyInteger(AI_CONFIG_IMPORT_ASE_RECONSTRUCT_NORMALS, 0);
        }

        // Triangulate stays on: without it SortByPType splits a mesh that mixes triangles and
        // polygons, dropping UV channels above the first gap and the morph targets' names and
        // weights. Assimp formats therefore record no polygon sizes. The node hierarchy stays
        // as authored and missing normals are left to the renderer. join_identical_vertices joins
        // vertices after conversion.
        const unsigned int flags =
            aiProcess_Triangulate | aiProcess_SortByPType | aiProcess_GenUVCoords | aiProcess_ValidateDataStructure;

        std::vector<std::string> &assertions = assertion_log();
        assertions.clear();
        const std::string amf = extension == ".amf" ? unzipped_amf(ctx.path) : std::string();
        const aiScene *source = amf.empty() ? importer.ReadFile(ctx.path, flags)
                                            : importer.ReadFileFromMemory(amf.data(), amf.size(), flags, "amf");
        for (const std::string &assertion : assertions)
        {
            ctx.diagnostics.note(assertion);
        }
        assertions.clear();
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

        read_source(out, *source);
        const int importer_index = importer.GetPropertyInteger("importerIndex");
        const aiImporterDesc *description =
            importer_index >= 0 ? importer.GetImporterInfo(static_cast<size_t>(importer_index)) : nullptr;
        const std::string importer_name =
            description != nullptr && description->mName != nullptr ? description->mName : "";
        if (!importer_name.empty())
        {
            out.extras.properties.push_back({ "assimp_importer", importer_name });
        }
        // Collada files can also end in .xml.
        const bool collada = importer_name.starts_with("Collada");
        const bool material_zero_alpha_opaque =
            extension == ".dxf" || extension == ".irr" || extension == ".irrmesh" || extension == ".3mf";
        const std::vector<uint32_t> materials =
            assimp::read_materials(*source, extension, collada, material_zero_alpha_opaque, ctx, out);

        MeshTable table;
        table.source = source;
        table.fixes = geometry_fixes(extension);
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

        if (collada && !out.nodes.front().local.matrix.has_value())
        {
            // Assimp scales the root to meters, but not the cameras' clip planes or the lights'
            // attenuation, so the scene keeps the file's unit. The root holds nothing else but the
            // rotation of the up axis.
            scene::dvec3 &scale = out.nodes.front().local.trs.scale;
            out.source.meters_per_unit = std::max(scale.x, 0.0);
            scale = { 1.0, 1.0, 1.0 };
        }
        if (z_up_format(extension))
        {
            turn_z_up(out.nodes.front());
            out.source.up = scene::Axis::PosZ;
        }

        // The lookup covers the authored nodes only, so the camera and light helpers appended
        // below never satisfy a name another item references.
        const assimp::NodeLookup nodes = assimp::nodes_by_name(out);
        if (!assimp::read_skins(*source, mesh_lists, nodes, ctx, out))
        {
            return false;
        }
        assimp::read_morph_targets(*source, mesh_lists, ctx, out);
        for (scene::Mesh &mesh : out.meshes)
        {
            std::ranges::for_each(mesh.primitives, assimp::join_identical_vertices);
        }
        if (!assimp::read_cameras_and_lights(*source, extension, collada, nodes, ctx, out))
        {
            return false;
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

    std::vector<std::string> assimp_extensions()
    {
        const Assimp::Importer importer;
        std::vector<std::string> out;
        for (size_t i = 0; i < importer.GetImporterCount(); ++i)
        {
            const aiImporterDesc *description = importer.GetImporterInfo(i);
            if (description == nullptr || description->mFileExtensions == nullptr)
            {
                continue;
            }
            // Space-separated, without dots; the Ogre importer lists the two-part "mesh.xml".
            const std::string_view list = description->mFileExtensions;
            size_t start = 0;
            while (start < list.size())
            {
                const size_t end = std::min(list.find(' ', start), list.size());
                if (end > start)
                {
                    std::string extension = ".";
                    for (const char c : list.substr(start, end - start))
                    {
                        extension += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    }
                    out.push_back(std::move(extension));
                }
                start = end + 1;
            }
        }
        std::ranges::sort(out);
        const auto [first, last] = std::ranges::unique(out);
        out.erase(first, last);
        return out;
    }
} // namespace importer
