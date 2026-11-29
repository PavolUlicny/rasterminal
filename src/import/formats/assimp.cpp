#include "src/import/formats/formats.h"

#include "src/import/context.h"
#include "src/import/formats/assimp_animation.h"
#include "src/import/formats/assimp_geometry.h"
#include "src/import/formats/assimp_materials.h"
#include "src/import/formats/assimp_objects.h"
#include "src/import/formats/assimp_prechecks.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/AssertHandler.h>
#include <assimp/Importer.hpp>
#include <assimp/color4.h>
#include <assimp/commonMetaData.h>
#include <assimp/config.h>
#include <assimp/importerdesc.h>
#include <assimp/material.h>
#include <assimp/matrix4x4.h>
#include <assimp/mesh.h>
#include <assimp/postprocess.h>
#include <assimp/quaternion.h>
#include <assimp/scene.h>
#include <assimp/types.h>
#include <assimp/vector3.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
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

        std::string lower_extension(const std::string &path)
        {
            const size_t pos = path.find_last_of('.');
            if (pos == std::string::npos || pos + 1 == path.size())
            {
                return {};
            }
            std::string out = path.substr(pos);
            std::transform(
                out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); }
            );
            return out;
        }

        std::string normalized_directory(const std::string &path)
        {
            const size_t slash = path.find_last_of("/\\");
            std::string out = slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
            std::replace(out.begin(), out.end(), '\\', '/');
            return out;
        }

        bool z_up_format(const std::string &extension, const std::string &path)
        {
            if (extension == ".ogex")
            {
                return assimp::ogex_declared_up_axis(path) != 'y';
            }
            return extension == ".blend" || extension == ".smd" || extension == ".hmp" || extension == ".ter" ||
                   extension == ".bsp" || extension == ".pk3" || extension == ".3d" || extension == ".cob" ||
                   extension == ".scn" || extension == ".amf" || extension == ".3mf" || extension == ".ac" ||
                   extension == ".acc" || extension == ".ac3d";
        }

        constexpr scene::dquat kZUpRotation = { -0.70710678118654752, 0.0, 0.0, 0.70710678118654752 };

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

        bool decomposed_matches(const aiMatrix4x4 &source, const scene::dmat4 &rebuilt)
        {
            double largest = 1.0;
            for (unsigned int row = 0; row < 4; row++)
            {
                for (unsigned int column = 0; column < 4; column++)
                {
                    largest = std::max(largest, std::fabs(static_cast<double>(source[row][column])));
                }
            }
            const double tolerance = 1e-5 * largest;
            for (unsigned int row = 0; row < 4; row++)
            {
                for (unsigned int column = 0; column < 4; column++)
                {
                    const double difference =
                        std::fabs(static_cast<double>(source[row][column]) - rebuilt.m[(column * 4) + row]);
                    if (!(difference <= tolerance))
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        void read_transform(const aiMatrix4x4 &source, scene::Transform &out)
        {
            aiVector3D scaling;
            aiQuaternion rotation;
            aiVector3D position;
            source.Decompose(scaling, rotation, position);

            scene::Trs trs;
            trs.translation = { static_cast<double>(position.x), static_cast<double>(position.y),
                                static_cast<double>(position.z) };
            trs.rotation = { static_cast<double>(rotation.x), static_cast<double>(rotation.y),
                             static_cast<double>(rotation.z), static_cast<double>(rotation.w) };
            trs.scale = { static_cast<double>(scaling.x), static_cast<double>(scaling.y),
                          static_cast<double>(scaling.z) };

            if (decomposed_matches(source, compose_trs(trs)))
            {
                out.trs = trs;
                return;
            }

            // Animation (task 3.6d) can only target a TRS.
            scene::dmat4 matrix;
            for (unsigned int row = 0; row < 4; row++)
            {
                for (unsigned int column = 0; column < 4; column++)
                {
                    matrix.m[(column * 4) + row] = static_cast<double>(source[row][column]);
                }
            }
            out.matrix = matrix;
        }

        // The old loader mapped every vertex (x, y, z) to (x, z, -y): -90 degrees about X on
        // the left of the root's own transform.
        void fix_root_transform(scene::Node &root)
        {
            if (root.local.matrix.has_value())
            {
                root.local.matrix = multiply(rotation_matrix(kZUpRotation), *root.local.matrix);
                return;
            }
            root.local.trs.translation = rotate(kZUpRotation, root.local.trs.translation);
            root.local.trs.rotation = multiply(kZUpRotation, root.local.trs.rotation);
        }

        bool is_weapon_placeholder(const aiScene &source, const std::string &extension, const aiMesh &mesh)
        {
            if ((extension != ".3d" && extension != ".uc") || mesh.mMaterialIndex >= source.mNumMaterials)
            {
                return false;
            }
            aiString name;
            return source.mMaterials[mesh.mMaterialIndex]->Get(AI_MATKEY_NAME, name) == AI_SUCCESS &&
                   std::strcmp(name.C_Str(), "$WeaponTag$") == 0;
        }

        assimp::GeometryFixes geometry_fixes(const aiScene &source, const std::string &extension)
        {
            assimp::GeometryFixes fixes;
            fixes.extension = extension;
            fixes.reverse_winding =
                extension == ".ter" || extension == ".hmp" || extension == ".bsp" || extension == ".pk3";
            fixes.flip_v = extension == ".hmp" || extension == ".bsp" || extension == ".pk3";
            fixes.amf_default_white = extension == ".amf";
            fixes.zero_alpha_opaque = extension == ".irr" || extension == ".irrmesh" || extension == ".3mf";
            fixes.synthetic_alpha = extension == ".dxf";

            if (extension != ".blend" && extension != ".off")
            {
                return fixes;
            }
            for (unsigned int i = 0; i < source.mNumMeshes; i++)
            {
                const aiMesh *mesh = source.mMeshes[i];
                for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_COLOR_SETS; k++)
                {
                    if (!mesh->HasVertexColors(k))
                    {
                        continue;
                    }
                    for (unsigned int v = 0; v < mesh->mNumVertices; v++)
                    {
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
            std::vector<scene::Primitive> converted;
            std::vector<char> converted_flags;
            std::map<std::vector<uint32_t>, uint32_t> by_list;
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
                    if (is_weapon_placeholder(*source, extension, mesh))
                    {
                        continue;
                    }
                    if (converted_flags[index] == 0)
                    {
                        if (!assimp::read_primitive(mesh, source->mNumMaterials, fixes, *ctx, converted[index]))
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

        void read_source(scene::Scene &out, const aiScene &source, bool z_up)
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
            out.source.up = z_up ? scene::Axis::PosZ : scene::Axis::Unknown;
        }
    } // namespace

    bool load_assimp(ImportContext &ctx, scene::Scene &out)
    {
        std::string extension = lower_extension(ctx.path);
        Assimp::Importer importer;
        // Ogre registers the two-part .mesh.xml extension.
        if (!importer.IsExtensionSupported(extension))
        {
            const size_t extension_pos = ctx.path.find_last_of('.');
            if (extension_pos > 0)
            {
                const std::string two = lower_extension(ctx.path.substr(0, extension_pos));
                if (!two.empty() && importer.IsExtensionSupported(two))
                {
                    extension = two;
                }
                else
                {
                    ctx.fail("Assimp does not read '" + extension + "' files");
                    return false;
                }
            }
            else
            {
                ctx.fail("Assimp does not read '" + extension + "' files");
                return false;
            }
        }

        const std::string reason = assimp::precheck(extension, ctx.path);
        if (!reason.empty())
        {
            ctx.fail(reason);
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

        unsigned int flags = aiProcess_Triangulate | aiProcess_SortByPType | aiProcess_JoinIdenticalVertices |
                             aiProcess_ValidateDataStructure | aiProcess_GenUVCoords | aiProcess_TransformUVCoords;
        // X3D stores one-byte booleans where TextureTransformStep reads four-byte enums.
        if (extension == ".x3d" || extension == ".x3db")
        {
            flags &= ~aiProcess_TransformUVCoords;
        }
        // The node hierarchy stays as authored and missing normals are left to the renderer.

        std::vector<std::string> &assertions = assertion_log();
        assertions.clear();
        const aiScene *source = importer.ReadFile(ctx.path, flags);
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

        const bool z_up = z_up_format(extension, ctx.path);
        read_source(out, *source, z_up);
        if (const aiImporterDesc *description = importer.GetImporterInfo(importer.GetImporterIndex(extension.c_str()));
            description != nullptr && description->mName != nullptr)
        {
            out.extras.properties.push_back({ "assimp_importer", description->mName });
        }
        assimp::read_materials(*source, extension, ctx, out);

        MeshTable table;
        table.source = source;
        table.extension = extension;
        table.fixes = geometry_fixes(*source, extension);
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

        if (z_up)
        {
            fix_root_transform(out.nodes.front());
        }

        // The lookup covers the authored nodes only, so the camera and light helpers appended
        // below never satisfy a name another item references.
        const assimp::NodeLookup nodes = assimp::nodes_by_name(out);
        assimp::read_skins(*source, mesh_lists, nodes, ctx, out);
        assimp::read_morph_targets(*source, mesh_lists, ctx, out);
        if (!assimp::read_cameras_and_lights(*source, nodes, ctx, out))
        {
            return false;
        }
        // Weights channels address the morph targets, so animations come last.
        assimp::read_animations(*source, nodes, ctx, out);

        scene::SceneRoot root;
        root.nodes.push_back(0);
        out.scenes.push_back(std::move(root));
        out.default_scene = 0;
        return true;
    }
} // namespace importer
