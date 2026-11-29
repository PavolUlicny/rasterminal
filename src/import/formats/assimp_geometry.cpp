#include "src/import/formats/assimp_geometry.h"

#include "src/import/byte_reader.h"
#include "src/import/context.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/color4.h>
#include <assimp/defs.h>
#include <assimp/material.h>
#include <assimp/mesh.h>
#include <assimp/scene.h>
#include <assimp/types.h>
#include <assimp/vector3.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        bool finite(ai_real value)
        {
            return std::isfinite(value);
        }

        bool finite(const aiVector3D &value)
        {
            return finite(value.x) && finite(value.y) && finite(value.z);
        }

        bool finite(const aiColor4D &value)
        {
            return finite(value.r) && finite(value.g) && finite(value.b) && finite(value.a);
        }

        // Whether a vertex alpha is authored rather than an importer's fill value, tested on the
        // value after the extension's defaults and before OFF's 0..255 channels are scaled.
        bool alpha_authored(const std::string &extension, double alpha)
        {
            if (extension == ".off")
            {
                return alpha != 1.0 && alpha != 255.0;
            }
            if (extension == ".irr" || extension == ".irrmesh" || extension == ".3mf")
            {
                return alpha > 0.0 && alpha < 1.0;
            }
            return alpha < 1.0;
        }

        bool read_indices(
            const aiMesh &mesh, size_t corners, bool reverse_winding, ImportContext &ctx, scene::Primitive &out
        )
        {
            size_t index_count = 0;
            if (!checked_mul(static_cast<size_t>(mesh.mNumFaces), corners, index_count))
            {
                ctx.fail("Assimp scene is too large");
                return false;
            }
            out.indices.reserve(index_count);
            for (unsigned int f = 0; f < mesh.mNumFaces; f++)
            {
                const aiFace &face = mesh.mFaces[f];
                if (face.mIndices == nullptr || face.mNumIndices != corners)
                {
                    ctx.fail("Assimp mesh '" + std::string(mesh.mName.C_Str()) + "' has a malformed face");
                    return false;
                }
                for (unsigned int corner = 0; corner < face.mNumIndices; corner++)
                {
                    if (face.mIndices[corner] >= mesh.mNumVertices)
                    {
                        ctx.fail("Assimp mesh '" + std::string(mesh.mName.C_Str()) + "' has a malformed face");
                        return false;
                    }
                }
                out.indices.push_back(face.mIndices[0]);
                if (corners == 3 && reverse_winding)
                {
                    out.indices.push_back(face.mIndices[2]);
                    out.indices.push_back(face.mIndices[1]);
                }
                else
                {
                    for (unsigned int corner = 1; corner < face.mNumIndices; corner++)
                    {
                        out.indices.push_back(face.mIndices[corner]);
                    }
                }
            }
            return true;
        }
    } // namespace

    // Disabling Unreal's flag handling exposes the weapon-attachment placeholder.
    bool is_weapon_placeholder(const aiScene &scene, const std::string &extension, const aiMesh &mesh)
    {
        if ((extension != ".3d" && extension != ".uc") || mesh.mMaterialIndex >= scene.mNumMaterials)
        {
            return false;
        }
        aiString name;
        return scene.mMaterials[mesh.mMaterialIndex]->Get(AI_MATKEY_NAME, name) == AI_SUCCESS &&
               std::strcmp(name.C_Str(), "$WeaponTag$") == 0;
    }

    bool read_primitive(
        const aiMesh &mesh,
        const std::vector<uint32_t> &material_map,
        const GeometryFixes &fixes,
        ImportContext &ctx,
        scene::Primitive &out
    )
    {
        size_t corners = 0;
        if ((mesh.mPrimitiveTypes & aiPrimitiveType_TRIANGLE) != 0)
        {
            out.topology = scene::Topology::Triangles;
            corners = 3;
        }
        else if ((mesh.mPrimitiveTypes & aiPrimitiveType_LINE) != 0)
        {
            out.topology = scene::Topology::Lines;
            corners = 2;
        }
        else if ((mesh.mPrimitiveTypes & aiPrimitiveType_POINT) != 0)
        {
            out.topology = scene::Topology::Points;
            corners = 1;
        }
        else
        {
            return true;
        }

        out.name = mesh.mName.C_Str();
        out.material = mesh.mMaterialIndex < material_map.size() ? material_map[mesh.mMaterialIndex] : scene::NONE;

        if (!read_indices(mesh, corners, fixes.reverse_winding, ctx, out))
        {
            return false;
        }

        out.vertices.positions.reserve(mesh.mNumVertices);
        for (unsigned int v = 0; v < mesh.mNumVertices; v++)
        {
            const aiVector3D &position = mesh.mVertices[v];
            out.vertices.positions.emplace_back(position.x, position.y, position.z);
        }

        bool keep_normals = mesh.HasNormals();
        if (keep_normals)
        {
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const aiVector3D &normal = mesh.mNormals[v];
                if (!finite(normal) || (normal.x == 0.0f && normal.y == 0.0f && normal.z == 0.0f))
                {
                    keep_normals = false;
                    break;
                }
            }
        }
        if (keep_normals)
        {
            out.vertices.normals.reserve(mesh.mNumVertices);
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const aiVector3D &normal = mesh.mNormals[v];
                out.vertices.normals.emplace_back(normal.x, normal.y, normal.z);
            }
            if (mesh.mTangents != nullptr && mesh.mBitangents != nullptr)
            {
                out.vertices.tangents.reserve(mesh.mNumVertices);
                for (unsigned int v = 0; v < mesh.mNumVertices; v++)
                {
                    const aiVector3D &normal = mesh.mNormals[v];
                    const aiVector3D &tangent = mesh.mTangents[v];
                    const aiVector3D &bitangent = mesh.mBitangents[v];
                    const aiVector3D cross_product(
                        (normal.y * tangent.z) - (normal.z * tangent.y),
                        (normal.z * tangent.x) - (normal.x * tangent.z), (normal.x * tangent.y) - (normal.y * tangent.x)
                    );
                    const float alignment = (cross_product.x * bitangent.x) + (cross_product.y * bitangent.y) +
                                            (cross_product.z * bitangent.z);
                    const float handedness = alignment < 0.0f ? -1.0f : 1.0f;
                    out.vertices.tangents.emplace_back(tangent.x, tangent.y, tangent.z, handedness);
                }
            }
        }

        for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_TEXTURECOORDS; k++)
        {
            if (!mesh.HasTextureCoords(k))
            {
                continue;
            }
            scene::UvSet set;
            if (mesh.mTextureCoordsNames != nullptr && mesh.mTextureCoordsNames[k] != nullptr)
            {
                set.name = mesh.mTextureCoordsNames[k]->C_Str();
            }
            set.values.reserve(mesh.mNumVertices);
            const bool one_component = mesh.mNumUVComponents[k] == 1;
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const aiVector3D &uv = mesh.mTextureCoords[k][v];
                float y = one_component ? 0.0f : uv.y;
                if (fixes.flip_v)
                {
                    y = 1.0f - y;
                }
                set.values.emplace_back(uv.x, y);
            }
            out.vertices.uvs.push_back(std::move(set));
        }

        if (!fixes.drop_colors)
        {
            for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_COLOR_SETS; k++)
            {
                if (!mesh.HasVertexColors(k))
                {
                    continue;
                }
                scene::ColorSet set;
                set.values.reserve(mesh.mNumVertices);
                for (unsigned int v = 0; v < mesh.mNumVertices; v++)
                {
                    const aiColor4D &color = mesh.mColors[k][v];
                    if (!finite(color))
                    {
                        ctx.fail("Assimp mesh '" + std::string(mesh.mName.C_Str()) + "' has a non-finite vertex color");
                        return false;
                    }
                    auto r = static_cast<double>(color.r);
                    auto g = static_cast<double>(color.g);
                    auto b = static_cast<double>(color.b);
                    auto a = static_cast<double>(color.a);
                    if (fixes.amf_default_white && r == 0.0 && g == 0.0 && b == 0.0 && a == 0.0)
                    {
                        r = g = b = a = 1.0;
                    }
                    else if (fixes.zero_alpha_opaque && a == 0.0)
                    {
                        a = 1.0;
                    }
                    if (!fixes.synthetic_alpha && alpha_authored(fixes.extension, a))
                    {
                        set.has_alpha = true;
                    }
                    const double scale = fixes.off_byte_colors ? 1.0 / 255.0 : 1.0;
                    set.values.emplace_back(
                        static_cast<float>(r * scale), static_cast<float>(g * scale), static_cast<float>(b * scale),
                        static_cast<float>(a * scale)
                    );
                }
                out.vertices.colors.push_back(std::move(set));
            }
        }

        return true;
    }
} // namespace importer::assimp
