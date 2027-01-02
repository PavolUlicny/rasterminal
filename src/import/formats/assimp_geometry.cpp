#include "src/import/formats/assimp_geometry.h"

#include "src/import/byte_reader.h"
#include "src/import/context.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/color4.h>
#include <assimp/defs.h>
#include <assimp/mesh.h>
#include <assimp/types.h>
#include <assimp/vector3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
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

        void append_words(std::vector<uint32_t> &out, float value)
        {
            uint32_t word = 0;
            std::memcpy(&word, &value, sizeof(word));
            out.push_back(word);
        }

        void append_words(std::vector<uint32_t> &out, uint32_t value)
        {
            out.push_back(value);
        }

        void append_words(std::vector<uint32_t> &out, const vec2 &value)
        {
            append_words(out, value.x);
            append_words(out, value.y);
        }

        void append_words(std::vector<uint32_t> &out, const vec3 &value)
        {
            append_words(out, value.x);
            append_words(out, value.y);
            append_words(out, value.z);
        }

        void append_words(std::vector<uint32_t> &out, const vec4 &value)
        {
            append_words(out, value.x);
            append_words(out, value.y);
            append_words(out, value.z);
            append_words(out, value.w);
        }

        void append_words(std::vector<uint32_t> &out, const std::array<uint16_t, 4> &value)
        {
            out.insert(out.end(), value.begin(), value.end());
        }

        // Calls visit(values, per_vertex) for every per-vertex array of the primitive, where one
        // vertex owns per_vertex consecutive elements. The morph shapes must be dense.
        template <typename PrimitiveT, typename Visit> void for_each_vertex_stream(PrimitiveT &primitive, Visit &visit)
        {
            auto &vertices = primitive.vertices;
            visit(vertices.positions, 1);
            visit(vertices.normals, 1);
            visit(vertices.tangents, 1);
            for (auto &set : vertices.uvs)
            {
                visit(set.values, 1);
            }
            for (auto &set : vertices.colors)
            {
                visit(set.values, 1);
            }
            for (auto &set : vertices.joints)
            {
                visit(set.joints, 1);
                visit(set.weights, 1);
            }
            visit(vertices.source_position, 1);
            for (auto &attribute : vertices.custom)
            {
                visit(attribute.values, attribute.components);
            }
            for (auto &target : primitive.targets)
            {
                for (auto &shape : target.shapes)
                {
                    visit(shape.positions, 1);
                    visit(shape.normals, 1);
                    visit(shape.tangents, 1);
                    for (auto &set : shape.uvs)
                    {
                        visit(set, 1);
                    }
                    for (auto &set : shape.colors)
                    {
                        visit(set, 1);
                    }
                }
            }
        }

        // A vertex's key is the bit pattern of all its values, `width` words per vertex.
        struct KeyHash
        {
            const std::vector<uint32_t> *keys = nullptr;
            size_t width = 0;

            size_t operator()(uint32_t vertex) const
            {
                uint64_t hash = 14695981039346656037ULL;
                const size_t begin = static_cast<size_t>(vertex) * width;
                for (size_t i = begin; i < begin + width; i++)
                {
                    hash = (hash ^ (*keys)[i]) * 1099511628211ULL;
                }
                return static_cast<size_t>(hash);
            }
        };

        struct KeyEqual
        {
            const std::vector<uint32_t> *keys = nullptr;
            size_t width = 0;

            bool operator()(uint32_t a, uint32_t b) const
            {
                const auto first = keys->begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(a) * width);
                const auto second = keys->begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * width);
                return std::equal(first, first + static_cast<std::ptrdiff_t>(width), second);
            }
        };

    } // namespace

    void join_identical_vertices(scene::Primitive &primitive)
    {
        const size_t count = primitive.vertices.count();
        const auto sparse = [](const scene::MorphTarget &target) {
            return std::ranges::any_of(
                target.shapes, [](const scene::MorphShape &shape) { return !shape.vertices.empty(); }
            );
        };
        if (count == 0 || primitive.indices.empty() || std::ranges::any_of(primitive.targets, sparse))
        {
            return;
        }

        bool dense = true;
        auto check = [&](const auto &values, size_t per_vertex)
        { dense = dense && (values.empty() || values.size() == count * per_vertex); };
        for_each_vertex_stream(std::as_const(primitive), check);
        if (!dense)
        {
            return;
        }

        std::vector<uint32_t> keys;
        size_t vertex = 0;
        auto append = [&](const auto &values, size_t per_vertex)
        {
            for (size_t k = 0; k < per_vertex && !values.empty(); k++)
            {
                append_words(keys, values[(vertex * per_vertex) + k]);
            }
        };
        for_each_vertex_stream(std::as_const(primitive), append);
        const size_t width = keys.size();
        keys.reserve(width * count);
        for (vertex = 1; vertex < count; vertex++)
        {
            for_each_vertex_stream(std::as_const(primitive), append);
        }

        std::vector<char> used(count, 0);
        for (const uint32_t index : primitive.indices)
        {
            used[index] = 1;
        }
        std::unordered_map<uint32_t, uint32_t, KeyHash, KeyEqual> first_of(
            count, KeyHash{ &keys, width }, KeyEqual{ &keys, width }
        );
        std::vector<uint32_t> remap(count, scene::NONE);
        std::vector<uint32_t> kept;
        for (uint32_t v = 0; v < count; v++)
        {
            if (used[v] == 0)
            {
                continue;
            }
            const auto [found, inserted] = first_of.emplace(v, static_cast<uint32_t>(kept.size()));
            if (inserted)
            {
                kept.push_back(v);
            }
            remap[v] = found->second;
        }
        if (kept.size() == count)
        {
            return;
        }

        std::ranges::transform(
            primitive.indices, primitive.indices.begin(), [&remap](uint32_t index) { return remap[index]; }
        );
        auto gather = [&](auto &values, size_t per_vertex)
        {
            if (values.empty())
            {
                return;
            }
            std::remove_reference_t<decltype(values)> joined;
            joined.reserve(kept.size() * per_vertex);
            for (const uint32_t v : kept)
            {
                for (size_t k = 0; k < per_vertex; k++)
                {
                    joined.push_back(values[(static_cast<size_t>(v) * per_vertex) + k]);
                }
            }
            values = std::move(joined);
        };
        for_each_vertex_stream(primitive, gather);
    }

    std::vector<char> referenced_vertices(const aiMesh &mesh)
    {
        std::vector<char> used(mesh.mNumVertices, 0);
        for (unsigned int f = 0; f < mesh.mNumFaces; f++)
        {
            const aiFace &face = mesh.mFaces[f];
            for (unsigned int corner = 0; face.mIndices != nullptr && corner < face.mNumIndices; corner++)
            {
                if (face.mIndices[corner] < mesh.mNumVertices)
                {
                    used[face.mIndices[corner]] = 1;
                }
            }
        }
        return used;
    }

    bool read_primitive(
        const aiMesh &mesh,
        uint32_t material,
        const GeometryFixes &fixes,
        std::unordered_set<std::string> &normal_notes,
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
        out.material = material;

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

        const std::vector<char> used = referenced_vertices(mesh);
        // Assimp's 3DS and ASE readers compute normals themselves and give a degenerate face a
        // NaN or zero one, so an unusable normal drops the mesh's normals instead of the file.
        bool keep_normals = mesh.HasNormals();
        if (keep_normals)
        {
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const aiVector3D &normal = mesh.mNormals[v];
                const bool non_finite = !finite(normal);
                const bool zero = !non_finite && normal.x == 0.0f && normal.y == 0.0f && normal.z == 0.0f;
                if (used[v] != 0 && (non_finite || zero))
                {
                    const std::string name = mesh.mName.C_Str();
                    if (name.empty() || normal_notes.insert(name).second)
                    {
                        // The renderer generates normals for triangles only.
                        ctx.diagnostics.note(
                            "Assimp mesh '" + name + "' normal " + std::to_string(v) +
                            (zero ? " is zero" : " is not finite") + ", so the mesh's normals are " +
                            (out.topology == scene::Topology::Triangles ? "generated" : "dropped")
                        );
                    }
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
                // GenUVCoords divides by the extent of a flat mesh.
                const aiVector3D &uv = mesh.mTextureCoords[k][v];
                const float x = finite(uv.x) ? uv.x : 0.0f;
                float y = one_component || !finite(uv.y) ? 0.0f : uv.y;
                if (fixes.flip_v)
                {
                    y = 1.0f - y;
                }
                set.values.emplace_back(x, y);
            }
            out.vertices.uvs.push_back(std::move(set));
        }

        for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_COLOR_SETS; k++)
        {
            const aiColor4D *const colors = mesh.mColors[k];
            if (!mesh.HasVertexColors(k))
            {
                continue;
            }
            // Assimp reads the color bytes of old Blender files as signed.
            if (fixes.extension == ".blend" &&
                std::any_of(
                    colors, colors + mesh.mNumVertices, [](const aiColor4D &color)
                    { return color.r < 0.0f || color.g < 0.0f || color.b < 0.0f || color.a < 0.0f; }
                ))
            {
                continue;
            }
            scene::ColorSet set;
            // The 3MF core specification states its colors in sRGB.
            if (fixes.extension == ".3mf")
            {
                set.space = scene::ColorSpace::SRGB;
            }
            set.values.reserve(mesh.mNumVertices);
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                if (used[v] == 0)
                {
                    set.values.emplace_back();
                    continue;
                }
                const aiColor4D &color = colors[v];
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
                if (!fixes.synthetic_alpha && a < 1.0)
                {
                    set.has_alpha = true;
                }
                set.values.emplace_back(
                    static_cast<float>(r), static_cast<float>(g), static_cast<float>(b), static_cast<float>(a)
                );
            }
            out.vertices.colors.push_back(std::move(set));
        }

        return true;
    }
} // namespace importer::assimp
