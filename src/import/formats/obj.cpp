#include "src/import/formats/formats.h"

#include "src/import/context.h"
#include "src/import/images.h"
#include "src/import/resources.h"
#include "src/import/triangulate.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <istream>
#include <streambuf>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

namespace importer
{
    namespace
    {
        // One line of `text` starting at `begin`, which moves past the line's terminator.
        // tinyobjloader ends lines at '\n' and at '\r', alone or before '\n', so the loaders
        // that scan text themselves split the same way.
        std::string_view next_line(std::string_view text, size_t &begin)
        {
            const size_t end = text.find_first_of("\r\n", begin);
            if (end == std::string_view::npos)
            {
                const std::string_view line = text.substr(begin);
                begin = text.size();
                return line;
            }
            const std::string_view line = text.substr(begin, end - begin);
            begin = end + 1;
            if (text[end] == '\r' && begin < text.size() && text[begin] == '\n')
            {
                begin++;
            }
            return line;
        }

        std::string_view as_text(const std::vector<uint8_t> &bytes)
        {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): char view of the same bytes
            return { reinterpret_cast<const char *>(bytes.data()), bytes.size() };
        }

        // OBJ and MTL continue a line on the next one when a backslash is its last
        // non-whitespace character; tinyobjloader does not join these, so the text is joined
        // before parsing, with one space in the backslash's place.
        std::string join_continuations(std::string_view text)
        {
            std::string joined;
            joined.reserve(text.size());
            size_t begin = 0;
            bool continued = false;
            while (begin < text.size())
            {
                std::string_view line = next_line(text, begin);
                if (continued)
                {
                    while (!line.empty() && (line.front() == ' ' || line.front() == '\t'))
                    {
                        line.remove_prefix(1);
                    }
                    joined.push_back(' ');
                }
                // Only the whitespace around a joining backslash goes; other lines stay as written.
                size_t content_end = line.size();
                while (content_end > 0 && (line[content_end - 1] == ' ' || line[content_end - 1] == '\t'))
                {
                    content_end--;
                }
                continued = content_end > 0 && line[content_end - 1] == '\\';
                if (continued)
                {
                    content_end--;
                    while (content_end > 0 && (line[content_end - 1] == ' ' || line[content_end - 1] == '\t'))
                    {
                        content_end--;
                    }
                }
                else
                {
                    content_end = line.size();
                }
                joined.append(line.substr(0, content_end));
                if (!continued)
                {
                    joined.push_back('\n');
                }
            }
            return joined;
        }

        bool is_smoothing_directive(std::string_view line)
        {
            size_t i = 0;
            while (i < line.size() && (std::isspace(static_cast<unsigned char>(line[i])) != 0))
            {
                i++;
            }
            // Match the complete `s` token, not prefixes such as `surf`.
            if (i >= line.size() || line[i] != 's')
            {
                return false;
            }
            size_t j = i + 1;
            if (j < line.size() && (std::isspace(static_cast<unsigned char>(line[j])) == 0))
            {
                return false;
            }
            // Ignore a malformed bare `s`.
            while (j < line.size() && (std::isspace(static_cast<unsigned char>(line[j])) != 0))
            {
                j++;
            }
            return j < line.size();
        }

        bool ends_in_continuation(std::string_view line)
        {
            size_t end = line.size();
            while (end > 0 && (line[end - 1] == ' ' || line[end - 1] == '\t' || line[end - 1] == '\r'))
            {
                end--;
            }
            return end > 0 && line[end - 1] == '\\';
        }

        // What one streaming pass over the OBJ finds. tinyobjloader maps absent smoothing and
        // explicit `s off` to zero, so `smoothing` decides whether zero means crease-angle
        // smoothing or authored faceting. Only a file with continuations is joined in memory;
        // every other file streams, because an OBJ can be larger than the scene it makes.
        struct ObjScan
        {
            bool continuations = false;
            bool smoothing = false;
        };

        bool scan_obj(const std::string &path, ObjScan &out)
        {
            std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
            if (!in)
            {
                return false;
            }
            // Lines end where tinyobjloader ends them: at '\n', '\r' or "\r\n".
            const auto finish = [&](const std::string &line)
            {
                out.continuations = out.continuations || ends_in_continuation(line);
                out.smoothing = out.smoothing || is_smoothing_directive(line);
            };
            std::string line;
            std::vector<char> block(size_t{ 1 } << 16U);
            while (in)
            {
                in.read(block.data(), static_cast<std::streamsize>(block.size()));
                const auto got = static_cast<size_t>(in.gcount());
                for (size_t i = 0; i < got; i++)
                {
                    const char c = block[i];
                    if (c == '\n' || c == '\r')
                    {
                        finish(line);
                        line.clear();
                    }
                    else
                    {
                        line.push_back(c);
                    }
                }
            }
            finish(line);
            return !in.bad();
        }

        // Reads a string in place, so joined text is not copied again into a stream.
        class TextBuffer : public std::streambuf
        {
          public:
            TextBuffer(char *data, size_t size) { setg(data, data, data + size); }
        };

        void report_warnings(const std::string &warnings, ImportContext &ctx)
        {
            size_t begin = 0;
            while (begin < warnings.size())
            {
                size_t end = warnings.find('\n', begin);
                if (end == std::string::npos)
                {
                    end = warnings.size();
                }
                std::string line = warnings.substr(begin, end - begin);
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
                {
                    line.pop_back();
                }
                if (!line.empty())
                {
                    ctx.diagnostics.note("tinyobjloader: " + line);
                }
                begin = end + 1;
            }
        }

        bool index_in_range(int index, size_t count, bool optional) noexcept
        {
            if (index == -1)
            {
                return optional;
            }
            return index >= 0 && static_cast<size_t>(index) < count;
        }

        bool check_indices(const tinyobj::shape_t &shape, const tinyobj::attrib_t &attrib, ImportContext &ctx)
        {
            const size_t positions = attrib.vertices.size() / 3;
            const size_t normals = attrib.normals.size() / 3;
            const size_t texcoords = attrib.texcoords.size() / 2;
            const auto check = [&](const std::vector<tinyobj::index_t> &indices)
            {
                const auto invalid = std::find_if(
                    indices.begin(), indices.end(),
                    [&](const tinyobj::index_t &index)
                    {
                        return !index_in_range(index.vertex_index, positions, false) ||
                               !index_in_range(index.normal_index, normals, true) ||
                               !index_in_range(index.texcoord_index, texcoords, true);
                    }
                );
                if (invalid == indices.end())
                {
                    return true;
                }
                ctx.fail("OBJ shape '" + shape.name + "' references a position, normal or texcoord index out of range");
                return false;
            };
            return check(shape.mesh.indices) && check(shape.lines.indices) && check(shape.points.indices);
        }

        struct TextureCache
        {
            ImportContext *ctx = nullptr;
            scene::Scene *scene = nullptr;
            std::map<std::pair<uint32_t, bool>, uint32_t> textures;
            std::map<std::pair<scene::Wrap, scene::Wrap>, uint32_t> samplers;

            uint32_t sampler(bool clamp)
            {
                if (!clamp)
                {
                    return scene::NONE;
                }
                const std::pair<scene::Wrap, scene::Wrap> key{ scene::Wrap::ClampToEdge, scene::Wrap::ClampToEdge };
                const auto found = samplers.find(key);
                if (found != samplers.end())
                {
                    return found->second;
                }
                const auto index = static_cast<uint32_t>(scene->samplers.size());
                scene::Sampler entry;
                entry.wrap_s = key.first;
                entry.wrap_t = key.second;
                scene->samplers.push_back(entry);
                samplers.emplace(key, index);
                return index;
            }

            uint32_t texture(std::string_view name, bool clamp)
            {
                const uint32_t image = add_image_file(*ctx, *scene, name);
                const std::pair<uint32_t, bool> key{ image, clamp };
                const auto found = textures.find(key);
                if (found != textures.end())
                {
                    return found->second;
                }
                const auto index = static_cast<uint32_t>(scene->textures.size());
                scene::Texture entry;
                entry.image = image;
                entry.sampler = sampler(clamp);
                scene->textures.push_back(entry);
                textures.emplace(key, index);
                return index;
            }
        };

        // tinyobjloader initializes -imfchan to 'm' on color maps and 'l' on height maps, so
        // those values are indistinguishable from an absent option and keep the slot's default.
        // Files spell the channel in either case, so it folds to lowercase.
        scene::Channel channel_from_imfchan(char imfchan, bool height) noexcept
        {
            const char folded = static_cast<char>(std::tolower(static_cast<unsigned char>(imfchan)));
            if (folded == (height ? 'l' : 'm'))
            {
                return scene::Channel::Default;
            }
            switch (folded)
            {
            case 'r':
                return scene::Channel::R;
            case 'g':
                return scene::Channel::G;
            case 'b':
            case 'z':
                return scene::Channel::B;
            case 'm':
                return scene::Channel::A;
            case 'l':
                return scene::Channel::Luminance;
            default:
                return scene::Channel::Default;
            }
        }

        scene::TextureRef
        texture_ref(TextureCache &cache, const std::string &name, const tinyobj::texture_option_t &options, bool height)
        {
            scene::TextureRef ref;
            if (name.empty())
            {
                return ref;
            }
            ref.texture = cache.texture(name, options.clamp);
            // MTL -o and -s act on v-up coordinates; scene transforms use KHR_texture_transform's
            // v-down convention, so the v offset becomes 1 - o_v - s_v.
            if (options.origin_offset[0] != 0.0f || options.origin_offset[1] != 0.0f || options.scale[0] != 1.0f ||
                options.scale[1] != 1.0f)
            {
                const auto offset_v = static_cast<float>(options.origin_offset[1]);
                const auto scale_v = static_cast<float>(options.scale[1]);
                scene::UvTransform transform;
                transform.offset = { static_cast<float>(options.origin_offset[0]), 1.0f - offset_v - scale_v };
                transform.scale = { static_cast<float>(options.scale[0]), scale_v };
                // Values past float range cannot be carried; the texture stays without them.
                if (std::isfinite(transform.offset.x) && std::isfinite(transform.offset.y) &&
                    std::isfinite(transform.scale.x) && std::isfinite(transform.scale.y))
                {
                    ref.transform = transform;
                }
                else
                {
                    cache.ctx->diagnostics.note("texture '" + name + "': -o or -s is out of range, ignored");
                }
            }
            // -bm is a bump-strength multiplier; scalar maps are the only ones that carry one.
            ref.scale = height ? static_cast<float>(options.bump_multiplier) : 1.0f;
            ref.channel = channel_from_imfchan(options.imfchan, height);
            return ref;
        }

        // What one `newmtl` block states, scanned from the joined text: the keys it states
        // (absent keys keep the scene's defaults) and every stated key in file order (the
        // unknown ones pass through, in that order).
        struct MtlBlock
        {
            std::set<std::string> keys;
            std::vector<std::string> stated;
        };

        // Splits the joined MTL text into LoadMtl's material blocks: a block starts at each
        // `newmtl` that names one, LoadMtl flushes a named block when the next starts, and the
        // last block at end of file unconditionally. Lines are trimmed the way LoadMtl trims
        // them, and a line states its key only when a space or tab follows it, which is also
        // LoadMtl's rule for reading the key at all.
        void scan_mtl_blocks(const std::string &text, std::vector<MtlBlock> &blocks)
        {
            MtlBlock block;
            bool named = false;
            size_t begin = 0;
            while (begin < text.size())
            {
                std::string_view line = next_line(text, begin);
                while (!line.empty() && (line.front() == ' ' || line.front() == '\t'))
                {
                    line.remove_prefix(1);
                }
                while (!line.empty() && (line.back() == ' ' || line.back() == '\t'))
                {
                    line.remove_suffix(1);
                }
                if (line.empty() || line.front() == '#')
                {
                    continue;
                }
                const size_t space = line.find_first_of(" \t");
                if (space == std::string::npos)
                {
                    continue;
                }
                const std::string key(line.substr(0, space));
                if (key == "newmtl")
                {
                    // LoadMtl resets the block at every `newmtl`, and flushes it only when it
                    // has a name, so keys before the first named block reach no material.
                    if (named)
                    {
                        blocks.push_back(std::move(block));
                    }
                    block = MtlBlock{};
                    named = line.size() > space + 1;
                    continue;
                }
                block.keys.insert(key);
                // LoadMtl names an unknown key up to the first space, or the first tab when
                // the line has no space.
                size_t unknown_end = line.find(' ');
                if (unknown_end == std::string_view::npos)
                {
                    unknown_end = space;
                }
                block.stated.emplace_back(line.substr(0, unknown_end));
            }
            blocks.push_back(std::move(block));
        }

        // Resolves `mtllib` names through the import's resources, joins the MTL text's
        // continuations and scans which keys each material's block states.
        class MtlReader : public tinyobj::MaterialReader
        {
          public:
            MtlReader(ImportContext &ctx, std::vector<MtlBlock> &blocks) : ctx_(&ctx), blocks_(&blocks) {}

            bool operator()(
                const std::string &mat_id,
                std::vector<tinyobj::material_t> *materials,
                std::map<std::string, int> *material_map,
                std::string *warn,
                std::string *err
            ) override
            {
                const std::string resolved = ctx_->resources.resolve(mat_id, ctx_->diagnostics);
                if (resolved.empty())
                {
                    if (warn != nullptr)
                    {
                        *warn += "Material file [ " + mat_id + " ] not found\n";
                    }
                    return false;
                }
                std::vector<uint8_t> bytes;
                if (!read_file(resolved, bytes))
                {
                    // A warning, because tinyobjloader drops `err` when the geometry loads.
                    if (warn != nullptr)
                    {
                        *warn += "Material file [ " + resolved + " ] could not be read\n";
                    }
                    return false;
                }
                std::string text = join_continuations(as_text(bytes));
                scan_mtl_blocks(text, *blocks_);
                TextBuffer buffer(text.data(), text.size());
                std::istream stream(&buffer);
                tinyobj::LoadMtl(material_map, materials, &stream, warn, err);
                return true;
            }

          private:
            ImportContext *ctx_;
            std::vector<MtlBlock> *blocks_;
        };

        scene::Material convert_material(const tinyobj::material_t &source, const MtlBlock &block, TextureCache &cache)
        {
            scene::Material material;
            material.name = source.name;

            // The block's absent keys keep the scene's Phong defaults. Only Kd, Ns, Tf (with
            // its Kt spelling) and illum differ from tinyobjloader's own defaults (Ka, Ks
            // and Ke 0, d and Ni 1 agree), so the rest need no presence check.
            scene::Phong phong;
            phong.ambient = { source.ambient[0], source.ambient[1], source.ambient[2] };
            if (block.keys.count("Kd") != 0)
            {
                phong.diffuse = { source.diffuse[0], source.diffuse[1], source.diffuse[2] };
            }
            phong.specular = { source.specular[0], source.specular[1], source.specular[2] };
            if (block.keys.count("Ns") != 0)
            {
                phong.shininess = source.shininess;
            }
            phong.opacity = source.dissolve;
            phong.optical_density = source.ior;
            if (block.keys.count("Tf") != 0 || block.keys.count("Kt") != 0)
            {
                phong.transmission_filter = { source.transmittance[0], source.transmittance[1],
                                              source.transmittance[2] };
            }
            if (block.keys.count("illum") != 0)
            {
                phong.illum = source.illum;
            }
            phong.ambient_texture = texture_ref(cache, source.ambient_texname, source.ambient_texopt, false);
            phong.diffuse_texture = texture_ref(cache, source.diffuse_texname, source.diffuse_texopt, false);
            phong.specular_texture = texture_ref(cache, source.specular_texname, source.specular_texopt, false);
            phong.shininess_texture =
                texture_ref(cache, source.specular_highlight_texname, source.specular_highlight_texopt, false);
            phong.opacity_texture = texture_ref(cache, source.alpha_texname, source.alpha_texopt, false);
            phong.bump_texture = texture_ref(cache, source.bump_texname, source.bump_texopt, true);
            phong.normal_texture = texture_ref(cache, source.normal_texname, source.normal_texopt, false);
            phong.displacement_texture =
                texture_ref(cache, source.displacement_texname, source.displacement_texopt, false);
            phong.reflection_texture = texture_ref(cache, source.reflection_texname, source.reflection_texopt, false);
            material.phong = phong;

            material.base_color = { phong.diffuse.x, phong.diffuse.y, phong.diffuse.z, source.dissolve };
            material.roughness = source.roughness;
            material.metallic = source.metallic;
            material.base_color_texture = texture_ref(cache, source.diffuse_texname, source.diffuse_texopt, false);
            material.roughness_texture = texture_ref(cache, source.roughness_texname, source.roughness_texopt, false);
            material.metallic_texture = texture_ref(cache, source.metallic_texname, source.metallic_texopt, false);
            material.normal_texture = texture_ref(cache, source.normal_texname, source.normal_texopt, false);
            material.emissive = { source.emission[0], source.emission[1], source.emission[2] };
            material.emissive_texture = texture_ref(cache, source.emissive_texname, source.emissive_texopt, false);
            material.ior = source.ior;

            // tinyobjloader cannot tell an absent Pr from Pr 0, so any PBR value or map makes
            // the metallic-roughness block the authoritative one.
            const bool uses_pbr = !source.roughness_texname.empty() || !source.metallic_texname.empty() ||
                                  source.roughness > 0.0f || source.metallic > 0.0f;
            material.model = uses_pbr ? scene::ShadingModel::MetallicRoughness : scene::ShadingModel::Phong;

            if (source.sheen > 0.0f || !source.sheen_texname.empty())
            {
                scene::Sheen sheen;
                sheen.color = { source.sheen, source.sheen, source.sheen };
                sheen.color_texture = texture_ref(cache, source.sheen_texname, source.sheen_texopt, false);
                material.sheen = sheen;
            }
            if (source.clearcoat_thickness > 0.0f)
            {
                scene::Clearcoat clearcoat;
                clearcoat.factor = source.clearcoat_thickness;
                clearcoat.roughness = source.clearcoat_roughness;
                material.clearcoat = clearcoat;
            }
            if (source.anisotropy > 0.0f)
            {
                scene::Anisotropy anisotropy;
                anisotropy.strength = source.anisotropy;
                material.anisotropy = anisotropy;
            }
            // MTL does not define anisor's unit; keep the authored value as text.
            if (source.anisotropy_rotation != 0.0f)
            {
                material.extras.properties.push_back({ "anisor", std::to_string(source.anisotropy_rotation) });
            }
            // Keys tinyobjloader does not map, in file order. Its unknown_parameter keeps
            // the first value of a repeated key.
            std::set<std::string> passed;
            for (const std::string &key : block.stated)
            {
                const auto unknown = source.unknown_parameter.find(key);
                if (unknown != source.unknown_parameter.end() && passed.insert(key).second)
                {
                    material.extras.properties.push_back({ unknown->first, unknown->second });
                }
            }
            return material;
        }

        constexpr size_t kMaxVertices = std::numeric_limits<uint32_t>::max() - 1;

        struct CornerKey
        {
            int position = -1;
            int texcoord = -1;
            int normal = -1;

            bool operator==(const CornerKey &other) const noexcept
            {
                return position == other.position && texcoord == other.texcoord && normal == other.normal;
            }
        };

        struct CornerKeyHash
        {
            size_t operator()(const CornerKey &key) const noexcept
            {
                uint64_t hash = static_cast<uint32_t>(key.position);
                hash = (hash * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(key.texcoord);
                hash = (hash * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(key.normal);
                const uint64_t mixed = hash ^ (hash >> 32U);
                return static_cast<size_t>(mixed);
            }
        };

        struct CornerStats
        {
            size_t total = 0;
            size_t normals = 0;
            size_t texcoords = 0;
        };

        void count_corner(CornerStats &stats, const tinyobj::index_t &index) noexcept
        {
            stats.total++;
            if (index.normal_index >= 0)
            {
                stats.normals++;
            }
            if (index.texcoord_index >= 0)
            {
                stats.texcoords++;
            }
        }

        // The scene cannot express a primitive with normals or UVs on only some vertices.
        void note_partial_attributes(const std::string &shape_name, const CornerStats &stats, ImportContext &ctx)
        {
            if (stats.normals != 0 && stats.normals != stats.total)
            {
                ctx.diagnostics.note(
                    "OBJ shape '" + shape_name + "' has normals on some corners only, so its primitive has none"
                );
            }
            if (stats.texcoords != 0 && stats.texcoords != stats.total)
            {
                ctx.diagnostics.note(
                    "OBJ shape '" + shape_name + "' has texcoords on some corners only, so its primitive has none"
                );
            }
        }

        struct PrimitiveBuilder
        {
            scene::Primitive primitive;
            std::unordered_map<CornerKey, uint32_t, CornerKeyHash> vertices;
            bool include_normals = false;
            bool include_uvs = false;
            bool include_colors = false;
        };

        void begin_primitive(
            PrimitiveBuilder &build,
            scene::Topology topology,
            uint32_t material,
            const CornerStats &stats,
            bool include_colors
        )
        {
            build.primitive.topology = topology;
            build.primitive.material = material;
            build.include_normals = stats.total != 0 && stats.normals == stats.total;
            build.include_uvs = stats.total != 0 && stats.texcoords == stats.total;
            build.include_colors = include_colors;
            if (build.include_uvs)
            {
                build.primitive.vertices.uvs.emplace_back();
            }
            if (build.include_colors)
            {
                build.primitive.vertices.colors.emplace_back();
            }
        }

        bool vertex_index(
            PrimitiveBuilder &build,
            const tinyobj::attrib_t &attrib,
            const tinyobj::index_t &index,
            ImportContext &ctx,
            uint32_t &result
        )
        {
            const CornerKey key{ index.vertex_index, index.texcoord_index, index.normal_index };
            const auto found = build.vertices.find(key);
            if (found != build.vertices.end())
            {
                result = found->second;
                return true;
            }
            if (build.primitive.vertices.positions.size() >= kMaxVertices)
            {
                ctx.fail("OBJ holds too many vertices in one primitive");
                return false;
            }

            result = static_cast<uint32_t>(build.primitive.vertices.positions.size());
            const size_t p = static_cast<size_t>(index.vertex_index) * 3;
            build.primitive.vertices.positions.emplace_back(
                attrib.vertices[p], attrib.vertices[p + 1], attrib.vertices[p + 2]
            );
            if (build.include_normals)
            {
                const size_t n = static_cast<size_t>(index.normal_index) * 3;
                build.primitive.vertices.normals.emplace_back(
                    attrib.normals[n], attrib.normals[n + 1], attrib.normals[n + 2]
                );
            }
            if (build.include_uvs)
            {
                const size_t t = static_cast<size_t>(index.texcoord_index) * 2;
                build.primitive.vertices.uvs[0].values.emplace_back(attrib.texcoords[t], attrib.texcoords[t + 1]);
            }
            if (build.include_colors)
            {
                const size_t c = static_cast<size_t>(index.vertex_index) * 3;
                build.primitive.vertices.colors[0].values.emplace_back(
                    attrib.colors[c], attrib.colors[c + 1], attrib.colors[c + 2], 1.0f
                );
            }
            build.primitive.vertices.source_position.push_back(static_cast<uint32_t>(index.vertex_index));
            build.vertices.emplace(key, result);
            return true;
        }

        struct FaceInfo
        {
            size_t corner = 0;
            uint32_t corners = 0;
            uint32_t smoothing = 0;
            int material = -1;
        };

        struct FaceGroup
        {
            int material = -1;
            std::vector<size_t> faces;
        };

        bool add_triangle_group(
            const tinyobj::attrib_t &attrib,
            const tinyobj::shape_t &shape,
            const std::vector<FaceInfo> &faces,
            const FaceGroup &group,
            bool use_smoothing_groups,
            bool include_colors,
            scene::Mesh &mesh,
            ImportContext &ctx
        )
        {
            CornerStats stats;
            bool has_polygon = false;
            for (const size_t face_index : group.faces)
            {
                const FaceInfo &face = faces[face_index];
                has_polygon = has_polygon || face.corners > 3;
                for (uint32_t k = 0; k < face.corners; k++)
                {
                    count_corner(stats, shape.mesh.indices[face.corner + k]);
                }
            }
            note_partial_attributes(shape.name, stats, ctx);

            const uint32_t material = group.material >= 0 ? static_cast<uint32_t>(group.material) : scene::NONE;
            PrimitiveBuilder build;
            begin_primitive(build, scene::Topology::Triangles, material, stats, include_colors);

            if (has_polygon)
            {
                build.primitive.polygon_sizes.reserve(group.faces.size());
                for (const size_t face_index : group.faces)
                {
                    build.primitive.polygon_sizes.push_back(faces[face_index].corners);
                }
            }
            build.primitive.faces.smoothing_kind = scene::SmoothingKind::Ids;

            PolygonTriangulator triangulator;
            std::vector<vec3> polygon;
            std::vector<uint32_t> triangles;
            std::vector<uint32_t> corner_vertices;
            for (const size_t face_index : group.faces)
            {
                const FaceInfo &face = faces[face_index];
                corner_vertices.resize(face.corners);
                for (uint32_t k = 0; k < face.corners; k++)
                {
                    if (!vertex_index(build, attrib, shape.mesh.indices[face.corner + k], ctx, corner_vertices[k]))
                    {
                        return false;
                    }
                }
                if (face.corners == 3)
                {
                    build.primitive.indices.push_back(corner_vertices[0]);
                    build.primitive.indices.push_back(corner_vertices[1]);
                    build.primitive.indices.push_back(corner_vertices[2]);
                }
                else
                {
                    polygon.resize(face.corners);
                    for (uint32_t k = 0; k < face.corners; k++)
                    {
                        const size_t p = static_cast<size_t>(shape.mesh.indices[face.corner + k].vertex_index) * 3;
                        polygon[k] = { attrib.vertices[p], attrib.vertices[p + 1], attrib.vertices[p + 2] };
                    }
                    triangles.clear();
                    triangulator.triangulate(polygon.data(), polygon.size(), triangles);
                    for (const uint32_t corner : triangles)
                    {
                        build.primitive.indices.push_back(corner_vertices[corner]);
                    }
                }
                if (use_smoothing_groups)
                {
                    build.primitive.faces.smoothing_groups.push_back(face.smoothing);
                }
            }

            mesh.primitives.push_back(std::move(build.primitive));
            return true;
        }

        bool add_lines(
            const tinyobj::attrib_t &attrib,
            const tinyobj::shape_t &shape,
            bool include_colors,
            scene::Mesh &mesh,
            ImportContext &ctx
        )
        {
            CornerStats stats;
            for (const tinyobj::index_t &index : shape.lines.indices)
            {
                count_corner(stats, index);
            }
            note_partial_attributes(shape.name, stats, ctx);

            PrimitiveBuilder build;
            begin_primitive(build, scene::Topology::Lines, scene::NONE, stats, include_colors);

            size_t offset = 0;
            for (const int count_value : shape.lines.num_line_vertices)
            {
                const auto count = static_cast<size_t>(count_value);
                for (size_t k = 0; k + 1 < count; k++)
                {
                    uint32_t first = 0;
                    uint32_t second = 0;
                    if (!vertex_index(build, attrib, shape.lines.indices[offset + k], ctx, first) ||
                        !vertex_index(build, attrib, shape.lines.indices[offset + k + 1], ctx, second))
                    {
                        return false;
                    }
                    build.primitive.indices.push_back(first);
                    build.primitive.indices.push_back(second);
                }
                offset += count;
            }

            mesh.primitives.push_back(std::move(build.primitive));
            return true;
        }

        bool add_points(
            const tinyobj::attrib_t &attrib,
            const tinyobj::shape_t &shape,
            bool include_colors,
            scene::Mesh &mesh,
            ImportContext &ctx
        )
        {
            CornerStats stats;
            for (const tinyobj::index_t &index : shape.points.indices)
            {
                count_corner(stats, index);
            }
            note_partial_attributes(shape.name, stats, ctx);

            PrimitiveBuilder build;
            begin_primitive(build, scene::Topology::Points, scene::NONE, stats, include_colors);
            for (const tinyobj::index_t &index : shape.points.indices)
            {
                uint32_t vertex = 0;
                if (!vertex_index(build, attrib, index, ctx, vertex))
                {
                    return false;
                }
                build.primitive.indices.push_back(vertex);
            }

            mesh.primitives.push_back(std::move(build.primitive));
            return true;
        }

        bool add_shape(
            const tinyobj::attrib_t &attrib,
            const tinyobj::shape_t &shape,
            bool smoothing_directive,
            bool include_colors,
            scene::Mesh &mesh,
            ImportContext &ctx
        )
        {
            if (shape.mesh.material_ids.size() != shape.mesh.num_face_vertices.size() ||
                shape.mesh.smoothing_group_ids.size() != shape.mesh.num_face_vertices.size())
            {
                ctx.fail("OBJ shape '" + shape.name + "' has inconsistent face data");
                return false;
            }

            std::vector<FaceInfo> faces;
            faces.reserve(shape.mesh.num_face_vertices.size());
            bool any_nonzero_group = false;
            size_t corner = 0;
            for (size_t f = 0; f < shape.mesh.num_face_vertices.size(); f++)
            {
                FaceInfo face;
                face.corner = corner;
                face.corners = shape.mesh.num_face_vertices[f];
                face.material = shape.mesh.material_ids[f];
                face.smoothing = shape.mesh.smoothing_group_ids[f];
                if (face.corners < 3)
                {
                    ctx.fail(
                        "OBJ shape '" + shape.name + "' has a face with " + std::to_string(face.corners) + " corners"
                    );
                    return false;
                }
                if (corner > shape.mesh.indices.size() || face.corners > shape.mesh.indices.size() - corner)
                {
                    ctx.fail("OBJ shape '" + shape.name + "' has a face that extends past its corners");
                    return false;
                }
                any_nonzero_group = any_nonzero_group || face.smoothing != 0;
                faces.push_back(face);
                corner += face.corners;
            }
            const bool use_smoothing_groups = any_nonzero_group || smoothing_directive;

            // One primitives group per material, in first-use order.
            std::vector<FaceGroup> groups;
            std::unordered_map<int, size_t> group_of_material;
            for (size_t f = 0; f < faces.size(); f++)
            {
                const auto [found, inserted] = group_of_material.try_emplace(faces[f].material, groups.size());
                if (inserted)
                {
                    groups.push_back(FaceGroup{ faces[f].material, {} });
                }
                groups[found->second].faces.push_back(f);
            }

            const bool built = std::all_of(
                groups.begin(), groups.end(),
                [&](const FaceGroup &group) {
                    return add_triangle_group(
                        attrib, shape, faces, group, use_smoothing_groups, include_colors, mesh, ctx
                    );
                }
            );
            if (!built)
            {
                return false;
            }
            if (!shape.lines.indices.empty() && !add_lines(attrib, shape, include_colors, mesh, ctx))
            {
                return false;
            }
            if (!shape.points.indices.empty() && !add_points(attrib, shape, include_colors, mesh, ctx))
            {
                return false;
            }
            return true;
        }
    } // namespace

    bool load_obj(ImportContext &ctx, scene::Scene &out)
    {
        ObjScan scan;
        if (!scan_obj(ctx.path, scan))
        {
            ctx.fail("cannot read " + ctx.path);
            return false;
        }
        std::ifstream file;
        std::string joined;
        if (scan.continuations)
        {
            std::vector<uint8_t> bytes;
            if (!read_file(ctx.path, bytes))
            {
                ctx.fail("cannot read " + ctx.path);
                return false;
            }
            joined = join_continuations(as_text(bytes));
            // Smoothing directives are logical lines, and a continuation can split one.
            scan.smoothing = false;
            for (size_t begin = 0; begin < joined.size() && !scan.smoothing;)
            {
                scan.smoothing = is_smoothing_directive(next_line(joined, begin));
            }
        }
        else
        {
            file.open(std::filesystem::u8path(ctx.path), std::ios::binary);
            if (!file)
            {
                ctx.fail("cannot read " + ctx.path);
                return false;
            }
        }
        TextBuffer joined_buffer(joined.data(), joined.size());
        std::istream joined_stream(&joined_buffer);
        std::istream &obj_stream = scan.continuations ? joined_stream : file;

        std::vector<MtlBlock> blocks;
        MtlReader mtl_reader(ctx, blocks);
        tinyobj::attrib_t attrib;
        std::vector<tinyobj::shape_t> shapes;
        std::vector<tinyobj::material_t> materials;
        std::string warning;
        std::string error;
        const bool parsed = tinyobj::LoadObj(
            &attrib, &shapes, &materials, &warning, &error, &obj_stream, &mtl_reader, /*triangulate=*/false,
            /*vertex_color=*/true
        );
        if (!parsed)
        {
            ctx.fail(error.empty() ? "could not be parsed" : error);
            return false;
        }
        report_warnings(warning, ctx);

        const bool invalid_indices = std::any_of(
            shapes.begin(), shapes.end(),
            [&](const tinyobj::shape_t &shape) { return !check_indices(shape, attrib, ctx); }
        );
        if (invalid_indices)
        {
            return false;
        }
        if (shapes.empty())
        {
            ctx.fail("no faces, lines or points");
            return false;
        }

        TextureCache textures;
        textures.ctx = &ctx;
        textures.scene = &out;
        // One block per material, in the same order. Should the scan ever split a file
        // differently from LoadMtl, every material keeps tinyobjloader's values instead.
        if (blocks.size() != materials.size())
        {
            ctx.diagnostics.note(
                "MTL statements could not be matched to materials; absent keys take tinyobjloader's defaults"
            );
            blocks.assign(materials.size(), MtlBlock{});
            for (size_t i = 0; i < materials.size(); i++)
            {
                blocks[i].keys = { "Kd", "Ns", "Tf", "illum" };
                for (const auto &unknown : materials[i].unknown_parameter)
                {
                    blocks[i].stated.push_back(unknown.first);
                }
            }
        }
        for (size_t i = 0; i < materials.size(); i++)
        {
            out.materials.push_back(convert_material(materials[i], blocks[i], textures));
        }

        // tinyobjloader fills white for vertices without a color, so an all-white set is
        // indistinguishable from no color data.
        const bool include_colors =
            attrib.colors.size() == attrib.vertices.size() &&
            std::any_of(attrib.colors.begin(), attrib.colors.end(), [](float value) { return value != 1.0f; });
        const bool smoothing_directive = scan.smoothing;

        // One mesh for the whole file: OBJ positions and smoothing groups are global, so faces
        // of different `o` / `g` shapes can share a smoothing group, and a consumer generating
        // normals per mesh must see them together. Each primitive keeps its shape's name.
        scene::Mesh mesh;
        for (const tinyobj::shape_t &shape : shapes)
        {
            const size_t first = mesh.primitives.size();
            if (!add_shape(attrib, shape, smoothing_directive, include_colors, mesh, ctx))
            {
                return false;
            }
            for (size_t p = first; p < mesh.primitives.size(); p++)
            {
                mesh.primitives[p].name = shape.name;
            }
        }
        out.meshes.push_back(std::move(mesh));

        scene::Node node;
        node.mesh = 0;
        out.nodes.push_back(std::move(node));
        scene::SceneRoot root;
        root.nodes.push_back(0);
        out.scenes.push_back(std::move(root));
        out.default_scene = 0;
        out.source.format = "Wavefront OBJ";
        return true;
    }
} // namespace importer
