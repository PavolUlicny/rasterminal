#include "src/import/formats/formats.h"

#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/formats/mtl_reader.h"
#include "src/import/formats/obj_reader.h"
#include "src/import/formats/obj_text.h"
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
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace importer
{
    namespace
    {
        using obj::kAbsent;

        constexpr double kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
        constexpr size_t kMaxVertices = std::numeric_limits<uint32_t>::max() - 1;

        std::string_view unquote(std::string_view text)
        {
            if (text.size() >= 2 && text.front() == '"' && text.back() == '"')
            {
                return text.substr(1, text.size() - 2);
            }
            return text;
        }

        std::string keyword_list(const std::vector<const obj::Skipped *> &entries)
        {
            constexpr size_t kNamed = 8;
            std::string list;
            for (size_t i = 0; i < entries.size() && i < kNamed; i++)
            {
                list += (i == 0 ? "" : ", ") + entries[i]->keyword + " (" + std::to_string(entries[i]->count) + ")";
            }
            if (entries.size() > kNamed)
            {
                list += " and " + std::to_string(entries.size() - kNamed) + " more";
            }
            return list;
        }

        void note_document(const obj::Document &document, ImportContext &ctx)
        {
            std::vector<const obj::Skipped *> known;
            std::vector<const obj::Skipped *> unknown;
            for (const obj::Skipped &skipped : document.skipped)
            {
                (skipped.known ? known : unknown).push_back(&skipped);
            }
            if (!known.empty())
            {
                ctx.diagnostics.note(
                    "OBJ free-form geometry and render statements are not read: " + keyword_list(known)
                );
            }
            if (!unknown.empty())
            {
                ctx.diagnostics.note("OBJ statements with unknown keywords are ignored: " + keyword_list(unknown));
            }
            if (document.weights)
            {
                ctx.diagnostics.note(
                    "OBJ vertex weights apply to rational curves and surfaces only; polygons ignore them"
                );
            }
            if (document.depths)
            {
                ctx.diagnostics.note("OBJ texture vertices with a w coordinate are read as 2D");
            }
        }

        class Textures
        {
          public:
            Textures(ImportContext &ctx, scene::Scene &scene) : ctx_(ctx), scene_(scene) {}

            // `library` resolves relative paths against the MTL's directory when that differs
            // from the model's; what it does not find goes through the import's resources. A
            // path that exists as written from either directory wins over a fallback match, which
            // the resolver reports with a note.
            uint32_t texture(std::string_view file, bool clamp, Resources *library)
            {
                uint32_t image = scene::NONE;
                if (library != nullptr && !is_absolute_path(file))
                {
                    Diagnostics notes;
                    const std::string resolved = library->resolve(file, notes);
                    Diagnostics model_notes;
                    const bool exact_in_model =
                        !notes.empty() && !ctx_.resources.resolve(file, model_notes).empty() && model_notes.empty();
                    if (!resolved.empty() && !exact_in_model)
                    {
                        ctx_.diagnostics.append(notes);
                        image = add_resolved_image_file(ctx_, scene_, file, resolved);
                    }
                }
                if (image == scene::NONE)
                {
                    image = add_image_file(ctx_, scene_, file);
                }
                const std::pair<uint32_t, bool> key{ image, clamp };
                const auto found = textures_.find(key);
                if (found != textures_.end())
                {
                    return found->second;
                }
                const auto index = static_cast<uint32_t>(scene_.textures.size());
                scene::Texture entry;
                entry.image = image;
                entry.sampler = clamp ? clamp_sampler() : scene::NONE;
                scene_.textures.push_back(entry);
                textures_.emplace(key, index);
                return index;
            }

          private:
            uint32_t clamp_sampler()
            {
                if (clamp_ == scene::NONE)
                {
                    clamp_ = static_cast<uint32_t>(scene_.samplers.size());
                    scene::Sampler sampler;
                    sampler.wrap_s = scene::Wrap::ClampToEdge;
                    sampler.wrap_t = scene::Wrap::ClampToEdge;
                    scene_.samplers.push_back(sampler);
                }
                return clamp_;
            }

            // Views for the length of add_materials; the cache is never copied or stored.
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            ImportContext &ctx_;
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            scene::Scene &scene_;
            std::map<std::pair<uint32_t, bool>, uint32_t> textures_;
            uint32_t clamp_ = scene::NONE;
        };

        enum class Slot : uint8_t
        {
            None,
            Ambient,
            Diffuse,
            Specular,
            Shininess,
            Opacity,
            Bump,
            Displacement,
            Reflection,
            Emissive,
            Roughness,
            Metallic,
            Sheen,
            Clearcoat,
            ClearcoatRoughness,
            Normal,
        };

        Slot slot_of(const obj::MapStatement &map)
        {
            static const std::map<std::string_view, Slot> slots = {
                { "map_Ka", Slot::Ambient },
                { "map_Kd", Slot::Diffuse },
                { "map_Ks", Slot::Specular },
                { "map_Ns", Slot::Shininess },
                { "map_d", Slot::Opacity },
                { "bump", Slot::Bump },
                { "map_bump", Slot::Bump },
                { "map_Bump", Slot::Bump },
                { "disp", Slot::Displacement },
                { "refl", Slot::Reflection },
                { "map_refl", Slot::Reflection },
                { "map_Ke", Slot::Emissive },
                { "map_Pr", Slot::Roughness },
                { "map_Pm", Slot::Metallic },
                { "map_Ps", Slot::Sheen },
                { "map_Pc", Slot::Clearcoat },
                { "map_Pcr", Slot::ClearcoatRoughness },
                { "norm", Slot::Normal },
                { "map_Kn", Slot::Normal },
                { "map_norm", Slot::Normal },
            };
            const auto found = slots.find(map.keyword);
            if (found == slots.end())
            {
                return Slot::None;
            }
            // The scene's reflection slot is a sphere map; cube maps have no slot.
            if (found->second == Slot::Reflection && !map.type.empty() && map.type != "sphere")
            {
                return Slot::None;
            }
            return found->second;
        }

        bool fits_float(double value) noexcept
        {
            return value >= -kFloatMax && value <= kFloatMax;
        }

        class MaterialConverter
        {
          public:
            MaterialConverter(ImportContext &ctx, Textures &textures) : ctx_(ctx), textures_(textures) {}

            scene::Material convert(const obj::MtlMaterial &source, Resources *library)
            {
                library_ = library;
                scene::Material material;
                material.name = source.name;
                const auto rgb = [](const obj::Rgb &color) { return vec3{ color[0], color[1], color[2] }; };

                scene::Phong phong;
                if (source.ka)
                {
                    phong.ambient = rgb(*source.ka);
                }
                if (source.kd)
                {
                    phong.diffuse = rgb(*source.kd);
                }
                if (source.ks)
                {
                    phong.specular = rgb(*source.ks);
                }
                if (source.ns)
                {
                    phong.shininess = *source.ns;
                }
                // Tr is the older inverse spelling; d wins where both are stated.
                if (source.d)
                {
                    phong.opacity = *source.d;
                }
                else if (source.tr)
                {
                    phong.opacity = 1.0f - *source.tr;
                }
                phong.optical_density = source.ni;
                // Exporters write Ni 0 for an unset index; only glTF can author ior 0.
                if (source.ni && *source.ni > 0.0f)
                {
                    material.ior = *source.ni;
                }
                if (source.tf)
                {
                    phong.transmission_filter = rgb(*source.tf);
                }
                if (source.illum)
                {
                    phong.illum = *source.illum;
                }
                if (source.ke)
                {
                    material.emissive = rgb(*source.ke);
                }
                if (source.halo)
                {
                    note(source, "d -halo is drawn as a constant opacity");
                }
                for (const auto &[keyword, arguments] : source.spectral)
                {
                    note(source, keyword + " is a spectral curve, which is not read");
                    material.extras.properties.push_back({ keyword, arguments });
                }

                std::optional<scene::TextureRef> roughness_map;
                std::optional<scene::TextureRef> metallic_map;
                std::optional<scene::TextureRef> sheen_map;
                std::optional<scene::TextureRef> clearcoat_map;
                std::optional<scene::TextureRef> clearcoat_roughness_map;
                std::vector<scene::Property> unused;
                for (const obj::MapStatement &map : source.maps)
                {
                    const Slot slot = slot_of(map);
                    if (slot == Slot::None)
                    {
                        note(source, map.keyword + " is not used");
                        unused.push_back({ map.keyword, map.arguments });
                        continue;
                    }
                    bool kept = false;
                    const scene::TextureRef ref = texture_ref(source, map, slot, kept);
                    if (kept)
                    {
                        unused.push_back({ map.keyword, map.arguments });
                    }
                    switch (slot)
                    {
                    case Slot::Ambient:
                        phong.ambient_texture = ref;
                        break;
                    case Slot::Diffuse:
                        phong.diffuse_texture = ref;
                        material.base_color_texture = ref;
                        break;
                    case Slot::Specular:
                        phong.specular_texture = ref;
                        break;
                    case Slot::Shininess:
                        phong.shininess_texture = ref;
                        break;
                    case Slot::Opacity:
                        material.opacity_texture = ref;
                        break;
                    case Slot::Bump:
                        material.bump_texture = ref;
                        break;
                    case Slot::Displacement:
                        material.displacement_texture = ref;
                        break;
                    case Slot::Reflection:
                        phong.reflection_texture = ref;
                        break;
                    case Slot::Emissive:
                        material.emissive_texture = ref;
                        break;
                    case Slot::Roughness:
                        roughness_map = ref;
                        break;
                    case Slot::Metallic:
                        metallic_map = ref;
                        break;
                    case Slot::Sheen:
                        sheen_map = ref;
                        break;
                    case Slot::Clearcoat:
                        clearcoat_map = ref;
                        break;
                    case Slot::ClearcoatRoughness:
                        clearcoat_roughness_map = ref;
                        break;
                    case Slot::Normal:
                        material.normal_texture = ref;
                        break;
                    case Slot::None:
                        break;
                    }
                }

                material.base_color = { phong.diffuse.x, phong.diffuse.y, phong.diffuse.z, phong.opacity };
                material.phong = phong;
                // d and map_d both dissolve the surface. A metallic-roughness consumer reads opacity
                // only under a stated mode.
                material.alpha_mode = phong.opacity < 1.0f || material.opacity_texture.valid()
                                          ? scene::AlphaMode::Blend
                                          : scene::AlphaMode::Unspecified;
                // The model follows what the file states, not the values: any physically based
                // statement selects it, and Pr 0 is a mirror. A map with no factor beside it
                // reads at full strength, as a map multiplies its factor.
                const bool physical = source.pr || source.pm || source.ps || source.pc || source.pcr || source.aniso ||
                                      roughness_map || metallic_map || sheen_map || clearcoat_map ||
                                      clearcoat_roughness_map;
                material.model = physical ? scene::ShadingModel::MetallicRoughness : scene::ShadingModel::Phong;
                material.roughness = source.pr.value_or(1.0f);
                material.metallic = source.pm.value_or(metallic_map ? 1.0f : 0.0f);
                material.roughness_texture = roughness_map.value_or(scene::TextureRef{});
                material.metallic_texture = metallic_map.value_or(scene::TextureRef{});
                if (source.ps || sheen_map)
                {
                    scene::Sheen sheen;
                    const float value = source.ps.value_or(1.0f);
                    sheen.color = { value, value, value };
                    sheen.color_texture = sheen_map.value_or(scene::TextureRef{});
                    // MTL states no roughness. This is close to the broad sheen of the Disney model Ps comes from.
                    sheen.roughness = 0.5f;
                    material.sheen = sheen;
                }
                if (source.pc || source.pcr || clearcoat_map || clearcoat_roughness_map)
                {
                    scene::Clearcoat clearcoat;
                    clearcoat.factor = source.pc.value_or(clearcoat_map ? 1.0f : 0.0f);
                    clearcoat.texture = clearcoat_map.value_or(scene::TextureRef{});
                    clearcoat.roughness = source.pcr.value_or(clearcoat_roughness_map ? 1.0f : 0.0f);
                    clearcoat.roughness_texture = clearcoat_roughness_map.value_or(scene::TextureRef{});
                    material.clearcoat = clearcoat;
                }
                if (source.aniso)
                {
                    scene::Anisotropy anisotropy;
                    // The Disney model's aspect is sqrt(1 - 0.9 * aniso).
                    anisotropy.strength = *source.aniso * 0.9f;
                    anisotropy.rule = scene::AnisotropyRule::StandardSurface;
                    material.anisotropy = anisotropy;
                }
                // Statements without a field, anisor among them (MTL gives it no unit), then the
                // maps kept whole because the scene cannot carry them or some of their options.
                for (const auto &[keyword, arguments] : source.other)
                {
                    material.extras.properties.push_back({ keyword, arguments });
                }
                material.extras.properties.insert(material.extras.properties.end(), unused.begin(), unused.end());
                return material;
            }

          private:
            void note(const obj::MtlMaterial &material, const std::string &message)
            {
                ctx_.diagnostics.note("MTL material '" + material.name + "': " + message);
            }

            // `kept` reports options the reference cannot carry; the statement then goes to the
            // material's extras whole.
            scene::TextureRef
            texture_ref(const obj::MtlMaterial &material, const obj::MapStatement &map, Slot slot, bool &kept)
            {
                std::vector<std::string> ignored;
                scene::TextureRef ref;
                ref.texture = textures_.texture(map.file, map.clamp == obj::Switch::On, library_);
                const double offset_u = map.offset[0];
                const double offset_v = map.offset[1];
                const double scale_u = map.scale[0];
                const double scale_v = map.scale[1];
                if (offset_u != 0.0 || offset_v != 0.0 || scale_u != 1.0 || scale_v != 1.0)
                {
                    // MTL -o and -s act on v-up coordinates; scene transforms use
                    // KHR_texture_transform's v-down convention, so the v offset becomes
                    // 1 - o_v - s_v.
                    const double flipped_v = 1.0 - offset_v - scale_v;
                    if (fits_float(offset_u) && fits_float(flipped_v) && fits_float(scale_u) && fits_float(scale_v))
                    {
                        scene::UvTransform transform;
                        transform.offset = { static_cast<float>(offset_u), static_cast<float>(flipped_v) };
                        transform.scale = { static_cast<float>(scale_u), static_cast<float>(scale_v) };
                        ref.transform = transform;
                    }
                    else
                    {
                        ignored.emplace_back("-o and -s past float range");
                    }
                }
                if (map.offsets == 3 && map.offset[2] != 0.0)
                {
                    ignored.emplace_back("-o w");
                }
                if (map.scales == 3 && map.scale[2] != 1.0)
                {
                    ignored.emplace_back("-s w");
                }
                if (map.bm)
                {
                    if (slot == Slot::Bump && fits_float(*map.bm))
                    {
                        ref.scale = static_cast<float>(*map.bm);
                    }
                    else
                    {
                        ignored.emplace_back("-bm");
                    }
                }
                // The spec reads bump and scalar maps as luminance unless -imfchan says
                // otherwise. The PBR extension's scalar maps follow the same rule; the opacity
                // slot's Default is luminance already.
                if (slot == Slot::Shininess || slot == Slot::Bump || slot == Slot::Displacement ||
                    slot == Slot::Roughness || slot == Slot::Metallic || slot == Slot::Clearcoat ||
                    slot == Slot::ClearcoatRoughness)
                {
                    ref.channel = scene::Channel::Luminance;
                }
                switch (map.imfchan)
                {
                case 'r':
                    ref.channel = scene::Channel::R;
                    break;
                case 'g':
                    ref.channel = scene::Channel::G;
                    break;
                case 'b':
                    ref.channel = scene::Channel::B;
                    break;
                case 'm':
                    ref.channel = scene::Channel::A;
                    break;
                case 'l':
                    ref.channel = scene::Channel::Luminance;
                    break;
                case 'z':
                    ignored.emplace_back("-imfchan z");
                    break;
                default:
                    break;
                }
                // Options at their default values change nothing.
                if (map.blendu == obj::Switch::Off)
                {
                    ignored.emplace_back("-blendu");
                }
                if (map.blendv == obj::Switch::Off)
                {
                    ignored.emplace_back("-blendv");
                }
                if (map.cc == obj::Switch::On)
                {
                    ignored.emplace_back("-cc");
                }
                if (map.boost)
                {
                    ignored.emplace_back("-boost");
                }
                if (map.mms != 0)
                {
                    ignored.emplace_back("-mm");
                }
                if (map.turbulences != 0)
                {
                    ignored.emplace_back("-t");
                }
                if (map.texres)
                {
                    ignored.emplace_back("-texres");
                }
                if (!map.colorspace.empty())
                {
                    ignored.emplace_back("-colorspace");
                }
                if (!map.type.empty() && slot != Slot::Reflection)
                {
                    ignored.emplace_back("-type");
                }
                std::ranges::transform(
                    map.unknown, std::back_inserter(ignored), [](const std::string &option) { return "-" + option; }
                );
                kept = !ignored.empty();
                if (kept)
                {
                    std::string list;
                    for (const std::string &option : ignored)
                    {
                        list += (list.empty() ? "" : ", ") + option;
                    }
                    note(material, map.keyword + " options not applied: " + list);
                }
                return ref;
            }

            // Views for the length of add_materials; the converter is never copied or stored.
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            ImportContext &ctx_;
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            Textures &textures_;
            Resources *library_ = nullptr;
        };

        struct Library
        {
            std::string name; // as the OBJ names it
            obj::MtlLibrary parsed;
            // Set when the MTL lies in another directory than the model, to resolve its maps.
            std::optional<Resources> resources;
        };

        bool
        load_library(const std::string &name, const std::string &path, ImportContext &ctx, std::vector<Library> &out)
        {
            std::vector<uint8_t> bytes;
            if (!read_file(path, bytes))
            {
                ctx.fail("cannot read material library " + path);
                return false;
            }
            Library library;
            library.name = name;
            std::string error;
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): char view of the same bytes
            const std::string_view text(reinterpret_cast<const char *>(bytes.data()), bytes.size());
            if (!obj::parse_mtl(text, library.parsed, error))
            {
                ctx.fail("material library '" + name + "' " + error);
                return false;
            }
            if (library.parsed.orphans != 0)
            {
                ctx.diagnostics.note(
                    "material library '" + name + "': " + std::to_string(library.parsed.orphans) +
                    " statements before the first newmtl are ignored"
                );
            }
            if (directory_of(path) != ctx.resources.directory())
            {
                library.resources.emplace(path);
            }
            out.push_back(std::move(library));
            return true;
        }

        // Each mtllib argument is tried whole first, so names with blanks load, then as the
        // blank-separated list the specification defines. Every file loads once.
        bool load_libraries(const obj::Document &document, ImportContext &ctx, std::vector<Library> &out)
        {
            std::set<std::string> loaded;
            const auto load = [&](std::string_view name, Diagnostics &notes, bool &found)
            {
                const std::string path = ctx.resources.resolve(name, notes);
                found = !path.empty();
                if (!found || !loaded.insert(path).second)
                {
                    return true;
                }
                ctx.diagnostics.append(notes);
                return load_library(std::string(name), path, ctx, out);
            };
            const auto missing = [&](std::string_view name)
            { ctx.diagnostics.note("material library '" + std::string(name) + "' not found"); };
            // Each statement loads and notes as it goes, which a predicate for all_of would hide.
            // cppcheck-suppress useStlAlgorithm
            for (const std::string &statement : document.libraries)
            {
                Diagnostics notes;
                bool found = false;
                if (!load(unquote(statement), notes, found))
                {
                    return false;
                }
                if (found)
                {
                    continue;
                }
                std::string_view rest = statement;
                const std::string_view first = obj::take_token(rest);
                if (obj::trim(rest).empty())
                {
                    missing(unquote(first));
                    continue;
                }
                rest = statement;
                for (std::string_view token = obj::take_token(rest); !token.empty(); token = obj::take_token(rest))
                {
                    Diagnostics token_notes;
                    if (!load(unquote(token), token_notes, found))
                    {
                        return false;
                    }
                    if (!found)
                    {
                        missing(unquote(token));
                    }
                }
            }
            return true;
        }

        // Converts every library's materials in load order and resolves each usemtl name to the
        // first definition. Returns the scene material per Document::material_names entry.
        std::vector<uint32_t> add_materials(
            const obj::Document &document, std::vector<Library> &libraries, ImportContext &ctx, scene::Scene &out
        )
        {
            Textures textures(ctx, out);
            MaterialConverter converter(ctx, textures);
            std::map<std::string, uint32_t, std::less<>> defined;
            for (Library &library : libraries)
            {
                Resources *resources = library.resources.has_value() ? &library.resources.value() : nullptr;
                for (const obj::MtlMaterial &material : library.parsed.materials)
                {
                    defined.try_emplace(material.name, static_cast<uint32_t>(out.materials.size()));
                    out.materials.push_back(converter.convert(material, resources));
                }
            }
            std::vector<uint32_t> materials(document.material_names.size(), scene::NONE);
            for (size_t i = 0; i < materials.size(); i++)
            {
                const auto found = defined.find(document.material_names[i]);
                if (found != defined.end())
                {
                    materials[i] = found->second;
                }
                // An undefined empty name is Blender's empty material slot, not a missing material.
                else if (!document.material_names[i].empty())
                {
                    ctx.diagnostics.note(
                        "OBJ usemtl '" + document.material_names[i] +
                        "' names no material of the material libraries; its elements use the default material"
                    );
                }
            }
            return materials;
        }

        // Builds one primitive per element state in a single pass over the elements, giving
        // each distinct (v, vt, vn) one vertex per primitive.
        class MeshBuilder
        {
          public:
            MeshBuilder(const obj::Document &document, const std::vector<uint32_t> &materials, ImportContext &ctx)
                : document_(document), materials_(materials), ctx_(ctx)
            {
            }

            bool build(scene::Mesh &mesh)
            {
                if (!find_origin())
                {
                    return false;
                }
                mesh.origin = { origin_[0], origin_[1], origin_[2] };
                start_primitives();
                head_.assign(document_.positions.size() / 3, kNone);
                reserve();

                const bool smoothing = document_.smoothing;
                std::vector<uint32_t> ids;
                std::vector<vec3> polygon;
                std::vector<uint32_t> triangles;
                PolygonTriangulator triangulator;
                size_t corner = 0;
                for (const obj::Element &element : document_.elements)
                {
                    const obj::ElementState &state = document_.states[element.state];
                    Pending &pending = pending_[element.state];
                    std::vector<uint32_t> &indices = pending.primitive.indices;
                    ids.resize(element.corners);
                    for (uint32_t k = 0; k < element.corners; k++)
                    {
                        ids[k] = vertex(element.state, state, document_.corners[corner + k]);
                        if (ids[k] == kNone)
                        {
                            return false;
                        }
                    }
                    switch (state.kind)
                    {
                    case obj::Kind::Face:
                        if (element.corners == 3)
                        {
                            indices.insert(indices.end(), ids.begin(), ids.end());
                        }
                        else
                        {
                            polygon.resize(element.corners);
                            for (uint32_t k = 0; k < element.corners; k++)
                            {
                                polygon[k] = point(document_.corners[corner + k].position);
                            }
                            triangles.clear();
                            triangulator.triangulate(polygon.data(), polygon.size(), triangles);
                            std::ranges::transform(
                                triangles, std::back_inserter(indices),
                                [&](uint32_t triangle_corner) { return ids[triangle_corner]; }
                            );
                            pending.polygons = true;
                        }
                        pending.primitive.polygon_sizes.push_back(element.corners);
                        if (smoothing)
                        {
                            pending.primitive.faces.smoothing_groups.push_back(element.smoothing);
                        }
                        break;
                    case obj::Kind::Line:
                        for (uint32_t k = 0; k + 1 < element.corners; k++)
                        {
                            indices.push_back(ids[k]);
                            indices.push_back(ids[k + 1]);
                        }
                        break;
                    case obj::Kind::Point:
                        indices.insert(indices.end(), ids.begin(), ids.end());
                        break;
                    }
                    corner += element.corners;
                }
                finish_primitives(mesh);
                return true;
            }

          private:
            static constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

            struct Pending
            {
                scene::Primitive primitive;
                bool polygons = false;  // some face has more than three corners
                bool colored = false;   // some vertex has a color
                bool uncolored = false; // some vertex has none
            };

            // A vertex of one primitive, chained from its position's head entry.
            struct Entry
            {
                uint32_t primitive;
                uint32_t texcoord;
                uint32_t normal;
                uint32_t vertex;
                uint32_t next;
            };

            // A position whose chain reaches this length moves to a hash table, so one shared by
            // thousands of texture vertices or primitives costs no more than any other.
            static constexpr uint32_t kLongChain = 32;
            // head_ of a position whose vertices are in hashed_.
            static constexpr uint32_t kHashed = kNone - 1;

            struct Key
            {
                uint32_t position;
                uint32_t primitive;
                uint32_t texcoord;
                uint32_t normal;

                bool operator==(const Key &other) const noexcept
                {
                    return position == other.position && primitive == other.primitive && texcoord == other.texcoord &&
                           normal == other.normal;
                }
            };

            struct KeyHash
            {
                size_t operator()(const Key &key) const noexcept
                {
                    uint64_t hash = (uint64_t{ key.position } << 32U) | key.primitive;
                    hash = (hash * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t{ key.texcoord } << 32U) | key.normal);
                    hash *= 0x9E3779B97F4A7C15ULL;
                    const uint64_t mixed = hash ^ (hash >> 32U);
                    return static_cast<size_t>(mixed);
                }
            };

            // Positions are read as doubles and stored as float offsets from the bounding-box
            // centre, which keeps large coordinates precise, as the scene's Mesh::origin asks.
            // The centre is rounded to a multiple of the power of two at or above the half
            // extent, so it has few significant bits: a coordinate exact in float then usually
            // survives the subtraction here and the renderer's addition unchanged, and a vertex
            // at 0 stays at 0.
            // Only the positions some element uses become vertices, so only they bound the mesh:
            // one stray vertex far away would otherwise pull the origin off the geometry.
            bool find_origin()
            {
                const obj::Array<double> &positions = document_.positions;
                std::vector<uint8_t> used(positions.size() / 3, 0);
                for (const obj::Corner &corner : document_.corners)
                {
                    used[corner.position] = 1;
                }
                // Every element has a corner, so some position is used.
                const size_t first = static_cast<size_t>(std::ranges::find(used, 1) - used.begin());
                std::array<double, 3> low = { positions[first * 3], positions[(first * 3) + 1],
                                              positions[(first * 3) + 2] };
                std::array<double, 3> high = low;
                for (size_t i = first + 1; i < used.size(); i++)
                {
                    if (used[i] == 0)
                    {
                        continue;
                    }
                    for (size_t axis = 0; axis < 3; axis++)
                    {
                        low[axis] = std::min(low[axis], positions[(i * 3) + axis]);
                        high[axis] = std::max(high[axis], positions[(i * 3) + axis]);
                    }
                }
                for (size_t axis = 0; axis < 3; axis++)
                {
                    // Halving first keeps the centre and the half extent finite for any doubles.
                    const double centre = (low[axis] * 0.5) + (high[axis] * 0.5);
                    const double half = (high[axis] * 0.5) - (low[axis] * 0.5);
                    if (half == 0.0)
                    {
                        origin_[axis] = centre;
                        continue;
                    }
                    int exponent = 0;
                    (void)std::frexp(half, &exponent);
                    const double step = std::ldexp(1.0, exponent);
                    // Rounding moves the offsets by up to half a step; where that leaves float
                    // range the exact centre serves instead.
                    const auto fits = [&](double origin)
                    { return high[axis] - origin <= kFloatMax && origin - low[axis] <= kFloatMax; };
                    origin_[axis] = std::isfinite(step) ? std::round(centre / step) * step : centre;
                    if (!fits(origin_[axis]))
                    {
                        origin_[axis] = centre;
                    }
                    if (!fits(origin_[axis]))
                    {
                        ctx_.fail("OBJ coordinates span more than float range");
                        return false;
                    }
                }
                return true;
            }

            [[nodiscard]] vec3 point(uint32_t position) const
            {
                const double *p = &document_.positions[static_cast<size_t>(position) * 3];
                return { static_cast<float>(p[0] - origin_[0]), static_cast<float>(p[1] - origin_[1]),
                         static_cast<float>(p[2] - origin_[2]) };
            }

            void start_primitives()
            {
                pending_.resize(document_.states.size());
                for (size_t i = 0; i < pending_.size(); i++)
                {
                    const obj::ElementState &state = document_.states[i];
                    scene::Primitive &primitive = pending_[i].primitive;
                    primitive.topology = state.kind == obj::Kind::Face   ? scene::Topology::Triangles
                                         : state.kind == obj::Kind::Line ? scene::Topology::Lines
                                                                         : scene::Topology::Points;
                    primitive.material = state.material != kAbsent ? materials_[state.material] : scene::NONE;
                    if (state.object != kAbsent)
                    {
                        primitive.name = document_.objects[state.object];
                        primitive.extras.properties.push_back({ "o", document_.objects[state.object] });
                    }
                    if (state.groups != kAbsent)
                    {
                        if (state.object == kAbsent)
                        {
                            primitive.name = document_.group_names[state.groups];
                        }
                        primitive.extras.properties.push_back({ "g", document_.group_names[state.groups] });
                    }
                    if (state.texcoords)
                    {
                        primitive.vertices.uvs.emplace_back();
                    }
                    if (!document_.colored.empty())
                    {
                        primitive.vertices.colors.emplace_back();
                    }
                }
            }

            void reserve()
            {
                struct Count
                {
                    size_t elements = 0;
                    size_t corners = 0;
                    size_t indices = 0;
                };
                std::vector<Count> counts(pending_.size());
                for (const obj::Element &element : document_.elements)
                {
                    Count &count = counts[element.state];
                    count.elements++;
                    count.corners += element.corners;
                    switch (document_.states[element.state].kind)
                    {
                    case obj::Kind::Face:
                        count.indices += (element.corners - 2) * size_t{ 3 };
                        break;
                    case obj::Kind::Line:
                        count.indices += (element.corners - 1) * size_t{ 2 };
                        break;
                    case obj::Kind::Point:
                        count.indices += element.corners;
                        break;
                    }
                }
                const size_t positions = document_.positions.size() / 3;
                // A primitive's share of the corners, scaled by positions per corner, guesses
                // its vertex count: exact for one mesh whose vertices each carry one texture
                // vertex and normal, and close for objects that split one. Bounding by corners
                // alone would reserve each shared vertex once per corner that uses it.
                const double per_corner =
                    document_.corners.empty()
                        ? 0.0
                        : std::min(1.0, static_cast<double>(positions) / static_cast<double>(document_.corners.size()));
                for (size_t i = 0; i < pending_.size(); i++)
                {
                    scene::Primitive &primitive = pending_[i].primitive;
                    const obj::ElementState &state = document_.states[i];
                    primitive.indices.reserve(counts[i].indices);
                    if (state.kind == obj::Kind::Face)
                    {
                        primitive.polygon_sizes.reserve(counts[i].elements);
                        if (document_.smoothing)
                        {
                            primitive.faces.smoothing_groups.reserve(counts[i].elements);
                        }
                    }
                    const auto vertices = static_cast<size_t>(static_cast<double>(counts[i].corners) * per_corner);
                    scene::VertexData &data = primitive.vertices;
                    data.positions.reserve(vertices);
                    data.source_position.reserve(vertices);
                    if (state.normals)
                    {
                        data.normals.reserve(vertices);
                    }
                    if (state.texcoords)
                    {
                        data.uvs[0].values.reserve(vertices);
                    }
                }
                entries_.reserve(positions);
            }

            uint32_t vertex(uint32_t primitive, const obj::ElementState &state, const obj::Corner &corner)
            {
                const uint32_t head = head_[corner.position];
                const Key key{ corner.position, primitive, corner.texcoord, corner.normal };
                uint32_t chain = 0;
                if (head == kHashed)
                {
                    const auto found = hashed_.find(key);
                    if (found != hashed_.end())
                    {
                        return found->second;
                    }
                }
                else
                {
                    for (uint32_t e = head; e != kNone; e = entries_[e].next, chain++)
                    {
                        const Entry &entry = entries_[e];
                        if (entry.primitive == primitive && entry.texcoord == corner.texcoord &&
                            entry.normal == corner.normal)
                        {
                            return entry.vertex;
                        }
                    }
                }
                Pending &pending = pending_[primitive];
                scene::VertexData &vertices = pending.primitive.vertices;
                if (vertices.positions.size() >= kMaxVertices || entries_.size() >= kHashed)
                {
                    ctx_.fail("OBJ holds too many vertices in one primitive");
                    return kNone;
                }
                const auto id = static_cast<uint32_t>(vertices.positions.size());
                vertices.positions.push_back(point(corner.position));
                if (state.normals)
                {
                    const float *n = &document_.normals[static_cast<size_t>(corner.normal) * 3];
                    vertices.normals.emplace_back(n[0], n[1], n[2]);
                }
                if (state.texcoords)
                {
                    const float *t = &document_.texcoords[static_cast<size_t>(corner.texcoord) * 2];
                    vertices.uvs[0].values.emplace_back(t[0], t[1]);
                }
                if (!document_.colored.empty())
                {
                    const float *c = &document_.colors[static_cast<size_t>(corner.position) * 3];
                    vertices.colors[0].values.emplace_back(c[0], c[1], c[2], 1.0f);
                    const bool colored = document_.colored[corner.position] != 0;
                    pending.colored = pending.colored || colored;
                    pending.uncolored = pending.uncolored || !colored;
                }
                vertices.source_position.push_back(corner.position);
                if (head != kHashed && chain + 1 < kLongChain)
                {
                    entries_.push_back(Entry{ primitive, corner.texcoord, corner.normal, id, head });
                    head_[corner.position] = static_cast<uint32_t>(entries_.size() - 1);
                    return id;
                }
                if (head != kHashed)
                {
                    for (uint32_t e = head; e != kNone; e = entries_[e].next)
                    {
                        const Entry &entry = entries_[e];
                        hashed_.emplace(
                            Key{ corner.position, entry.primitive, entry.texcoord, entry.normal }, entry.vertex
                        );
                    }
                    head_[corner.position] = kHashed;
                }
                hashed_.emplace(key, id);
                return id;
            }

            void finish_primitives(scene::Mesh &mesh)
            {
                bool partly_colored = false;
                mesh.primitives.reserve(pending_.size());
                for (Pending &pending : pending_)
                {
                    scene::Primitive &primitive = pending.primitive;
                    if (!pending.polygons)
                    {
                        std::vector<uint32_t>().swap(primitive.polygon_sizes);
                    }
                    if (!pending.colored)
                    {
                        primitive.vertices.colors.clear();
                    }
                    partly_colored = partly_colored || (pending.colored && pending.uncolored);
                    mesh.primitives.push_back(std::move(primitive));
                }
                if (partly_colored)
                {
                    ctx_.diagnostics.note(
                        "OBJ vertices without a color take white where others in their primitive have one"
                    );
                }
            }

            // Views for the length of build(); the builder is never copied or stored.
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            const obj::Document &document_;
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            const std::vector<uint32_t> &materials_;
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            ImportContext &ctx_;
            std::array<double, 3> origin_ = { 0.0, 0.0, 0.0 };
            std::vector<Pending> pending_;
            std::vector<uint32_t> head_; // per position, the last entry made for it, or kHashed
            std::vector<Entry> entries_;
            std::unordered_map<Key, uint32_t, KeyHash> hashed_; // vertex of each key of a long chain
        };
    } // namespace

    bool load_obj(ImportContext &ctx, scene::Scene &out)
    {
        obj::Document document;
        obj::ReadOptions options;
        options.pool = ctx.options.pool;
        std::string error;
        if (!obj::read_obj(ctx.path, options, document, error))
        {
            ctx.fail(error);
            return false;
        }
        note_document(document, ctx);

        std::vector<Library> libraries;
        if (!load_libraries(document, ctx, libraries))
        {
            return false;
        }
        const std::vector<uint32_t> materials = add_materials(document, libraries, ctx, out);
        libraries.clear();

        // One mesh for the whole file: OBJ positions and smoothing groups are global, so
        // elements under different o and g statements can share a smoothing group, and a
        // consumer generating normals per mesh must see them together.
        scene::Mesh mesh;
        if (!MeshBuilder(document, materials, ctx).build(mesh))
        {
            return false;
        }
        document = obj::Document{};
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
