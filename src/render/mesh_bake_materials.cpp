#include "src/render/mesh_bake_materials.h"

#include "src/math/light.h"
#include "src/math/linalg.h"
#include "src/render/mesh.h"
#include "src/render/texture.h"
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
#include <cstring>
#include <iterator>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <utility>

namespace
{
    constexpr float EMISSIVE_LIMIT = 1e6f;
    constexpr float GLASS_ALPHA_FLOOR = 0.18f;
    constexpr float BUMP_LIMIT = 1e6f;

    struct SlotRefs
    {
        const scene::TextureRef *diffuse = nullptr;
        const scene::TextureRef *specular = nullptr;
        const scene::TextureRef *normal = nullptr;
        const scene::TextureRef *emissive = nullptr;
        const scene::TextureRef *mr = nullptr;
        const scene::TextureRef *roughness = nullptr;
        const scene::TextureRef *metallic = nullptr;
        const scene::TextureRef *occlusion = nullptr;
    };

    struct TextureKey
    {
        uint32_t image = scene::NONE;
        uint8_t wrap_s = 0;
        uint8_t wrap_t = 0;
        char channel = 0; // 0: a plain copy; otherwise the height channel
        uint32_t bump_bits = 0;

        bool operator==(const TextureKey &other) const noexcept
        {
            return image == other.image && wrap_s == other.wrap_s && wrap_t == other.wrap_t &&
                   channel == other.channel && bump_bits == other.bump_bits;
        }
    };

    struct TextureKeyHash
    {
        size_t operator()(const TextureKey &key) const noexcept
        {
            uint64_t hash = key.image;
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(key.wrap_s);
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(key.wrap_t);
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint8_t>(key.channel));
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(key.bump_bits);
            hash ^= hash >> 32u;
            return static_cast<size_t>(hash);
        }
    };

    struct PackedKey
    {
        uint32_t roughness_image = scene::NONE;
        uint32_t metallic_image = scene::NONE;
        uint8_t roughness_channel = 0;
        uint8_t metallic_channel = 0;
        uint8_t wrap_s = 0;
        uint8_t wrap_t = 0;

        bool operator==(const PackedKey &other) const noexcept
        {
            return roughness_image == other.roughness_image && metallic_image == other.metallic_image &&
                   roughness_channel == other.roughness_channel && metallic_channel == other.metallic_channel &&
                   wrap_s == other.wrap_s && wrap_t == other.wrap_t;
        }
    };

    struct PackedKeyHash
    {
        size_t operator()(const PackedKey &key) const noexcept
        {
            uint64_t hash = key.roughness_image;
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(key.metallic_image);
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(key.roughness_channel);
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(key.metallic_channel);
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(key.wrap_s);
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(key.wrap_t);
            hash ^= hash >> 32u;
            return static_cast<size_t>(hash);
        }
    };

    struct MaterialKey
    {
        uint32_t material = scene::NONE;
        std::array<uint8_t, 6> uv_sets{};

        bool operator==(const MaterialKey &other) const noexcept
        {
            return material == other.material && uv_sets == other.uv_sets;
        }
    };

    struct MaterialKeyHash
    {
        size_t operator()(const MaterialKey &key) const noexcept
        {
            const uint64_t hash = std::accumulate(
                key.uv_sets.begin(), key.uv_sets.end(), static_cast<uint64_t>(key.material),
                [](uint64_t value, uint8_t uv_set)
                { return (value * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(uv_set); }
            );
            const uint64_t mixed = hash ^ (hash >> 32u);
            return static_cast<size_t>(mixed);
        }
    };

    vec3 baked_emissive(const scene::Material &material)
    {
        const float strength = clamp(material.emissive_strength, 0.0f, EMISSIVE_LIMIT);
        return { clamp(material.emissive.x, 0.0f, EMISSIVE_LIMIT) * strength,
                 clamp(material.emissive.y, 0.0f, EMISSIVE_LIMIT) * strength,
                 clamp(material.emissive.z, 0.0f, EMISSIVE_LIMIT) * strength };
    }

    bool emission_active(const vec3 &emissive)
    {
        return emissive.x > 0.0f || emissive.y > 0.0f || emissive.z > 0.0f;
    }

    const scene::TextureRef *valid_ref(const scene::TextureRef &ref)
    {
        return ref.valid() ? &ref : nullptr;
    }

    SlotRefs slot_refs(const scene::Material &material)
    {
        SlotRefs refs;
        refs.emissive = emission_active(baked_emissive(material)) ? valid_ref(material.emissive_texture) : nullptr;

        if (material.model == scene::ShadingModel::Phong && material.phong)
        {
            const scene::Phong &phong = *material.phong;
            refs.diffuse = valid_ref(phong.diffuse_texture);
            refs.specular = valid_ref(phong.specular_texture);
            if (material.normal_texture.valid())
            {
                refs.normal = &material.normal_texture;
            }
            else if (material.bump_texture.valid())
            {
                refs.normal = &material.bump_texture;
            }
            refs.occlusion = valid_ref(material.occlusion_texture);
            return refs;
        }

        if (material.model == scene::ShadingModel::SpecularGlossiness && material.specular_glossiness)
        {
            const scene::SpecularGlossiness &specular_glossiness = *material.specular_glossiness;
            refs.diffuse = valid_ref(specular_glossiness.diffuse_texture);
            refs.specular = valid_ref(specular_glossiness.specular_glossiness_texture);
            refs.normal = valid_ref(material.normal_texture);
            refs.occlusion = valid_ref(material.occlusion_texture);
            return refs;
        }

        refs.diffuse = valid_ref(material.base_color_texture);
        refs.mr = valid_ref(material.metallic_roughness_texture);
        refs.roughness = valid_ref(material.roughness_texture);
        refs.metallic = valid_ref(material.metallic_texture);
        refs.normal = material.normal_texture.valid() ? &material.normal_texture : valid_ref(material.bump_texture);
        refs.occlusion = valid_ref(material.occlusion_texture);
        return refs;
    }

    uint8_t resolve_uv_set(const scene::TextureRef &ref, const scene::Primitive &primitive)
    {
        size_t set = ref.uv_set;
        if (!ref.uv_set_name.empty())
        {
            for (size_t i = 0; i < primitive.vertices.uvs.size(); i++)
            {
                if (primitive.vertices.uvs[i].name == ref.uv_set_name)
                {
                    set = i;
                    break;
                }
            }
        }
        // The renderer stores two sets; a reference to an absent second set falls back to zero.
        return set == 1 && primitive.vertices.uvs.size() >= 2 ? 1 : 0;
    }

    uint8_t resolved_uv_set(const scene::TextureRef *ref, const scene::Primitive &primitive)
    {
        return ref != nullptr ? resolve_uv_set(*ref, primitive) : uint8_t{ 0 };
    }

    WrapMode wrap_mode(scene::Wrap wrap)
    {
        switch (wrap)
        {
        case scene::Wrap::ClampToEdge:
            return WrapMode::Clamp;
        case scene::Wrap::MirroredRepeat:
            return WrapMode::Mirror;
        case scene::Wrap::Repeat:
        default:
            return WrapMode::Repeat;
        }
    }

    char height_channel(scene::Channel channel)
    {
        switch (channel)
        {
        case scene::Channel::R:
            return 'r';
        case scene::Channel::G:
            return 'g';
        case scene::Channel::B:
            return 'b';
        case scene::Channel::A:
            return 'm';
        case scene::Channel::Luminance:
        case scene::Channel::Default:
        default:
            return 'l';
        }
    }

    void bake_transform(TexSlot &slot, const scene::UvTransform &transform)
    {
        const float c = std::cos(transform.rotation);
        const float s = -std::sin(transform.rotation);
        const float sx = transform.scale.x;
        const float sy = transform.scale.y;
        const float ox = transform.offset.x;
        const float oy = transform.offset.y;
        slot.has_transform = true;
        slot.t[0] = c * sx;
        slot.t[1] = s * sy;
        slot.t[2] = ox - (s * sy);
        slot.t[3] = -s * sx;
        slot.t[4] = c * sy;
        slot.t[5] = 1.0f - oy - (c * sy);
    }

    uint32_t float_bits(float value)
    {
        if (value == 0.0f)
        {
            return 0;
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        return bits;
    }

    uint8_t encode_srgb(float value)
    {
        if (!(value > 0.0f))
        {
            return 0;
        }
        const float encoded = (std::pow(value, 1.0f / 2.2f) * 255.0f) + 0.5f;
        return static_cast<uint8_t>(std::min(encoded, 255.0f));
    }

    uint8_t encode_alpha(float value)
    {
        if (!(value > 0.0f))
        {
            return 0;
        }
        return static_cast<uint8_t>(std::min((value * 255.0f) + 0.5f, 255.0f));
    }

    // `take` moves an 8-bit image's pixels instead of copying them.
    Texture convert_image(scene::Image &image, bool take)
    {
        Texture texture;
        if (image.levels.empty())
        {
            return texture;
        }
        scene::ImageLevel &level = image.levels.front();
        const size_t texels = static_cast<size_t>(level.width) * static_cast<size_t>(level.height);
        const size_t texel_bytes =
            image.format == scene::PixelFormat::RGBA8 ? 4u : (image.format == scene::PixelFormat::RGBA16 ? 8u : 16u);
        if (level.pixels.size() != texels * texel_bytes)
        {
            return texture;
        }

        texture.width = static_cast<int>(level.width);
        texture.height = static_cast<int>(level.height);
        if (take && image.format == scene::PixelFormat::RGBA8)
        {
            texture.pixels = std::move(level.pixels);
            return texture;
        }
        texture.pixels.resize(texels * 4);
        const uint8_t *source = level.pixels.data();
        if (image.format == scene::PixelFormat::RGBA8)
        {
            std::memcpy(texture.pixels.data(), source, texels * 4);
        }
        else if (image.format == scene::PixelFormat::RGBA16)
        {
            for (size_t i = 0; i < texels * 4; i++)
            {
                uint16_t value = 0;
                std::memcpy(&value, source + (i * 2), sizeof value);
                texture.pixels[i] = static_cast<uint8_t>(value >> 8u);
            }
        }
        else
        {
            for (size_t i = 0; i < texels; i++)
            {
                float rgba[4];
                std::memcpy(rgba, source + (i * 16), sizeof rgba);
                texture.pixels[(i * 4) + 0] = encode_srgb(rgba[0]);
                texture.pixels[(i * 4) + 1] = encode_srgb(rgba[1]);
                texture.pixels[(i * 4) + 2] = encode_srgb(rgba[2]);
                texture.pixels[(i * 4) + 3] = encode_alpha(rgba[3]);
            }
        }
        return texture;
    }

    uint8_t scalar_channel(const uint8_t *texel, scene::Channel channel)
    {
        if (channel == scene::Channel::Luminance)
        {
            const int luminance = ((299 * texel[0]) + (587 * texel[1]) + (114 * texel[2]) + 500) / 1000;
            return static_cast<uint8_t>(luminance);
        }
        switch (channel)
        {
        case scene::Channel::G:
            return texel[1];
        case scene::Channel::B:
            return texel[2];
        case scene::Channel::A:
            return texel[3];
        case scene::Channel::R:
        case scene::Channel::Default:
        default:
            return texel[0];
        }
    }

    uint8_t source_channel(const Texture &source, int x, int y, int width, int height, scene::Channel channel)
    {
        const size_t sx = (static_cast<size_t>(x) * static_cast<size_t>(source.width)) / static_cast<size_t>(width);
        const size_t sy = (static_cast<size_t>(y) * static_cast<size_t>(source.height)) / static_cast<size_t>(height);
        const size_t offset = ((sy * static_cast<size_t>(source.width)) + sx) * 4;
        return scalar_channel(source.pixels.data() + offset, channel);
    }

    // Packs separate scalar maps into G roughness and B metallic. A missing map reads 255 so
    // the material's factor passes through, and differently sized maps stretch to the result.
    Texture pack_separate_maps(
        const Texture *roughness,
        scene::Channel roughness_channel,
        const Texture *metallic,
        scene::Channel metallic_channel
    )
    {
        const int roughness_width = roughness != nullptr ? roughness->width : 0;
        const int roughness_height = roughness != nullptr ? roughness->height : 0;
        const int metallic_width = metallic != nullptr ? metallic->width : 0;
        const int metallic_height = metallic != nullptr ? metallic->height : 0;
        const int width = std::max(roughness_width, metallic_width);
        const int height = std::max(roughness_height, metallic_height);

        Texture packed;
        if (width <= 0 || height <= 0)
        {
            return packed;
        }
        packed.width = width;
        packed.height = height;
        packed.pixels.assign(static_cast<size_t>(width) * static_cast<size_t>(height) * 4, 255);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                const size_t offset =
                    (((static_cast<size_t>(y) * static_cast<size_t>(width)) + static_cast<size_t>(x)) * 4);
                packed.pixels[offset + 0] = 0;
                packed.pixels[offset + 1] =
                    roughness != nullptr ? source_channel(*roughness, x, y, width, height, roughness_channel) : 255;
                packed.pixels[offset + 2] =
                    metallic != nullptr ? source_channel(*metallic, x, y, width, height, metallic_channel) : 255;
            }
        }
        return packed;
    }

    bool uses_uv1(const Material &material)
    {
        const TexSlot *slots[] = { &material.diffuse_map,  &material.specular_map, &material.normal_map,
                                   &material.emissive_map, &material.mr_map,       &material.occlusion_map };
        return std::any_of(
            std::begin(slots), std::end(slots), [](const TexSlot *slot) { return slot->tex >= 0 && slot->uv_set == 1; }
        );
    }

    // `opacity` is the model's opacity factor. A Phong factor below 1 blends without a stated
    // mode, because FBX and Assimp Phong materials leave the mode unstated.
    void apply_alpha(Material &material, const scene::Material &source, float opacity, bool unstated_blends)
    {
        if (source.alpha_mode == scene::AlphaMode::Mask)
        {
            material.alpha_cutoff = source.alpha_cutoff;
        }
        else if (source.alpha_mode == scene::AlphaMode::Unspecified || source.alpha_mode == scene::AlphaMode::Blend)
        {
            // The renderer samples no opacity map, so the map becomes a cutout by the color
            // texture's alpha and takes precedence over the factor.
            if (source.opacity_texture.valid())
            {
                material.alpha_cutoff = 0.5f;
            }
            else if (source.alpha_mode == scene::AlphaMode::Blend || (unstated_blends && opacity < 1.0f))
            {
                material.blend = true;
                material.alpha = opacity;
            }
        }
    }
} // namespace

struct MaterialBaker::Impl
{
    scene::Scene *scene = nullptr;
    Mesh *mesh = nullptr;
    std::unordered_map<TextureKey, int, TextureKeyHash> texture_ids;
    // The first mesh texture made from each image: it holds the pixels once they moved.
    std::unordered_map<uint32_t, int> image_textures;
    std::unordered_map<PackedKey, int, PackedKeyHash> packed_ids;
    std::unordered_map<uint32_t, bool> grayscale;
    std::unordered_map<MaterialKey, PrimitiveMaterial, MaterialKeyHash> material_ids;

    const scene::Sampler *sampler_for(uint32_t index) const;
    const scene::Texture *texture_of(const scene::TextureRef *ref) const;
    uint32_t image_for(const scene::Texture &texture) const;
    uint32_t ref_image(const scene::TextureRef *ref) const;
    void wraps(const scene::Texture &texture, WrapMode &wrap_s, WrapMode &wrap_t) const;
    int texture_for(uint32_t image, WrapMode wrap_s, WrapMode wrap_t);
    int height_texture(uint32_t image, WrapMode wrap_s, WrapMode wrap_t, char channel, float bump);
    int packed_texture(const PackedKey &key);
    const scene::TextureRef *mr_mapping_ref(const SlotRefs &refs) const;
    void bind(TexSlot &slot, const scene::TextureRef *ref, const scene::Primitive &primitive);
    void bind_bump(TexSlot &slot, const scene::TextureRef *ref, const scene::Primitive &primitive);
    void bind_mr(TexSlot &slot, const SlotRefs &refs, const scene::Primitive &primitive);
    Material build(const scene::Material &source, const scene::Primitive &primitive, const SlotRefs &refs);
    PrimitiveMaterial material_for(const scene::Primitive &primitive);
};

const scene::Sampler *MaterialBaker::Impl::sampler_for(uint32_t index) const
{
    if (index == scene::NONE || index >= scene->samplers.size())
    {
        return nullptr;
    }
    return &scene->samplers[static_cast<size_t>(index)];
}

const scene::Texture *MaterialBaker::Impl::texture_of(const scene::TextureRef *ref) const
{
    if (ref == nullptr || ref->texture >= scene->textures.size())
    {
        return nullptr;
    }
    return &scene->textures[ref->texture];
}

uint32_t MaterialBaker::Impl::image_for(const scene::Texture &texture) const
{
    if (texture.image < scene->images.size() && !scene->images[texture.image].levels.empty())
    {
        return texture.image;
    }
    if (texture.fallback < scene->images.size() && !scene->images[texture.fallback].levels.empty())
    {
        return texture.fallback;
    }
    return scene::NONE;
}

uint32_t MaterialBaker::Impl::ref_image(const scene::TextureRef *ref) const
{
    const scene::Texture *texture = texture_of(ref);
    return texture != nullptr ? image_for(*texture) : scene::NONE;
}

void MaterialBaker::Impl::wraps(const scene::Texture &texture, WrapMode &wrap_s, WrapMode &wrap_t) const
{
    const scene::Sampler *sampler = sampler_for(texture.sampler);
    if (sampler == nullptr)
    {
        return;
    }
    wrap_s = wrap_mode(sampler->wrap_s);
    wrap_t = wrap_mode(sampler->wrap_t);
}

int MaterialBaker::Impl::texture_for(uint32_t image, WrapMode wrap_s, WrapMode wrap_t)
{
    TextureKey key;
    key.image = image;
    key.wrap_s = static_cast<uint8_t>(wrap_s);
    key.wrap_t = static_cast<uint8_t>(wrap_t);
    const auto existing = texture_ids.find(key);
    if (existing != texture_ids.end())
    {
        return existing->second;
    }
    if (image >= scene->images.size())
    {
        return -1;
    }

    const auto made = image_textures.find(image);
    Texture texture = made != image_textures.end() ? mesh->textures[static_cast<size_t>(made->second)]
                                                   : convert_image(scene->images[image], true);
    if (!texture.valid())
    {
        return -1;
    }
    texture.wrap_s = wrap_s;
    texture.wrap_t = wrap_t;
    const int index = static_cast<int>(mesh->textures.size());
    mesh->textures.push_back(std::move(texture));
    texture_ids.emplace(key, index);
    image_textures.emplace(image, index);
    return index;
}

int MaterialBaker::Impl::height_texture(uint32_t image, WrapMode wrap_s, WrapMode wrap_t, char channel, float bump)
{
    const int source = texture_for(image, wrap_s, wrap_t);
    if (source < 0)
    {
        return -1;
    }

    TextureKey key;
    key.image = image;
    key.wrap_s = static_cast<uint8_t>(wrap_s);
    key.wrap_t = static_cast<uint8_t>(wrap_t);
    key.channel = channel;
    key.bump_bits = float_bits(bump);
    const auto existing = texture_ids.find(key);
    if (existing != texture_ids.end())
    {
        return existing->second;
    }

    // An explicit channel names a height map. With luminance, exporters often put an RGB
    // normal map in the bump slot, so only a grayscale image is converted.
    const bool explicit_channel = channel == 'r' || channel == 'g' || channel == 'b' || channel == 'm';
    if (!explicit_channel)
    {
        const auto known = grayscale.find(image);
        bool gray = false;
        if (known != grayscale.end())
        {
            gray = known->second;
        }
        else
        {
            gray = is_grayscale(mesh->textures[static_cast<size_t>(source)]);
            grayscale.emplace(image, gray);
        }
        if (!gray)
        {
            return source;
        }
    }

    Texture normal = height_to_normal_map(mesh->textures[static_cast<size_t>(source)], channel, bump);
    const int index = static_cast<int>(mesh->textures.size());
    mesh->textures.push_back(std::move(normal));
    texture_ids.emplace(key, index);
    return index;
}

void MaterialBaker::Impl::bind(TexSlot &slot, const scene::TextureRef *ref, const scene::Primitive &primitive)
{
    const scene::Texture *texture = texture_of(ref);
    if (texture == nullptr)
    {
        return;
    }
    const uint32_t image = image_for(*texture);
    if (image == scene::NONE)
    {
        return;
    }
    WrapMode wrap_s = WrapMode::Repeat;
    WrapMode wrap_t = WrapMode::Repeat;
    wraps(*texture, wrap_s, wrap_t);
    const int tex = texture_for(image, wrap_s, wrap_t);
    if (tex < 0)
    {
        return;
    }
    slot.tex = tex;
    slot.uv_set = resolve_uv_set(*ref, primitive);
    if (ref->transform)
    {
        bake_transform(slot, *ref->transform);
    }
}

void MaterialBaker::Impl::bind_bump(TexSlot &slot, const scene::TextureRef *ref, const scene::Primitive &primitive)
{
    const scene::Texture *texture = texture_of(ref);
    if (texture == nullptr)
    {
        return;
    }
    const uint32_t image = image_for(*texture);
    if (image == scene::NONE)
    {
        return;
    }
    WrapMode wrap_s = WrapMode::Repeat;
    WrapMode wrap_t = WrapMode::Repeat;
    wraps(*texture, wrap_s, wrap_t);
    const int tex =
        height_texture(image, wrap_s, wrap_t, height_channel(ref->channel), clamp(ref->scale, -BUMP_LIMIT, BUMP_LIMIT));
    if (tex < 0)
    {
        return;
    }
    slot.tex = tex;
    slot.uv_set = resolve_uv_set(*ref, primitive);
    if (ref->transform)
    {
        bake_transform(slot, *ref->transform);
    }
}

int MaterialBaker::Impl::packed_texture(const PackedKey &key)
{
    const auto existing = packed_ids.find(key);
    if (existing != packed_ids.end())
    {
        return existing->second;
    }

    // An image whose pixels already moved into a mesh texture is read from there.
    const auto source = [this](uint32_t image, Texture &copy) -> const Texture *
    {
        if (image == scene::NONE)
        {
            return nullptr;
        }
        const auto made = image_textures.find(image);
        if (made != image_textures.end())
        {
            return &mesh->textures[static_cast<size_t>(made->second)];
        }
        copy = convert_image(scene->images[image], false);
        return copy.valid() ? &copy : nullptr;
    };
    Texture roughness_copy;
    Texture metallic_copy;
    const Texture *roughness = source(key.roughness_image, roughness_copy);
    const Texture *metallic = source(key.metallic_image, metallic_copy);
    Texture packed = pack_separate_maps(
        roughness, static_cast<scene::Channel>(key.roughness_channel), metallic,
        static_cast<scene::Channel>(key.metallic_channel)
    );
    if (!packed.valid())
    {
        return -1;
    }
    packed.wrap_s = static_cast<WrapMode>(key.wrap_s);
    packed.wrap_t = static_cast<WrapMode>(key.wrap_t);
    const int index = static_cast<int>(mesh->textures.size());
    mesh->textures.push_back(std::move(packed));
    packed_ids.emplace(key, index);
    return index;
}

// The reference whose UV set and transform the metallic-roughness slot follows.
const scene::TextureRef *MaterialBaker::Impl::mr_mapping_ref(const SlotRefs &refs) const
{
    if (refs.mr != nullptr)
    {
        return refs.mr;
    }
    if (ref_image(refs.roughness) != scene::NONE)
    {
        return refs.roughness;
    }
    return ref_image(refs.metallic) != scene::NONE ? refs.metallic : nullptr;
}

void MaterialBaker::Impl::bind_mr(TexSlot &slot, const SlotRefs &refs, const scene::Primitive &primitive)
{
    if (refs.mr != nullptr)
    {
        bind(slot, refs.mr, primitive);
        return;
    }
    const uint32_t roughness_image = ref_image(refs.roughness);
    const uint32_t metallic_image = ref_image(refs.metallic);
    if (roughness_image == scene::NONE && metallic_image == scene::NONE)
    {
        return;
    }

    const bool has_roughness = roughness_image != scene::NONE;
    const scene::Texture *wrap_source = texture_of(has_roughness ? refs.roughness : refs.metallic);
    WrapMode wrap_s = WrapMode::Repeat;
    WrapMode wrap_t = WrapMode::Repeat;
    if (wrap_source != nullptr)
    {
        wraps(*wrap_source, wrap_s, wrap_t);
    }

    PackedKey key;
    key.roughness_image = roughness_image;
    key.metallic_image = metallic_image;
    key.roughness_channel = has_roughness ? static_cast<uint8_t>(refs.roughness->channel) : uint8_t{ 0 };
    key.metallic_channel = metallic_image != scene::NONE ? static_cast<uint8_t>(refs.metallic->channel) : uint8_t{ 0 };
    key.wrap_s = static_cast<uint8_t>(wrap_s);
    key.wrap_t = static_cast<uint8_t>(wrap_t);
    const int tex = packed_texture(key);
    if (tex < 0)
    {
        return;
    }

    const scene::TextureRef *uv = mr_mapping_ref(refs);
    slot.tex = tex;
    slot.uv_set = resolve_uv_set(*uv, primitive);
    if (uv->transform)
    {
        bake_transform(slot, *uv->transform);
    }
}

Material
MaterialBaker::Impl::build(const scene::Material &source, const scene::Primitive &primitive, const SlotRefs &refs)
{
    Material material;
    if (source.model == scene::ShadingModel::Phong && source.phong)
    {
        const scene::Phong &phong = *source.phong;
        material.diffuse = phong.diffuse;
        material.specular = phong.specular * clamp(phong.shininess_strength, 0.0f, 1.0f);
        // The renderer needs an exponent: a zero one (absent, or written as 0) keeps the
        // renderer's default, and small ones are raised to the matte exponent. Roughness is
        // not used here: formats without PBR data leave it at a default that means nothing.
        if (phong.shininess > 0.0f)
        {
            material.shininess = std::max(phong.shininess, roughness_to_shininess(1.0f));
        }
        const bool ambient_zero = phong.ambient.x == 0.0f && phong.ambient.y == 0.0f && phong.ambient.z == 0.0f;
        material.ambient = ambient_zero ? phong.diffuse : phong.ambient;
        bind(material.diffuse_map, refs.diffuse, primitive);
        bind(material.specular_map, refs.specular, primitive);
        if (refs.normal == &source.bump_texture)
        {
            bind_bump(material.normal_map, refs.normal, primitive);
        }
        else
        {
            bind(material.normal_map, refs.normal, primitive);
        }
        material.emissive = baked_emissive(source);
        if (emission_active(material.emissive))
        {
            bind(material.emissive_map, refs.emissive, primitive);
        }
        bind(material.occlusion_map, refs.occlusion, primitive);
        if (refs.occlusion != nullptr)
        {
            material.occlusion_strength = clamp(refs.occlusion->scale, 0.0f, 1.0f);
        }
        material.double_sided = source.double_sided;
        material.metallic = 0.0f;
        apply_alpha(material, source, phong.opacity, true);
        return material;
    }

    if (source.model == scene::ShadingModel::SpecularGlossiness && source.specular_glossiness)
    {
        const scene::SpecularGlossiness &specular_glossiness = *source.specular_glossiness;
        material.diffuse = { specular_glossiness.diffuse.x, specular_glossiness.diffuse.y,
                             specular_glossiness.diffuse.z };
        material.ambient = material.diffuse;
        material.specular = specular_glossiness.specular;
        material.roughness = 1.0f - specular_glossiness.glossiness;
        material.shininess = roughness_to_shininess(material.roughness);
        material.metallic = 0.0f;
        bind(material.diffuse_map, refs.diffuse, primitive);
        bind(material.specular_map, refs.specular, primitive);
        bind(material.normal_map, refs.normal, primitive);
        if (refs.normal != nullptr)
        {
            material.normal_scale = refs.normal->scale;
        }
        bind(material.occlusion_map, refs.occlusion, primitive);
        if (refs.occlusion != nullptr)
        {
            material.occlusion_strength = clamp(refs.occlusion->scale, 0.0f, 1.0f);
        }
        material.emissive = baked_emissive(source);
        if (emission_active(material.emissive))
        {
            bind(material.emissive_map, refs.emissive, primitive);
        }
        material.double_sided = source.double_sided;
        apply_alpha(material, source, specular_glossiness.diffuse.w, false);
        return material;
    }

    material.diffuse = { source.base_color.x, source.base_color.y, source.base_color.z };
    material.ambient = material.diffuse;
    material.specular = { source.metallic, source.metallic, source.metallic };
    material.shininess = roughness_to_shininess(source.roughness);
    material.metallic = source.metallic;
    material.roughness = source.roughness;
    bind_mr(material.mr_map, refs, primitive);
    bind(material.diffuse_map, refs.diffuse, primitive);
    if (refs.normal == &source.bump_texture)
    {
        bind_bump(material.normal_map, refs.normal, primitive);
    }
    else
    {
        bind(material.normal_map, refs.normal, primitive);
        if (refs.normal != nullptr)
        {
            material.normal_scale = refs.normal->scale;
        }
    }
    bind(material.occlusion_map, refs.occlusion, primitive);
    if (refs.occlusion != nullptr)
    {
        material.occlusion_strength = clamp(refs.occlusion->scale, 0.0f, 1.0f);
    }
    material.emissive = baked_emissive(source);
    if (emission_active(material.emissive))
    {
        bind(material.emissive_map, refs.emissive, primitive);
    }
    material.double_sided = source.double_sided;
    material.unlit = source.model == scene::ShadingModel::Unlit;

    // Transmission blends unless the material states a mask or a blend, and takes precedence over
    // an opacity map, which would otherwise cut the glass out.
    const bool stated = source.alpha_mode == scene::AlphaMode::Mask || source.alpha_mode == scene::AlphaMode::Blend;
    if (stated || !source.transmission || !(source.transmission->factor > 0.0f))
    {
        apply_alpha(material, source, source.base_color.w, false);
    }
    else
    {
        material.blend = true;
        material.alpha = clamp(1.0f - source.transmission->factor, GLASS_ALPHA_FLOOR, 1.0f);
        material.double_sided = true;
        if (source.volume)
        {
            material.diffuse = material.diffuse * source.volume->attenuation_color;
            material.ambient = material.ambient * source.volume->attenuation_color;
        }
    }
    return material;
}

PrimitiveMaterial MaterialBaker::Impl::material_for(const scene::Primitive &primitive)
{
    if (primitive.material == scene::NONE || primitive.material >= scene->materials.size())
    {
        return {};
    }

    const scene::Material &source = scene->materials[primitive.material];
    const SlotRefs refs = slot_refs(source);
    MaterialKey key;
    key.material = primitive.material;
    key.uv_sets = {
        resolved_uv_set(refs.diffuse, primitive),         resolved_uv_set(refs.specular, primitive),
        resolved_uv_set(refs.normal, primitive),          resolved_uv_set(refs.emissive, primitive),
        resolved_uv_set(mr_mapping_ref(refs), primitive), resolved_uv_set(refs.occlusion, primitive),
    };
    const auto existing = material_ids.find(key);
    if (existing != material_ids.end())
    {
        return existing->second;
    }

    const Material material = build(source, primitive, refs);
    PrimitiveMaterial result;
    result.index = static_cast<uint32_t>(mesh->materials.size());
    result.uses_uv1 = uses_uv1(material);
    mesh->materials.push_back(material);
    material_ids.emplace(key, result);
    return result;
}

MaterialBaker::MaterialBaker(scene::Scene &scene, Mesh &mesh) : impl_(std::make_unique<Impl>())
{
    impl_->scene = &scene;
    impl_->mesh = &mesh;
}

MaterialBaker::~MaterialBaker() = default;

PrimitiveMaterial MaterialBaker::material_for(const scene::Primitive &primitive)
{
    return impl_->material_for(primitive);
}
