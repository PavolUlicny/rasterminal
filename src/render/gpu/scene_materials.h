#pragma once

// A prepared scene's materials and their textures on the GPU: one bindless slot per image view
// (an RGBA8 image read both as sRGB and linear takes two), one sampler slot per prepared
// sampler, the material records shade.slang reads, a second set of them without textures for frames
// with textures off, the per-texture slot table and the scene's layer table.

#include "src/frame/frame_desc.h"
#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/gpu/layer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <tuple>
#include <vector>

namespace render::gpu
{
    // A texture use as shade.slang reads it. `image` is a bindless slot, NONE without a texture;
    // the rows are the slot's affine UV transform.
    struct MaterialSlot
    {
        uint32_t image = 0xFFFFFFFFU;
        uint32_t sampler = 0;
        uint32_t uv_set = 0;
        uint32_t channel = 0; // prep::Channel
        std::array<float, 4> u_row = { 1.0f, 0.0f, 0.0f, 0.0f };
        std::array<float, 4> v_row = { 0.0f, 1.0f, 0.0f, 0.0f };
    };

    // Bits of MaterialRecord::flags[0].
    inline constexpr uint32_t MATERIAL_UNLIT = 1U;
    inline constexpr uint32_t MATERIAL_SPECULAR_GLOSSINESS = 2U;
    // The glossiness is the alpha of the specular texel: one sample serves both slots.
    inline constexpr uint32_t MATERIAL_GLOSSINESS_IN_SPECULAR = 4U;
    // A transmissive material's coverage when not opaque: masked by the alpha cutoff, or blended
    // by the opacity (prep::Material::coverage).
    inline constexpr uint32_t MATERIAL_COVERAGE_MASK = 8U;
    inline constexpr uint32_t MATERIAL_COVERAGE_BLEND = 16U;
    // Shading reads the mesh's tangents: for a normal map of the material or of one of its layers, or for
    // the direction of its anisotropy.
    inline constexpr uint32_t MATERIAL_TANGENTS = 32U;

    // prep::Material as surface.slang reads it.
    struct MaterialRecord
    {
        std::array<float, 4> base_color = {};
        std::array<float, 4> emissive_ior = {};       // emissive, then ior
        std::array<float, 4> metallic_roughness = {}; // metallic, roughness, normal scale, occlusion strength
        std::array<float, 4> specular = {};           // specular-glossiness F0
        std::array<uint32_t, 4> flags = {};           // MATERIAL_ bits, layer mask, layer offset, prep::BlendMode
        std::array<float, 4> opacity = {};            // factor, alpha cutoff
        MaterialSlot base_color_texture;
        MaterialSlot metallic_texture;
        MaterialSlot roughness_texture;
        MaterialSlot emissive_texture;
        MaterialSlot normal_texture;
        MaterialSlot occlusion_texture;
        MaterialSlot specular_texture;
        MaterialSlot glossiness_texture;
        // The source prep::Material::opacity_source names, read through its channel; no texture
        // for the factor alone.
        MaterialSlot opacity_texture;
    };

    // Which material features a scene's records use: the shading pass compiles a variant without
    // the code of the rest, since their branches cost registers on every pixel even when no
    // material takes them.
    struct ShadeFeatures
    {
        bool unlit = false;
        bool specular_glossiness = false;
        bool tangents = false;
        bool occlusion = false;
        uint32_t layers = 0; // the union of the layer masks

        bool operator==(const ShadeFeatures &) const = default;
    };

    [[nodiscard]] ShadeFeatures shade_features(std::span<const MaterialRecord> records);

    // The layers the opaque pass shades of the materials: all but transmission, and a volume only where it serves
    // diffuse transmission.
    [[nodiscard]] uint32_t opaque_layers(std::span<const prep::Material> materials);

    // `record` with every texture slot reading as absent; the factors stay.
    [[nodiscard]] MaterialRecord untextured(const MaterialRecord &record);

    // A prepared texture's bindless slots, through which layer blocks resolve their
    // prep::TextureSlot words: its image's sRGB and linear views (NONE for a view preparation did
    // not ask for) and its sampler.
    struct TextureRecord
    {
        uint32_t srgb = 0xFFFFFFFFU;
        uint32_t linear = 0xFFFFFFFFU;
        uint32_t sampler = 0;
        uint32_t unused = 0;
    };

    // Bindless slots of an image's views, NONE for a view preparation did not ask for.
    struct ImageSlots
    {
        uint32_t srgb = 0xFFFFFFFFU;
        uint32_t linear = 0xFFFFFFFFU;
    };

    // The scene's texture table when image i's views took slots `images[i]`, and the record of a
    // material whose layer blocks lie in `layer_table`. Both throw std::invalid_argument for
    // references preparation never makes.
    [[nodiscard]] std::vector<TextureRecord>
    texture_records(const prep::PreparedScene &scene, std::span<const ImageSlots> images);
    [[nodiscard]] MaterialRecord material_record(
        const prep::Material &m, std::span<const uint32_t> layer_table, std::span<const TextureRecord> textures
    );

    // The device format of a material image. RGBA8 keeps its bytes, in an sRGB format when only
    // sRGB reads need it. RGBA16 keeps its bits where the device filters RGBA16Unorm linearly;
    // everything else becomes RGBA16F.
    [[nodiscard]] Format texture_format(const prep::PreparedImage &image, const DeviceInfo &info);

    // The levels each material image uploads. Image i uploads its levels from first_levels[i] on:
    // the levels above its first that fits max_texture_size, or `dropped` levels when that is more,
    // but never past its last level.
    struct TexturePlan
    {
        std::vector<uint32_t> first_levels;
        uint32_t dropped = 0;   // levels every image skips for the memory budget
        uint32_t oversized = 0; // images whose level 0 is larger than max_texture_size
        uint64_t texel_bytes = 0;
        uint64_t table_bytes = 0; // the records and tables
    };

    class SceneMaterials
    {
      public:
        explicit SceneMaterials(Device &device) : m_device(&device) {}
        ~SceneMaterials();

        SceneMaterials(const SceneMaterials &) = delete;
        SceneMaterials &operator=(const SceneMaterials &) = delete;
        SceneMaterials(SceneMaterials &&) = delete;
        SceneMaterials &operator=(SceneMaterials &&) = delete;

        // Replaces the textures, samplers, records and tables with the scene's, each image with
        // the levels `plan` names. Image views take slots from `first_slot`. Throws
        // std::runtime_error when the device has too few slots or a table is larger than it
        // supports, and std::invalid_argument for references preparation never makes and a plan
        // for another scene. Advances `progress` once per mebibyte of uploaded texels.
        void upload(
            const prep::PreparedScene &scene, const TexturePlan &plan, uint32_t first_slot, platform::Progress &progress
        );

        // Notes which of `materials`, a frame's of the uploaded scene, need writing: the changed ones, and the first
        // time after an upload all of them. Call for every frame, since the next one does not mark them changed
        // again. Throws std::invalid_argument for materials other than those the scene animates.
        void mark(std::span<const frame::MaterialValues> materials);
        // Writes the noted ones as the frame has them. Call where an execute follows, which the next call needs.
        // Throws std::invalid_argument for references preparation never makes.
        void write_marked(std::span<const frame::MaterialValues> materials);

        // Destroys what the last upload made.
        void release();

        // The plan with the fewest dropped levels whose texels and tables take at most `available`
        // bytes, or the one with every image at its last level when none does. Throws
        // std::runtime_error for an image whose last level is larger than `max_texture_size`.
        [[nodiscard]] static TexturePlan
        plan(const prep::PreparedScene &scene, uint32_t max_texture_size, uint64_t available);
        [[nodiscard]] static uint64_t progress_units(const TexturePlan &plan);

        // The records for frames with frame::Look::textures `textures`, and the features they use.
        // Layer blocks find their textures through the texture table, so frames with textures off
        // shade with a texture count of 0 instead.
        [[nodiscard]] BufferHandle records(bool textures) const { return textures ? m_records : m_untextured; }
        // The features the opaque pass shades: every material's but transmission, dispersion and
        // the volumes that only those read. With `blend`, those of the blend class materials,
        // which transparent fragments shade. Variants switch materials at runtime, so each covers
        // every material it may shade, drawn or not.
        [[nodiscard]] ShadeFeatures features(bool textures, bool blend) const
        {
            return m_features.at((textures ? 0U : 2U) + (blend ? 1U : 0U));
        }
        [[nodiscard]] BufferHandle texture_table() const { return m_texture_table; }
        [[nodiscard]] BufferHandle layer_table() const { return m_layer_table; }
        [[nodiscard]] uint32_t count() const { return m_count; }
        [[nodiscard]] uint32_t texture_count() const { return m_texture_count; }
        [[nodiscard]] uint64_t bytes() const { return m_bytes; }

      private:
        [[nodiscard]] SamplerHandle sampler_for(const prep::Sampler &sampler);
        [[nodiscard]] BufferHandle table(std::span<const std::byte> bytes, const char *name);

        Device *m_device;
        std::vector<TextureHandle> m_textures;
        // Samplers live as long as the device, which cannot destroy them, so equal ones are shared
        // across uploads.
        std::map<std::tuple<Filter, Filter, Filter, Wrap, Wrap, float>, SamplerHandle> m_samplers;
        BufferHandle m_records;
        BufferHandle m_untextured;
        BufferHandle m_texture_table;
        BufferHandle m_layer_table;
        // A material that frames write, and the place of its layer blocks in the table.
        struct Animated
        {
            uint32_t material = 0;
            uint32_t layer_offset = 0;
            uint32_t layer_words = 0;
            bool marked = true;
        };
        std::vector<Animated> m_animated;           // as prep::PreparedScene::animated_materials
        std::vector<TextureRecord> m_table_records; // what m_texture_table holds, where materials are animated
        std::vector<std::byte> m_run;               // of write_marked, kept for its capacity
        uint32_t m_count = 0;
        uint32_t m_texture_count = 0;
        std::array<ShadeFeatures, 4> m_features; // textured opaque pass, blend; untextured opaque pass, blend
        uint64_t m_bytes = 0;
    };
} // namespace render::gpu
