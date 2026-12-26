#include "tests/test.h"

#include "src/import/import.h"
#include "src/math/linalg.h"
#include "src/platform/path.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/prep/textures.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace
{
    // One-level RGBA8 image from per-texel alpha values; color is mid grey.
    scene::Image alpha_image(
        const std::vector<uint8_t> &alpha,
        scene::SourceChannels channels = scene::SourceChannels::RGBA,
        uint32_t width = 0
    )
    {
        scene::Image image;
        image.format = scene::PixelFormat::RGBA8;
        image.source_channels = channels;
        scene::ImageLevel level;
        level.width = width == 0 ? static_cast<uint32_t>(alpha.size()) : width;
        level.height = static_cast<uint32_t>(alpha.size()) / level.width;
        for (const uint8_t a : alpha)
        {
            level.pixels.insert(level.pixels.end(), { 128, 128, 128, a });
        }
        image.levels.push_back(std::move(level));
        return image;
    }

    // Grey RGBA8 image whose R, G and B carry `values`; alpha is 255.
    scene::Image grey_image(const std::vector<uint8_t> &values)
    {
        scene::Image image;
        image.source_channels = scene::SourceChannels::Gray;
        scene::ImageLevel level;
        level.width = static_cast<uint32_t>(values.size());
        level.height = 1;
        for (const uint8_t v : values)
        {
            level.pixels.insert(level.pixels.end(), { v, v, v, 255 });
        }
        image.levels.push_back(std::move(level));
        return image;
    }

    template <class T> scene::Image wide_image(scene::PixelFormat format, const std::vector<T> &alpha)
    {
        scene::Image image;
        image.format = format;
        image.source_channels = scene::SourceChannels::RGBA;
        scene::ImageLevel level;
        level.width = static_cast<uint32_t>(alpha.size());
        level.height = 1;
        level.pixels.resize(alpha.size() * 4 * sizeof(T));
        for (size_t i = 0; i < alpha.size(); ++i)
        {
            std::memcpy(level.pixels.data() + (((i * 4) + 3) * sizeof(T)), &alpha[i], sizeof(T));
        }
        image.levels.push_back(std::move(level));
        return image;
    }

    uint32_t add_image(scene::Scene &s, scene::Image image)
    {
        s.images.push_back(std::move(image));
        return static_cast<uint32_t>(s.images.size() - 1);
    }

    uint32_t add_texture(scene::Scene &s, uint32_t image, uint32_t sampler = scene::NONE)
    {
        scene::Texture texture;
        texture.image = image;
        texture.sampler = sampler;
        s.textures.push_back(texture);
        return static_cast<uint32_t>(s.textures.size() - 1);
    }

    scene::TextureRef ref(uint32_t texture, uint32_t uv_set = 0)
    {
        scene::TextureRef r;
        r.texture = texture;
        r.uv_set = uv_set;
        return r;
    }

    scene::Material named(const char *name)
    {
        scene::Material m;
        m.name = name;
        return m;
    }

    scene::Phong exponent(float shininess)
    {
        scene::Phong phong;
        phong.shininess = shininess;
        return phong;
    }

    scene::Material phong_material(const char *name, const scene::Phong &phong)
    {
        scene::Material m = named(name);
        m.model = scene::ShadingModel::Phong;
        m.phong = phong;
        return m;
    }

    scene::Scene obj_scene()
    {
        scene::Scene s;
        s.source.format = "Wavefront OBJ";
        return s;
    }

    bool has_note(const prep::MaterialResult &result, const std::string &note)
    {
        return std::ranges::find(result.notes, note) != result.notes.end();
    }

    // Compares whole note lists and shows both on a mismatch.
    void expect_notes(const prep::MaterialResult &result, const std::vector<std::string> &expected)
    {
        if (result.notes != expected)
        {
            std::string message = "notes differ; got:";
            for (const std::string &note : result.notes)
            {
                message += "\n  " + note;
            }
            message += "\nexpected:";
            for (const std::string &note : expected)
            {
                message += "\n  " + note;
            }
            ASSERT_FAIL(message);
        }
    }

    float phong_roughness(float ns)
    {
        return std::sqrt(std::sqrt(2.0f / (ns + 2.0f)));
    }

    // Writes a model under the temporary directory and removes it when the test ends.
    class TempModel
    {
      public:
        TempModel(const std::string &name, const std::string &text)
            : m_path(platform::path_utf8(std::filesystem::temp_directory_path() / ("rasterminal_prep_" + name)))
        {
            std::FILE *out = std::fopen(m_path.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(text.data(), 1, text.size(), out);
            const int closed = std::fclose(out);
            if (written != text.size() || closed != 0)
            {
                std::remove(m_path.c_str());
                ASSERT_FAIL("short write while building " + name);
            }
        }
        ~TempModel()
        {
            std::error_code ec;
            std::filesystem::remove(m_path, ec);
        }
        TempModel(const TempModel &) = delete;
        TempModel &operator=(const TempModel &) = delete;
        TempModel(TempModel &&) = delete;
        TempModel &operator=(TempModel &&) = delete;

        [[nodiscard]] const std::string &path() const noexcept { return m_path; }

      private:
        std::string m_path;
    };

    scene::Scene import_ok(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + path + " failed: " + result.error);
        }
        return std::move(result.scene);
    }

    prep::Material by_name(const prep::MaterialResult &result, const scene::Scene &s, const std::string &name)
    {
        for (size_t i = 0; i < s.materials.size(); ++i)
        {
            if (s.materials[i].name == name)
            {
                return result.materials[i + 1];
            }
        }
        ASSERT_FAIL("no material " + name);
    }
} // namespace

TEST(prep_materials, default_material_and_index_shift)
{
    scene::Scene s = obj_scene();
    s.materials.push_back(named("first"));
    s.materials.push_back(named("second"));
    s.materials[1].roughness = 0.25f;
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);

    ASSERT_EQ(result.materials.size(), size_t{ 3 });
    ASSERT_EQ(result.uv_reads.size(), size_t{ 3 });
    ASSERT_EQ(result.normal_uvs.size(), size_t{ 3 });
    // sRGB 0.8 stored linear.
    const prep::Material &fallback = result.materials[0];
    ASSERT_NEAR(fallback.base_color.x, 0.603827, 1e-5);
    ASSERT_NEAR(fallback.base_color.y, 0.603827, 1e-5);
    ASSERT_NEAR(fallback.base_color.z, 0.603827, 1e-5);
    ASSERT_NEAR(fallback.base_color.w, 1.0, 0.0);
    ASSERT_NEAR(fallback.roughness, 0.5, 0.0);
    ASSERT_NEAR(fallback.metallic, 0.0, 0.0);
    ASSERT_TRUE(fallback.double_sided);
    ASSERT_TRUE(fallback.alpha_class == prep::AlphaClass::Opaque);
    ASSERT_NEAR(result.materials[1].roughness, 1.0, 0.0);
    ASSERT_NEAR(result.materials[2].roughness, 0.25, 0.0);
    ASSERT_TRUE(result.notes.empty());
}

TEST(prep_materials, sidedness_tri_state)
{
    scene::Scene s = obj_scene();
    for (const scene::Sidedness sided :
         { scene::Sidedness::Unstated, scene::Sidedness::Single, scene::Sidedness::Double })
    {
        scene::Material m;
        m.sidedness = sided;
        s.materials.push_back(m);
    }
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    ASSERT_TRUE(result.materials[1].double_sided);
    ASSERT_FALSE(result.materials[2].double_sided);
    ASSERT_TRUE(result.materials[3].double_sided);
}

TEST(prep_materials, alpha_classified_from_the_data)
{
    scene::Scene s = obj_scene();
    const uint32_t full = add_texture(s, add_image(s, alpha_image({ 255, 255, 255, 255 })));
    const uint32_t cutout = add_texture(s, add_image(s, alpha_image({ 0, 255, 255, 0 })));
    const uint32_t soft = add_texture(s, add_image(s, alpha_image({ 0, 128, 255, 255 })));
    // The alpha bytes would make it a cutout; RGB says they are the decoder's fill.
    const uint32_t no_alpha = add_texture(s, add_image(s, alpha_image({ 0, 255 }, scene::SourceChannels::RGB)));
    const uint32_t mask_map = add_texture(s, add_image(s, grey_image({ 0, 255, 0 })));

    const auto with_color = [&](const char *name, uint32_t texture)
    {
        scene::Material m = named(name);
        m.base_color_texture = ref(texture);
        return m;
    };
    scene::Material faded = named("faded");
    faded.base_color.w = 0.5f;
    s.materials.push_back(faded);
    s.materials.push_back(with_color("full", full));
    s.materials.push_back(with_color("cutout", cutout));
    s.materials.push_back(with_color("soft", soft));
    s.materials.push_back(with_color("no_alpha", no_alpha));
    // opacity_texture wins over the color texture's alpha.
    scene::Material masked = with_color("masked", soft);
    masked.opacity_texture = ref(mask_map);
    s.materials.push_back(masked);
    // OBJ states d < 1 or map_d as Blend; no source left means opaque.
    scene::Material stated = named("stated");
    stated.alpha_mode = scene::AlphaMode::Blend;
    s.materials.push_back(stated);
    scene::Material additive = with_color("additive", full);
    additive.alpha_mode = scene::AlphaMode::Additive;
    s.materials.push_back(additive);
    scene::Material multiply = named("multiply");
    multiply.alpha_mode = scene::AlphaMode::Multiply;
    s.materials.push_back(multiply);

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto &m = result.materials;
    ASSERT_TRUE(m[1].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(m[1].opacity_source == prep::OpacitySource::Factor);
    ASSERT_TRUE(m[2].alpha_class == prep::AlphaClass::Opaque);
    ASSERT_TRUE(m[2].opacity_source == prep::OpacitySource::ColorAlpha);
    ASSERT_TRUE(m[3].alpha_class == prep::AlphaClass::Mask);
    ASSERT_NEAR(m[3].alpha_cutoff, 0.5, 0.0);
    ASSERT_TRUE(m[4].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(m[5].alpha_class == prep::AlphaClass::Opaque);
    ASSERT_TRUE(m[6].alpha_class == prep::AlphaClass::Mask);
    ASSERT_TRUE(m[6].opacity_source == prep::OpacitySource::OpacityTexture);
    ASSERT_EQ(m[6].opacity_texture.channel, static_cast<uint32_t>(prep::Channel::Luminance));
    ASSERT_TRUE(m[7].alpha_class == prep::AlphaClass::Opaque);
    ASSERT_TRUE(m[8].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(m[8].blend_mode == prep::BlendMode::Additive);
    ASSERT_TRUE(m[9].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(m[9].blend_mode == prep::BlendMode::Multiply);

    // The cutout mask reads alpha, so its texture keeps coverage per mip; the luminance mask
    // does not read alpha.
    const prep::TextureUse &cutout_use = result.textures[m[3].base_color_texture.texture];
    ASSERT_TRUE(cutout_use.coverage_cutoffs == std::vector<float>{ 0.5f });
    ASSERT_TRUE(result.textures[m[6].opacity_texture.texture].coverage_cutoffs.empty());
}

// Shading compares the texel times the factor with the cutoff, so coverage counts the texels above
// the cutoff over the factor.
TEST(prep_materials, mask_coverage_follows_the_alpha_factor)
{
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t soft = add_texture(s, add_image(s, alpha_image({ 0, 128, 255, 60 })));
    const auto cutoffs = [&](float cutoff, float factor)
    {
        scene::Material mask = named("mask");
        mask.alpha_mode = scene::AlphaMode::Mask;
        mask.alpha_cutoff = cutoff;
        mask.base_color.w = factor;
        mask.base_color_texture = ref(soft);
        s.materials = { mask };
        const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
        return result.textures[result.materials[1].base_color_texture.texture].coverage_cutoffs;
    };
    ASSERT_TRUE(cutoffs(0.3f, 0.6f) == std::vector<float>{ 0.3f / 0.6f });
    // No texel covers past the factor, and every one does at a cutoff of 0.
    ASSERT_TRUE(cutoffs(0.5f, 0.4f).empty());
    ASSERT_TRUE(cutoffs(0.5f, 0.0f).empty());
    ASSERT_TRUE(cutoffs(0.0f, 0.0f).empty());
    ASSERT_TRUE(cutoffs(0.0f, 1.0f).empty());
}

// Coverage scales a mip's alpha, which would make a blended material of the same image more or less
// opaque in the distance. Opaque ones do not read it.
TEST(prep_materials, blended_materials_do_not_share_a_masks_mips)
{
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t shared = add_texture(s, add_image(s, alpha_image({ 0, 128, 255, 60 })));
    const uint32_t alone = add_texture(s, add_image(s, alpha_image({ 0, 128, 255, 60 })));
    const auto material = [](scene::AlphaMode mode, uint32_t texture)
    {
        scene::Material m = named("material");
        m.alpha_mode = mode;
        m.base_color_texture = ref(texture);
        return m;
    };
    scene::Material glass = material(scene::AlphaMode::Blend, shared);
    glass.transmission = scene::Transmission{ .factor = 1.0f, .texture = {} };
    s.materials = { material(scene::AlphaMode::Blend, shared),
                    material(scene::AlphaMode::Mask, shared),
                    material(scene::AlphaMode::Opaque, shared),
                    material(scene::AlphaMode::Blend, shared),
                    glass,
                    material(scene::AlphaMode::Blend, alone),
                    material(scene::AlphaMode::Opaque, alone) };
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto texture = [&](size_t i) { return result.materials[i + 1].base_color_texture.texture; };
    ASSERT_EQ(texture(2), texture(1));
    ASSERT_TRUE(texture(0) != texture(1));
    ASSERT_EQ(texture(3), texture(0));
    ASSERT_EQ(texture(4), texture(0));
    ASSERT_EQ(texture(6), texture(5));
    ASSERT_EQ(result.textures.size(), size_t{ 3 });

    const prep::TextureResult textures = prep::prepare_textures(s, result, 8, nullptr, nullptr);
    ASSERT_EQ(textures.images.size(), size_t{ 3 });
    const prep::PreparedImage &blended = textures.images[textures.textures[texture(0)].image];
    const prep::PreparedImage &unmasked = textures.images[textures.textures[texture(5)].image];
    ASSERT_TRUE(blended.texels == unmasked.texels);
}

TEST(prep_materials, gltf_alpha_modes_map_directly)
{
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t soft = add_texture(s, add_image(s, alpha_image({ 0, 128 })));
    const uint32_t full = add_texture(s, add_image(s, alpha_image({ 255, 255 })));
    scene::Material opaque = named("opaque");
    opaque.alpha_mode = scene::AlphaMode::Opaque;
    opaque.base_color_texture = ref(soft);
    opaque.base_color.w = 0.5f;
    scene::Material mask = named("mask");
    mask.alpha_mode = scene::AlphaMode::Mask;
    mask.alpha_cutoff = 0.3f;
    mask.base_color_texture = ref(soft);
    scene::Material blend = named("blend");
    blend.alpha_mode = scene::AlphaMode::Blend;
    blend.base_color_texture = ref(full);
    s.materials = { opaque, mask, blend };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    ASSERT_TRUE(result.materials[1].alpha_class == prep::AlphaClass::Opaque);
    ASSERT_TRUE(result.materials[2].alpha_class == prep::AlphaClass::Mask);
    ASSERT_NEAR(result.materials[2].alpha_cutoff, 0.3, 1e-7);
    ASSERT_TRUE(result.materials[3].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(
        result.textures[result.materials[2].base_color_texture.texture].coverage_cutoffs == std::vector<float>{ 0.3f }
    );
}

TEST(prep_materials, alpha_scan_reads_wide_formats)
{
    scene::Scene s = obj_scene();
    const uint32_t cut16 =
        add_texture(s, add_image(s, wide_image<uint16_t>(scene::PixelFormat::RGBA16, { 0, 65535, 65535 })));
    const uint32_t soft16 =
        add_texture(s, add_image(s, wide_image<uint16_t>(scene::PixelFormat::RGBA16, { 65535, 65534 })));
    const uint32_t full32 =
        add_texture(s, add_image(s, wide_image<float>(scene::PixelFormat::RGBA32F, { 1.0f, 1.0f })));
    const uint32_t soft32 =
        add_texture(s, add_image(s, wide_image<float>(scene::PixelFormat::RGBA32F, { 1.0f, 0.5f })));
    const uint32_t nan32 = add_texture(
        s,
        add_image(s, wide_image<float>(scene::PixelFormat::RGBA32F, { 0.0f, std::numeric_limits<float>::quiet_NaN() }))
    );
    for (const uint32_t texture : { cut16, soft16, full32, soft32, nan32 })
    {
        scene::Material m;
        m.base_color_texture = ref(texture);
        s.materials.push_back(m);
    }
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    ASSERT_TRUE(result.materials[1].alpha_class == prep::AlphaClass::Mask);
    ASSERT_TRUE(result.materials[2].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(result.materials[3].alpha_class == prep::AlphaClass::Opaque);
    ASSERT_TRUE(result.materials[4].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(result.materials[5].alpha_class == prep::AlphaClass::Blend);
}

TEST(prep_materials, phong_to_pbr)
{
    scene::Scene s = obj_scene();
    const float exponents[] = { 0.0f, 10.0f, 100.0f, 1000.0f };
    for (const float ns : exponents)
    {
        s.materials.push_back(phong_material("ns", exponent(ns)));
    }
    s.materials.push_back(phong_material("negative", exponent(-5.0f)));
    for (const float ni : { 1.0f, 1.33f, 5.0f })
    {
        scene::Phong phong = exponent(10.0f);
        phong.optical_density = ni;
        s.materials.push_back(phong_material("ni", phong));
    }
    scene::Phong colors = exponent(10.0f);
    colors.diffuse = { 0.2f, 0.4f, 0.6f };
    colors.specular = { 1.0f, 0.0f, 0.0f };
    colors.opacity = 0.75f;
    scene::Material colored = phong_material("colored", colors);
    // The core fields hold what the file states for PBR consumers; Phong ignores them.
    colored.base_color = { 0.9f, 0.9f, 0.9f, 1.0f };
    colored.metallic = 1.0f;
    s.materials.push_back(colored);

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    for (size_t i = 0; i < 4; ++i)
    {
        const prep::Material &m = result.materials[i + 1];
        ASSERT_NEAR(m.roughness, phong_roughness(exponents[i]), 1e-6);
        ASSERT_NEAR(m.metallic, 0.0, 0.0);
        ASSERT_NEAR(m.ior, 1.5, 0.0);
    }
    ASSERT_NEAR(result.materials[1].roughness, 1.0, 1e-7);
    ASSERT_NEAR(result.materials[2].roughness, 0.638943, 1e-5);
    ASSERT_NEAR(result.materials[4].roughness, 0.211369, 1e-5);
    // A negative exponent is clamped to 0 first.
    ASSERT_NEAR(result.materials[5].roughness, 1.0, 1e-7);
    ASSERT_TRUE(has_note(result, "material 'negative': shininess below 0, clamped"));
    ASSERT_NEAR(result.materials[6].ior, 1.5, 0.0);
    ASSERT_NEAR(result.materials[7].ior, 1.33, 1e-6);
    ASSERT_NEAR(result.materials[8].ior, 1.5, 0.0);

    const prep::Material &c = result.materials[9];
    ASSERT_NEAR(c.base_color.x, 0.2, 1e-7);
    ASSERT_NEAR(c.base_color.y, 0.4, 1e-7);
    ASSERT_NEAR(c.base_color.z, 0.6, 1e-7);
    ASSERT_NEAR(c.base_color.w, 0.75, 1e-7);
    ASSERT_NEAR(c.metallic, 0.0, 0.0);
    ASSERT_TRUE(c.alpha_class == prep::AlphaClass::Blend);
    ASSERT_FALSE(c.specular_glossiness);
    ASSERT_EQ(result.notes.size(), size_t{ 1 });
}

TEST(prep_materials, phong_textures)
{
    scene::Scene s = obj_scene();
    const uint32_t diffuse = add_texture(s, add_image(s, alpha_image({ 255 })));
    const uint32_t shininess = add_texture(s, add_image(s, grey_image({ 200 })));
    scene::Phong phong = exponent(50.0f);
    phong.diffuse_texture = ref(diffuse);
    phong.shininess_texture = ref(shininess);
    phong.shininess_texture.channel = scene::Channel::G;
    s.materials.push_back(phong_material("textured", phong));

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const prep::Material &out = result.materials[1];
    ASSERT_TRUE(out.base_color_texture.present());
    ASSERT_TRUE(result.textures[out.base_color_texture.texture].srgb);
    // The derived map holds the final roughness, so the factor is 1.
    ASSERT_NEAR(out.roughness, 1.0, 0.0);
    ASSERT_TRUE(out.roughness_texture.present());
    const prep::TextureUse &derived = result.textures[out.roughness_texture.texture];
    ASSERT_TRUE(derived.source == prep::TextureUse::Source::ShininessToRoughness);
    ASSERT_EQ(derived.image, 1u);
    ASSERT_NEAR(derived.shininess, 50.0, 0.0);
    ASSERT_TRUE(derived.channel == prep::Channel::G);
    ASSERT_TRUE(derived.linear);
    ASSERT_FALSE(derived.srgb);
    ASSERT_EQ(out.roughness_texture.channel, static_cast<uint32_t>(prep::Channel::R));
}

TEST(prep_materials, specular_glossiness_unlit_and_lightmap)
{
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t packed = add_texture(s, add_image(s, alpha_image({ 255, 255 })));
    const uint32_t light = add_texture(s, add_image(s, alpha_image({ 255 })));
    const uint32_t normal = add_texture(s, add_image(s, alpha_image({ 255 })));

    scene::Material sg = named("sg");
    sg.model = scene::ShadingModel::SpecularGlossiness;
    scene::SpecularGlossiness &gloss = sg.specular_glossiness.emplace();
    gloss.diffuse = { 0.5f, 0.25f, 0.125f, 1.0f };
    gloss.specular = { 0.04f, 0.05f, 0.06f };
    gloss.glossiness = 0.75f;
    gloss.specular_glossiness_texture = ref(packed);
    sg.alpha_mode = scene::AlphaMode::Opaque;

    scene::Material unlit = named("unlit");
    unlit.model = scene::ShadingModel::Unlit;
    unlit.base_color = { 0.1f, 0.2f, 0.3f, 1.0f };
    unlit.normal_texture = ref(normal);
    unlit.alpha_mode = scene::AlphaMode::Opaque;

    scene::Material baked = named("baked");
    baked.lightmap_texture = ref(light, 1);
    baked.alpha_mode = scene::AlphaMode::Opaque;
    s.materials = { sg, unlit, baked, baked };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const prep::Material &g = result.materials[1];
    ASSERT_TRUE(g.specular_glossiness);
    ASSERT_NEAR(g.base_color.x, 0.5, 0.0);
    ASSERT_NEAR(g.base_color.y, 0.25, 0.0);
    ASSERT_NEAR(g.specular.x, 0.04, 1e-7);
    ASSERT_NEAR(g.specular.z, 0.06, 1e-7);
    ASSERT_NEAR(g.roughness, 0.25, 1e-7);
    ASSERT_NEAR(g.metallic, 0.0, 0.0);
    ASSERT_EQ(g.specular_texture.texture, g.glossiness_texture.texture);
    ASSERT_EQ(g.glossiness_texture.channel, static_cast<uint32_t>(prep::Channel::A));
    // Alpha reads the same through the sRGB view, so the glossiness slot adds no linear view.
    ASSERT_TRUE(result.textures[g.specular_texture.texture].srgb);
    ASSERT_FALSE(result.textures[g.specular_texture.texture].linear);

    const prep::Material &u = result.materials[2];
    ASSERT_TRUE(u.unlit);
    ASSERT_NEAR(u.base_color.z, 0.3, 1e-7);
    ASSERT_FALSE(u.normal_texture.present());
    ASSERT_TRUE(result.normal_uvs[2].empty());

    // Both baked materials have their own block; layer_block finds each.
    for (size_t i = 3; i < 5; ++i)
    {
        const prep::Material &b = result.materials[i];
        ASSERT_TRUE(prep::has_layer(b, prep::Layer::Lightmap));
        ASSERT_EQ(b.layer_offset, static_cast<uint32_t>((i - 3) * prep::block_words<prep::LightmapParams>()));
        const auto block = prep::layer_block(b, result.layer_table, prep::Layer::Lightmap);
        ASSERT_EQ(block.size(), size_t{ prep::block_words<prep::LightmapParams>() });
        std::array<uint32_t, prep::block_words<prep::LightmapParams>()> words{};
        std::ranges::copy(block, words.begin());
        const auto params = std::bit_cast<prep::LightmapParams>(words);
        ASSERT_TRUE(params.texture.present());
        ASSERT_TRUE(result.textures[params.texture.texture].srgb);
        ASSERT_EQ(result.textures[params.texture.texture].image, 1u);
        ASSERT_EQ(params.texture.uv_set, 0u);
        ASSERT_EQ(result.uv_reads[i].size(), size_t{ 1 });
        ASSERT_EQ(result.uv_reads[i][0].set.index, 1u);
    }
    ASSERT_EQ(result.layer_table.size(), size_t{ 2 } * prep::block_words<prep::LightmapParams>());
    ASSERT_EQ(result.materials[1].layer_mask, 0u);
}

namespace
{
    template <class Params> Params block_of(const prep::MaterialResult &result, size_t material, prep::Layer layer)
    {
        const auto block = prep::layer_block(result.materials[material], result.layer_table, layer);
        std::array<uint32_t, prep::block_words<Params>()> words{};
        if (block.size() == words.size())
        {
            std::ranges::copy(block, words.begin());
        }
        return std::bit_cast<Params>(words);
    }
} // namespace

// Transmission keeps each authored coverage mode, which the composite reads beside the blend
// class every transmissive material takes.
TEST(prep_materials, transmission_keeps_its_coverage)
{
    scene::Scene s;
    s.source.format = "glTF";
    scene::Material glass = named("glass");
    glass.alpha_mode = scene::AlphaMode::Opaque;
    glass.transmission = scene::Transmission{ .factor = 0.25f, .texture = {} };
    scene::Material tinted = named("tinted");
    tinted.alpha_mode = scene::AlphaMode::Blend;
    tinted.base_color.w = 0.4f;
    tinted.transmission = scene::Transmission{ .factor = 0.5f, .texture = {} };
    const uint32_t cutout = add_texture(s, add_image(s, alpha_image({ 0, 255 })));
    scene::Material leaf = named("leaf");
    leaf.alpha_mode = scene::AlphaMode::Mask;
    leaf.alpha_cutoff = 0.25f;
    leaf.base_color_texture = ref(cutout);
    const uint32_t amount = add_texture(s, add_image(s, grey_image({ 0, 255 })));
    leaf.transmission = scene::Transmission{ .factor = 0.5f, .texture = ref(amount) };
    // Factor 0 is no transmission, whatever the texture.
    scene::Material off = named("off");
    off.alpha_mode = scene::AlphaMode::Opaque;
    off.transmission = scene::Transmission{ .factor = 0.0f, .texture = ref(amount) };
    scene::Material glow = named("glow");
    glow.alpha_mode = scene::AlphaMode::Additive;
    glow.transmission = scene::Transmission{ .factor = 0.5f, .texture = {} };
    s.materials = { glass, tinted, leaf, off, glow };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto &m = result.materials;
    for (size_t i = 1; i <= 3; ++i)
    {
        ASSERT_TRUE(m[i].alpha_class == prep::AlphaClass::Blend);
        ASSERT_TRUE(m[i].blend_mode == prep::BlendMode::Transmission);
        ASSERT_TRUE(prep::has_layer(m[i], prep::Layer::Transmission));
        ASSERT_FALSE(prep::has_layer(m[i], prep::Layer::Volume));
        // Thin surfaces keep their authored sidedness.
        ASSERT_TRUE(m[i].double_sided);
    }
    ASSERT_TRUE(m[1].coverage == prep::AlphaClass::Opaque);
    ASSERT_NEAR(m[1].base_color.w, 1.0, 0.0);
    ASSERT_TRUE(m[2].coverage == prep::AlphaClass::Blend);
    ASSERT_NEAR(m[2].base_color.w, 0.4, 1e-7);
    ASSERT_TRUE(m[3].coverage == prep::AlphaClass::Mask);
    ASSERT_NEAR(m[3].alpha_cutoff, 0.25, 0.0);
    // The mask's texture keeps coverage per mip as an opaque mask's does.
    ASSERT_TRUE(result.textures[m[3].base_color_texture.texture].coverage_cutoffs == std::vector<float>{ 0.25f });

    const auto glass_params = block_of<prep::TransmissionParams>(result, 1, prep::Layer::Transmission);
    ASSERT_NEAR(glass_params.factor, 0.25, 0.0);
    ASSERT_FALSE(glass_params.texture.present());
    const auto leaf_params = block_of<prep::TransmissionParams>(result, 3, prep::Layer::Transmission);
    ASSERT_NEAR(leaf_params.factor, 0.5, 0.0);
    ASSERT_TRUE(leaf_params.texture.present());
    ASSERT_EQ(leaf_params.texture.channel, static_cast<uint32_t>(prep::Channel::R));
    ASSERT_TRUE(result.textures[leaf_params.texture.texture].linear);

    ASSERT_TRUE(m[4].alpha_class == prep::AlphaClass::Opaque);
    ASSERT_EQ(m[4].layer_mask, 0u);
    ASSERT_TRUE(m[5].blend_mode == prep::BlendMode::Additive);
    ASSERT_EQ(m[5].layer_mask, 0u);

    ASSERT_TRUE(result.transmission.present);
    ASSERT_FALSE(result.transmission.volume);
    const std::vector<std::string> expected = {
        "material 'glow': transmission with additive or multiply blending, transmission ignored",
    };
    expect_notes(result, expected);
}

// A volume counts only with a thickness above 0 and under transmission; its boundary is
// single-sided whatever the material states.
TEST(prep_materials, volume_needs_thickness_and_transmission)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t thickness_map = add_texture(s, add_image(s, grey_image({ 255 })));
    const auto glass = [](const char *name)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.sidedness = scene::Sidedness::Double;
        m.transmission = scene::Transmission{ .factor = 1.0f, .texture = {} };
        return m;
    };
    scene::Material solid = glass("solid");
    solid.volume = scene::Volume{ .thickness = 2.0f,
                                  .thickness_texture = ref(thickness_map),
                                  .attenuation_distance = 0.5f,
                                  .attenuation_color = { 0.25f, 0.5f, 1.5f } };
    scene::Material clear = glass("clear");
    clear.volume = scene::Volume{ .thickness = 1.0f };
    // Shaped as FBX glass: a transmission depth without thickness, and no stated sidedness.
    scene::Material flat = glass("flat");
    flat.sidedness = scene::Sidedness::Unstated;
    flat.volume = scene::Volume{ .thickness = 0.0f, .attenuation_distance = 3.0f };
    scene::Material plain_flat = glass("plain_flat");
    plain_flat.volume = scene::Volume{};
    scene::Material lone = named("lone");
    lone.volume = scene::Volume{ .thickness = 1.0f };
    scene::Material negative = glass("negative");
    negative.volume = scene::Volume{ .thickness = 1.0f, .attenuation_distance = -1.0f };
    scene::Material undefined = glass("undefined");
    undefined.volume = scene::Volume{ .thickness = 1.0f, .attenuation_distance = nan };
    scene::Material below = glass("below");
    below.volume = scene::Volume{ .thickness = 1.0f, .attenuation_distance = -inf };
    s.materials = { solid, clear, flat, plain_flat, lone, negative, undefined, below };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto &m = result.materials;
    ASSERT_TRUE(prep::has_layer(m[1], prep::Layer::Volume));
    ASSERT_FALSE(m[1].double_sided);
    const auto solid_params = block_of<prep::VolumeParams>(result, 1, prep::Layer::Volume);
    ASSERT_NEAR(solid_params.thickness, 2.0, 0.0);
    ASSERT_TRUE(solid_params.thickness_texture.present());
    ASSERT_EQ(solid_params.thickness_texture.channel, static_cast<uint32_t>(prep::Channel::G));
    ASSERT_NEAR(solid_params.attenuation_distance, 0.5, 0.0);
    ASSERT_NEAR(solid_params.attenuation_color[0], 0.25, 0.0);
    ASSERT_NEAR(solid_params.attenuation_color[2], 1.0, 0.0);
    // The transmission block comes first, then the volume's.
    ASSERT_TRUE(
        prep::layer_block(m[1], result.layer_table, prep::Layer::Volume).data() ==
        result.layer_table.data() + m[1].layer_offset + prep::block_words<prep::TransmissionParams>()
    );

    // Infinity is the default, stored as 0.
    ASSERT_NEAR(block_of<prep::VolumeParams>(result, 2, prep::Layer::Volume).attenuation_distance, 0.0, 0.0);
    for (const size_t thin : { size_t{ 3 }, size_t{ 4 } })
    {
        ASSERT_TRUE(prep::has_layer(m[thin], prep::Layer::Transmission));
        ASSERT_FALSE(prep::has_layer(m[thin], prep::Layer::Volume));
        ASSERT_TRUE(m[thin].double_sided);
    }
    ASSERT_EQ(m[5].layer_mask, 0u);
    ASSERT_TRUE(m[5].alpha_class == prep::AlphaClass::Opaque);
    for (const size_t i : { size_t{ 6 }, size_t{ 7 }, size_t{ 8 } })
    {
        ASSERT_TRUE(prep::has_layer(m[i], prep::Layer::Volume));
        ASSERT_NEAR(block_of<prep::VolumeParams>(result, i, prep::Layer::Volume).attenuation_distance, 0.0, 0.0);
    }

    ASSERT_TRUE(result.transmission.volume);
    ASSERT_TRUE(result.transmission.can_refract());
    const std::vector<std::string> expected = {
        "material 'solid': attenuation color outside [0, 1], clamped",
        "material 'flat': attenuation without thickness has no effect",
        "material 'lone': volume needs transmission, ignored",
        "materials 'negative', 'undefined', 'below': attenuation distance is not positive, infinity used",
    };
    expect_notes(result, expected);
}

// The specular block holds F0 with its color factor, and a layer that changes nothing has none.
TEST(prep_materials, specular)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t packed = add_texture(s, add_image(s, alpha_image({ 0, 255 })));
    const auto shiny = [](const char *name, const scene::Specular &specular)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.specular = specular;
        return m;
    };
    const scene::Material neutral = shiny("neutral", {});
    scene::Material tinted = shiny("tinted", { .factor = 0.5f, .color = { 1.0f, 0.5f, 30.0f } });
    // An F0 of 0.25 exactly, above which the color may take it. Shading clamps it.
    tinted.ior = 3.0f;
    const scene::Material textured = shiny("textured", { .texture = ref(packed), .color_texture = ref(packed) });
    scene::Material glass = shiny("glass", { .factor = 0.0f });
    glass.transmission = scene::Transmission{ .factor = 1.0f, .texture = {} };
    // IOR 0 reflects as the color says at every angle.
    scene::Material mirror = shiny("mirror", { .color = { 1.0f, 0.25f, 0.0f } });
    mirror.ior = 0.0f;
    const scene::Material strong = shiny("strong", { .factor = 2.0f });
    const scene::Material negative = shiny("negative", { .color = { -1.0f, 1.0f, nan } });
    s.materials = { neutral, tinted, textured, glass, mirror, strong, negative };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto &m = result.materials;
    const auto params = [&result](size_t i)
    { return block_of<prep::SpecularParams>(result, i, prep::Layer::Specular); };
    ASSERT_EQ(m[1].layer_mask, 0u);
    ASSERT_TRUE(params(2).f0 == (std::array{ 0.25f, 0.125f, 7.5f }));
    ASSERT_EQ(params(2).weight, 0.5f);
    ASSERT_FALSE(params(2).color_texture.present());
    ASSERT_FALSE(params(2).weight_texture.present());

    // One image holds both. Alpha reads the same through the sRGB view, so the weight adds no linear one.
    ASSERT_TRUE(params(3).color_texture.present());
    ASSERT_EQ(params(3).color_texture.texture, params(3).weight_texture.texture);
    ASSERT_EQ(params(3).weight_texture.channel, static_cast<uint32_t>(prep::Channel::A));
    ASSERT_TRUE(result.textures[params(3).color_texture.texture].srgb);
    ASSERT_FALSE(result.textures[params(3).color_texture.texture].linear);

    ASSERT_EQ(params(4).weight, 0.0f);
    ASSERT_TRUE(
        prep::layer_block(m[4], result.layer_table, prep::Layer::Transmission).data() ==
        result.layer_table.data() + m[4].layer_offset + prep::block_words<prep::SpecularParams>()
    );
    ASSERT_EQ(block_of<prep::TransmissionParams>(result, 4, prep::Layer::Transmission).factor, 1.0f);

    ASSERT_TRUE(params(5).f0 == (std::array{ 1.0f, 0.25f, 0.0f }));
    // Clamped to the default, which changes nothing.
    ASSERT_EQ(m[6].layer_mask, 0u);
    ASSERT_EQ(params(7).f0[0], 0.0f);
    ASSERT_NEAR(params(7).f0[1], 0.04, 1e-7);
    ASSERT_NEAR(params(7).f0[2], 0.04, 1e-7);
    const std::vector<std::string> expected = {
        "material 'strong': specular outside [0, 1], clamped",
        "material 'negative': specular color below 0, clamped",
        "material 'negative': specular color is not finite, default used",
    };
    expect_notes(result, expected);
}

// A coat needs a factor above 0. Its block comes after the glass's and before the lightmap's, and its
// normal map's UV set after the base's.
TEST(prep_materials, clearcoat)
{
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t packed = add_texture(s, add_image(s, alpha_image({ 255 })));
    const auto coated = [](const char *name, const scene::Clearcoat &coat)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.clearcoat = coat;
        return m;
    };
    const scene::Material off = coated("off", { .texture = ref(packed), .normal_texture = ref(packed) });
    // An F0 of 0.25 exactly.
    const scene::Material plain =
        coated("plain", { .factor = 0.5f, .roughness = 0.25f, .color = { 1.0f, 0.5f, 0.0f }, .ior = 3.0f });
    scene::TextureRef bumps = ref(packed, 1);
    bumps.scale = 0.5f;
    scene::Material full = coated(
        "full", { .factor = 1.0f,
                  .texture = ref(packed),
                  .roughness = 1.0f,
                  .roughness_texture = ref(packed),
                  .normal_texture = bumps }
    );
    full.normal_texture = ref(packed);
    full.specular = scene::Specular{ .factor = 0.5f };
    full.iridescence = scene::Iridescence{ .factor = 1.0f };
    full.anisotropy = scene::Anisotropy{ .strength = 1.0f };
    full.diffuse_roughness = 1.0f;
    full.transmission = scene::Transmission{ .factor = 1.0f, .texture = {} };
    full.volume = scene::Volume{ .thickness = 1.0f };
    full.dispersion = 0.5f;
    full.diffuse_transmission = scene::DiffuseTransmission{ .factor = 0.5f };
    full.sheen = scene::Sheen{ .color = { 1.0f, 1.0f, 1.0f } };
    full.lightmap_texture = ref(packed);
    const scene::Material strong =
        coated("strong", { .factor = 2.0f, .roughness = -1.0f, .color = { 2.0f, 1.0f, 1.0f }, .ior = 0.5f });
    s.materials = { off, plain, full, strong };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto params = [&result](size_t i)
    { return block_of<prep::ClearcoatParams>(result, i, prep::Layer::Clearcoat); };
    ASSERT_EQ(result.materials[1].layer_mask, 0u);
    ASSERT_TRUE(result.normal_uvs[1].empty());

    ASSERT_EQ(params(2).factor, 0.5f);
    ASSERT_EQ(params(2).roughness, 0.25f);
    ASSERT_EQ(params(2).f0, 0.25f);
    ASSERT_TRUE(params(2).color == (std::array{ 1.0f, 0.5f, 0.0f }));
    ASSERT_FALSE(params(2).factor_texture.present());
    ASSERT_FALSE(params(2).normal_texture.present());

    const prep::Material &all = result.materials[3];
    ASSERT_EQ(all.layer_mask, (1u << prep::LAYERS.size()) - 1);
    uint32_t at = all.layer_offset;
    for (const prep::LayerInfo &info : prep::LAYERS)
    {
        ASSERT_TRUE(prep::layer_block(all, result.layer_table, info.layer).data() == result.layer_table.data() + at);
        at += info.words;
    }
    ASSERT_NEAR(params(3).f0, 0.04, 1e-7);
    ASSERT_EQ(params(3).factor_texture.channel, static_cast<uint32_t>(prep::Channel::R));
    ASSERT_EQ(params(3).roughness_texture.channel, static_cast<uint32_t>(prep::Channel::G));
    ASSERT_EQ(params(3).normal_texture.scale, 0.5f);
    ASSERT_EQ(params(3).normal_texture.uv_set, 1u);
    ASSERT_TRUE(result.textures[params(3).normal_texture.texture].linear);
    ASSERT_TRUE(result.normal_uvs[3] == (std::vector<prep::UvSet>{ { 0, "" }, { 1, "" } }));

    ASSERT_EQ(params(4).factor, 1.0f);
    ASSERT_EQ(params(4).roughness, 0.0f);
    ASSERT_EQ(params(4).f0, 0.0f);
    ASSERT_TRUE(params(4).color == (std::array{ 1.0f, 1.0f, 1.0f }));
    const std::vector<std::string> expected = {
        "material 'strong': clearcoat outside [0, 1], clamped",
        "material 'strong': clearcoat roughness outside [0, 1], clamped",
        "material 'strong': clearcoat ior below 1, clamped",
        "material 'strong': clearcoat color outside [0, 1], clamped",
    };
    expect_notes(result, expected);
}

// A film needs a factor and a thickness. Which of its two thicknesses counts depends on the texture.
TEST(prep_materials, iridescence)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t packed = add_texture(s, add_image(s, alpha_image({ 255 })));
    const uint32_t unread = add_texture(s, add_image(s, alpha_image({ 255 })));
    const auto filmed = [](const char *name, const scene::Iridescence &film)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.iridescence = film;
        return m;
    };
    s.materials = {
        filmed("off", { .texture = ref(unread, 1), .ior = 0.5f, .thickness_texture = ref(unread, 1) }),
        filmed("thin", { .factor = 1.0f, .thickness_min = 100.0f, .thickness_max = 0.0f }),
        filmed(
            "thin_where_white",
            { .factor = 1.0f, .thickness_min = 100.0f, .thickness_max = 0.0f, .thickness_texture = ref(packed) }
        ),
        filmed(
            "thin_everywhere",
            { .factor = 1.0f, .thickness_min = 0.0f, .thickness_max = 0.0f, .thickness_texture = ref(packed) }
        ),
        filmed("plain", { .factor = 0.5f, .ior = 1.8f, .thickness_max = 250.0f }),
        filmed("textured", { .factor = 1.0f, .texture = ref(packed), .thickness_texture = ref(packed) }),
        filmed("strong", { .factor = 2.0f, .ior = 0.5f, .thickness_min = -1.0f }),
        filmed("unset", { .factor = 1.0f, .ior = nan, .thickness_max = nan }),
        filmed("dense", { .factor = 1.0f, .ior = std::numeric_limits<float>::max() }),
    };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto params = [&result](size_t i)
    { return block_of<prep::IridescenceParams>(result, i, prep::Layer::Iridescence); };
    for (const size_t i : { 1U, 2U, 4U })
    {
        ASSERT_EQ(result.materials[i].layer_mask, 0u);
    }
    ASSERT_EQ(result.textures.size(), size_t{ 1 });
    ASSERT_TRUE(result.uv_reads[1].empty());
    ASSERT_EQ(params(3).thickness_min, 100.0f);
    ASSERT_EQ(params(3).thickness_max, 0.0f);
    ASSERT_EQ(params(5).factor, 0.5f);
    ASSERT_EQ(params(5).ior, 1.8f);
    ASSERT_EQ(params(5).thickness_max, 250.0f);
    ASSERT_FALSE(params(5).factor_texture.present());
    ASSERT_FALSE(params(5).thickness_texture.present());
    ASSERT_EQ(params(6).factor_texture.channel, static_cast<uint32_t>(prep::Channel::R));
    ASSERT_EQ(params(6).thickness_texture.channel, static_cast<uint32_t>(prep::Channel::G));
    ASSERT_TRUE(result.textures[params(6).thickness_texture.texture].linear);
    ASSERT_EQ(params(7).factor, 1.0f);
    ASSERT_EQ(params(7).ior, 1.0f);
    ASSERT_EQ(params(7).thickness_min, 0.0f);
    ASSERT_EQ(params(8).ior, 1.3f);
    ASSERT_EQ(params(8).thickness_max, 400.0f);
    // GPUs flush the reciprocal of a larger one to 0.
    ASSERT_EQ(params(9).ior, 1e8f);
    const std::vector<std::string> expected = {
        "material 'strong': iridescence outside [0, 1], clamped",
        "material 'strong': iridescence ior below 1, clamped",
        "material 'strong': film thickness below 0, clamped",
        "material 'unset': iridescence ior is not finite, default used",
        "material 'unset': film thickness is not finite, default used",
    };
    expect_notes(result, expected);
}

// An anisotropy needs a strength above 0. It wants tangents along its texture's UV set, or along the first set
// where no map asks for another.
TEST(prep_materials, anisotropy)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t packed = add_texture(s, add_image(s, alpha_image({ 255 })));
    const auto stretched = [](const char *name, const scene::Anisotropy &anisotropy)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.anisotropy = anisotropy;
        return m;
    };
    scene::TextureRef strengths = ref(packed);
    strengths.channel = scene::Channel::G;
    scene::Material bumpy = stretched("bumpy", { .strength = 0.5f });
    bumpy.normal_texture = ref(packed, 2);
    scene::Material both = stretched("both", { .strength = 0.5f, .texture = ref(packed, 1) });
    both.normal_texture = ref(packed, 2);
    scene::Material coated = stretched("coated", { .strength = 0.5f });
    coated.clearcoat = scene::Clearcoat{ .factor = 1.0f, .normal_texture = ref(packed, 1) };
    s.materials = {
        stretched("off", { .rotation = 1.0f, .texture = ref(packed, 1) }),
        stretched("plain", { .strength = 0.25f, .rotation = 0.5f }),
        stretched("textured", { .strength = 1.0f, .texture = ref(packed, 1), .rule = scene::AnisotropyRule::OpenPbr }),
        stretched(
            "strength_only", { .strength = 1.0f, .texture = strengths, .rule = scene::AnisotropyRule::StandardSurface }
        ),
        stretched("strong", { .strength = 2.0f, .rotation = nan }),
        stretched("unset", { .strength = nan }),
        bumpy,
        both,
        coated,
    };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto params = [&result](size_t i)
    { return block_of<prep::AnisotropyParams>(result, i, prep::Layer::Anisotropy); };
    ASSERT_EQ(result.materials[1].layer_mask, 0u);
    ASSERT_EQ(result.materials[6].layer_mask, 0u);

    ASSERT_EQ(params(2).strength, 0.25f);
    ASSERT_NEAR(params(2).cosine, std::cos(0.5), 1e-7);
    ASSERT_NEAR(params(2).sine, std::sin(0.5), 1e-7);
    ASSERT_EQ(params(2).rule, static_cast<uint32_t>(scene::AnisotropyRule::Gltf));
    ASSERT_FALSE(params(2).texture.present());
    ASSERT_EQ(params(2).directed, 0u);

    ASSERT_EQ(params(3).texture.channel, static_cast<uint32_t>(prep::Channel::B));
    ASSERT_EQ(params(3).directed, 1u);
    ASSERT_EQ(params(3).cosine, 1.0f);
    ASSERT_EQ(params(3).sine, 0.0f);
    ASSERT_EQ(params(3).rule, static_cast<uint32_t>(scene::AnisotropyRule::OpenPbr));
    ASSERT_TRUE(result.textures[params(3).texture.texture].linear);

    ASSERT_EQ(params(4).texture.channel, static_cast<uint32_t>(prep::Channel::G));
    ASSERT_EQ(params(4).directed, 0u);
    ASSERT_EQ(params(4).rule, static_cast<uint32_t>(scene::AnisotropyRule::StandardSurface));

    ASSERT_EQ(params(5).strength, 1.0f);
    ASSERT_EQ(params(5).cosine, 1.0f);
    ASSERT_EQ(params(5).sine, 0.0f);

    const std::optional<prep::UvSet> none;
    const std::optional<prep::UvSet> first = prep::UvSet{ 0, "" };
    const std::optional<prep::UvSet> second = prep::UvSet{ 1, "" };
    const std::vector<std::optional<prep::UvSet>> uvs = { none,  none, first, second, first,
                                                          first, none, none,  second, none };
    ASSERT_TRUE(result.anisotropy_uvs == uvs);
    const std::vector<std::string> expected = {
        "material 'strong': anisotropy outside [0, 1], clamped",
        "material 'strong': anisotropy rotation is not finite, default used",
        "material 'unset': anisotropy is not finite, default used",
    };
    expect_notes(result, expected);
}

TEST(prep_materials, diffuse_roughness)
{
    scene::Scene s;
    s.source.format = "FBX";
    const uint32_t map = add_texture(s, add_image(s, alpha_image({ 0, 255 })));
    const auto rough = [](const char *name, float roughness, const scene::TextureRef &texture = {})
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.diffuse_roughness = roughness;
        m.diffuse_roughness_texture = texture;
        return m;
    };
    scene::TextureRef blue = ref(map, 1);
    blue.channel = scene::Channel::B;
    s.materials = {
        rough("smooth", 0.0f, ref(map)), rough("unset", std::numeric_limits<float>::quiet_NaN()),
        rough("negative", -1.0f),        rough("half", 0.5f),
        rough("strong", 2.0f, ref(map)), rough("blue", 1.0f, blue),
    };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto params = [&result](size_t i)
    { return block_of<prep::DiffuseRoughnessParams>(result, i, prep::Layer::DiffuseRoughness); };
    for (size_t i = 1; i <= 3; ++i)
    {
        ASSERT_EQ(result.materials[i].layer_mask, 0u);
        ASSERT_TRUE(result.uv_reads[i].empty());
    }
    ASSERT_EQ(params(4).roughness, 0.5f);
    ASSERT_FALSE(params(4).texture.present());
    ASSERT_EQ(params(5).roughness, 1.0f);
    ASSERT_EQ(params(5).texture.channel, static_cast<uint32_t>(prep::Channel::R));
    ASSERT_TRUE(result.textures[params(5).texture.texture].linear);
    ASSERT_FALSE(result.textures[params(5).texture.texture].srgb);
    ASSERT_EQ(params(6).texture.channel, static_cast<uint32_t>(prep::Channel::B));
    ASSERT_EQ(result.uv_reads[6][0].set.index, 1u);
    const std::vector<std::string> expected = {
        "material 'unset': diffuse roughness is not finite, default used",
        "materials 'negative', 'strong': diffuse roughness outside [0, 1], clamped",
    };
    expect_notes(result, expected);
}

// A volume serves either kind of transmission, but only glass refracts through it.
TEST(prep_materials, diffuse_transmission)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t packed = add_texture(s, add_image(s, alpha_image({ 0, 255 })));
    const auto leaf = [](const char *name, const scene::DiffuseTransmission &through, float thickness = 0.0f)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.sidedness = scene::Sidedness::Double;
        m.diffuse_transmission = through;
        if (thickness > 0.0f)
        {
            m.volume = scene::Volume{ .thickness = thickness };
        }
        return m;
    };
    s.materials = {
        leaf("off", { .texture = ref(packed), .color_texture = ref(packed) }),
        leaf("unset", { .factor = nan }, 1.0f),
        leaf("thin", { .factor = 0.25f, .color = { 0.5f, 0.25f, 0.125f } }),
        leaf("cup", { .factor = 1.0f, .texture = ref(packed), .color_texture = ref(packed) }, 2.0f),
        leaf("strong", { .factor = 2.0f, .color = { 2.0f, -1.0f, nan } }),
    };

    const auto params = [](const prep::MaterialResult &result, size_t i)
    { return block_of<prep::DiffuseTransmissionParams>(result, i, prep::Layer::DiffuseTransmission); };
    const auto bit = [](prep::Layer layer) { return 1u << static_cast<uint32_t>(layer); };
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    ASSERT_EQ(result.materials[1].layer_mask, 0u);
    ASSERT_TRUE(result.uv_reads[1].empty());
    ASSERT_EQ(result.materials[2].layer_mask, 0u);
    ASSERT_TRUE(result.materials[2].double_sided);

    ASSERT_EQ(result.materials[3].layer_mask, bit(prep::Layer::DiffuseTransmission));
    ASSERT_TRUE(result.materials[3].alpha_class == prep::AlphaClass::Opaque);
    ASSERT_TRUE(result.materials[3].double_sided);
    ASSERT_EQ(params(result, 3).factor, 0.25f);
    ASSERT_TRUE(params(result, 3).color == (std::array{ 0.5f, 0.25f, 0.125f }));
    ASSERT_FALSE(params(result, 3).color_texture.present());
    ASSERT_FALSE(params(result, 3).factor_texture.present());

    ASSERT_EQ(result.materials[4].layer_mask, bit(prep::Layer::Volume) | bit(prep::Layer::DiffuseTransmission));
    ASSERT_FALSE(result.materials[4].double_sided);
    ASSERT_EQ(block_of<prep::VolumeParams>(result, 4, prep::Layer::Volume).thickness, 2.0f);
    // One image holds both. Alpha reads the same through the sRGB view, so the factor adds no linear one.
    ASSERT_EQ(params(result, 4).color_texture.texture, params(result, 4).factor_texture.texture);
    ASSERT_EQ(params(result, 4).factor_texture.channel, static_cast<uint32_t>(prep::Channel::A));
    ASSERT_TRUE(result.textures[params(result, 4).color_texture.texture].srgb);
    ASSERT_FALSE(result.textures[params(result, 4).color_texture.texture].linear);

    ASSERT_EQ(params(result, 5).factor, 1.0f);
    ASSERT_TRUE(params(result, 5).color == (std::array{ 1.0f, 0.0f, 1.0f }));
    ASSERT_FALSE(result.transmission.present);
    ASSERT_FALSE(result.transmission.volume);
    const std::vector<std::string> expected = {
        "material 'unset': diffuse transmission is not finite, default used",
        "material 'unset': volume needs transmission, ignored",
        "material 'strong': diffuse transmission outside [0, 1], clamped",
        "material 'strong': diffuse transmission color outside [0, 1], clamped",
        "material 'strong': diffuse transmission color is not finite, default used",
    };
    expect_notes(result, expected);

    // Glass without a volume beside the cup does not refract through the cup's, with one of its own it does.
    scene::Material glass = named("glass");
    glass.transmission = scene::Transmission{ .factor = 1.0f, .texture = {} };
    s.materials.push_back(glass);
    ASSERT_FALSE(prep::prepare_materials(s, nullptr).transmission.volume);
    s.materials[3].transmission = glass.transmission;
    const prep::MaterialResult both = prep::prepare_materials(s, nullptr);
    ASSERT_TRUE(both.transmission.volume);
    ASSERT_TRUE(both.materials[4].blend_mode == prep::BlendMode::Transmission);
    ASSERT_EQ(params(both, 4).factor, 1.0f);
}

// Dispersion needs a refracted ray inside a medium: transmission, a volume and an ior above 1.
TEST(prep_materials, dispersion)
{
    scene::Scene s;
    s.source.format = "glTF";
    const auto prism = [](const char *name, float strength)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.ior = 1.5f;
        m.transmission = scene::Transmission{ .factor = 1.0f, .texture = {} };
        m.volume = scene::Volume{ .thickness = 1.0f };
        m.dispersion = strength;
        return m;
    };
    scene::Material opaque = prism("opaque", 0.5f);
    opaque.transmission.reset();
    // Its volume serves the diffuse light, which does not refract.
    scene::Material cup = prism("cup", 0.5f);
    cup.transmission.reset();
    cup.diffuse_transmission = scene::DiffuseTransmission{ .factor = 1.0f };
    scene::Material thin = prism("thin", 0.5f);
    thin.volume.reset();
    scene::Material flat = prism("flat", 0.5f);
    flat.volume = scene::Volume{};
    scene::Material air = prism("air", 0.5f);
    air.ior = 1.0f;
    scene::Material mirror = prism("mirror", 0.5f);
    mirror.ior = 0.0f;
    const std::vector<scene::Material> without = { prism("none", 0.0f),
                                                   prism("negative", -1.0f),
                                                   prism("unset", std::numeric_limits<float>::quiet_NaN()),
                                                   opaque,
                                                   cup,
                                                   thin,
                                                   flat,
                                                   air,
                                                   mirror };
    s.materials = without;
    const prep::MaterialResult none = prep::prepare_materials(s, nullptr);
    for (const prep::Material &m : none.materials)
    {
        ASSERT_FALSE(prep::has_layer(m, prep::Layer::Dispersion));
    }
    ASSERT_TRUE(none.transmission.volume);
    ASSERT_FALSE(none.transmission.dispersion);
    const std::vector<std::string> expected = {
        "material 'negative': dispersion below 0, clamped",
        "material 'unset': dispersion is not finite, default used",
        "material 'opaque': volume needs transmission, ignored",
        "materials 'opaque', 'cup', 'thin', 'flat', 'air', 'mirror': dispersion needs transmission, thickness and "
        "an ior above 1, ignored",
    };
    expect_notes(none, expected);

    // Values above 1 are allowed.
    s.materials.push_back(prism("prism", 2.5f));
    const prep::MaterialResult split = prep::prepare_materials(s, nullptr);
    ASSERT_EQ(block_of<prep::DispersionParams>(split, s.materials.size(), prep::Layer::Dispersion).dispersion, 2.5f);
    ASSERT_TRUE(split.transmission.dispersion);
    expect_notes(split, expected);
}

// A sheen needs a color that is not black. Its values stay in [0, 1].
TEST(prep_materials, sheen)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t packed = add_texture(s, add_image(s, alpha_image({ 0, 255 })));
    const auto brushed = [](const char *name, const scene::Sheen &sheen)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.sheen = sheen;
        return m;
    };
    s.materials = {
        brushed("black", { .color_texture = ref(packed), .roughness = 0.5f }),
        brushed("blue", { .color = { 0.0f, 0.0f, 0.25f }, .roughness = 0.5f }),
        brushed(
            "textured", { .color = { 1.0f, 0.5f, 0.25f },
                          .color_texture = ref(packed),
                          .roughness = 1.0f,
                          .roughness_texture = ref(packed) }
        ),
        brushed("strong", { .color = { 2.0f, 0.5f, 0.5f }, .roughness = 3.0f }),
        brushed("unset", { .color = { nan, 1.0f, 1.0f }, .roughness = nan }),
        brushed("negative", { .color = { -1.0f, 0.0f, 0.0f } }),
    };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto params = [&result](size_t i) { return block_of<prep::SheenParams>(result, i, prep::Layer::Sheen); };
    ASSERT_EQ(result.materials[1].layer_mask, 0u);
    ASSERT_TRUE(params(2).color == (std::array{ 0.0f, 0.0f, 0.25f }));
    ASSERT_EQ(params(2).roughness, 0.5f);
    ASSERT_FALSE(params(2).color_texture.present());
    ASSERT_FALSE(params(2).roughness_texture.present());
    ASSERT_TRUE(params(3).color == (std::array{ 1.0f, 0.5f, 0.25f }));
    // One image holds both. Alpha reads the same through the sRGB view, so the roughness adds no linear one.
    ASSERT_EQ(params(3).color_texture.texture, params(3).roughness_texture.texture);
    ASSERT_EQ(params(3).roughness_texture.channel, static_cast<uint32_t>(prep::Channel::A));
    ASSERT_TRUE(result.textures[params(3).color_texture.texture].srgb);
    ASSERT_FALSE(result.textures[params(3).color_texture.texture].linear);
    ASSERT_TRUE(params(4).color == (std::array{ 1.0f, 0.5f, 0.5f }));
    ASSERT_EQ(params(4).roughness, 1.0f);
    ASSERT_TRUE(params(5).color == (std::array{ 0.0f, 1.0f, 1.0f }));
    ASSERT_EQ(params(5).roughness, 0.0f);
    ASSERT_EQ(result.materials[6].layer_mask, 0u);
    const std::vector<std::string> expected = {
        "materials 'strong', 'negative': sheen color outside [0, 1], clamped",
        "material 'strong': sheen roughness outside [0, 1], clamped",
        "material 'unset': sheen color is not finite, default used",
        "material 'unset': sheen roughness is not finite, default used",
    };
    expect_notes(result, expected);
}

TEST(prep_materials, metallic_roughness_layers)
{
    scene::Scene s;
    s.source.format = "glTF";
    scene::Material unlit = named("unlit");
    unlit.model = scene::ShadingModel::Unlit;
    unlit.alpha_mode = scene::AlphaMode::Opaque;
    unlit.transmission = scene::Transmission{ .factor = 1.0f, .texture = {} };
    unlit.specular = scene::Specular{ .factor = 0.5f };
    scene::Material sg = named("sg");
    sg.model = scene::ShadingModel::SpecularGlossiness;
    sg.specular_glossiness.emplace();
    sg.alpha_mode = scene::AlphaMode::Opaque;
    sg.volume = scene::Volume{ .thickness = 1.0f };
    sg.dispersion = 0.5f;
    sg.diffuse_transmission = scene::DiffuseTransmission{ .factor = 1.0f };
    sg.specular.emplace();
    sg.iridescence.emplace();
    sg.anisotropy.emplace();
    sg.diffuse_roughness = 0.5f;
    sg.sheen.emplace();
    sg.clearcoat.emplace();
    s.materials = { unlit, sg };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    for (size_t i = 1; i <= 2; ++i)
    {
        ASSERT_TRUE(result.materials[i].alpha_class == prep::AlphaClass::Opaque);
        ASSERT_EQ(result.materials[i].layer_mask, 0u);
    }
    ASSERT_FALSE(result.transmission.present);
    const std::vector<std::string> expected = {
        "materials 'unlit', 'sg': specular needs the metallic-roughness model, ignored",
        "material 'unlit': transmission needs the metallic-roughness model, ignored",
        "material 'sg': iridescence needs the metallic-roughness model, ignored",
        "material 'sg': anisotropy needs the metallic-roughness model, ignored",
        "material 'sg': diffuse roughness needs the metallic-roughness model, ignored",
        "material 'sg': volume needs the metallic-roughness model, ignored",
        "material 'sg': dispersion needs the metallic-roughness model, ignored",
        "material 'sg': diffuse transmission needs the metallic-roughness model, ignored",
        "material 'sg': sheen needs the metallic-roughness model, ignored",
        "material 'sg': clearcoat needs the metallic-roughness model, ignored",
    };
    expect_notes(result, expected);
}

// The backdrop is sized by the blurriest transmissive surface: roughness at its largest texel,
// before shading's floor, times the IOR remap clamp(2 ior - 2, 0, 1).
TEST(prep_materials, max_blur_over_transmissive_materials)
{
    scene::Scene s;
    s.source.format = "glTF";
    const auto glass = [](const char *name, float roughness, float ior)
    {
        scene::Material m = named(name);
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.roughness = roughness;
        m.ior = ior;
        m.transmission = scene::Transmission{ .factor = 1.0f, .texture = {} };
        return m;
    };
    // G holds roughness; its largest texel, the last of a map a pool splits, is 102 / 255 = 0.4.
    scene::Image packed;
    packed.source_channels = scene::SourceChannels::RGB;
    scene::ImageLevel level;
    level.width = 512;
    level.height = 512;
    level.pixels.assign(size_t{ 512 } * 512 * 4, uint8_t{ 255 });
    for (size_t at = 1; at < level.pixels.size(); at += 4)
    {
        level.pixels[at] = 51;
    }
    level.pixels[level.pixels.size() - 3] = 102;
    packed.levels.push_back(std::move(level));
    const uint32_t mr = add_texture(s, add_image(s, std::move(packed)));
    scene::Material textured = glass("textured", 0.5f, 1.5f);
    textured.metallic_roughness_texture = ref(mr);
    scene::Material remapped = glass("remapped", 0.3f, 1.25f);
    scene::Material opaque = named("opaque");
    opaque.alpha_mode = scene::AlphaMode::Opaque;
    opaque.roughness = 1.0f;

    s.materials = { textured, remapped, opaque };
    ASSERT_NEAR(prep::prepare_materials(s, nullptr).transmission.max_blur, 0.2, 1e-6);
    platform::ThreadPool pool(8);
    ASSERT_NEAR(prep::prepare_materials(s, &pool).transmission.max_blur, 0.2, 1e-6);
    ASSERT_NEAR(prep::prepare_materials(s, nullptr).transmission.max_untextured_blur, 0.5, 1e-6);
    s.materials = { remapped, opaque };
    ASSERT_NEAR(prep::prepare_materials(s, nullptr).transmission.max_blur, 0.15, 1e-6);
    ASSERT_NEAR(prep::prepare_materials(s, nullptr).transmission.max_untextured_blur, 0.15, 1e-6);
    ASSERT_TRUE(prep::prepare_materials(s, nullptr).transmission.can_refract());
    // Smooth thin glass, and glass at IOR 1, refract nothing.
    s.materials = { glass("smooth", 0.0f, 1.5f), glass("matched", 1.0f, 1.0f), opaque };
    const prep::TransmissionFacts none = prep::prepare_materials(s, nullptr).transmission;
    ASSERT_TRUE(none.present);
    ASSERT_NEAR(none.max_blur, 0.0, 0.0);
    ASSERT_FALSE(none.can_refract());
    s.materials = { opaque };
    ASSERT_FALSE(prep::prepare_materials(s, nullptr).transmission.present);
}

// KHR_materials_ior allows 0 (F0 of 1); other values below 1 have no meaning and clamp.
TEST(prep_materials, ior_zero_is_kept)
{
    scene::Scene s;
    s.source.format = "glTF";
    scene::Material zero = named("zero");
    zero.ior = 0.0f;
    scene::Material negative = named("negative");
    negative.ior = -2.0f;
    scene::Material dense = named("dense");
    dense.ior = 10.0f;
    s.materials = { zero, negative, dense };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    ASSERT_NEAR(result.materials[1].ior, 0.0, 0.0);
    ASSERT_NEAR(result.materials[2].ior, 1.0, 0.0);
    ASSERT_NEAR(result.materials[3].ior, 10.0, 0.0);
    const std::vector<std::string> expected = { "material 'negative': ior below 1, clamped" };
    expect_notes(result, expected);
}

TEST(prep_materials, unsupported_extension_notes)
{
    scene::Scene s;
    s.source.format = "glTF";
    scene::Material smoky = named("smoky");
    smoky.alpha_mode = scene::AlphaMode::Opaque;
    smoky.subsurface.emplace();
    scene::Material fancy;
    fancy.alpha_mode = scene::AlphaMode::Opaque;
    fancy.subsurface.emplace();
    fancy.thin_walled = true;
    s.materials = { smoky, fancy };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const std::vector<std::string> expected = {
        "materials 'smoky', #1: subsurface is not supported yet, ignored",
        "material #1: thin walled is not supported yet, ignored",
    };
    expect_notes(result, expected);
}

TEST(prep_materials, bump_becomes_a_derived_normal_map)
{
    scene::Scene s = obj_scene();
    const uint32_t bump = add_texture(s, add_image(s, grey_image({ 0, 128 })));
    const uint32_t normal = add_texture(s, add_image(s, alpha_image({ 255 })));
    scene::Material bumpy = named("bumpy");
    bumpy.bump_texture = ref(bump);
    bumpy.bump_texture.scale = 2.0f;
    scene::Material both = named("both");
    both.bump_texture = ref(bump, 1);
    both.normal_texture = ref(normal);
    both.normal_texture.scale = 0.5f;
    scene::Material plain = named("plain");
    s.materials = { bumpy, both, plain };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const prep::Material &b = result.materials[1];
    ASSERT_TRUE(b.normal_texture.present());
    ASSERT_NEAR(b.normal_texture.scale, 1.0, 0.0);
    const prep::TextureUse &derived = result.textures[b.normal_texture.texture];
    ASSERT_TRUE(derived.source == prep::TextureUse::Source::BumpToNormal);
    ASSERT_EQ(derived.image, 0u);
    ASSERT_NEAR(derived.bump_scale, 2.0, 0.0);
    ASSERT_TRUE(derived.linear);
    ASSERT_TRUE((result.normal_uvs[1] == std::vector<prep::UvSet>{ { 0, "" } }));

    const prep::Material &n = result.materials[2];
    ASSERT_TRUE(result.textures[n.normal_texture.texture].source == prep::TextureUse::Source::Scene);
    ASSERT_EQ(result.textures[n.normal_texture.texture].image, 1u);
    ASSERT_NEAR(n.normal_texture.scale, 0.5, 0.0);
    ASSERT_TRUE((result.normal_uvs[2] == std::vector<prep::UvSet>{ { 0, "" } }));
    ASSERT_TRUE(result.normal_uvs[3].empty());
    // The ignored bump map's UV set is not prepared.
    ASSERT_EQ(result.uv_reads[2].size(), size_t{ 1 });
    expect_notes(result, { "material 'both': has both a normal map and a bump map, bump map ignored" });
}

TEST(prep_materials, fallbacks_and_texture_dedup)
{
    scene::Scene s = obj_scene();
    const uint32_t decoded = add_image(s, alpha_image({ 255 }));
    const uint32_t failed = add_image(s, scene::Image{});
    scene::Texture with_fallback;
    with_fallback.image = failed;
    with_fallback.fallback = decoded;
    s.textures.push_back(with_fallback);
    scene::Texture broken;
    broken.image = failed;
    s.textures.push_back(broken);
    const uint32_t direct = add_texture(s, decoded);
    const uint32_t clamped_sampler = add_texture(s, decoded, 0);
    s.samplers.emplace_back();

    scene::Material color = named("color");
    color.base_color_texture = ref(0);
    color.emissive_texture = ref(direct);
    scene::Material data = named("data");
    data.occlusion_texture = ref(direct);
    data.normal_texture = ref(1);
    data.metallic_texture = ref(clamped_sampler);
    s.materials = { color, data };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    // Texture 0 falls back to the decoded image; texture 2 samples it directly with the same
    // default sampler, so both are one use, sampled as sRGB and as linear data.
    const prep::Material &c = result.materials[1];
    const prep::Material &d = result.materials[2];
    ASSERT_EQ(c.base_color_texture.texture, c.emissive_texture.texture);
    ASSERT_EQ(d.occlusion_texture.texture, c.base_color_texture.texture);
    const prep::TextureUse &shared = result.textures[c.base_color_texture.texture];
    ASSERT_EQ(shared.image, decoded);
    ASSERT_EQ(shared.sampler, scene::NONE);
    ASSERT_TRUE(shared.srgb);
    ASSERT_TRUE(shared.linear);
    ASSERT_FALSE(d.normal_texture.present());
    ASSERT_TRUE(result.normal_uvs[2].empty());
    ASSERT_TRUE(d.metallic_texture.texture != c.base_color_texture.texture);
    ASSERT_EQ(result.textures[d.metallic_texture.texture].sampler, 0u);
    ASSERT_EQ(result.textures.size(), size_t{ 2 });
    ASSERT_TRUE(result.notes.empty());
}

TEST(prep_materials, channel_selectors)
{
    scene::Scene s;
    s.source.format = "glTF";
    const uint32_t tex = add_texture(s, add_image(s, alpha_image({ 255 })));
    scene::Material packed = named("packed");
    packed.metallic_roughness_texture = ref(tex);
    packed.occlusion_texture = ref(tex);
    packed.opacity_texture = ref(tex);
    scene::Material separate = named("separate");
    separate.metallic_texture = ref(tex);
    separate.roughness_texture = ref(tex);
    separate.roughness_texture.channel = scene::Channel::A;
    separate.opacity_texture = ref(tex);
    separate.opacity_texture.channel = scene::Channel::G;
    s.materials = { packed, separate };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto channel = [](const prep::TextureSlot &slot) { return static_cast<prep::Channel>(slot.channel); };
    const prep::Material &p = result.materials[1];
    ASSERT_TRUE(channel(p.metallic_texture) == prep::Channel::B);
    ASSERT_TRUE(channel(p.roughness_texture) == prep::Channel::G);
    ASSERT_TRUE(channel(p.occlusion_texture) == prep::Channel::R);
    ASSERT_TRUE(channel(p.opacity_texture) == prep::Channel::Luminance);
    const prep::Material &q = result.materials[2];
    ASSERT_TRUE(channel(q.metallic_texture) == prep::Channel::R);
    ASSERT_TRUE(channel(q.roughness_texture) == prep::Channel::A);
    ASSERT_TRUE(channel(q.opacity_texture) == prep::Channel::G);
}

TEST(prep_materials, uv_sets_by_index_and_name)
{
    scene::Scene s = obj_scene();
    const uint32_t tex = add_texture(s, add_image(s, alpha_image({ 255 })));
    scene::Material m = named("uvs");
    m.base_color_texture = ref(tex, 0);
    m.normal_texture = ref(tex, 1);
    m.occlusion_texture = ref(tex, 0);
    m.emissive_texture = ref(tex, 0);
    m.emissive_texture.uv_set_name = "UVMap";
    m.metallic_texture = ref(tex, 1);
    s.materials = { m, named("none") };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    // Equal requests share an entry; the order of the list is free.
    const std::vector<prep::UvRead> &sets = result.uv_reads[1];
    ASSERT_EQ(sets.size(), size_t{ 3 });
    const prep::Material &out = result.materials[1];
    const auto set_of = [&sets](const prep::TextureSlot &slot) { return sets.at(slot.uv_set).set; };
    ASSERT_TRUE(set_of(out.base_color_texture) == (prep::UvSet{ 0, "" }));
    ASSERT_TRUE(set_of(out.normal_texture) == (prep::UvSet{ 1, "" }));
    ASSERT_TRUE(set_of(out.occlusion_texture) == (prep::UvSet{ 0, "" }));
    ASSERT_TRUE(set_of(out.emissive_texture) == (prep::UvSet{ 0, "UVMap" }));
    ASSERT_TRUE(set_of(out.metallic_texture) == (prep::UvSet{ 1, "" }));
    ASSERT_TRUE(result.uv_reads[0].empty());
    ASSERT_TRUE(result.uv_reads[2].empty());
}

namespace
{
    // A primitive that draws with `material` and, under each scene variant, with one of `variants`.
    scene::Primitive switching(uint32_t material, const std::vector<uint32_t> &variants)
    {
        scene::Primitive p;
        p.material = material;
        for (uint32_t i = 0; i < variants.size(); ++i)
        {
            p.variants.push_back({ variants[i], { i } });
        }
        return p;
    }
} // namespace

// Materials that one primitive can draw with, directly or through other primitives, give a UV set one
// number, in core slots and in layers. Others number their own sets from 0.
TEST(prep_materials, linked_materials_share_uv_numbers)
{
    scene::Scene s;
    const uint32_t tex = add_texture(s, add_image(s, grey_image({ 128 })));
    const auto reading = [tex](uint32_t color, uint32_t occlusion)
    {
        scene::Material m;
        m.base_color_texture = ref(tex, color);
        m.occlusion_texture = ref(tex, occlusion);
        return m;
    };
    scene::Material coat;
    coat.clearcoat = scene::Clearcoat{ .factor = 1.0f, .texture = ref(tex, 1) };
    scene::Material by_name = reading(2, 0);
    by_name.base_color_texture.uv_set_name = "UVMap";
    s.materials = { reading(0, 1), reading(1, 0), coat,          reading(1, 1), by_name,
                    reading(3, 1), reading(1, 0), reading(0, 1), reading(2, 2), reading(1, 0) };
    s.variants = { "a", "b" };
    s.meshes.resize(2);
    // 1 links to 4 only through 2, and 5 and 6 only as variants of a primitive without a material.
    s.meshes[0].primitives = { switching(0, { 1, 2 }), switching(4, { 2, scene::NONE }) };
    s.meshes[1].primitives = { switching(scene::NONE, { 5, 6 }), switching(3, {}) };
    // 9 links to 7 first and then to 8, which must not take it from 7.
    s.meshes[1].primitives.push_back(switching(7, { 9 }));
    s.meshes[1].primitives.push_back(switching(8, { 9 }));

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const auto numbers = [&result](size_t i)
    {
        const prep::Material &m = result.materials[i + 1];
        return std::pair{ m.base_color_texture.uv_set, m.occlusion_texture.uv_set };
    };
    using Pair = std::pair<uint32_t, uint32_t>;
    ASSERT_TRUE(numbers(0) == (Pair{ 0, 1 }));
    ASSERT_TRUE(numbers(1) == (Pair{ 1, 0 }));
    ASSERT_EQ(block_of<prep::ClearcoatParams>(result, 3, prep::Layer::Clearcoat).factor_texture.uv_set, 1u);
    ASSERT_TRUE(numbers(4) == (Pair{ 2, 0 }));
    ASSERT_TRUE(numbers(3) == (Pair{ 0, 0 }));
    ASSERT_TRUE(numbers(5) == (Pair{ 0, 1 }));
    ASSERT_TRUE(numbers(6) == (Pair{ 1, 2 }));
    ASSERT_TRUE(numbers(7) == (Pair{ 0, 1 }));
    ASSERT_TRUE(numbers(8) == (Pair{ 2, 2 }));
    ASSERT_TRUE(numbers(9) == (Pair{ 1, 0 }));

    // Only what the material itself reads, in the order its slots do.
    ASSERT_EQ(result.uv_reads[3].size(), size_t{ 1 });
    ASSERT_EQ(result.uv_reads[3][0].entry, 1u);
    ASSERT_TRUE(result.uv_reads[3][0].set == (prep::UvSet{ 1, "" }));
    ASSERT_EQ(result.uv_reads[5].size(), size_t{ 2 });
    ASSERT_EQ(result.uv_reads[5][0].entry, 2u);
    ASSERT_TRUE(result.uv_reads[5][0].set == (prep::UvSet{ 2, "UVMap" }));
    ASSERT_EQ(result.uv_reads[5][1].entry, 0u);
    expect_notes(result, {});
}

// Past the limit a texture is left out as if it had not decoded: nothing prepares it, and a value it
// would have replaced stays. Sets already numbered still work.
TEST(prep_materials, linked_materials_past_the_uv_limit)
{
    scene::Scene s;
    const uint32_t image = add_image(s, grey_image({ 128 }));
    const uint32_t tex = add_texture(s, image);
    const uint32_t other = add_texture(s, add_image(s, grey_image({ 64 })));
    std::vector<uint32_t> variants;
    for (uint32_t i = 0; i < prep::MAX_UV_SETS; ++i)
    {
        s.materials.push_back(named("fits"));
        s.materials.back().base_color_texture = ref(tex, i);
        s.variants.emplace_back("v");
        variants.push_back(i);
    }
    scene::Phong phong = exponent(200.0f);
    phong.diffuse_texture = ref(tex, prep::MAX_UV_SETS - 1);
    phong.shininess_texture = ref(other, prep::MAX_UV_SETS);
    s.materials.push_back(phong_material("over", phong));
    s.meshes.resize(1);
    s.meshes[0].primitives = { switching(static_cast<uint32_t>(prep::MAX_UV_SETS), variants) };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    for (uint32_t i = 0; i < prep::MAX_UV_SETS; ++i)
    {
        ASSERT_TRUE(result.materials[i + 1].base_color_texture.present());
        ASSERT_EQ(result.materials[i + 1].base_color_texture.uv_set, i);
    }
    const prep::Material &over = result.materials.back();
    ASSERT_EQ(over.base_color_texture.uv_set, static_cast<uint32_t>(prep::MAX_UV_SETS - 1));
    ASSERT_FALSE(over.roughness_texture.present());
    ASSERT_EQ(over.roughness, prep::phong_roughness(200.0f));
    ASSERT_EQ(result.textures.size(), size_t{ 1 });
    ASSERT_EQ(result.textures[0].image, image);
    expect_notes(result, { "material 'over': reads a UV set past the limit of 16, a texture is left out" });
}

TEST(prep_materials, uv_transform_on_sample_points)
{
    scene::Scene s = obj_scene();
    const uint32_t tex = add_texture(s, add_image(s, alpha_image({ 255 })));
    scene::UvTransform t;
    t.offset = { 0.1f, 0.2f };
    t.rotation = 0.3f;
    t.scale = { 2.0f, 0.5f };
    scene::Material m;
    m.base_color_texture = ref(tex);
    m.base_color_texture.transform = t;
    s.materials = { m };
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const std::array<float, 6> &k = result.materials[1].base_color_texture.transform;

    const vec2 points[] = { { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 0.0f, 1.0f }, { 0.25f, 0.75f }, { -1.5f, 2.0f } };
    for (const vec2 p : points)
    {
        // KHR_texture_transform on the top-left form, then back to v-up.
        const float w = 1.0f - p.y;
        const float c = std::cos(t.rotation);
        const float sn = std::sin(t.rotation);
        const float u2 = t.offset.x + (t.scale.x * c * p.x) + (t.scale.y * sn * w);
        const float w2 = t.offset.y - (t.scale.x * sn * p.x) + (t.scale.y * c * w);
        ASSERT_NEAR((k[0] * p.x) + (k[1] * p.y) + k[2], u2, 1e-6);
        ASSERT_NEAR((k[3] * p.x) + (k[4] * p.y) + k[5], 1.0f - w2, 1e-6);
    }
    // No transform is the identity.
    scene::Scene plain = obj_scene();
    add_texture(plain, add_image(plain, alpha_image({ 255 })));
    scene::Material n;
    n.base_color_texture = ref(0);
    plain.materials = { n };
    const std::array<float, 6> identity = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
    ASSERT_TRUE(prep::prepare_materials(plain, nullptr).materials[1].base_color_texture.transform == identity);
}

TEST(prep_materials, clamps_and_replaces_non_finite_values)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    scene::Scene s;
    s.source.format = "glTF";
    scene::Material wild = named("wild");
    wild.base_color = { 1.5f, -0.2f, nan, 1.0f };
    wild.metallic = inf;
    wild.roughness = -1.0f;
    wild.emissive = { -1.0f, 2.0f, 0.0f };
    wild.emissive_strength = 2.0f;
    wild.ior = 0.5f;
    wild.alpha_mode = scene::AlphaMode::Mask;
    wild.alpha_cutoff = 2.0f;
    scene::Material low = named("low");
    low.roughness = 0.01f;
    low.metallic = nan;
    low.ior = 4.0f;
    low.alpha_mode = scene::AlphaMode::Opaque;
    s.materials = { wild, low };

    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    const prep::Material &w = result.materials[1];
    ASSERT_NEAR(w.base_color.x, 1.0, 0.0);
    ASSERT_NEAR(w.base_color.y, 0.0, 0.0);
    ASSERT_NEAR(w.base_color.z, 1.0, 0.0);
    ASSERT_NEAR(w.metallic, 1.0, 0.0);
    ASSERT_NEAR(w.roughness, 0.0, 0.0);
    ASSERT_NEAR(w.emissive.x, 0.0, 0.0);
    ASSERT_NEAR(w.emissive.y, 4.0, 0.0);
    ASSERT_NEAR(w.ior, 1.0, 0.0);
    ASSERT_NEAR(w.alpha_cutoff, 1.0, 0.0);
    // The shading clamps roughness to 0.03, not preparation.
    ASSERT_NEAR(result.materials[2].roughness, 0.01, 1e-7);
    ASSERT_NEAR(result.materials[2].metallic, 1.0, 0.0);
    // No upper limit: F0 approaches 1.
    ASSERT_NEAR(result.materials[2].ior, 4.0, 0.0);

    const std::vector<std::string> expected = {
        "material 'wild': base color outside [0, 1], clamped",
        "material 'wild': base color is not finite, default used",
        "materials 'wild', 'low': metallic is not finite, default used",
        "material 'wild': roughness outside [0, 1], clamped",
        "material 'wild': ior below 1, clamped",
        "material 'wild': emissive below 0, clamped",
        "material 'wild': alpha cutoff outside [0, 1], clamped",
    };
    expect_notes(result, expected);
}

TEST(prep_materials, same_result_for_any_pool)
{
    // Large enough for the scan to split into ranges; the one soft texel is in the last row.
    constexpr uint32_t size = 512;
    std::vector<uint8_t> soft(size_t{ size } * size, 255);
    soft.back() = 128;
    std::vector<uint8_t> cutout(size_t{ size } * size, 255);
    for (size_t i = 0; i < cutout.size(); i += 7)
    {
        cutout[i] = 0;
    }
    scene::Scene s = obj_scene();
    const uint32_t soft_tex = add_texture(s, add_image(s, alpha_image(soft, scene::SourceChannels::RGBA, size)));
    const uint32_t cut_tex = add_texture(s, add_image(s, alpha_image(cutout, scene::SourceChannels::RGBA, size)));
    const uint32_t opaque_tex = add_texture(
        s, add_image(s, alpha_image(std::vector<uint8_t>(soft.size(), 255), scene::SourceChannels::RGBA, size))
    );
    for (const uint32_t texture : { soft_tex, cut_tex, opaque_tex })
    {
        scene::Material m;
        m.base_color_texture = ref(texture);
        s.materials.push_back(m);
    }

    const prep::MaterialResult serial = prep::prepare_materials(s, nullptr);
    ASSERT_TRUE(serial.materials[1].alpha_class == prep::AlphaClass::Blend);
    ASSERT_TRUE(serial.materials[2].alpha_class == prep::AlphaClass::Mask);
    ASSERT_TRUE(serial.materials[3].alpha_class == prep::AlphaClass::Opaque);
    for (const size_t threads : { size_t{ 1 }, size_t{ 8 } })
    {
        platform::ThreadPool pool(threads);
        const prep::MaterialResult pooled = prep::prepare_materials(s, &pool);
        ASSERT_EQ(pooled.materials.size(), serial.materials.size());
        for (size_t i = 0; i < serial.materials.size(); ++i)
        {
            ASSERT_TRUE(pooled.materials[i].alpha_class == serial.materials[i].alpha_class);
            ASSERT_NEAR(pooled.materials[i].alpha_cutoff, serial.materials[i].alpha_cutoff, 0.0);
        }
        ASSERT_EQ(pooled.textures.size(), serial.textures.size());
        for (size_t i = 0; i < serial.textures.size(); ++i)
        {
            ASSERT_TRUE(pooled.textures[i].coverage_cutoffs == serial.textures[i].coverage_cutoffs);
        }
        ASSERT_TRUE(pooled.notes == serial.notes);
    }
}

TEST(prep_materials, mtl_fixture)
{
    const scene::Scene s = import_ok("tests/fixtures/bump_dome.obj");
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);
    // Kd 0.8, Ns 32, map_Bump, no Ni and no d.
    const prep::Material m = by_name(result, s, "M");
    ASSERT_NEAR(m.base_color.x, 0.8, 1e-6);
    ASSERT_NEAR(m.base_color.w, 1.0, 0.0);
    ASSERT_NEAR(m.metallic, 0.0, 0.0);
    ASSERT_NEAR(m.roughness, phong_roughness(32.0f), 1e-6);
    ASSERT_NEAR(m.ior, 1.5, 0.0);
    ASSERT_TRUE(m.double_sided);
    ASSERT_TRUE(m.alpha_class == prep::AlphaClass::Opaque);
    ASSERT_TRUE(m.normal_texture.present());
    ASSERT_TRUE(result.textures[m.normal_texture.texture].source == prep::TextureUse::Source::BumpToNormal);
    ASSERT_TRUE(result.notes.empty());
}

namespace
{
    // A triangle with the 3ds Max Classic Phong material and a Physical material with a coat,
    // as the FBX importer tests build them, without textures.
    constexpr const char *kFbxMaterials = R"FBX(; FBX 7.4.0 project file
FBXHeaderExtension:  {
	FBXHeaderVersion: 1003
	FBXVersion: 7400
	Creator: "rasterminal test"
}
Objects:  {
	Geometry: 100, "Geometry::Shape", "Mesh" {
		Vertices: *9 {
			a: 0,0,0,1,0,0,0,1,0
		}
		PolygonVertexIndex: *3 {
			a: 0,1,-3
		}
		GeometryVersion: 124
	}
	Model: 200, "Model::MatNode", "Mesh" {
		Version: 232
	}
	Material: 300, "Material::Classic", "" {
		Version: 102
		ShadingModel: "phong"
		Properties70:  {
			P: "DiffuseColor", "Color", "", "A",1,0,0
			P: "DiffuseFactor", "Number", "", "A",0.5
			P: "SpecularColor", "Color", "", "A",0.25,0.25,0.25
			P: "Shininess", "Number", "", "A",20
			P: "ShininessExponent", "Number", "", "A",20
			P: "EmissiveColor", "Color", "", "A",0,1,0
			P: "EmissiveFactor", "Number", "", "A",3
			P: "TransparencyFactor", "Number", "", "A",0.25
		}
	}
	Material: 301, "Material::Physical", "" {
		Version: 102
		ShadingModel: "unknown"
		Properties70:  {
			P: "3dsMax|ClassIDa", "int", "Integer", "",1030429932
			P: "3dsMax|ClassIDb", "int", "Integer", "",-559038463
			P: "3dsMax|Parameters|base_weight", "Float", "", "A",0.5
			P: "3dsMax|Parameters|base_color", "ColorAndAlpha", "", "A",0.2,0.4,0.6,1
			P: "3dsMax|Parameters|metalness", "Float", "", "A",0.8
			P: "3dsMax|Parameters|roughness", "Float", "", "A",0.3
			P: "3dsMax|Parameters|coating", "Float", "", "A",0.7
		}
	}
}
Connections:  {
	C: "OO",200,0
	C: "OO",100,200
	C: "OO",300,200
	C: "OO",301,200
}
)FBX";

    // Two Collada Phong effects on one triangle each: one plain, one with transparency and an
    // index of refraction.
    constexpr const char *kColladaMaterials = R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Y_UP</up_axis></asset>
  <library_effects>
    <effect id="fx0"><profile_COMMON><technique sid="common"><phong>
      <diffuse><color>0.2 0.4 0.6 1</color></diffuse>
      <shininess><float>50</float></shininess>
    </phong></technique></profile_COMMON></effect>
    <effect id="fx1"><profile_COMMON><technique sid="common"><phong>
      <diffuse><color>0.5 0.5 0.5 1</color></diffuse>
      <shininess><float>0</float></shininess>
      <transparent opaque="A_ONE"><color>1 1 1 1</color></transparent>
      <transparency><float>0.5</float></transparency>
      <index_of_refraction><float>1.33</float></index_of_refraction>
    </phong></technique></profile_COMMON></effect>
  </library_effects>
  <library_materials>
    <material id="mat0" name="Plain"><instance_effect url="#fx0"/></material>
    <material id="mat1" name="Glassy"><instance_effect url="#fx1"/></material>
  </library_materials>
  <library_geometries>
    <geometry id="shape" name="Shape"><mesh>
      <source id="pos"><float_array id="pos-array" count="9">0 0 0 1 0 0 0 1 0</float_array>
        <technique_common><accessor source="#pos-array" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
      </source>
      <vertices id="vtx"><input semantic="POSITION" source="#pos"/></vertices>
      <triangles material="mat0" count="1"><input semantic="VERTEX" source="#vtx" offset="0"/><p>0 1 2</p></triangles>
      <triangles material="mat1" count="1"><input semantic="VERTEX" source="#vtx" offset="0"/><p>0 2 1</p></triangles>
    </mesh></geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="scene" name="Scene">
      <node id="node" name="Node"><instance_geometry url="#shape"><bind_material><technique_common>
        <instance_material symbol="mat0" target="#mat0"/>
        <instance_material symbol="mat1" target="#mat1"/>
      </technique_common></bind_material></instance_geometry></node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
)";
} // namespace

TEST(prep_materials, fbx_fixture)
{
    const TempModel file("materials.fbx", kFbxMaterials);
    const scene::Scene s = import_ok(file.path());
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);

    const prep::Material classic = by_name(result, s, "Classic");
    ASSERT_NEAR(classic.base_color.x, 0.5, 1e-6);
    ASSERT_NEAR(classic.base_color.y, 0.0, 1e-6);
    ASSERT_NEAR(classic.base_color.w, 0.75, 1e-6);
    ASSERT_TRUE(classic.alpha_class == prep::AlphaClass::Blend);
    ASSERT_NEAR(classic.roughness, phong_roughness(20.0f), 1e-6);
    ASSERT_NEAR(classic.metallic, 0.0, 0.0);
    ASSERT_NEAR(classic.emissive.y, 3.0, 1e-6);
    ASSERT_NEAR(classic.ior, 1.5, 0.0);

    const prep::Material physical = by_name(result, s, "Physical");
    ASSERT_NEAR(physical.metallic, 0.8, 1e-6);
    ASSERT_NEAR(physical.roughness, 0.3, 1e-6);
    ASSERT_TRUE(physical.alpha_class == prep::AlphaClass::Opaque);
    const auto coat = prep::layer_params<prep::ClearcoatParams>(physical, result.layer_table, prep::Layer::Clearcoat);
    ASSERT_NEAR(coat.factor, 0.7, 1e-6);
}

TEST(prep_materials, collada_fixture)
{
    const TempModel file("materials.dae", kColladaMaterials);
    const scene::Scene s = import_ok(file.path());
    const prep::MaterialResult result = prep::prepare_materials(s, nullptr);

    const prep::Material plain = by_name(result, s, "Plain");
    ASSERT_NEAR(plain.base_color.x, 0.2, 1e-6);
    ASSERT_NEAR(plain.base_color.y, 0.4, 1e-6);
    ASSERT_NEAR(plain.base_color.z, 0.6, 1e-6);
    ASSERT_NEAR(plain.roughness, phong_roughness(50.0f), 1e-6);
    ASSERT_NEAR(plain.metallic, 0.0, 0.0);
    ASSERT_TRUE(plain.alpha_class == prep::AlphaClass::Opaque);
    // Assimp's Collada importer always states sidedness: single unless the effect says double.
    ASSERT_FALSE(plain.double_sided);

    const prep::Material glassy = by_name(result, s, "Glassy");
    ASSERT_NEAR(glassy.roughness, 1.0, 1e-7);
    ASSERT_NEAR(glassy.ior, 1.33, 1e-6);
    ASSERT_NEAR(glassy.base_color.w, 0.5, 1e-6);
    ASSERT_TRUE(glassy.alpha_class == prep::AlphaClass::Blend);
}
