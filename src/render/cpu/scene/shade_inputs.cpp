#include "src/render/cpu/scene/shade_inputs.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/environment.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/background.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/scene/programs.h"
#include "src/render/cpu/scene/streams.h"
#include "src/render/styles.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace render::cpu
{
    namespace
    {
        constexpr size_t RGB = 3;
        // Bordered texels per pool range when a specular level converts.
        constexpr size_t CONVERT_GRAIN_TEXELS = 16384;

        uint32_t texel_bytes(prep::TexelFormat format)
        {
            switch (format)
            {
            case prep::TexelFormat::RGBA8:
                return 4;
            case prep::TexelFormat::RGBA16:
            case prep::TexelFormat::RGBA16F:
                return 8;
            case prep::TexelFormat::RGBA32F:
                break;
            }
            return 16;
        }

        void require_float(const prep::PreparedImage &image)
        {
            if (image.format != prep::TexelFormat::RGBA16F && image.format != prep::TexelFormat::RGBA32F)
            {
                throw std::invalid_argument("an environment image is neither RGBA16F nor RGBA32F");
            }
        }

        // Texel i of an RGBA16F or RGBA32F image from byte `offset` on, as linear RGB in `out`.
        void decode_rgb(const prep::PreparedImage &image, size_t offset, size_t i, float *out)
        {
            const uint8_t *texel = image.texels.data() + offset;
            if (image.format == prep::TexelFormat::RGBA16F)
            {
                std::array<uint16_t, 3> half{};
                std::memcpy(half.data(), texel + (i * 8), sizeof(half));
                for (size_t c = 0; c < RGB; ++c)
                {
                    out[c] = prep::half_to_float(half.at(c));
                }
                return;
            }
            std::memcpy(out, texel + (i * 16), RGB * sizeof(float));
        }

        // The kernels sample the background in place: every level lies in the texels, and every texel
        // index fits an int32_t.
        void check_background(const prep::Panorama &background)
        {
            if (background.levels.size() > MAX_TEXTURE_LEVELS ||
                background.texels.size() > size_t{ std::numeric_limits<int32_t>::max() })
            {
                throw std::invalid_argument("an environment background is too large for the CPU backend");
            }
            const auto outside = [&](const prep::Panorama::Level &level)
            {
                return level.width == 0 || level.height == 0 || level.first > background.texels.size() ||
                       uint64_t{ level.width } * level.height > background.texels.size() - level.first;
            };
            if (std::ranges::any_of(background.levels, outside))
            {
                throw std::invalid_argument("an environment background's level lies past its texels");
            }
        }

        size_t cube_levels(const prep::Environment &environment)
        {
            return std::min<size_t>(environment.specular.levels.size(), MAX_TEXTURE_LEVELS);
        }

        // The floats after a cube, which a lane's read of the last texels takes in and drops.
        constexpr size_t CUBE_PADDING = 2;

        // The floats of the bordered specular cube.
        size_t cube_floats(const prep::Environment &environment)
        {
            size_t floats = CUBE_PADDING;
            for (size_t k = 0; k < cube_levels(environment); ++k)
            {
                const size_t stride = size_t{ environment.specular.levels[k].width } + 2;
                floats += stride * stride * 6 * RGB;
            }
            return floats;
        }

        // One specular level, `size` texels square from byte `offset` on, in the layout of
        // prep::add_borders, as RGB floats in `out`. The pool runs rows.
        void convert_level(
            const prep::PreparedImage &image, size_t offset, uint32_t size, float *out, platform::ThreadPool *pool
        )
        {
            const size_t stride = size_t{ size } + 2;
            const auto rows = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t row = begin; row < end; ++row)
                {
                    const auto face = static_cast<uint32_t>(row / stride);
                    const int64_t y = static_cast<int64_t>(row % stride) - 1;
                    for (size_t x = 0; x < stride; ++x)
                    {
                        const prep::FaceTexel t = prep::edge_texel(size, face, static_cast<int64_t>(x) - 1, y);
                        decode_rgb(
                            image, offset, (((size_t{ t.face } * size) + t.y) * size) + t.x,
                            out + (((row * stride) + x) * RGB)
                        );
                    }
                }
            };
            const size_t count = stride * 6;
            if (pool == nullptr)
            {
                rows(0, count, 0);
            }
            else
            {
                pool->parallel_for(count, std::max<size_t>(1, CONVERT_GRAIN_TEXELS / stride), rows);
            }
        }

        // Sets each face corner of a bordered level to the mean of the three texels meeting there:
        // the face's corner texel and the two neighbor faces' corner texels, which the border holds
        // next to it. Every face then holds the same value at the cube corner, and bilinear reads
        // are continuous across it, as the Vulkan specification's "Cube Map Edge Handling" asks.
        void average_corners(float *texels, uint32_t size)
        {
            const size_t stride = size_t{ size } + 2;
            const size_t last = stride - 1;
            const auto at = [&](size_t face, size_t x, size_t y)
            {
                const float *t = texels + (((((face * stride) + y) * stride) + x) * RGB);
                return vec3{ t[0], t[1], t[2] };
            };
            for (size_t face = 0; face < 6; ++face)
            {
                for (const size_t y : { size_t{ 0 }, last })
                {
                    for (const size_t x : { size_t{ 0 }, last })
                    {
                        const size_t inner_x = x == 0 ? 1 : last - 1;
                        const size_t inner_y = y == 0 ? 1 : last - 1;
                        const vec3 sum = at(face, inner_x, inner_y) + at(face, x, inner_y) + at(face, inner_x, y);
                        const vec3 mean = sum * (1.0f / 3.0f);
                        float *t = texels + (((((face * stride) + y) * stride) + x) * RGB);
                        t[0] = mean.x;
                        t[1] = mean.y;
                        t[2] = mean.z;
                    }
                }
            }
        }

        // The kernels sample a texture's prepared image in place (texture/sample.h): every level
        // lies in the texels at a whole texel, an RGBA8 image has its tail, and every word index
        // fits an int32_t.
        void check_in_place(const prep::PreparedImage &image)
        {
            if (image.levels.size() > MAX_TEXTURE_LEVELS ||
                image.texels.size() / 4 > uint64_t{ std::numeric_limits<int32_t>::max() })
            {
                throw std::runtime_error("a texture is too large for the CPU backend");
            }
            const uint64_t per_texel = texel_bytes(image.format);
            uint64_t end = 0;
            for (const prep::MipLevel &level : image.levels)
            {
                if (level.offset % per_texel != 0)
                {
                    throw std::out_of_range("a texture level does not start at a whole texel");
                }
                end = std::max(end, level.offset + (uint64_t{ level.width } * level.height * per_texel));
            }
            if (image.format == prep::TexelFormat::RGBA8)
            {
                end += prep::RGBA8_TAIL_BYTES;
            }
            if (end > image.texels.size())
            {
                throw std::out_of_range("a texture's levels or tail lie past its texels");
            }
        }

        const prep::TextureSlot &core_slot(const prep::Material &material, CoreSlot slot)
        {
            switch (slot)
            {
            case CoreSlot::BaseColor:
                return material.base_color_texture;
            case CoreSlot::Metallic:
                return material.metallic_texture;
            case CoreSlot::Roughness:
                return material.roughness_texture;
            case CoreSlot::Emissive:
                return material.emissive_texture;
            case CoreSlot::Normal:
                return material.normal_texture;
            case CoreSlot::Occlusion:
                return material.occlusion_texture;
            case CoreSlot::Specular:
                return material.specular_texture;
            case CoreSlot::Glossiness:
            case CoreSlot::Count:
                break;
            }
            return material.glossiness_texture;
        }

        // Every texture slot of `material`, by slot_index: the core slots, then its layer blocks'
        // slots, absent where it lacks the layer. Throws std::out_of_range for a layer mask naming
        // a layer that does not exist or blocks that lie past the layer table.
        std::array<prep::TextureSlot, TEXTURE_SLOTS>
        texture_slots(const prep::Material &material, std::span<const uint32_t> table)
        {
            std::array<prep::TextureSlot, TEXTURE_SLOTS> out{};
            for (size_t k = 0; k < CORE_SLOTS; ++k)
            {
                out.at(k) = core_slot(material, static_cast<CoreSlot>(k));
            }
            const uint64_t known = (uint64_t{ 1 } << prep::LAYERS.size()) - 1;
            if ((material.layer_mask & ~known) != 0)
            {
                throw std::out_of_range("a material names a shading layer that does not exist");
            }
            const uint64_t total_words = std::accumulate(
                prep::LAYERS.begin(), prep::LAYERS.end(), uint64_t{ 0 },
                [&material](uint64_t sum, const prep::LayerInfo &info)
                { return sum + (prep::has_layer(material, info.layer) ? info.words : 0); }
            );
            if (material.layer_offset > table.size() || table.size() - material.layer_offset < total_words)
            {
                throw std::out_of_range("a material's layer blocks lie past the layer table");
            }
            const auto set = [&out](LayerSlot slot, const prep::TextureSlot &texture)
            { out.at(slot_index(slot)) = texture; };
            const auto specular = prep::layer_params<prep::SpecularParams>(material, table, prep::Layer::Specular);
            set(LayerSlot::SpecularColor, specular.color_texture);
            set(LayerSlot::SpecularWeight, specular.weight_texture);
            const auto film = prep::layer_params<prep::IridescenceParams>(material, table, prep::Layer::Iridescence);
            set(LayerSlot::Iridescence, film.factor_texture);
            set(LayerSlot::IridescenceThickness, film.thickness_texture);
            const auto anisotropy =
                prep::layer_params<prep::AnisotropyParams>(material, table, prep::Layer::Anisotropy);
            set(LayerSlot::AnisotropyDirection, anisotropy.directed != 0 ? anisotropy.texture : prep::TextureSlot{});
            set(LayerSlot::AnisotropyStrength, anisotropy.texture);
            set(LayerSlot::DiffuseRoughness,
                prep::layer_params<prep::DiffuseRoughnessParams>(material, table, prep::Layer::DiffuseRoughness).texture
            );
            set(LayerSlot::Transmission,
                prep::layer_params<prep::TransmissionParams>(material, table, prep::Layer::Transmission).texture);
            set(LayerSlot::Thickness,
                prep::layer_params<prep::VolumeParams>(material, table, prep::Layer::Volume).thickness_texture);
            const auto through =
                prep::layer_params<prep::DiffuseTransmissionParams>(material, table, prep::Layer::DiffuseTransmission);
            set(LayerSlot::DiffuseTransmissionColor, through.color_texture);
            set(LayerSlot::DiffuseTransmission, through.factor_texture);
            const auto sheen = prep::layer_params<prep::SheenParams>(material, table, prep::Layer::Sheen);
            set(LayerSlot::SheenColor, sheen.color_texture);
            set(LayerSlot::SheenRoughness, sheen.roughness_texture);
            const auto coat = prep::layer_params<prep::ClearcoatParams>(material, table, prep::Layer::Clearcoat);
            set(LayerSlot::Clearcoat, coat.factor_texture);
            set(LayerSlot::ClearcoatRoughness, coat.roughness_texture);
            set(LayerSlot::ClearcoatNormal, coat.normal_texture);
            const auto lightmap = prep::layer_params<prep::LightmapParams>(material, table, prep::Layer::Lightmap);
            // The hook samples the slot unconditionally; prep adds the layer only for a texture.
            if (prep::has_layer(material, prep::Layer::Lightmap) && !lightmap.texture.present())
            {
                throw std::out_of_range("a material's lightmap block names no texture");
            }
            set(LayerSlot::Lightmap, lightmap.texture);
            return out;
        }

        // The slot opacity reads (prep::OpacitySource) with the channel it reads; absent for the
        // factor alone.
        prep::TextureSlot opacity_source(const prep::Material &material)
        {
            switch (material.opacity_source)
            {
            case prep::OpacitySource::Factor:
                break;
            case prep::OpacitySource::ColorAlpha:
            {
                prep::TextureSlot slot = material.base_color_texture;
                slot.channel = static_cast<uint32_t>(prep::Channel::A);
                return slot;
            }
            case prep::OpacitySource::OpacityTexture:
                return material.opacity_texture;
            }
            return {};
        }

        // The texture slots of `material` and then its opacity slot. Throws as texture_slots does, and
        // std::out_of_range for a slot that names a texture, a channel or a UV set out of range.
        MaterialSlots
        material_slots(const prep::Material &material, std::span<const uint32_t> table, size_t texture_count)
        {
            MaterialSlots all{};
            std::ranges::copy(texture_slots(material, table), all.begin());
            all.back() = opacity_source(material);
            for (const prep::TextureSlot &s : all)
            {
                if (!s.present())
                {
                    continue;
                }
                if (s.texture >= texture_count)
                {
                    throw std::out_of_range("a material names a texture the scene does not have");
                }
                if (s.channel > static_cast<uint32_t>(prep::Channel::Luminance))
                {
                    throw std::out_of_range("a material slot names a channel that does not exist");
                }
                if (s.uv_set >= prep::MAX_UV_SETS)
                {
                    throw std::out_of_range("a material slot names a UV set past those a material can read");
                }
            }
            return all;
        }

        void copy3(float out[3], const vec3 &v)
        {
            out[0] = v.x;
            out[1] = v.y;
            out[2] = v.z;
        }

        // Writes what `out` has besides its bindings, from checked `slots` over `textures`.
        void fill_values(
            ShadeMaterial &out,
            const prep::Material &material,
            std::span<const uint32_t> table,
            const MaterialSlots &slots,
            std::span<const ShadeTexture> textures
        )
        {
            auto specular = prep::layer_params<prep::SpecularParams>(material, table, prep::Layer::Specular);
            if (material.specular_glossiness)
            {
                specular.f0 = { material.specular.x, material.specular.y, material.specular.z };
            }
            const auto rough =
                prep::layer_params<prep::DiffuseRoughnessParams>(material, table, prep::Layer::DiffuseRoughness);
            const auto transmission =
                prep::layer_params<prep::TransmissionParams>(material, table, prep::Layer::Transmission);
            const auto volume = prep::layer_params<prep::VolumeParams>(material, table, prep::Layer::Volume);
            const auto split = prep::layer_params<prep::DispersionParams>(material, table, prep::Layer::Dispersion);
            const auto film = prep::layer_params<prep::IridescenceParams>(material, table, prep::Layer::Iridescence);
            const auto anisotropy =
                prep::layer_params<prep::AnisotropyParams>(material, table, prep::Layer::Anisotropy);
            const auto through =
                prep::layer_params<prep::DiffuseTransmissionParams>(material, table, prep::Layer::DiffuseTransmission);
            const auto sheen = prep::layer_params<prep::SheenParams>(material, table, prep::Layer::Sheen);
            const auto coat = prep::layer_params<prep::ClearcoatParams>(material, table, prep::Layer::Clearcoat);
            const auto set = [&out](ValueRow row, const vec3 &xyz, float w)
            {
                float(&values)[4] = out.values.rows[static_cast<size_t>(row)];
                copy3(values, xyz);
                values[3] = w;
            };
            const vec4 &color = material.base_color;
            const std::array<float, 3> &attenuation = volume.attenuation_color;
            set(ValueRow::BaseColorMetallic, { color.x, color.y, color.z }, material.metallic);
            set(ValueRow::EmissiveRoughness, material.emissive, material.roughness);
            set(ValueRow::IorScales, { material.ior, material.normal_texture.scale, material.occlusion_texture.scale },
                color.w);
            set(ValueRow::Specular, { specular.f0[0], specular.f0[1], specular.f0[2] }, specular.weight);
            set(ValueRow::Iridescence, { film.factor, film.ior, film.thickness_min }, film.thickness_max);
            set(ValueRow::Anisotropy, { anisotropy.strength, anisotropy.cosine, anisotropy.sine },
                static_cast<float>(anisotropy.rule));
            set(ValueRow::Attenuation, { attenuation[0], attenuation[1], attenuation[2] }, volume.attenuation_distance);
            set(ValueRow::LayerScalars, { volume.thickness, transmission.factor, split.dispersion }, rough.roughness);
            set(ValueRow::DiffuseTransmission, { through.color[0], through.color[1], through.color[2] },
                through.factor);
            set(ValueRow::Sheen, { sheen.color[0], sheen.color[1], sheen.color[2] }, sheen.roughness);
            set(ValueRow::Clearcoat, { coat.factor, coat.roughness, coat.f0 }, coat.normal_texture.scale);
            set(ValueRow::ClearcoatColor, { coat.color[0], coat.color[1], coat.color[2] }, 0.0f);

            out.opacity = {};
            const prep::TextureSlot &opacity = slots.at(OPACITY_SLOT);
            if (opacity.present())
            {
                out.opacity.texture = &textures[opacity.texture];
                std::ranges::copy(opacity.transform, out.opacity.transform);
                out.opacity.uv_set = opacity.uv_set;
                out.opacity.channel = static_cast<prep::Channel>(opacity.channel);
            }
            out.opacity.factor = color.w;
            out.opacity.cutoff = material.alpha_cutoff;
        }

        // The shading variant of a look. The Wireframe style shades only points and lines, as Unlit
        // does.
        ShadeStyle shade_style(const frame::Look &look)
        {
            switch (look.style)
            {
            case frame::Style::Solid:
                return look.solid_lighting == frame::SolidLighting::Matcap ? ShadeStyle::SolidMatcap
                                                                           : ShadeStyle::SolidStudio;
            case frame::Style::Unlit:
            case frame::Style::Wireframe:
                return ShadeStyle::Unlit;
            case frame::Style::Pbr:
                break;
            }
            return ShadeStyle::Pbr;
        }

        // The Solid albedo of draw-instance `instance` of `frame` with `material`, which is null
        // for an instance no pixel shows.
        vec3 solid_color(
            frame::SolidColor mode, const frame::FrameDesc &frame, const ShadeMaterial *material, size_t instance
        )
        {
            switch (mode)
            {
            case frame::SolidColor::Material:
                if (material != nullptr)
                {
                    const float *color = material->values.rows[static_cast<size_t>(ValueRow::BaseColorMetallic)];
                    return { color[0], color[1], color[2] };
                }
                break;
            case frame::SolidColor::Neutral:
                break;
            case frame::SolidColor::Random:
                return node_color(frame.instance_nodes.at(instance));
            }
            return SOLID_NEUTRAL;
        }

        // Rows per range of the per-instance tables and draws per range of their checks, a few
        // microseconds of work each.
        constexpr size_t INSTANCE_GRAIN = 64;
        constexpr size_t DRAW_GRAIN = 256;

        // Whether the front end draws `draw`: the triangles of opaque, masked and blend draws, which
        // the Wireframe style draws as lines, and points and lines. The front end runs at the same
        // time and reports draws naming instances, meshes or primitives that do not exist; this
        // skips them.
        bool shades_with(
            const frame::Draw &draw,
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            const ShadeScene &shade
        )
        {
            const bool points = draw.draw_class == frame::DrawClass::Points;
            const bool lines = draw.draw_class == frame::DrawClass::Lines;
            const bool drawn = points || lines || draw.draw_class == frame::DrawClass::Opaque ||
                               draw.draw_class == frame::DrawClass::Mask || draw.draw_class == frame::DrawClass::Blend;
            if (!drawn || draw.instance_count == 0 || scene == nullptr ||
                draw.first_instance > frame.instances.size() ||
                draw.instance_count > frame.instances.size() - draw.first_instance ||
                draw.mesh >= scene->meshes.size() || draw.primitive >= scene->meshes[draw.mesh].primitives.size())
            {
                return false;
            }
            const prep::PreparedPrimitive &primitive = scene->meshes[draw.mesh].primitives[draw.primitive];
            const scene::Topology topology =
                points ? scene::Topology::Points : (lines ? scene::Topology::Lines : scene::Topology::Triangles);
            const size_t least = points ? 0 : (lines ? 2 : 3);
            if (primitive.topology != topology || primitive.indices.size() < least || primitive.positions.empty())
            {
                return false;
            }
            if (draw.material >= shade.materials().size())
            {
                throw std::out_of_range("a draw names a material the uploaded scene does not have");
            }
            return true;
        }

        // The power of two that takes the largest element of a 3x3 of these columns to [1, 2), as in
        // cofactors_of (surface.slang).
        float normal_scale(const vec3 &a, const vec3 &b, const vec3 &c) noexcept
        {
            const auto largest_of = [](const vec3 &v)
            { return std::max({ std::abs(v.x), std::abs(v.y), std::abs(v.z) }); };
            const float largest = std::max({ largest_of(a), largest_of(b), largest_of(c) });
            const uint32_t exponent = std::bit_cast<uint32_t>(largest) & 0x7F800000U;
            return std::bit_cast<float>(0x7F000000U - std::min(exponent, 0x7E800000U));
        }

        // Throws as vertex_streams does.
        ShadeInstance shade_instance(
            const frame::FrameDesc &frame,
            const prep::PreparedScene &scene,
            const std::vector<ShadeMaterial> &materials,
            const frame::Draw &draw,
            const frame::InstanceTransform &transform,
            const mat4 &clip_from_camera
        )
        {
            const prep::PreparedPrimitive &primitive = scene.meshes[draw.mesh].primitives[draw.primitive];
            const size_t vertices = primitive.positions.size();
            const VertexStreams streams = vertex_streams(frame, draw, primitive);
            ShadeInstance s;
            s.positions = streams.positions;
            s.normals = streams.normals;
            s.colors = primitive.colors.size() == vertices ? primitive.colors.data() : nullptr;
            s.tangents = streams.tangents;
            s.indices = primitive.indices.data();
            s.material = &materials[draw.material];
            if (draw.draw_class == frame::DrawClass::Points || draw.draw_class == frame::DrawClass::Lines)
            {
                // Edges and the back-face highlight do not apply.
                const bool sphere = draw.point_shape == frame::PointShape::Sphere;
                s.element = draw.draw_class == frame::DrawClass::Lines
                                ? ElementKind::Lines
                                : (sphere ? ElementKind::SpherePoints : ElementKind::CirclePoints);
                s.half = 0.5f * draw.size * static_cast<float>(frame.view.supersample);
            }
            else
            {
                s.edge_masks =
                    primitive.edge_masks.size() == primitive.indices.size() / 3 ? primitive.edge_masks.data() : nullptr;
                s.winding = draw.flip_winding ? -1.0f : 1.0f;
                s.lifted = draw.casters != frame::CasterFaces::Both ? 1.0f : 0.0f;
            }
            for (size_t set = 0; set < std::min(primitive.uvs.size(), prep::MAX_UV_SETS); ++set)
            {
                const std::vector<vec2> &uvs = primitive.uvs[set];
                s.uvs[set] = uvs.size() == vertices ? uvs.data() : nullptr;
            }
            s.checker_uvs = primitive.checker_uv < prep::MAX_UV_SETS ? s.uvs[primitive.checker_uv] : nullptr;
            mat4 local = mat4::identity();
            for (size_t r = 0; r < 3; ++r)
            {
                const vec4 &row = transform.rows.at(r);
                s.rows[r][0] = local.m[0][r] = row.x;
                s.rows[r][1] = local.m[1][r] = row.y;
                s.rows[r][2] = local.m[2][r] = row.z;
                s.rows[r][3] = local.m[3][r] = row.w;
            }
            // The cofactor rows are the cross products of the matrix's columns.
            vec3 a = { s.rows[0][0], s.rows[1][0], s.rows[2][0] };
            vec3 b = { s.rows[0][1], s.rows[1][1], s.rows[2][1] };
            vec3 c = { s.rows[0][2], s.rows[1][2], s.rows[2][2] };
            const float scale = normal_scale(a, b, c);
            a = a * scale;
            b = b * scale;
            c = c * scale;
            const std::array<vec3, 3> cofactor = { cross(b, c), cross(c, a), cross(a, b) };
            s.tangent_scale = dot(a, cofactor[0]) < 0.0f ? -scale : scale;
            for (size_t r = 0; r < 3; ++r)
            {
                const auto component = [r](const vec3 &v) { return r == 0 ? v.x : (r == 1 ? v.y : v.z); };
                s.normal_rows[r][0] = component(cofactor[0]);
                s.normal_rows[r][1] = component(cofactor[1]);
                s.normal_rows[r][2] = component(cofactor[2]);
            }
            const mat4 clip = clip_from_camera * local;
            for (size_t r = 0; r < 4; ++r)
            {
                for (size_t k = 0; k < 4; ++k)
                {
                    s.clip_rows[r][k] = clip.m[k][r];
                }
            }
            return s;
        }

        vec3 unit(const vec3 &v)
        {
            const float n = std::sqrt(dot(v, v));
            return n > 0.0f ? v * (1.0f / n) : v;
        }

        // `map` for the lookup. A directional map's travel is its light's, or `derived_travel` for
        // the derived environment light.
        ShadeShadowMap
        shade_shadow_map(const frame::FrameDesc &frame, const frame::ShadowMap &map, const vec3 &derived_travel)
        {
            if (map.size == 0 || map.size % 32 != 0)
            {
                throw std::invalid_argument("a shadow map's size is not a positive multiple of 32");
            }
            const bool lit = map.light != scene::NONE;
            if (lit && map.light >= frame.lights.size())
            {
                throw std::out_of_range("a shadow map names a light the frame does not have");
            }
            ShadeShadowMap out;
            out.kind = map.kind;
            out.size = static_cast<int32_t>(map.size);
            out.light = map.light;
            out.texel = map.texel;
            out.lift = map.lift;
            const size_t faces = map.kind == frame::ShadowMapKind::Cube ? 6 : 1;
            for (size_t f = 0; f < faces; ++f)
            {
                const mat4 &m = map.view_projection.at(f);
                for (size_t r = 0; r < 4; ++r)
                {
                    for (size_t c = 0; c < 4; ++c)
                    {
                        out.matrix[(16 * f) + (4 * r) + c] = m.m[c][r];
                    }
                }
            }
            if (lit)
            {
                const frame::Light &light = frame.lights[map.light];
                copy3(out.light_anchor, light.position + frame.eye_from_anchor);
                copy3(out.travel, unit(light.direction));
            }
            else
            {
                copy3(out.travel, derived_travel);
            }
            return out;
        }

        // The derived environment light's travel: opposite the environment's light direction turned
        // into the world by `rotation`, as frame fits its map.
        vec3 derived_travel(const prep::Environment &environment, const mat4 &rotation)
        {
            const vec3 &d = environment.light_direction;
            const vec3 world = {
                (rotation.m[0][0] * d.x) + (rotation.m[1][0] * d.y) + (rotation.m[2][0] * d.z),
                (rotation.m[0][1] * d.x) + (rotation.m[1][1] * d.y) + (rotation.m[2][1] * d.z),
                (rotation.m[0][2] * d.x) + (rotation.m[1][2] * d.y) + (rotation.m[2][2] * d.z),
            };
            return unit(world) * -1.0f;
        }
    } // namespace

    uint64_t converted_environment_bytes(const prep::Environment &environment)
    {
        uint64_t floats = 0;
        if (!environment.specular.levels.empty())
        {
            require_float(environment.specular);
            floats += cube_floats(environment);
        }
        check_background(environment.background);
        return floats * sizeof(float);
    }

    ConvertedEnvironment convert_environment(const prep::Environment &environment, platform::ThreadPool *pool)
    {
        ConvertedEnvironment out;
        ShadeEnvironment &view = out.view;
        const prep::PreparedImage &specular = environment.specular;
        if (!specular.levels.empty())
        {
            require_float(specular);
            out.floats = cube_floats(environment);
            // NOLINTNEXTLINE(modernize-make-unique,cppcoreguidelines-owning-memory)
            out.cube.reset(new float[out.floats]);
            size_t first = 0;
            for (size_t k = 0; k < cube_levels(environment); ++k)
            {
                const prep::MipLevel &level = specular.levels[k];
                const size_t stride = size_t{ level.width } + 2;
                convert_level(specular, level.offset, level.width, &out.cube[first], pool);
                average_corners(&out.cube[first], level.width);
                view.cube_size[k] = static_cast<int32_t>(level.width);
                view.cube_first[k] = static_cast<int32_t>(first / RGB);
                first += stride * stride * 6 * RGB;
            }
            std::fill_n(&out.cube[first], CUBE_PADDING, 0.0f);
            view.cube_levels = static_cast<int32_t>(cube_levels(environment));
        }
        const prep::Panorama &background = environment.background;
        check_background(background);
        if (!background.levels.empty())
        {
            // A signed read of the words prep stores unsigned, which the two types may alias.
            const void *texels = background.texels.data();
            view.equirect = static_cast<const int32_t *>(texels);
            view.equirect_levels = static_cast<int32_t>(background.levels.size());
            for (size_t k = 0; k < background.levels.size(); ++k)
            {
                view.equirect_width[k] = static_cast<int32_t>(background.levels[k].width);
                view.equirect_height[k] = static_cast<int32_t>(background.levels[k].height);
                view.equirect_first[k] = static_cast<int32_t>(background.levels[k].first);
            }
        }
        for (size_t i = 0; i < environment.irradiance.size(); ++i)
        {
            copy3(view.sh[i], environment.irradiance.at(i));
            copy3(view.ambient[i], environment.ambient.at(i));
        }
        view.cube = out.cube.get();
        return out;
    }

    void ShadeScene::upload(
        const prep::PreparedScene &scene, uint64_t budget, platform::ThreadPool &pool, platform::Progress &progress
    )
    {
        // Check every index and size the work before allocating any of it.
        std::vector<bool> used(scene.images.size(), false);
        std::vector<MaterialSlots> slots;
        slots.reserve(scene.materials.size());
        for (const prep::Material &material : scene.materials)
        {
            slots.push_back(material_slots(material, scene.layer_table, scene.textures.size()));
            for (const prep::TextureSlot &s : slots.back())
            {
                if (!s.present())
                {
                    continue;
                }
                const prep::Texture &texture = scene.textures[s.texture];
                if (texture.image >= scene.images.size() || texture.sampler >= scene.samplers.size())
                {
                    throw std::out_of_range("a texture names an image or sampler the scene does not have");
                }
                used[texture.image] = true;
            }
        }
        for (uint32_t i = 0; i < used.size(); ++i)
        {
            if (used[i])
            {
                check_in_place(scene.images[i]);
            }
        }
        uint64_t total = std::accumulate(
            scene.environments.begin(), scene.environments.end(), uint64_t{ 0 },
            [](uint64_t sum, const prep::Environment &env) { return sum + converted_environment_bytes(env); }
        );
        const std::shared_ptr<const prep::PreparedImage> &brdf = scene.brdf_table;
        const bool has_table = brdf != nullptr && !brdf->levels.empty();
        const uint32_t table_size = has_table ? brdf->levels[0].width : 0;
        // environment::brdf_lookup reads two entries a row.
        if (table_size == 1)
        {
            throw std::invalid_argument("the BRDF table has a single entry");
        }
        total += uint64_t{ table_size } * table_size * 2 * sizeof(float);
        if (total > budget)
        {
            throw std::runtime_error("the scene's textures and environments do not fit the CPU backend's memory budget"
            );
        }

        m_environments.clear();
        m_environments.resize(scene.environments.size());
        m_brdf.assign(size_t{ table_size } * table_size * 2, 0.0f);
        m_brdf_size = static_cast<int32_t>(table_size);
        // Conversion takes a few milliseconds even on one thread, too short for a progress bar.
        progress.begin("upload", 1);
        const size_t jobs = scene.environments.size() + (has_table ? 1 : 0);
        pool.parallel_for(
            jobs, 1,
            [&](size_t first, size_t end, size_t /*slot*/)
            {
                for (size_t job = first; job < end; ++job)
                {
                    if (job < scene.environments.size())
                    {
                        m_environments[job] = convert_environment(scene.environments[job], &pool);
                    }
                    else
                    {
                        for (size_t i = 0; i < size_t{ table_size } * table_size; ++i)
                        {
                            std::array<float, RGB> entry{};
                            decode_rgb(*brdf, brdf->levels[0].offset, i, entry.data());
                            m_brdf[(i * 2) + 0] = entry[0];
                            m_brdf[(i * 2) + 1] = entry[1];
                        }
                    }
                }
            }
        );

        m_textures.assign(scene.textures.size(), {});
        for (size_t i = 0; i < scene.textures.size(); ++i)
        {
            const prep::Texture &texture = scene.textures[i];
            if (texture.image >= scene.images.size() || !used[texture.image])
            {
                continue;
            }
            const prep::PreparedImage &image = scene.images[texture.image];
            const prep::Sampler &sampler = scene.samplers[texture.sampler];
            ShadeTexture &out = m_textures[i];
            // The kernels gather 4-byte words from the bytes check_in_place accepted. Prep writes
            // them only through uint8_t stores and memcpy, which may alias those reads.
            const void *texels = image.texels.data();
            out.words = static_cast<const int32_t *>(texels);
            out.format = image.format;
            out.sampler = sampler;
            out.sampler.anisotropy = std::max(sampler.anisotropy, 1.0f);
            out.level_count = static_cast<int32_t>(image.levels.size());
            const uint32_t per_texel = texel_bytes(image.format);
            for (size_t k = 0; k < image.levels.size(); ++k)
            {
                const prep::MipLevel &level = image.levels[k];
                out.width[k] = static_cast<int32_t>(level.width);
                out.height[k] = static_cast<int32_t>(level.height);
                out.first_texel[k] = static_cast<int32_t>(level.offset / per_texel);
            }
        }

        std::vector<ShadeMaterial>().swap(m_untextured);
        m_programs = {};
        m_materials.assign(scene.materials.size(), {});
        m_animated.clear();
        m_fresh = true;
        for (const prep::AnimatedMaterial &animated : scene.animated_materials)
        {
            if (animated.material >= scene.materials.size() ||
                (!m_animated.empty() && animated.material <= m_animated.back().material))
            {
                throw std::out_of_range("the animated materials are not materials of the scene in ascending order");
            }
            m_animated.push_back({ .material = animated.material });
        }
        auto animated = m_animated.begin();
        for (uint32_t i = 0; i < scene.materials.size(); ++i)
        {
            const prep::Material &material = scene.materials[i];
            fill_values(m_materials[i], material, scene.layer_table, slots[i], m_textures);
            const bool changes = animated != m_animated.end() && animated->material == i;
            animated += changes ? 1 : 0;
            for (size_t purpose = 0; purpose < PURPOSES; ++purpose)
            {
                MaterialBinding &binding = m_materials[i].binding[purpose];
                const auto p = static_cast<Purpose>(purpose);
                if (changes)
                {
                    binding = m_programs.reserve();
                    m_programs.rebind(binding, material, i, slots[i], m_textures, p);
                }
                else
                {
                    binding = m_programs.bind(material, i, slots[i], m_textures, p);
                }
            }
        }
        m_bytes = total;
        progress.advance();
    }

    void ShadeScene::update(std::span<const frame::MaterialValues> materials)
    {
        if (!std::ranges::equal(materials, m_animated, {}, &frame::MaterialValues::material, &Evaluated::material))
        {
            throw std::out_of_range("a frame has values for other materials than the uploaded scene animates");
        }
        for (size_t i = 0; i < materials.size(); ++i)
        {
            const frame::MaterialValues &m = materials[i];
            if (!m.changed && !m_fresh)
            {
                continue;
            }
            const MaterialSlots slots = material_slots(m.values, m.layers, m_textures.size());
            ShadeMaterial &out = m_materials[m.material];
            fill_values(out, m.values, m.layers, slots, m_textures);
            ShadeMaterial *untextured = m_untextured.empty() ? nullptr : &m_untextured[m.material];
            if (untextured != nullptr)
            {
                untextured->values = out.values;
                untextured->opacity = out.opacity;
                untextured->opacity.texture = nullptr;
            }

            // Most animations move values alone, which leave the programs as they are.
            Evaluated now{ .material = m.material,
                           .traits = prep::draw_traits(m.values),
                           .layer_mask = m.values.layer_mask,
                           .slots = slots };
            for (prep::TextureSlot &slot : now.slots)
            {
                slot.scale = 1.0f;
            }
            if (!m_fresh && now == m_animated[i])
            {
                continue;
            }
            m_animated[i] = now;
            for (size_t purpose = 0; purpose < PURPOSES; ++purpose)
            {
                const MaterialBinding &binding = out.binding[purpose];
                m_programs.rebind(binding, m.values, m.material, slots, m_textures, static_cast<Purpose>(purpose));
                if (untextured != nullptr)
                {
                    m_programs.rebind_without_textures(untextured->binding[purpose], binding);
                }
            }
        }
        m_fresh = false;
    }

    void ShadeScene::build_untextured()
    {
        if (m_untextured.size() == m_materials.size())
        {
            return;
        }
        m_untextured = m_materials;
        auto animated = m_animated.begin();
        for (uint32_t i = 0; i < m_untextured.size(); ++i)
        {
            ShadeMaterial &m = m_untextured[i];
            m.opacity.texture = nullptr;
            const bool changes = animated != m_animated.end() && animated->material == i;
            animated += changes ? 1 : 0;
            for (MaterialBinding &binding : m.binding)
            {
                if (changes)
                {
                    const MaterialBinding place = m_programs.reserve();
                    m_programs.rebind_without_textures(place, binding);
                    binding = place;
                }
                else
                {
                    binding = m_programs.without_textures(binding);
                }
            }
        }
    }

    const ShadeEnvironment *ShadeScene::environment(uint32_t index) const
    {
        return index < m_environments.size() ? &m_environments[index].view : nullptr;
    }

    FrameInputs FrameTables::build(
        const frame::FrameDesc &frame,
        const prep::PreparedScene *scene,
        const ShadeScene &shade,
        const Background &background,
        platform::ThreadPool &pool
    )
    {
        const frame::View &view = frame.view;
        const frame::Look &look = frame.look;
        if (!look.textures && shade.untextured_materials().size() != shade.materials().size())
        {
            throw std::logic_error("a frame with textures off before ShadeScene::build_untextured");
        }
        const std::vector<ShadeMaterial> &materials = look.textures ? shade.materials() : shade.untextured_materials();
        FrameInputs out;
        out.overlay.wire = look.style == frame::Style::Wireframe;
        out.style.shading = shade_style(look);
        out.style.flat_shading = look.flat_shading;
        if (out.overlay.wire)
        {
            out.overlay.on = true;
            copy3(out.overlay.wire_color, look.wire_color);
        }
        else
        {
            out.overlay.inspect = look.inspect;
            out.overlay.highlight = look.back_faces == frame::BackFaces::Highlighted;
            out.overlay.edges = look.edges;
            out.overlay.on = out.overlay.inspect != frame::Inspect::None || out.overlay.highlight || out.overlay.edges;
            copy3(out.overlay.edge_color, look.edge_color);
            out.overlay.edge_half_width = 0.5f * look.line_width * static_cast<float>(view.supersample);
        }
        const bool solid = out.style.shading == ShadeStyle::SolidStudio || out.style.shading == ShadeStyle::SolidMatcap;
        m_draw_shades.resize(frame.draws.size());
        pool.parallel_for(
            frame.draws.size(), DRAW_GRAIN,
            [&](size_t first, size_t end, size_t /*slot*/)
            {
                for (size_t d = first; d < end; ++d)
                {
                    m_draw_shades[d] = shades_with(frame.draws[d], frame, scene, shade) ? 1 : 0;
                }
            }
        );
        bool shades = false;
        uint32_t layer_mask = 0; // of the materials the frame shades
        // The draw each instance shades with; a later draw of the same instance wins.
        m_draw_of.assign(frame.instances.size(), NO_DRAW);
        for (size_t d = 0; d < frame.draws.size(); ++d)
        {
            if (m_draw_shades[d] != 0)
            {
                shades = true;
                const frame::Draw &draw = frame.draws[d];
                const MaterialBinding &lit = materials[draw.material].binding[static_cast<size_t>(Purpose::Lit)];
                layer_mask |= shade.programs().programs()[lit.program].layer_mask;
                const auto first = m_draw_of.begin() + static_cast<ptrdiff_t>(draw.first_instance);
                std::fill(first, first + static_cast<ptrdiff_t>(draw.instance_count), static_cast<uint32_t>(d));
            }
        }

        m_instances.resize(frame.instances.size());
        if (solid)
        {
            m_solid_colors.resize(frame.instances.size() * RGB);
        }
        else
        {
            std::vector<float>().swap(m_solid_colors);
        }
        const mat4 clip_from_camera = view.projection * view.view;
        pool.parallel_for(
            m_instances.size(), INSTANCE_GRAIN,
            [&](size_t first, size_t end, size_t /*slot*/)
            {
                for (size_t i = first; i < end; ++i)
                {
                    const uint32_t d = m_draw_of[i];
                    m_instances[i] = d == NO_DRAW ? ShadeInstance{}
                                                  : shade_instance(
                                                        frame, *scene, materials, frame.draws[d], frame.instances[i],
                                                        clip_from_camera
                                                    );
                    if (solid)
                    {
                        copy3(
                            m_solid_colors.data() + (i * RGB),
                            solid_color(look.solid_color, frame, m_instances[i].material, i)
                        );
                    }
                }
            }
        );
        out.scene.instances = m_instances.data();
        if (solid)
        {
            out.style.solid_colors = m_solid_colors.data();
            out.style.material_colors = look.solid_color == frame::SolidColor::Material;
            const StudioRig rig = studio_rig(view);
            copy3(out.style.rig[0], rig.key);
            copy3(out.style.rig[1], rig.fill);
            copy3(out.style.rig[2], rig.rim);
            copy3(out.style.rig[3], rig.up);
            for (size_t r = 0; r < 3; ++r)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    out.view.rows[r][c] = view.view.m[c][r];
                }
            }
        }

        m_lights.clear();
        for (const frame::Light &light : frame.lights)
        {
            ShadeLight s;
            s.type = light.type;
            copy3(s.radiance, light.radiance);
            copy3(s.position, light.position);
            copy3(s.direction, unit(light.direction));
            s.range = std::isfinite(light.range) && light.range > 0.0f ? light.range : 0.0f;
            s.decay = static_cast<uint32_t>(light.decay);
            s.has_attenuation = light.has_attenuation;
            copy3(s.attenuation, light.attenuation);
            s.cos_inner = std::cos(light.inner_cone);
            s.cos_outer = std::cos(light.outer_cone);
            if (light.shadow_map < frame.shadow_maps.size())
            {
                s.shadow_map = light.shadow_map;
            }
            m_lights.push_back(s);
        }
        out.lights.lights = m_lights.data();
        out.lights.light_count = m_lights.size();

        vec3 travel = { 0.0f, -1.0f, 0.0f };
        const bool derived = frame.derived_light && !frame.shadow_maps.empty() &&
                             frame.shadow_maps.back().light == scene::NONE && scene != nullptr &&
                             look.environment < scene->environments.size();
        if (derived)
        {
            travel = derived_travel(scene->environments[look.environment], frame.environment_rotation);
            out.lights.derived_map = static_cast<uint32_t>(frame.shadow_maps.size() - 1);
        }
        m_shadow_maps.resize(frame.shadow_maps.size());
        std::ranges::transform(
            frame.shadow_maps, m_shadow_maps.begin(),
            [&](const frame::ShadowMap &map) { return shade_shadow_map(frame, map, travel); }
        );
        out.lights.shadow_maps = m_shadow_maps.data();
        out.lights.shadow_map_count = m_shadow_maps.size();
        copy3(out.lights.eye_from_anchor, frame.eye_from_anchor);

        if (scene != nullptr && look.environment < scene->environments.size())
        {
            out.lights.environment = shade.environment(look.environment);
            out.lights.environment_intensity =
                look.environment_intensity * scene->environments[look.environment].intensity;
        }
        const bool specular = out.lights.environment != nullptr && out.lights.environment->cube_levels > 0;
        if (shades && specular && shade.brdf_size() == 0)
        {
            throw std::invalid_argument("the scene has image-based light but no BRDF table");
        }
        out.lights.image_light = specular && shade.brdf_size() > 0;
        // Both kinds of transmission read the table with or without image light.
        constexpr uint32_t table_layers = (1U << static_cast<uint32_t>(prep::Layer::Transmission)) |
                                          (1U << static_cast<uint32_t>(prep::Layer::DiffuseTransmission));
        if (shades && out.style.shading == ShadeStyle::Pbr && out.overlay.inspect == frame::Inspect::None &&
            (layer_mask & table_layers) != 0 && shade.brdf_size() == 0)
        {
            throw std::invalid_argument("the scene has transmission but no BRDF table");
        }
        for (size_t r = 0; r < 3; ++r)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                out.lights.environment_rows[r][c] = frame.environment_rotation.m[r][c];
            }
        }
        out.lights.brdf_table = shade.brdf_table();
        out.lights.brdf_size = shade.brdf_size();
        const ProgramTable &programs = shade.programs();
        out.scene.programs = programs.programs().data();
        out.scene.program_count = programs.programs().size();
        out.scene.group_sizes = programs.sizes().data();
        out.scene.texels = programs.texels().data();
        out.view.orthographic = view.projection_kind == scene::Projection::Orthographic;
        copy3(
            out.view.toward_eye,
            unit({ view.inverse_view.m[2][0], view.inverse_view.m[2][1], view.inverse_view.m[2][2] })
        );
        copy3(
            out.view.right, unit({ view.inverse_view.m[0][0], view.inverse_view.m[0][1], view.inverse_view.m[0][2] })
        );
        copy3(out.view.up, unit({ view.inverse_view.m[1][0], view.inverse_view.m[1][1], view.inverse_view.m[1][2] }));
        // View space's +z is the backward axis, so a unit step toward the eye is projection column 2.
        out.view.toward_eye_z = view.projection.m[2][2];
        out.view.toward_eye_w = view.projection.m[2][3];
        out.view.pixel_world = view.render_width != 0 && view.projection.m[0][0] != 0.0f
                                   ? 2.0f / (static_cast<float>(view.render_width) * view.projection.m[0][0])
                                   : 0.0f;
        out.view.width = view.render_width;
        out.view.height = view.render_height;
        out.view.ndc_x = out.view.width != 0 ? 2.0f / static_cast<float>(out.view.width) : 0.0f;
        out.view.ndc_y = out.view.height != 0 ? 2.0f / static_cast<float>(out.view.height) : 0.0f;
        for (size_t c = 0; c < 4; ++c)
        {
            out.view.clip_rows[0][c] = clip_from_camera.m[c][0];
            out.view.clip_rows[1][c] = clip_from_camera.m[c][1];
            out.view.clip_rows[2][c] = clip_from_camera.m[c][3];
        }
        out.display.background = background;
        out.display.exposure = static_cast<float>(std::exp2(static_cast<double>(look.exposure)));

        // The Wireframe style draws no ground, and the front end bins none.
        if (frame.ground.on && !out.overlay.wire)
        {
            m_ground_corners = ground_corners(frame.ground);
            m_ground = {};
            m_ground.positions = m_ground_corners.data();
            m_ground.indices = GROUND_INDICES.data();
            for (size_t r = 0; r < 3; ++r)
            {
                m_ground.rows[r][r] = 1.0f;
                m_ground.normal_rows[r][r] = 1.0f;
            }
            for (size_t r = 0; r < 4; ++r)
            {
                for (size_t k = 0; k < 4; ++k)
                {
                    m_ground.clip_rows[r][k] = clip_from_camera.m[k][r];
                }
            }
            out.lights.ground = &m_ground;
        }
        return out;
    }
} // namespace render::cpu
