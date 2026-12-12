#include "src/render/gpu/shading.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/gpu/shadows.h"
#include "src/render/gpu/visibility.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace render::gpu
{
    namespace
    {
        using float4 = std::array<float, 4>;

        // The per-frame values of shade.slang's Frame.
        struct ShadeFrame
        {
            // Rows x, y and w of projection times view, for camera-relative positions.
            std::array<float4, 3> clip{};
            float4 eye_direction{};              // toward the eye in camera-relative space; w 1 when orthographic
            std::array<float4, 3> environment{}; // rows of the camera-relative to environment rotation
            std::array<float4, 9> irradiance{};  // the environment's radiance SH
            std::array<uint32_t, 4> counts{};    // width, height, lights, image-based light on
            std::array<uint32_t, 4> slots{};     // specular cube and BRDF table slots, texture table size
            float4 scales{};                     // environment intensity
            float4 eye_from_anchor{};
            std::array<float4, 9> ambient{};   // the environment's radiance SH without its derived light
            std::array<uint32_t, 4> shadows{}; // shadow maps, the derived light's map or NONE
        };
        static_assert(sizeof(ShadeFrame) == 480);

        // shade.slang's Light. Ranges are 0 for unbounded lights, which the shared range window
        // reads as no window.
        struct LightRecord
        {
            float4 radiance{};
            float4 position{};    // w: range
            float4 direction{};   // the way the light travels; w: cosine of the outer cone
            float4 attenuation{}; // constant, linear, quadratic; w: cosine of the inner cone
            // frame::LightType, scene::LightDecay, has attenuation, shadow map or NONE
            std::array<uint32_t, 4> kind{};
        };
        static_assert(sizeof(LightRecord) == 80);

        constexpr uint32_t GROUP_SIZE = 8; // shade.slang's numthreads per axis
        constexpr uint64_t FIRST_CAPACITY = 64;

        template <size_t N> Shader shader(const uint32_t (&words)[N])
        {
            return { std::as_bytes(std::span(words)), "main" };
        }

        float4 padded(const vec3 &v, float w = 0.0f)
        {
            return { v.x, v.y, v.z, w };
        }

        LightRecord record_of(const frame::Light &light)
        {
            const float range = std::isfinite(light.range) && light.range > 0.0f ? light.range : 0.0f;
            const bool spot = light.type == frame::LightType::Spot;
            const bool aimed = spot || light.type == frame::LightType::Directional;
            return { .radiance = padded(light.radiance),
                     .position = padded(light.position, range),
                     .direction = padded(
                         aimed ? normalize(light.direction) : light.direction, spot ? std::cos(light.outer_cone) : 0.0f
                     ),
                     .attenuation = padded(light.attenuation, spot ? std::cos(light.inner_cone) : 0.0f),
                     .kind = { static_cast<uint32_t>(light.type), static_cast<uint32_t>(light.decay),
                               light.has_attenuation ? 1U : 0U, light.shadow_map } };
        }
    } // namespace

    std::array<SpecConstant, 7> shade_constants(const ShadeVariant &variant)
    {
        // The constant_id values of shade.slang's SCENE_ and FRAME_ constants.
        const ShadeFeatures &features = variant.features;
        return { {
            { .id = 0, .value = features.unlit ? 1U : 0U },
            { .id = 1, .value = features.specular_glossiness ? 1U : 0U },
            { .id = 2, .value = features.normal_maps ? 1U : 0U },
            { .id = 3, .value = features.occlusion ? 1U : 0U },
            { .id = 4, .value = features.layers },
            { .id = 5, .value = variant.shadows ? 1U : 0U },
            { .id = 6, .value = variant.ground ? 1U : 0U },
        } };
    }

    Shading::Shading(Device &device) : m_device(&device)
    {
        m_pipeline = pipeline_for(ShadeVariant{});
        m_frame =
            m_device->create_buffer({ .size = sizeof(ShadeFrame), .usage = { .storage = true }, .name = "shade frame" }
            );
        m_device->bind_storage_buffer(SHADE_FRAME_BINDING, m_frame);
        reserve(m_lights, m_light_capacity, FIRST_CAPACITY * sizeof(LightRecord), "lights");
    }

    Shading::~Shading()
    {
        for (const BufferHandle buffer : { m_frame, m_lights })
        {
            m_device->destroy(buffer);
        }
        m_device->destroy(m_radiance);
    }

    PipelineHandle Shading::pipeline_for(const ShadeVariant &variant)
    {
        const auto found = std::ranges::find(m_variants, variant, &std::pair<ShadeVariant, PipelineHandle>::first);
        if (found != m_variants.end())
        {
            return found->second;
        }
        const std::array<SpecConstant, 7> shared = shade_constants(variant);
        std::array<SpecConstant, 8> constants{};
        std::ranges::copy(shared, constants.begin());
        constants.back() = { .id = 7, .value = variant.ao ? 1U : 0U }; // shade.slang's FRAME_AO
        const PipelineHandle made = m_device->create_pipeline(ComputePipelineDesc{
            .shader = shader(shaders::shade), .constants = constants, .name = "shade" });
        m_variants.emplace_back(variant, made);
        return made;
    }

    // Grows by doubling, so counts that creep up do not recreate every frame.
    void Shading::reserve(BufferHandle &buffer, uint64_t &capacity, uint64_t size, const char *name)
    {
        if (size <= capacity)
        {
            return;
        }
        const uint64_t grown = std::max(size, capacity * 2);
        m_device->destroy(buffer);
        buffer = {};
        capacity = 0;
        buffer = m_device->create_buffer({ .size = grown, .usage = { .storage = true }, .name = name });
        capacity = grown;
    }

    void Shading::grow(uint32_t width, uint32_t height)
    {
        if (width <= m_capacity_width && height <= m_capacity_height)
        {
            return;
        }
        const uint32_t new_width = std::max(width, m_capacity_width);
        const uint32_t new_height = std::max(height, m_capacity_height);
        m_device->destroy(m_radiance);
        m_radiance = {};
        m_capacity_width = 0;
        m_capacity_height = 0;
        m_radiance = m_device->create_texture({ .format = Format::RGBA16Float,
                                                .width = new_width,
                                                .height = new_height,
                                                .usage = { .storage = true },
                                                .name = "radiance" });
        m_capacity_width = new_width;
        m_capacity_height = new_height;
        m_device->bind_storage_image(RADIANCE_BINDING, m_radiance, 0);
    }

    void Shading::prepare(const frame::FrameDesc &frame, const ShadingInputs &inputs)
    {
        const frame::View &view = frame.view;
        m_width = view.render_width;
        m_height = view.render_height;
        const SceneGeometry &geometry = *inputs.geometry;
        const SceneMaterials &materials = *inputs.materials;
        const Shadows &shadows = *inputs.shadows;
        const uint32_t maps = shadows.count();
        if (std::ranges::any_of(
                frame.lights, [maps](const frame::Light &light)
                { return light.shadow_map != scene::NONE && light.shadow_map >= maps; }
            ))
        {
            throw std::invalid_argument("a light names a shadow map the frame does not have");
        }
        m_variant = {
            .features = materials.features(), .shadows = maps > 0, .ground = frame.ground.on, .ao = inputs.ao.index != 0
        };
        m_pipeline = pipeline_for(m_variant);

        // TODO(5.4a): points and lines.
        const bool shades = std::ranges::any_of(
            frame.draws,
            [](const frame::Draw &draw)
            {
                return (draw.draw_class == frame::DrawClass::Opaque || draw.draw_class == frame::DrawClass::Mask ||
                        draw.draw_class == frame::DrawClass::Blend) &&
                       draw.instance_count > 0;
            }
        );

        const uint32_t chosen = frame.look.environment;
        const UploadedEnvironment &env = inputs.environments->at(chosen);
        const bool has_table = inputs.environments->brdf_table().index != 0;
        if (shades && env.specular.index != 0 && !has_table)
        {
            throw std::invalid_argument("the scene has image-based light but no BRDF table");
        }
        const bool image_light = env.specular.index != 0 && has_table;

        ShadeFrame values;
        values.clip = clip_rows(view);
        const bool orthographic = view.projection_kind == scene::Projection::Orthographic;
        const mat4 &inverse_view = view.inverse_view;
        values.eye_direction = padded(
            normalize(vec3{ inverse_view.m[2][0], inverse_view.m[2][1], inverse_view.m[2][2] }),
            orthographic ? 1.0f : 0.0f
        );
        // The environment's rotation is environment to world, so its transpose goes back.
        const mat4 &rotation = frame.environment_rotation;
        for (size_t r = 0; r < 3; ++r)
        {
            values.environment.at(r) = { rotation.m[r][0], rotation.m[r][1], rotation.m[r][2], 0.0f };
        }
        for (size_t k = 0; k < env.irradiance.size(); ++k)
        {
            values.irradiance.at(k) = padded(env.irradiance.at(k));
        }
        values.counts = { m_width, m_height, static_cast<uint32_t>(frame.lights.size()), image_light ? 1U : 0U };
        values.slots = { Environments::specular_slot(chosen), BRDF_SLOT, materials.texture_count(), 0 };
        values.scales = { frame.look.environment_intensity * env.intensity, 0.0f, 0.0f, 0.0f };
        values.eye_from_anchor = padded(frame.eye_from_anchor);
        for (size_t k = 0; k < env.ambient.size(); ++k)
        {
            values.ambient.at(k) = padded(env.ambient.at(k));
        }
        // The derived light's map is the frame's last (frame::FrameDesc::shadow_maps).
        values.shadows = { maps, frame.derived_light && maps > 0 ? maps - 1 : scene::NONE, 0, 0 };
        m_device->write_buffer(m_frame, 0, std::as_bytes(std::span(&values, 1)));

        std::vector<LightRecord> lights;
        lights.reserve(frame.lights.size());
        std::ranges::transform(frame.lights, std::back_inserter(lights), record_of);
        reserve(m_lights, m_light_capacity, std::span(lights).size_bytes(), "lights");
        m_device->write_buffer(m_lights, 0, std::as_bytes(std::span(lights)));

        const std::array<std::array<uint32_t, 2>, 14> buffers = { {
            { POSITIONS_BINDING, geometry.positions().index },
            { INDICES_BINDING, geometry.indices().index },
            { NORMALS_BINDING, geometry.normals().index },
            { TANGENTS_BINDING, geometry.tangents().index },
            { COLORS_BINDING, geometry.colors().index },
            { UVS_BINDING, geometry.uvs().index },
            { PRIMITIVES_BINDING, geometry.records().index },
            { UV_SETS_BINDING, geometry.uv_sets().index },
            { MATERIALS_BINDING, materials.records().index },
            { TEXTURE_TABLE_BINDING, materials.texture_table().index },
            { LAYER_TABLE_BINDING, materials.layer_table().index },
            { DRAWS_BINDING, inputs.draws.index },
            { INSTANCE_DRAWS_BINDING, inputs.instance_draws.index },
            { LIGHTS_BINDING, m_lights.index },
        } };
        m_reads = { { .buffer = m_frame, .usage = Usage::StorageRead },
                    { .buffer = inputs.instances, .usage = Usage::StorageRead } };
        // Before the first upload the scene buffers do not exist; no pixel reads them then.
        for (const std::array<uint32_t, 2> &binding : buffers)
        {
            if (binding[1] != 0)
            {
                m_device->bind_storage_buffer(binding[0], BufferHandle{ binding[1] });
                m_reads.push_back({ .buffer = BufferHandle{ binding[1] }, .usage = Usage::StorageRead });
            }
        }
        m_device->bind_storage_buffer(INSTANCES_BINDING, inputs.instances);
        if (maps > 0)
        {
            m_reads.insert(m_reads.end(), shadows.reads().begin(), shadows.reads().end());
        }
        if (image_light)
        {
            m_reads.push_back({ .texture = env.specular, .usage = Usage::Sampled });
            m_reads.push_back({ .texture = inputs.environments->brdf_table(), .usage = Usage::Sampled });
        }
        m_accesses = { { .texture = inputs.ids, .usage = Usage::StorageRead },
                       { .texture = m_radiance, .usage = Usage::StorageWrite } };
        m_accesses.insert(m_accesses.end(), m_reads.begin(), m_reads.end());
        if (frame.ground.on)
        {
            m_accesses.push_back({ .buffer = inputs.ground, .usage = Usage::StorageRead });
        }
        if (m_variant.ao)
        {
            m_accesses.push_back({ .texture = inputs.ao, .usage = Usage::StorageRead });
        }
    }

    Pass Shading::pass() const
    {
        return Pass{ .name = "shade",
                     .accesses = m_accesses,
                     .record = [pipeline = m_pipeline, width = m_width, height = m_height](Commands &c)
                     {
                         c.bind(pipeline);
                         c.dispatch((width + GROUP_SIZE - 1) / GROUP_SIZE, (height + GROUP_SIZE - 1) / GROUP_SIZE, 1);
                     } };
    }
} // namespace render::gpu
