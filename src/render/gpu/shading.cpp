#include "src/render/gpu/shading.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/gpu/visibility.h"
#include "src/scene/scene.h"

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
        };
        static_assert(sizeof(ShadeFrame) == 304);

        // shade.slang's Light. Ranges are 0 for unbounded lights, which the shared range window
        // reads as no window.
        struct LightRecord
        {
            float4 radiance{};
            float4 position{};              // w: range
            float4 direction{};             // the way the light travels; w: cosine of the outer cone
            float4 attenuation{};           // constant, linear, quadratic; w: cosine of the inner cone
            std::array<uint32_t, 4> kind{}; // frame::LightType, scene::LightDecay, has attenuation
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
                               light.has_attenuation ? 1U : 0U, 0U } };
        }
    } // namespace

    Shading::Shading(Device &device) : m_device(&device)
    {
        m_pipeline = pipeline_for(ShadeFeatures{});
        m_frame =
            m_device->create_buffer({ .size = sizeof(ShadeFrame), .usage = { .storage = true }, .name = "shade frame" }
            );
        m_device->bind_storage_buffer(SHADE_FRAME_BINDING, m_frame);
        reserve(m_draws, m_draw_capacity, FIRST_CAPACITY * 16, "shade draws");
        reserve(m_instance_draws, m_instance_draw_capacity, FIRST_CAPACITY * 4, "instance draws");
        reserve(m_lights, m_light_capacity, FIRST_CAPACITY * sizeof(LightRecord), "lights");
    }

    Shading::~Shading()
    {
        for (const BufferHandle buffer : { m_frame, m_draws, m_instance_draws, m_lights })
        {
            m_device->destroy(buffer);
        }
        m_device->destroy(m_radiance);
    }

    PipelineHandle Shading::pipeline_for(const ShadeFeatures &features)
    {
        const auto found = std::ranges::find(m_variants, features, &std::pair<ShadeFeatures, PipelineHandle>::first);
        if (found != m_variants.end())
        {
            return found->second;
        }
        // The constant_id values of shade.slang's SCENE_ constants.
        const std::array<SpecConstant, 5> constants = { {
            { .id = 0, .value = features.unlit ? 1U : 0U },
            { .id = 1, .value = features.specular_glossiness ? 1U : 0U },
            { .id = 2, .value = features.normal_maps ? 1U : 0U },
            { .id = 3, .value = features.occlusion ? 1U : 0U },
            { .id = 4, .value = features.layers },
        } };
        const PipelineHandle made = m_device->create_pipeline(ComputePipelineDesc{
            .shader = shader(shaders::shade), .constants = constants, .name = "shade" });
        m_variants.emplace_back(features, made);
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
        m_pipeline = pipeline_for(materials.features());

        // TODO(4.2a, 4.3a, 5.4a): masked and blended triangles, points and lines; the table lists
        // every draw so the index in it is the frame's draw index.
        m_draw_records.clear();
        m_instance_draw_list.assign(frame.instances.size(), 0);
        bool shades = false;
        for (size_t d = 0; d < frame.draws.size(); ++d)
        {
            const frame::Draw &draw = frame.draws[d];
            std::array<uint32_t, 4> record = { SceneGeometry::NONE, draw.material, 0, 0 };
            if (draw.draw_class == frame::DrawClass::Opaque && draw.instance_count > 0)
            {
                if (draw.material >= materials.count())
                {
                    throw std::invalid_argument("a draw names a material the scene does not have");
                }
                record[0] = geometry.record_index(draw.mesh, draw.primitive);
                std::fill_n(
                    m_instance_draw_list.begin() + static_cast<ptrdiff_t>(draw.first_instance), draw.instance_count,
                    static_cast<uint32_t>(d)
                );
                shades = true;
            }
            m_draw_records.push_back(record);
        }

        const uint32_t chosen = frame.look.environment;
        const UploadedEnvironment &env = inputs.environments->at(chosen);
        const bool has_table = inputs.environments->brdf_table().index != 0;
        if (shades && env.specular.index != 0 && !has_table)
        {
            throw std::invalid_argument("the scene has image-based light but no BRDF table");
        }
        const bool image_light = env.specular.index != 0 && has_table;

        ShadeFrame values;
        const mat4 clip = view.projection * view.view;
        for (size_t r = 0; r < 3; ++r)
        {
            const size_t row = r == 2 ? 3 : r; // x, y, then w
            values.clip.at(r) = { clip.m[0][row], clip.m[1][row], clip.m[2][row], clip.m[3][row] };
        }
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
        m_device->write_buffer(m_frame, 0, std::as_bytes(std::span(&values, 1)));

        std::vector<LightRecord> lights;
        lights.reserve(frame.lights.size());
        std::ranges::transform(frame.lights, std::back_inserter(lights), record_of);
        reserve(m_lights, m_light_capacity, std::span(lights).size_bytes(), "lights");
        m_device->write_buffer(m_lights, 0, std::as_bytes(std::span(lights)));
        reserve(m_draws, m_draw_capacity, std::span(m_draw_records).size_bytes(), "shade draws");
        m_device->write_buffer(m_draws, 0, std::as_bytes(std::span(m_draw_records)));
        reserve(
            m_instance_draws, m_instance_draw_capacity, std::span(m_instance_draw_list).size_bytes(), "instance draws"
        );
        m_device->write_buffer(m_instance_draws, 0, std::as_bytes(std::span(m_instance_draw_list)));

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
            { DRAWS_BINDING, m_draws.index },
            { INSTANCE_DRAWS_BINDING, m_instance_draws.index },
            { LIGHTS_BINDING, m_lights.index },
        } };
        m_accesses = { { .texture = inputs.ids, .usage = Usage::StorageRead },
                       { .texture = m_radiance, .usage = Usage::StorageWrite },
                       { .buffer = m_frame, .usage = Usage::StorageRead },
                       { .buffer = inputs.instances, .usage = Usage::StorageRead } };
        // Before the first upload the scene buffers do not exist; no pixel reads them then.
        for (const std::array<uint32_t, 2> &binding : buffers)
        {
            if (binding[1] != 0)
            {
                m_device->bind_storage_buffer(binding[0], BufferHandle{ binding[1] });
                m_accesses.push_back({ .buffer = BufferHandle{ binding[1] }, .usage = Usage::StorageRead });
            }
        }
        m_device->bind_storage_buffer(INSTANCES_BINDING, inputs.instances);
        if (image_light)
        {
            m_accesses.push_back({ .texture = env.specular, .usage = Usage::Sampled });
            m_accesses.push_back({ .texture = inputs.environments->brdf_table(), .usage = Usage::Sampled });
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
