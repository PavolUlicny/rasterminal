#include "src/render/gpu/shading.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/prep/material.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/gpu/shadows.h"
#include "src/render/gpu/visibility.h"
#include "src/render/styles.h"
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
        // The Solid and Unlit styles read transmission's factor alone, for the background's weight.
        constexpr uint32_t TRANSMISSION_LAYER = 1U << static_cast<uint32_t>(prep::Layer::Transmission);
        // The PBR style reads the BRDF table for these with or without image light.
        constexpr uint32_t TABLE_LAYERS =
            TRANSMISSION_LAYER | (1U << static_cast<uint32_t>(prep::Layer::DiffuseTransmission));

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
            std::array<uint32_t, 4> slots{};     // specular cube and BRDF table slots, texture table size, matcap slot
            float4 scales{};                     // environment intensity
            float4 eye_from_anchor{};
            std::array<float4, 9> ambient{};   // the environment's radiance SH without its derived light
            std::array<uint32_t, 4> shadows{}; // shadow maps, the derived light's map or NONE
            std::array<float4, 4> studio{};    // render::StudioRig: key, fill, rim, up
            std::array<float4, 3> view{};      // rows of the camera-relative to view space rotation
            float4 neutral{};                  // render::SOLID_NEUTRAL
            float4 edge{};                     // frame::Look::edge_color, and the line width in render pixels
            float4 clip_depth{};               // row z of projection times view
        };
        static_assert(sizeof(ShadeFrame) == 640);

        // matcap.slang's MatcapPush.
        struct MatcapPush
        {
            float4 key{};
            float4 fill{};
            float4 rim{};
            std::array<uint32_t, 4> size{};
        };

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

        constexpr uint32_t GROUP_SIZE = 8; // shade.slang's and matcap.slang's numthreads per axis
        constexpr uint64_t FIRST_CAPACITY = 64;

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

        bool reads_matcap(const ShadeVariant &variant)
        {
            return variant.style == frame::Style::Solid && variant.solid_lighting == frame::SolidLighting::Matcap;
        }
    } // namespace

    std::array<SpecConstant, SHADE_CONSTANTS> shade_constants(const ShadeVariant &variant)
    {
        // The constant_id values of shade.slang's constants. The opaque pass adds
        // FRAME_AO (7), FRAME_INSPECT, FRAME_EDGES and FRAME_BACK_FACES (12 to 14) and FRAME_IMPOSTORS (15).
        const ShadeFeatures &features = variant.features;
        return { {
            { .id = 0, .value = features.unlit ? 1U : 0U },
            { .id = 1, .value = features.specular_glossiness ? 1U : 0U },
            { .id = 2, .value = features.tangents ? 1U : 0U },
            { .id = 3, .value = features.occlusion ? 1U : 0U },
            { .id = 4, .value = features.layers },
            { .id = 5, .value = variant.shadows ? 1U : 0U },
            { .id = 6, .value = variant.ground ? 1U : 0U },
            { .id = 8, .value = static_cast<uint32_t>(variant.style) },
            { .id = 9, .value = variant.solid_lighting == frame::SolidLighting::Matcap ? 1U : 0U },
            { .id = 10, .value = static_cast<uint32_t>(variant.solid_color) },
            { .id = 11, .value = variant.flat_shading ? 1U : 0U },
        } };
    }

    ShadeVariants shade_variants(const frame::FrameDesc &frame, const SceneMaterials &materials, bool maps, bool ao)
    {
        const frame::Look &look = frame.look;
        // The Wireframe style shades only points and lines, as Unlit does.
        const bool wireframe = look.style == frame::Style::Wireframe;
        const bool ground = frame.ground.on && !wireframe;
        const auto impostor = [](const frame::Draw &draw)
        {
            return (draw.draw_class == frame::DrawClass::Points || draw.draw_class == frame::DrawClass::Lines) &&
                   draw.instance_count > 0;
        };
        const ShadeFeatures opaque = materials.features(look.textures, false);
        const ShadeFeatures blend = materials.features(look.textures, true);
        ShadeFeatures fragment_features = blend;
        ShadeVariant variant{ .features = opaque,
                              .shadows = maps,
                              .ground = ground,
                              .ao = ao,
                              .impostors = std::ranges::any_of(frame.draws, impostor) };
        // The Solid and Unlit styles read no material feature but the opacity, which every variant
        // has.
        switch (look.style)
        {
        case frame::Style::Solid:
            variant.features = {};
            fragment_features = { .layers = blend.layers & TRANSMISSION_LAYER };
            variant.style = frame::Style::Solid;
            variant.solid_lighting = look.solid_lighting;
            variant.solid_color = look.solid_color;
            variant.flat_shading = look.flat_shading;
            break;
        case frame::Style::Unlit:
        case frame::Style::Wireframe:
            variant.features = {};
            fragment_features = { .layers = blend.layers & TRANSMISSION_LAYER };
            variant.style = frame::Style::Unlit;
            break;
        case frame::Style::Pbr:
            variant.flat_shading = look.flat_shading;
            break;
        }
        // Wireframe ignores the views. In the other styles a view replaces the color and reads only its own inputs: the
        // normals view the normal maps and flat shading, the others neither.
        if (look.inspect != frame::Inspect::None && !wireframe)
        {
            const bool normals = look.inspect == frame::Inspect::Normals;
            variant.features = { .tangents = normals && opaque.tangents };
            fragment_features = {};
            variant.style = frame::Style::Pbr;
            variant.solid_lighting = frame::SolidLighting::Studio;
            variant.solid_color = frame::SolidColor::Material;
            variant.flat_shading = normals && look.flat_shading;
            variant.inspect = look.inspect;
        }
        // Edges and the highlight belong to triangles, which Wireframe frames do not shade.
        variant.edges = look.edges && !wireframe;
        variant.back_faces = look.back_faces == frame::BackFaces::Highlighted && !wireframe;
        ShadeVariant fragments = variant;
        fragments.features = fragment_features;
        fragments.ground = false; // they never shade the catcher
        fragments.ao = false;
        fragments.inspect = frame::Inspect::None;
        fragments.edges = false;
        fragments.back_faces = false;
        fragments.impostors = false;
        return { .opaque = variant, .fragments = fragments };
    }

    Shading::Shading(Device &device) : m_device(&device)
    {
        // Plain scenes run this one, and it compiles while the scene loads.
        compile({});
        m_frame =
            m_device->create_buffer({ .size = sizeof(ShadeFrame), .usage = { .storage = true }, .name = "shade frame" }
            );
        m_device->bind_storage_buffer(SHADE_FRAME_BINDING, m_frame);
        reserve(m_lights, m_light_capacity, FIRST_CAPACITY * sizeof(LightRecord), "lights");
    }

    Shading::~Shading()
    {
        for (const BufferHandle buffer : { m_frame, m_lights, m_node_colors })
        {
            m_device->destroy(buffer);
        }
        m_device->destroy(m_radiance);
        m_device->destroy(m_matcap);
    }

    PipelineHandle Shading::pipeline_for(const ShadeVariant &variant)
    {
        const auto found = std::ranges::find(m_variants, variant, &std::pair<ShadeVariant, PipelineHandle>::first);
        if (found != m_variants.end())
        {
            return found->second;
        }
        const std::array<SpecConstant, SHADE_CONSTANTS> shared = shade_constants(variant);
        std::array<SpecConstant, SHADE_CONSTANTS + 5> constants{};
        std::ranges::copy(shared, constants.begin());
        // shade.slang's FRAME_AO, FRAME_INSPECT, FRAME_EDGES, FRAME_BACK_FACES and FRAME_IMPOSTORS.
        const std::array<SpecConstant, 5> opaque = { {
            { .id = 7, .value = variant.ao ? 1U : 0U },
            { .id = 12, .value = static_cast<uint32_t>(variant.inspect) },
            { .id = 13, .value = variant.edges ? 1U : 0U },
            { .id = 14, .value = variant.back_faces ? 1U : 0U },
            { .id = 15, .value = variant.impostors ? 1U : 0U },
        } };
        std::ranges::copy(opaque, constants.begin() + SHADE_CONSTANTS);
        const PipelineHandle made = m_device->create_pipeline(ComputePipelineDesc{
            .shader = shaders::shade, .constants = constants, .name = "shade" });
        m_variants.emplace_back(variant, made);
        return made;
    }

    PipelineHandle Shading::matcap_pipeline()
    {
        if (m_matcap_pipeline.index == 0)
        {
            m_matcap_pipeline = m_device->create_pipeline(ComputePipelineDesc{
                .shader = shaders::matcap_fill, .push_constant_bytes = sizeof(MatcapPush), .name = "matcap" });
        }
        return m_matcap_pipeline;
    }

    void Shading::compile(const ShadeVariant &variant)
    {
        static_cast<void>(pipeline_for(variant));
        if (reads_matcap(variant) && !m_matcap_filled)
        {
            static_cast<void>(matcap_pipeline());
        }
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
        release_target();
        m_radiance = m_device->create_texture({ .format = Format::RGBA16Float,
                                                .width = new_width,
                                                .height = new_height,
                                                .usage = { .storage = true },
                                                .name = "radiance" });
        m_capacity_width = new_width;
        m_capacity_height = new_height;
        m_device->bind_storage_image(RADIANCE_BINDING, m_radiance, 0);
    }

    void Shading::release_target()
    {
        m_device->destroy(m_radiance);
        m_radiance = {};
        m_capacity_width = 0;
        m_capacity_height = 0;
    }

    void Shading::prepare_matcap()
    {
        m_fill_matcap = !m_matcap_filled;
        if (m_matcap.index != 0)
        {
            return;
        }
        m_matcap = m_device->create_texture({ .format = Format::RG16Float,
                                              .width = MATCAP_SIZE,
                                              .height = MATCAP_SIZE,
                                              .usage = { .sampled = true, .storage = true },
                                              .name = "matcap" });
        m_device->set_texture_slot(MATCAP_SLOT, m_matcap, View::Default);
        m_device->bind_storage_image(MATCAP_BINDING, m_matcap, 0);
    }

    void Shading::write_node_colors(const frame::FrameDesc &frame)
    {
        // The nodes change only with the frame's draws, so most frames keep the written colors.
        // Equal nodes are an equal size, so the buffer has not grown since and still holds them.
        if (m_node_colors.index == 0 || frame.instance_nodes != m_colored_nodes)
        {
            std::vector<float4> colors(std::max<size_t>(frame.instance_nodes.size(), 1));
            std::ranges::transform(
                frame.instance_nodes, colors.begin(), [](uint32_t node) { return padded(node_color(node)); }
            );
            reserve(m_node_colors, m_node_color_capacity, std::span(colors).size_bytes(), "node colors");
            m_device->write_buffer(m_node_colors, 0, std::as_bytes(std::span(colors)));
            m_colored_nodes = frame.instance_nodes;
        }
        m_device->bind_storage_buffer(NODE_COLORS_BINDING, m_node_colors);
    }

    void Shading::prepare(const frame::FrameDesc &frame, const ShadingInputs &inputs)
    {
        const frame::View &view = frame.view;
        const frame::Look &look = frame.look;
        m_width = view.render_width;
        m_height = view.render_height;
        const SceneGeometry &geometry = *inputs.geometry;
        const SceneMaterials &materials = *inputs.materials;
        const size_t named = frame.shadow_maps.size();
        if (std::ranges::any_of(
                frame.lights, [named](const frame::Light &light)
                { return light.shadow_map != scene::NONE && light.shadow_map >= named; }
            ))
        {
            throw std::invalid_argument("a light names a shadow map the frame does not have");
        }
        const uint32_t maps = inputs.shadows != nullptr ? inputs.shadows->count() : 0;
        const bool wireframe = look.style == frame::Style::Wireframe;
        const ShadeVariants variants = shade_variants(frame, materials, maps > 0, inputs.ao.index != 0);
        m_variant = variants.opaque;
        m_fragments = variants.fragments;
        const bool solid = m_variant.style == frame::Style::Solid;
        const bool matcap = reads_matcap(m_variant);
        const bool random = solid && m_variant.solid_color == frame::SolidColor::Random;
        m_fill_matcap = false;
        if (matcap)
        {
            prepare_matcap();
        }
        if (random)
        {
            write_node_colors(frame);
        }

        const auto surface = [](const frame::Draw &draw)
        {
            return (draw.draw_class == frame::DrawClass::Opaque || draw.draw_class == frame::DrawClass::Mask ||
                    draw.draw_class == frame::DrawClass::Blend) &&
                   draw.instance_count > 0;
        };
        const bool shades = m_variant.impostors || (!wireframe && std::ranges::any_of(frame.draws, surface));

        const uint32_t chosen = frame.look.environment;
        const UploadedEnvironment &env = inputs.environments->at(chosen);
        const bool has_table = inputs.environments->brdf_table().index != 0;
        if (shades && env.specular.index != 0 && !has_table)
        {
            throw std::invalid_argument("the scene has image-based light but no BRDF table");
        }
        const bool transmission = ((m_variant.features.layers | m_fragments.features.layers) & TABLE_LAYERS) != 0 &&
                                  m_variant.style == frame::Style::Pbr;
        if (shades && transmission && !has_table)
        {
            throw std::invalid_argument("the scene has transmission but no BRDF table");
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
        // Layer blocks find their textures through the table, so textures off empties it.
        values.slots = { Environments::specular_slot(chosen), BRDF_SLOT, look.textures ? materials.texture_count() : 0,
                         MATCAP_SLOT };
        values.scales = { frame.look.environment_intensity * env.intensity, 0.0f, 0.0f, 0.0f };
        values.eye_from_anchor = padded(frame.eye_from_anchor);
        for (size_t k = 0; k < env.ambient.size(); ++k)
        {
            values.ambient.at(k) = padded(env.ambient.at(k));
        }
        // The derived light's map is the frame's last (frame::FrameDesc::shadow_maps).
        values.shadows = { maps, frame.derived_light && maps > 0 ? maps - 1 : scene::NONE, 0, 0 };
        // The matcap and the impostor normals read the view's axes.
        for (size_t r = 0; r < 3; ++r)
        {
            values.view.at(r) = { view.view.m[0][r], view.view.m[1][r], view.view.m[2][r], 0.0f };
        }
        if (solid)
        {
            const StudioRig rig = studio_rig(view);
            values.studio = { padded(rig.key), padded(rig.fill), padded(rig.rim), padded(rig.up) };
            values.neutral = padded(SOLID_NEUTRAL);
        }
        // Line widths are in output pixels, so a supersampled render draws them that many times wider.
        values.edge = padded(look.edge_color, look.line_width * static_cast<float>(view.supersample));
        const mat4 clip = view.projection * view.view;
        values.clip_depth = { clip.m[0][2], clip.m[1][2], clip.m[2][2], clip.m[3][2] };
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
            { MATERIALS_BINDING, materials.records(look.textures).index },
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
            m_reads.insert(m_reads.end(), inputs.shadows->reads().begin(), inputs.shadows->reads().end());
        }
        if (matcap)
        {
            m_reads.push_back({ .texture = m_matcap, .usage = Usage::Sampled });
        }
        if (random)
        {
            m_reads.push_back({ .buffer = m_node_colors, .usage = Usage::StorageRead });
        }
        if (image_light)
        {
            m_reads.push_back({ .texture = env.specular, .usage = Usage::Sampled });
        }
        if (image_light || (transmission && has_table))
        {
            m_reads.push_back({ .texture = inputs.environments->brdf_table(), .usage = Usage::Sampled });
        }
        m_accesses = { { .texture = inputs.ids, .usage = Usage::StorageRead },
                       { .texture = m_radiance, .usage = Usage::StorageWrite } };
        m_accesses.insert(m_accesses.end(), m_reads.begin(), m_reads.end());
        if (m_variant.edges && geometry.edge_masks().index != 0)
        {
            m_device->bind_storage_buffer(EDGE_MASKS_BINDING, geometry.edge_masks());
            m_accesses.push_back({ .buffer = geometry.edge_masks(), .usage = Usage::StorageRead });
        }
        if (m_variant.ground)
        {
            m_accesses.push_back({ .buffer = inputs.ground, .usage = Usage::StorageRead });
        }
        if (m_variant.ao)
        {
            m_accesses.push_back({ .texture = inputs.ao, .usage = Usage::StorageRead });
        }
    }

    void Shading::append_passes(std::vector<Pass> &passes)
    {
        if (m_fill_matcap)
        {
            const MatcapPush push{ .key = padded(STUDIO_KEY),
                                   .fill = padded(STUDIO_FILL),
                                   .rim = padded(STUDIO_RIM),
                                   .size = { MATCAP_SIZE, 0, 0, 0 } };
            passes.push_back(Pass{ .name = "matcap",
                                   .accesses = { { .texture = m_matcap, .usage = Usage::StorageWrite } },
                                   .record = [pipeline = matcap_pipeline(), push](Commands &c)
                                   {
                                       constexpr uint32_t groups = (MATCAP_SIZE + GROUP_SIZE - 1) / GROUP_SIZE;
                                       c.bind(pipeline);
                                       c.push_constants(std::as_bytes(std::span(&push, 1)));
                                       c.dispatch(groups, groups, 1);
                                   } });
        }
        passes.push_back(Pass{
            .name = "shade",
            .accesses = m_accesses,
            .record = [pipeline = pipeline_for(m_variant), width = m_width, height = m_height](Commands &c)
            {
                c.bind(pipeline);
                c.dispatch((width + GROUP_SIZE - 1) / GROUP_SIZE, (height + GROUP_SIZE - 1) / GROUP_SIZE, 1);
            } });
    }
} // namespace render::gpu
