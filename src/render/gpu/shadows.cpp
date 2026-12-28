#include "src/render/gpu/shadows.h"

#include "src/frame/frame_desc.h"
#include "src/frame/shadows.h"
#include "src/math/linalg.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/visibility.h"
#include "src/scene/types.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace render::gpu
{
    namespace
    {
        // shade.slang's ShadowMapRecord.
        struct MapRecord
        {
            std::array<uint32_t, 4> info{}; // frame::ShadowMapKind, size, bindless slot, light or NONE
            // The light's anchor-relative position, or the travel direction of an orthographic map.
            // w: frame::ShadowMap::texel.
            std::array<float, 4> light{};
            std::array<float, 4> lift{};                 // x: frame::ShadowMap::lift
            std::array<std::array<float, 4>, 24> rows{}; // per face, rows x, y, z and w of its matrix
        };
        static_assert(sizeof(MapRecord) == 432);

        // visibility.slang's MapPush.
        struct MapPush
        {
            mat4 view_projection;
            std::array<float, 4> offset_size{}; // FrameDesc::eye_from_anchor, then the map's size
        };
        static_assert(sizeof(MapPush) == 80);

        uint32_t faces_of(frame::ShadowMapKind kind)
        {
            return kind == frame::ShadowMapKind::Cube ? 6 : 1;
        }

        // The derived light's travel direction, as frame fits its map from: opposite the
        // environment's light direction turned by the environment rotation.
        vec3 derived_travel(const frame::FrameDesc &frame, const Environments &environments)
        {
            const vec3 toward = environments.at(frame.look.environment).light_direction;
            return -normalize((frame.environment_rotation * vec4(toward, 0.0f)).xyz());
        }
    } // namespace

    Shadows::Shadows(Device &device) : m_device(&device)
    {
        m_device->set_sampler_slot(
            SHADOW_MAP_SAMPLER, m_device->create_sampler({ .mag = Filter::Nearest,
                                                           .min = Filter::Nearest,
                                                           .mip = Filter::Nearest,
                                                           .wrap_u = Wrap::ClampToBorder,
                                                           .wrap_v = Wrap::ClampToBorder })
        );
        m_records = m_device->create_buffer(
            { .size = sizeof(MapRecord) * SHADOW_MAP_SLOTS, .usage = { .storage = true }, .name = "shadow maps" }
        );
        m_device->bind_storage_buffer(SHADOW_MAPS_BINDING, m_records);
    }

    Shadows::~Shadows()
    {
        release();
        m_device->destroy(m_records);
    }

    void Shadows::free(Slot &slot)
    {
        m_device->destroy(slot.depth);
        slot = Slot{};
    }

    void Shadows::release()
    {
        for (Slot &slot : m_slots)
        {
            free(slot);
        }
        m_count = 0;
        m_reads.clear();
    }

    uint64_t Shadows::bytes() const
    {
        return std::accumulate(
            m_slots.begin(), m_slots.end(), uint64_t{ 0 },
            [](uint64_t sum, const Slot &slot)
            {
                return slot.depth.index == 0 ? sum
                                             : sum + (uint64_t{ slot.map.size } * slot.map.size *
                                                      faces_of(slot.map.kind) * sizeof(float));
            }
        );
    }

    void Shadows::prepare(const frame::FrameDesc &frame, const Visibility &visibility, const Environments &environments)
    {
        const std::vector<frame::ShadowMap> &maps = frame.shadow_maps;
        if (maps.size() > SHADOW_MAP_SLOTS)
        {
            throw std::invalid_argument("more shadow maps than the GPU backend has slots for");
        }
        if (frame.derived_light && (maps.empty() || maps.back().light != scene::NONE))
        {
            throw std::invalid_argument("the derived light's shadow map is not the frame's last");
        }
        for (const frame::ShadowMap &map : maps)
        {
            if (map.size == 0 || map.size > m_device->info().max_texture_size)
            {
                throw std::invalid_argument("a shadow map's size is 0 or above the GPU's limit");
            }
            // Only the derived light's map, which is orthographic, has no light.
            const bool named = map.light != scene::NONE;
            if (named ? map.light >= frame.lights.size() : map.kind != frame::ShadowMapKind::Orthographic)
            {
                throw std::invalid_argument("a shadow map names a light the frame does not have");
            }
        }
        m_count = static_cast<uint32_t>(maps.size());
        m_draws = visibility.caster_draws();
        m_eye_from_anchor = frame.eye_from_anchor;
        m_reads.clear();
        const bool casters_changed = frame.dirty.shadow_casters_changed();
        std::array<MapRecord, SHADOW_MAP_SLOTS> records{};
        for (size_t i = 0; i < m_slots.size(); ++i)
        {
            Slot &slot = m_slots.at(i);
            if (i >= maps.size())
            {
                free(slot);
                continue;
            }
            const frame::ShadowMap &map = maps[i];
            if (slot.depth.index != 0 && (slot.map.kind != map.kind || slot.map.size != map.size))
            {
                free(slot);
            }
            bool stale =
                casters_changed || slot.textures != frame.look.textures || !frame::same_shadow_map(slot.map, map);
            if (slot.depth.index == 0)
            {
                slot.depth = m_device->create_texture({ .kind = TextureKind::Array,
                                                        .format = Format::D32Float,
                                                        .width = map.size,
                                                        .height = map.size,
                                                        .layers = faces_of(map.kind),
                                                        .usage = { .sampled = true, .depth_target = true },
                                                        .name = "shadow map" });
                m_device->set_texture_slot(FIRST_SHADOW_MAP_SLOT + static_cast<uint32_t>(i), slot.depth, View::Default);
                stale = true;
            }
            slot.render = stale;
            slot.map = map;
            slot.textures = frame.look.textures;
            m_reads.push_back({ .texture = slot.depth, .usage = Usage::Sampled });

            MapRecord &record = records.at(i);
            record.info = { static_cast<uint32_t>(map.kind), map.size, FIRST_SHADOW_MAP_SLOT + static_cast<uint32_t>(i),
                            map.light };
            vec3 light;
            if (map.kind != frame::ShadowMapKind::Orthographic)
            {
                light = frame.lights[map.light].position + frame.eye_from_anchor;
            }
            else
            {
                light = map.light == scene::NONE ? derived_travel(frame, environments)
                                                 : normalize(frame.lights[map.light].direction);
            }
            record.light = { light.x, light.y, light.z, map.texel };
            record.lift[0] = map.lift;
            for (size_t face = 0; face < faces_of(map.kind); ++face)
            {
                const mat4 &m = map.view_projection.at(face);
                for (size_t r = 0; r < 4; ++r)
                {
                    record.rows.at((face * 4) + r) = { m.m[0][r], m.m[1][r], m.m[2][r], m.m[3][r] };
                }
            }
        }
        if (m_count == 0)
        {
            return;
        }
        m_device->write_buffer(m_records, 0, std::as_bytes(std::span(records).first(m_count)));
        m_reads.push_back({ .buffer = m_records, .usage = Usage::StorageRead });
        const bool rendering = std::ranges::any_of(m_slots, &Slot::render);
        if (!rendering)
        {
            return;
        }
        need_pipelines(std::ranges::any_of(m_draws.lifted, [](const CommandRange &range) { return range.count > 0; }));
    }

    void Shadows::need_pipelines(bool lifted)
    {
        const bool pulled = m_device->info().pulled_triangles;
        const auto create = [&](bool masked, CullMode cull, FrontFace front, const char *name)
        {
            RasterPipelineDesc desc{
                .vertex = pulled ? shaders::shadow_map_vertex_pulled : shaders::shadow_map_vertex,
                .push_constant_bytes = sizeof(MapPush),
                .cull = cull,
                .front_face = front,
                .name = name,
            };
            if (masked)
            {
                desc.fragment = pulled ? shaders::shadow_map_masked_pulled : shaders::shadow_map_masked;
            }
            return m_device->create_pipeline(desc);
        };
        if (m_opaque.index == 0)
        {
            m_opaque = create(false, CullMode::None, FrontFace::CounterClockwise, "shadow map");
            m_masked = create(true, CullMode::None, FrontFace::CounterClockwise, "shadow map masked");
        }
        if (lifted && m_lifted[0].index == 0)
        {
            for (const bool masked : { false, true })
            {
                for (const bool clockwise : { false, true })
                {
                    m_lifted.at(CasterDraws::lifted_key(masked, clockwise)) = create(
                        masked, CullMode::Back, clockwise ? FrontFace::Clockwise : FrontFace::CounterClockwise,
                        masked ? "shadow map lifted masked" : "shadow map lifted"
                    );
                }
            }
        }
    }

    void Shadows::compile(const frame::FrameDesc &frame)
    {
        if (!frame.shadow_maps.empty())
        {
            need_pipelines(std::ranges::any_of(
                frame.draws,
                [](const frame::Draw &draw)
                {
                    return (draw.draw_class == frame::DrawClass::Opaque || draw.draw_class == frame::DrawClass::Mask) &&
                           draw.casters != frame::CasterFaces::Both && draw.instance_count > 0;
                }
            ));
        }
    }

    void Shadows::append_passes(std::vector<Pass> &passes) const
    {
        const CasterDraws &draws = m_draws;
        std::vector<Access> accesses;
        if (draws.count() > 0)
        {
            accesses = { { .buffer = draws.positions, .usage = Usage::StorageRead },
                         { .buffer = draws.instances, .usage = Usage::StorageRead },
                         { .buffer = draws.commands, .usage = Usage::Indirect } };
            accesses.insert(accesses.end(), draws.triangle_reads.begin(), draws.triangle_reads.end());
        }
        if (draws.masked_count() > 0)
        {
            accesses.insert(accesses.end(), draws.masked_reads.begin(), draws.masked_reads.end());
        }
        for (size_t i = 0; i < m_count; ++i)
        {
            const Slot &slot = m_slots.at(i);
            if (!slot.render)
            {
                continue;
            }
            for (uint32_t face = 0; face < faces_of(slot.map.kind); ++face)
            {
                const MapPush push{
                    .view_projection = slot.map.view_projection.at(face),
                    .offset_size = { m_eye_from_anchor.x, m_eye_from_anchor.y, m_eye_from_anchor.z,
                                     static_cast<float>(slot.map.size) },
                };
                passes.push_back(Pass{
                    .name = SHADOW_MAPS_PASS,
                    .accesses = accesses,
                    .depth_target =
                        DepthTarget{ .texture = slot.depth, .layer = face, .load = LoadOp::Clear, .clear = 0.0f },
                    .record =
                        [opaque = m_opaque, masked = m_masked, lifted = m_lifted, draws = m_draws,
                         mirrored = slot.map.kind == frame::ShadowMapKind::Cube, lift = slot.map.lift,
                         pulled = m_device->info().pulled_triangles, push](Commands &c)
                    {
                        if (draws.count() == 0)
                        {
                            return;
                        }
                        if (!pulled)
                        {
                            c.bind_index_buffer(draws.indices, 0);
                        }
                        const auto draw = [&](PipelineHandle pipeline, CommandRange range, const MapPush &with)
                        {
                            if (range.count == 0)
                            {
                                return;
                            }
                            c.bind(pipeline);
                            c.push_constants(std::as_bytes(std::span(&with, 1)));
                            draw_triangles(c, draws.commands, range, pulled);
                        };
                        draw(opaque, draws.opaque, push);
                        draw(masked, draws.masked, push);
                        MapPush raised = push;
                        raised.view_projection.m[3][2] += lift;
                        for (const bool mask : { false, true })
                        {
                            for (const bool clockwise : { false, true })
                            {
                                // Cube faces are mirrored, so what winds clockwise elsewhere does not there.
                                draw(
                                    lifted.at(CasterDraws::lifted_key(mask, clockwise != mirrored)),
                                    draws.lifted.at(CasterDraws::lifted_key(mask, clockwise)), raised
                                );
                            }
                        }
                    },
                });
            }
        }
    }
} // namespace render::gpu
