#include "src/render/gpu/visibility.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace render::gpu
{
    namespace
    {
        // The push constants of the raster and the probe in visibility.slang.
        struct RasterPush
        {
            mat4 view;
            mat4 projection;
        };
        static_assert(sizeof(RasterPush) == MAX_PUSH_CONSTANT_BYTES);

        struct ProbePush
        {
            uint32_t x = 0;
            uint32_t y = 0;
            uint32_t depth_slot = DEPTH_SLOT;
            uint32_t unused = 0;
        };

        // surface.slang's Clip.
        struct ClipRecord
        {
            std::array<std::array<float, 4>, 3> rows{};
            std::array<float, 4> size{}; // width, height
        };

        static_assert(sizeof(frame::InstanceTransform) == 48);
        static_assert(sizeof(ClipRecord) == 64);
        constexpr uint64_t COMMAND_BYTES = 20;
        constexpr uint64_t DRAW_RECORD_BYTES = 16;
        constexpr uint64_t PROBE_BYTES = 16;
        // The ground catcher's two triangles over surface.slang's ground_corner numbering.
        constexpr std::array<uint32_t, 6> GROUND_INDICES = { 0, 1, 2, 0, 2, 3 };
        constexpr uint64_t FIRST_INSTANCE_CAPACITY = 64;
        // multiDrawIndirect guarantees at least this many draws per call.
        constexpr uint32_t MAX_DRAWS_PER_CALL = 65535;

        template <size_t N> Shader shader(const uint32_t (&words)[N])
        {
            return { std::as_bytes(std::span(words)), "main" };
        }

        constexpr size_t MASKED = 4;

        constexpr size_t pipeline_key(bool masked, bool cull_back, bool clockwise)
        {
            return (masked ? MASKED : 0U) + (cull_back ? 2U : 0U) + (clockwise ? 1U : 0U);
        }

    } // namespace

    void draw_commands(Commands &c, BufferHandle commands, CommandRange range)
    {
        for (uint32_t done = 0; done < range.count; done += MAX_DRAWS_PER_CALL)
        {
            c.draw_indexed_indirect(
                commands, uint64_t{ range.first + done } * COMMAND_BYTES,
                std::min(range.count - done, MAX_DRAWS_PER_CALL)
            );
        }
    }

    std::array<std::array<float, 4>, 3> clip_rows(const frame::View &view)
    {
        const mat4 clip = view.projection * view.view;
        std::array<std::array<float, 4>, 3> rows{};
        for (size_t r = 0; r < 3; ++r)
        {
            const size_t row = r == 2 ? 3 : r; // x, y, then w
            rows.at(r) = { clip.m[0][row], clip.m[1][row], clip.m[2][row], clip.m[3][row] };
        }
        return rows;
    }

    Visibility::Visibility(Device &device) : m_device(&device)
    {
        static_assert(sizeof(Command) == COMMAND_BYTES);
        static_assert(sizeof(Texel) == 12);
        for (size_t key = 0; key < MASKED; ++key)
        {
            create_pipeline(key);
        }
        m_probe_pipeline = m_device->create_pipeline(ComputePipelineDesc{
            .shader = shader(shaders::visibility_probe), .push_constant_bytes = sizeof(ProbePush), .name = "probe" });

        m_probe = m_device->create_buffer(
            { .size = PROBE_BYTES, .usage = { .storage = true, .transfer_src = true }, .name = "probe" }
        );
        m_probe_readback =
            m_device->create_buffer({ .size = PROBE_BYTES, .usage = { .readback = true }, .name = "probe readback" });
        m_device->bind_storage_buffer(PROBE_BINDING, m_probe);
        reserve_buffer(
            m_instances, m_instance_capacity, FIRST_INSTANCE_CAPACITY * sizeof(frame::InstanceTransform),
            { .storage = true }, "instances"
        );
        reserve_buffer(
            m_commands, m_command_capacity, FIRST_INSTANCE_CAPACITY * COMMAND_BYTES, { .indirect = true },
            "indirect commands"
        );
        reserve_buffer(
            m_draws, m_draw_capacity, FIRST_INSTANCE_CAPACITY * DRAW_RECORD_BYTES, { .storage = true }, "draws"
        );
        reserve_buffer(
            m_instance_draws, m_instance_draw_capacity, FIRST_INSTANCE_CAPACITY * sizeof(uint32_t), { .storage = true },
            "instance draws"
        );
        m_clip = m_device->create_buffer({ .size = sizeof(ClipRecord), .usage = { .storage = true }, .name = "clip" });
        m_device->bind_storage_buffer(CLIP_BINDING, m_clip);
        m_ground = m_device->create_buffer(
            { .size = sizeof(std::array<float, 4>), .usage = { .storage = true }, .name = "ground" }
        );
        m_device->bind_storage_buffer(GROUND_BINDING, m_ground);
        m_ground_indices = m_device->create_buffer(
            { .size = sizeof(GROUND_INDICES), .usage = { .index = true }, .name = "ground indices" }
        );
        m_device->write_buffer(m_ground_indices, 0, std::as_bytes(std::span(GROUND_INDICES)));
    }

    Visibility::~Visibility()
    {
        for (const BufferHandle buffer : { m_instances, m_commands, m_draws, m_instance_draws, m_clip, m_ground,
                                           m_ground_indices, m_probe, m_probe_readback })
        {
            m_device->destroy(buffer);
        }
        m_device->destroy(m_depth);
        m_device->destroy(m_ids);
    }

    void Visibility::create_pipeline(size_t key)
    {
        static constexpr std::array<const char *, 8> names = {
            "visibility cull none ccw",        "visibility cull none cw",         "visibility cull back ccw",
            "visibility cull back cw",         "visibility masked cull none ccw", "visibility masked cull none cw",
            "visibility masked cull back ccw", "visibility masked cull back cw",
        };
        const bool masked = key >= MASKED;
        const RasterPipelineDesc desc{
            .vertex = shader(shaders::visibility_vertex),
            .fragment = masked ? shader(shaders::visibility_masked) : shader(shaders::visibility_fragment),
            .push_constant_bytes = sizeof(RasterPush),
            .cull = (key & 2U) != 0 ? CullMode::Back : CullMode::None,
            .front_face = (key & 1U) != 0 ? FrontFace::Clockwise : FrontFace::CounterClockwise,
            .color_formats = { Format::RG32Uint },
            .name = names.at(key),
        };
        m_pipelines.at(key) = m_device->create_pipeline(desc);
    }

    // Grows by doubling, so a scene whose instance count creeps up does not recreate every frame.
    void Visibility::reserve_buffer(
        BufferHandle &buffer, uint64_t &capacity, uint64_t size, BufferUsage usage, const char *name
    )
    {
        if (size <= capacity)
        {
            return;
        }
        const uint64_t grown = std::max(size, capacity * 2);
        m_device->destroy(buffer);
        buffer = {};
        capacity = 0;
        buffer = m_device->create_buffer({ .size = grown, .usage = usage, .name = name });
        capacity = grown;
    }

    void Visibility::grow(uint32_t width, uint32_t height)
    {
        if (width <= m_capacity_width && height <= m_capacity_height)
        {
            return;
        }
        const uint32_t new_width = std::max(width, m_capacity_width);
        const uint32_t new_height = std::max(height, m_capacity_height);
        m_device->destroy(m_depth);
        m_device->destroy(m_ids);
        m_depth = {};
        m_ids = {};
        m_capacity_width = 0;
        m_capacity_height = 0;
        m_depth = m_device->create_texture({ .format = Format::D32Float,
                                             .width = new_width,
                                             .height = new_height,
                                             .usage = { .sampled = true, .depth_target = true },
                                             .name = "visibility depth" });
        m_ids = m_device->create_texture({ .format = Format::RG32Uint,
                                           .width = new_width,
                                           .height = new_height,
                                           .usage = { .storage = true, .color_target = true },
                                           .name = "visibility ids" });
        m_capacity_width = new_width;
        m_capacity_height = new_height;
        m_device->set_texture_slot(DEPTH_SLOT, m_depth, View::Default);
        m_device->bind_storage_image(ID_BINDING, m_ids, 0);
    }

    void Visibility::clear_frame()
    {
        m_queries.clear();
    }

    void
    Visibility::prepare(const frame::FrameDesc &frame, const SceneGeometry &geometry, const SceneMaterials &materials)
    {
        const frame::View &view = frame.view;
        m_raster_push = { view.view, view.projection };
        if (frame.instance_nodes.size() != frame.instances.size())
        {
            throw std::invalid_argument("FrameDesc::instance_nodes needs one node per instance");
        }
        m_queries.keep(frame, view.render_width, view.render_height);

        const std::span<const frame::InstanceTransform> instances(frame.instances);
        reserve_buffer(m_instances, m_instance_capacity, instances.size_bytes(), { .storage = true }, "instances");
        m_device->write_buffer(m_instances, 0, std::as_bytes(instances));
        m_device->bind_storage_buffer(INSTANCES_BINDING, m_instances);

        for (std::vector<Command> &bucket : m_buckets)
        {
            bucket.clear();
        }
        // The table lists every draw, so the index in it is the frame's draw index.
        m_draw_records.clear();
        m_instance_draw_list.assign(instances.size(), 0);
        for (size_t d = 0; d < frame.draws.size(); ++d)
        {
            const frame::Draw &draw = frame.draws[d];
            std::array<uint32_t, 4> &record = m_draw_records.emplace_back(std::array<uint32_t, 4>{
                SceneGeometry::NONE, draw.material, draw.flip_winding ? 1U : 0U, 0 });
            // TODO(5.4a): points and lines.
            // TODO(6.1a): deformed draws read their FrameDesc::deformed streams; they draw the rest
            // pose until then.
            const bool masked = draw.draw_class == frame::DrawClass::Mask;
            // Blend draws get their tables here for transparent fragments to shade with, and
            // raster in the transparency passes.
            const bool blended = draw.draw_class == frame::DrawClass::Blend;
            if ((draw.draw_class != frame::DrawClass::Opaque && !masked && !blended) || draw.instance_count == 0)
            {
                continue;
            }
            if (draw.first_instance > instances.size() || draw.instance_count > instances.size() - draw.first_instance)
            {
                throw std::invalid_argument("a draw's instances run past FrameDesc::instances");
            }
            if (draw.material >= materials.count())
            {
                throw std::invalid_argument("a draw names a material the scene does not have");
            }
            record[0] = geometry.record_index(draw.mesh, draw.primitive);
            std::fill_n(
                m_instance_draw_list.begin() + static_cast<ptrdiff_t>(draw.first_instance), draw.instance_count,
                static_cast<uint32_t>(d)
            );
            const PrimitiveRange &placed = geometry.range(draw.mesh, draw.primitive);
            if (placed.index_count == 0 || blended)
            {
                continue;
            }
            m_buckets.at(pipeline_key(masked, draw.cull_back, draw.flip_winding))
                .push_back({ .index_count = placed.index_count,
                             .instance_count = draw.instance_count,
                             .first_index = placed.first_index,
                             .vertex_offset = static_cast<int32_t>(placed.first_vertex),
                             .first_instance = draw.first_instance });
        }

        m_command_list.clear();
        bool any_masked = false;
        for (size_t key = 0; key < m_buckets.size(); ++key)
        {
            const std::vector<Command> &bucket = m_buckets.at(key);
            if (!bucket.empty() && m_pipelines.at(key).index == 0)
            {
                create_pipeline(key);
            }
            any_masked = any_masked || (key >= MASKED && !bucket.empty());
            m_groups.at(key) = { static_cast<uint32_t>(m_command_list.size()), static_cast<uint32_t>(bucket.size()) };
            m_command_list.insert(m_command_list.end(), bucket.begin(), bucket.end());
        }
        m_ground_on = frame.ground.on;
        if (m_ground_on)
        {
            if (m_ground_pipeline.index == 0)
            {
                m_ground_pipeline = m_device->create_pipeline(RasterPipelineDesc{
                    .vertex = shader(shaders::visibility_ground),
                    .fragment = shader(shaders::visibility_fragment),
                    .push_constant_bytes = sizeof(RasterPush),
                    .cull = CullMode::Back,
                    .front_face = FrontFace::CounterClockwise,
                    .color_formats = { Format::RG32Uint },
                    .name = "visibility ground",
                });
            }
            const frame::GroundPlane &plane = frame.ground;
            const std::array<float, 4> values = { plane.center.x, plane.center.y, plane.center.z, plane.half_extent };
            m_device->write_buffer(m_ground, 0, std::as_bytes(std::span(values)));
            m_command_list.push_back({ .index_count = static_cast<uint32_t>(GROUND_INDICES.size()),
                                       .instance_count = 1,
                                       .first_index = 0,
                                       .vertex_offset = 0,
                                       .first_instance = 0 });
        }
        const std::span<const Command> commands(m_command_list);
        reserve_buffer(
            m_commands, m_command_capacity, commands.size_bytes(), { .indirect = true }, "indirect commands"
        );
        m_device->write_buffer(m_commands, 0, std::as_bytes(commands));
        const std::span<const std::array<uint32_t, 4>> draws(m_draw_records);
        reserve_buffer(m_draws, m_draw_capacity, draws.size_bytes(), { .storage = true }, "draws");
        m_device->write_buffer(m_draws, 0, std::as_bytes(draws));
        m_device->bind_storage_buffer(DRAWS_BINDING, m_draws);
        const std::span<const uint32_t> instance_draws(m_instance_draw_list);
        reserve_buffer(
            m_instance_draws, m_instance_draw_capacity, instance_draws.size_bytes(), { .storage = true },
            "instance draws"
        );
        m_device->write_buffer(m_instance_draws, 0, std::as_bytes(instance_draws));
        m_device->bind_storage_buffer(INSTANCE_DRAWS_BINDING, m_instance_draws);

        m_positions = geometry.positions();
        m_indices = geometry.indices();
        if (m_positions.index != 0)
        {
            m_device->bind_storage_buffer(POSITIONS_BINDING, m_positions);
        }

        m_masked_reads.clear();
        if (!any_masked)
        {
            return;
        }
        const ClipRecord clip{ .rows = clip_rows(view),
                               .size = { static_cast<float>(view.render_width), static_cast<float>(view.render_height),
                                         0.0f, 0.0f } };
        m_device->write_buffer(m_clip, 0, std::as_bytes(std::span(&clip, 1)));
        // A masked draw names an uploaded primitive with indices and an uploaded material, so every
        // scene buffer here exists.
        const std::array<std::pair<uint32_t, BufferHandle>, 6> buffers = { {
            { INDICES_BINDING, m_indices },
            { COLORS_BINDING, geometry.colors() },
            { UVS_BINDING, geometry.uvs() },
            { PRIMITIVES_BINDING, geometry.records() },
            { UV_SETS_BINDING, geometry.uv_sets() },
            { MATERIALS_BINDING, materials.records(frame.look.textures) },
        } };
        m_masked_reads = { { .buffer = m_clip, .usage = Usage::StorageRead },
                           { .buffer = m_draws, .usage = Usage::StorageRead },
                           { .buffer = m_instance_draws, .usage = Usage::StorageRead } };
        for (const auto &[binding, buffer] : buffers)
        {
            m_device->bind_storage_buffer(binding, buffer);
            m_masked_reads.push_back({ .buffer = buffer, .usage = Usage::StorageRead });
        }
    }

    CommandRange Visibility::commands_of(size_t first_key, size_t last_key) const
    {
        uint32_t count = 0;
        for (size_t key = first_key; key < last_key; ++key)
        {
            count += m_groups.at(key).count;
        }
        return { .first = m_groups.at(first_key).first, .count = count };
    }

    CasterDraws Visibility::caster_draws() const
    {
        return { .positions = m_positions,
                 .instances = m_instances,
                 .indices = m_indices,
                 .commands = m_commands,
                 .opaque = commands_of(0, MASKED),
                 .masked = commands_of(MASKED, m_groups.size()),
                 .masked_reads = m_masked_reads };
    }

    Pass Visibility::raster() const
    {
        Pass pass{
            .name = "visibility",
            .color_targets = { { .texture = m_ids,
                                 .load = LoadOp::Clear,
                                 .clear_uint = { NO_GEOMETRY, NO_GEOMETRY, NO_GEOMETRY, NO_GEOMETRY } } },
            .depth_target = DepthTarget{ .texture = m_depth, .load = LoadOp::Clear, .clear = 0.0f },
            .width = m_queries.width(),
            .height = m_queries.height(),
        };
        if (m_command_list.empty())
        {
            return pass;
        }
        pass.accesses = { { .buffer = m_commands, .usage = Usage::Indirect } };
        const CommandRange scene = commands_of(0, m_groups.size());
        if (scene.count > 0)
        {
            pass.accesses.push_back({ .buffer = m_positions, .usage = Usage::StorageRead });
            pass.accesses.push_back({ .buffer = m_instances, .usage = Usage::StorageRead });
            pass.accesses.push_back({ .buffer = m_indices, .usage = Usage::Index });
            pass.accesses.insert(pass.accesses.end(), m_masked_reads.begin(), m_masked_reads.end());
        }
        if (m_ground_on)
        {
            pass.accesses.push_back({ .buffer = m_ground, .usage = Usage::StorageRead });
            pass.accesses.push_back({ .buffer = m_ground_indices, .usage = Usage::Index });
        }
        pass.record = [pipelines = m_pipelines, groups = m_groups, push = m_raster_push, indices = m_indices,
                       commands = m_commands, scene, ground = m_ground_on ? m_ground_pipeline : PipelineHandle{},
                       ground_indices = m_ground_indices](Commands &c)
        {
            if (scene.count > 0)
            {
                c.bind_index_buffer(indices, 0);
            }
            for (size_t key = 0; key < pipelines.size(); ++key)
            {
                const CommandRange &group = groups.at(key);
                if (group.count == 0)
                {
                    continue;
                }
                c.bind(pipelines.at(key));
                c.push_constants(std::as_bytes(std::span(push)));
                draw_commands(c, commands, group);
            }
            // After the scene, so the plane's hidden pixels fail the depth test early.
            if (ground.index != 0)
            {
                c.bind_index_buffer(ground_indices, 0);
                c.bind(ground);
                c.push_constants(std::as_bytes(std::span(push)));
                draw_commands(c, commands, { .first = scene.first + scene.count, .count = 1 });
            }
        };
        return pass;
    }

    std::optional<Visibility::Texel> Visibility::probe(uint32_t x, uint32_t y) const
    {
        if (x >= m_queries.width() || y >= m_queries.height())
        {
            return std::nullopt;
        }
        const ProbePush push{ .x = x, .y = y };
        const std::array<Pass, 3> passes = {
            Pass{ .name = "probe",
                  .accesses = { { .texture = m_ids, .usage = Usage::StorageRead },
                                { .texture = m_depth, .usage = Usage::Sampled },
                                { .buffer = m_probe, .usage = Usage::StorageWrite } },
                  .record =
                      [pipeline = m_probe_pipeline, push](Commands &c)
                  {
                      c.bind(pipeline);
                      c.push_constants(std::as_bytes(std::span(&push, 1)));
                      c.dispatch(1, 1, 1);
                  } },
            Pass{ .name = "probe copy",
                  .accesses = { { .buffer = m_probe, .usage = Usage::TransferSrc },
                                { .buffer = m_probe_readback, .usage = Usage::TransferDst } },
                  .record = [source = m_probe, target = m_probe_readback](Commands &c)
                  { c.copy_buffer(source, 0, target, 0, PROBE_BYTES); } },
            Pass{ .name = "probe host read", .accesses = { { .buffer = m_probe_readback, .usage = Usage::HostRead } } },
        };
        if (!m_device->execute(passes))
        {
            throw DeviceLost("the GPU device was lost while reading a pixel");
        }
        Texel texel;
        std::memcpy(&texel, m_device->mapped(m_probe_readback).data(), sizeof(texel));
        return texel;
    }

    std::optional<Hit> Visibility::id_at(uint32_t x, uint32_t y) const
    {
        const std::optional<Texel> texel = probe(x, y);
        if (!texel || texel->id_x == GROUND)
        {
            return std::nullopt;
        }
        return m_queries.hit(texel->id_x, texel->id_y);
    }

    float Visibility::depth_at(uint32_t x, uint32_t y) const
    {
        const std::optional<Texel> texel = probe(x, y);
        if (!texel || texel->id_x == NO_GEOMETRY || texel->id_x == GROUND)
        {
            return std::numeric_limits<float>::infinity();
        }
        return m_queries.distance(x, y, texel->stored);
    }
} // namespace render::gpu
