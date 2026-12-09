#include "src/render/gpu/visibility.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"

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

        static_assert(sizeof(frame::InstanceTransform) == 48);
        constexpr uint64_t COMMAND_BYTES = 20;
        constexpr uint64_t PROBE_BYTES = 16;
        constexpr uint64_t FIRST_INSTANCE_CAPACITY = 64;
        // multiDrawIndirect guarantees at least this many draws per call.
        constexpr uint32_t MAX_DRAWS_PER_CALL = 65535;

        template <size_t N> Shader shader(const uint32_t (&words)[N])
        {
            return { std::as_bytes(std::span(words)), "main" };
        }

        constexpr size_t pipeline_key(bool cull_back, bool clockwise)
        {
            return (cull_back ? 2U : 0U) + (clockwise ? 1U : 0U);
        }

    } // namespace

    Visibility::Visibility(Device &device) : m_device(&device)
    {
        static_assert(sizeof(Command) == COMMAND_BYTES);
        static_assert(sizeof(Texel) == 12);
        for (const bool cull_back : { false, true })
        {
            for (const bool clockwise : { false, true })
            {
                static constexpr std::array<const char *, 4> names = { "visibility cull none ccw",
                                                                       "visibility cull none cw",
                                                                       "visibility cull back ccw",
                                                                       "visibility cull back cw" };
                const size_t key = pipeline_key(cull_back, clockwise);
                const RasterPipelineDesc desc{
                    .vertex = shader(shaders::visibility_vertex),
                    .fragment = shader(shaders::visibility_fragment),
                    .push_constant_bytes = sizeof(RasterPush),
                    .cull = cull_back ? CullMode::Back : CullMode::None,
                    .front_face = clockwise ? FrontFace::Clockwise : FrontFace::CounterClockwise,
                    .color_formats = { Format::RG32Uint },
                    .name = names.at(key),
                };
                m_pipelines.at(key) = m_device->create_pipeline(desc);
            }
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
    }

    Visibility::~Visibility()
    {
        for (const BufferHandle buffer : { m_instances, m_commands, m_probe, m_probe_readback })
        {
            m_device->destroy(buffer);
        }
        m_device->destroy(m_depth);
        m_device->destroy(m_ids);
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

    void Visibility::prepare(const frame::FrameDesc &frame, const SceneGeometry &geometry)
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
        for (const frame::Draw &draw : frame.draws)
        {
            // TODO(4.2a, 4.3a, 5.4a): masked and blended triangles, points and lines.
            // TODO(6.1a): deformed draws read their FrameDesc::deformed streams; they draw the rest
            // pose until then.
            if (draw.draw_class != frame::DrawClass::Opaque || draw.instance_count == 0)
            {
                continue;
            }
            if (draw.first_instance > instances.size() || draw.instance_count > instances.size() - draw.first_instance)
            {
                throw std::invalid_argument("a draw's instances run past FrameDesc::instances");
            }
            const PrimitiveRange &placed = geometry.range(draw.mesh, draw.primitive);
            if (placed.index_count == 0)
            {
                continue;
            }
            m_buckets.at(pipeline_key(draw.cull_back, draw.flip_winding))
                .push_back({ .index_count = placed.index_count,
                             .instance_count = draw.instance_count,
                             .first_index = placed.first_index,
                             .vertex_offset = static_cast<int32_t>(placed.first_vertex),
                             .first_instance = draw.first_instance });
        }

        m_command_list.clear();
        for (size_t key = 0; key < m_buckets.size(); ++key)
        {
            m_groups.at(key) = { static_cast<uint32_t>(m_command_list.size()),
                                 static_cast<uint32_t>(m_buckets.at(key).size()) };
            m_command_list.insert(m_command_list.end(), m_buckets.at(key).begin(), m_buckets.at(key).end());
        }
        const std::span<const Command> commands(m_command_list);
        reserve_buffer(
            m_commands, m_command_capacity, commands.size_bytes(), { .indirect = true }, "indirect commands"
        );
        m_device->write_buffer(m_commands, 0, std::as_bytes(commands));

        m_positions = geometry.positions();
        m_indices = geometry.indices();
        if (m_positions.index != 0)
        {
            m_device->bind_storage_buffer(POSITIONS_BINDING, m_positions);
        }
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
        pass.accesses = { { .buffer = m_positions, .usage = Usage::StorageRead },
                          { .buffer = m_instances, .usage = Usage::StorageRead },
                          { .buffer = m_indices, .usage = Usage::Index },
                          { .buffer = m_commands, .usage = Usage::Indirect } };
        pass.record = [pipelines = m_pipelines, groups = m_groups, push = m_raster_push, indices = m_indices,
                       commands = m_commands](Commands &c)
        {
            c.bind_index_buffer(indices, 0);
            for (size_t key = 0; key < pipelines.size(); ++key)
            {
                const Group &group = groups.at(key);
                if (group.count == 0)
                {
                    continue;
                }
                c.bind(pipelines.at(key));
                c.push_constants(std::as_bytes(std::span(push)));
                for (uint32_t done = 0; done < group.count; done += MAX_DRAWS_PER_CALL)
                {
                    c.draw_indexed_indirect(
                        commands, uint64_t{ group.first + done } * COMMAND_BYTES,
                        std::min(group.count - done, MAX_DRAWS_PER_CALL)
                    );
                }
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
        if (!texel)
        {
            return std::nullopt;
        }
        return m_queries.hit(texel->id_x, texel->id_y);
    }

    float Visibility::depth_at(uint32_t x, uint32_t y) const
    {
        const std::optional<Texel> texel = probe(x, y);
        if (!texel || texel->id_x == NO_GEOMETRY)
        {
            return std::numeric_limits<float>::infinity();
        }
        return m_queries.distance(x, y, texel->stored);
    }
} // namespace render::gpu
