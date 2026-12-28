#include "src/render/gpu/wire_lines.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/shading.h"
#include "src/render/gpu/visibility.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace render::gpu
{
    namespace
    {
        // wire_lines.slang's WireFrame.
        struct WireFrame
        {
            std::array<std::array<float, 4>, 4> clip{}; // rows x, y, z and w of projection times view
            std::array<float, 4> size{};                // render width and height, quad and line half widths
        };
        static_assert(sizeof(WireFrame) == 80);

        // wire_lines.slang's BuildJob.
        struct BuildJob
        {
            uint32_t record = 0;
            uint32_t first = 0;
            uint32_t count = 0;
            uint32_t offset = 0;
        };

        constexpr uint64_t FIRST_CAPACITY = 64;
        // Quads in the shared index pattern; a draw of more segments takes one command per chunk.
        constexpr uint32_t WIRE_CHUNK = 4096;
        constexpr std::array<uint32_t, 6> QUAD_PATTERN = { 0, 1, 3, 0, 3, 2 };
        constexpr uint32_t QUAD_CORNERS = 4;
        // Workgroups per dispatch dimension that every device takes; wire_lines.slang's
        // build_block continues in y.
        constexpr uint32_t MAX_GROUPS = 65535;

        // A buffer that lives for one build.
        class Scratch
        {
          public:
            Scratch(Device &device, const BufferDesc &desc) : m_device(&device), m_buffer(device.create_buffer(desc)) {}
            ~Scratch() { m_device->destroy(m_buffer); }
            Scratch(const Scratch &) = delete;
            Scratch &operator=(const Scratch &) = delete;
            Scratch(Scratch &&) = delete;
            Scratch &operator=(Scratch &&) = delete;

            [[nodiscard]] BufferHandle get() const { return m_buffer; }

          private:
            Device *m_device;
            BufferHandle m_buffer;
        };

        void dispatch_blocks(Commands &c, uint32_t blocks)
        {
            c.dispatch(std::min(blocks, MAX_GROUPS), (blocks + MAX_GROUPS - 1) / MAX_GROUPS, 1);
        }

        bool draws_triangles(const frame::Draw &draw)
        {
            return (draw.draw_class == frame::DrawClass::Opaque || draw.draw_class == frame::DrawClass::Mask ||
                    draw.draw_class == frame::DrawClass::Blend) &&
                   draw.instance_count > 0;
        }
    } // namespace

    WireLines::~WireLines()
    {
        release();
    }

    uint64_t WireLines::bytes() const
    {
        uint64_t bytes =
            (uint64_t{ m_width } * m_height * WIRE_BYTES_PER_PIXEL) + m_command_capacity + m_segment_capacity;
        if (m_frame.index != 0)
        {
            bytes += sizeof(WireFrame);
        }
        if (m_quad_indices.index != 0)
        {
            bytes += uint64_t{ WIRE_CHUNK } * QUAD_PATTERN.size() * sizeof(uint32_t);
        }
        return bytes;
    }

    void WireLines::release()
    {
        release_coverage();
        for (const BufferHandle buffer : { m_quad_indices, m_frame, m_commands, m_segments })
        {
            m_device->destroy(buffer);
        }
        m_quad_indices = {};
        m_frame = {};
        m_commands = {};
        m_segments = {};
        m_command_capacity = 0;
        m_segment_capacity = 0;
        m_segment_count = 0;
        m_built.clear();
    }

    void WireLines::release_coverage()
    {
        m_device->destroy(m_coverage);
        m_coverage = {};
        m_width = 0;
        m_height = 0;
    }

    // Grows by doubling, so counts that creep up do not recreate every frame.
    void
    WireLines::reserve(BufferHandle &buffer, uint64_t &capacity, uint64_t size, BufferUsage usage, const char *name)
    {
        if (size <= capacity)
        {
            return;
        }
        const uint64_t grown = std::max({ size, capacity * 2, FIRST_CAPACITY });
        m_device->destroy(buffer);
        buffer = {};
        capacity = 0;
        buffer = m_device->create_buffer({ .size = grown, .usage = usage, .name = name });
        capacity = grown;
    }

    // Two executes: the count pass gives each block's segment count, the host places the blocks
    // after the list's current end, and the write pass fills them. Blocks keep their primitive's
    // triangle order, so the list does not depend on the device.
    void WireLines::build(const SceneGeometry &geometry)
    {
        std::vector<BuildJob> jobs;
        for (const Pending &p : m_unbuilt)
        {
            for (uint32_t first = 0; first < p.triangles; first += WIRE_BLOCK)
            {
                jobs.push_back(
                    { .record = p.record, .first = first, .count = std::min(WIRE_BLOCK, p.triangles - first) }
                );
            }
        }
        if (jobs.size() > std::numeric_limits<uint32_t>::max())
        {
            throw std::runtime_error("the scene has more triangles than the GPU Wireframe lines take at once");
        }
        const auto blocks = static_cast<uint32_t>(jobs.size());
        const uint64_t count_bytes = uint64_t{ blocks } * sizeof(uint32_t);
        const Scratch job_buffer(
            *m_device, { .size = jobs.size() * sizeof(BuildJob), .usage = { .storage = true }, .name = "wire jobs" }
        );
        const Scratch counts(
            *m_device,
            { .size = count_bytes, .usage = { .storage = true, .transfer_src = true }, .name = "wire counts" }
        );
        const Scratch readback(
            *m_device, { .size = count_bytes, .usage = { .readback = true }, .name = "wire counts readback" }
        );
        m_device->write_buffer(job_buffer.get(), 0, std::as_bytes(std::span(jobs)));
        m_device->bind_storage_buffer(WIRE_JOBS_BINDING, job_buffer.get());
        m_device->bind_storage_buffer(WIRE_SEGMENTS_BINDING, counts.get());
        m_device->bind_storage_buffer(EDGE_MASKS_BINDING, geometry.edge_masks());
        m_device->bind_storage_buffer(PRIMITIVES_BINDING, geometry.records());
        const std::vector<Access> masks = { { .buffer = job_buffer.get(), .usage = Usage::StorageRead },
                                            { .buffer = geometry.edge_masks(), .usage = Usage::StorageRead },
                                            { .buffer = geometry.records(), .usage = Usage::StorageRead } };
        std::vector<Access> counting = masks;
        counting.push_back({ .buffer = counts.get(), .usage = Usage::StorageWrite });
        const std::array<Pass, 3> count_passes = {
            Pass{ .name = "wire segment count",
                  .accesses = counting,
                  .record =
                      [pipeline = m_count_pipeline, blocks](Commands &c)
                  {
                      c.bind(pipeline);
                      c.push_constants(std::as_bytes(std::span(&blocks, 1)));
                      dispatch_blocks(c, blocks);
                  } },
            Pass{ .name = "wire segment count copy",
                  .accesses = { { .buffer = counts.get(), .usage = Usage::TransferSrc },
                                { .buffer = readback.get(), .usage = Usage::TransferDst } },
                  .record = [source = counts.get(), target = readback.get(), count_bytes](Commands &c)
                  { c.copy_buffer(source, 0, target, 0, count_bytes); } },
            Pass{ .name = "wire segment count read",
                  .accesses = { { .buffer = readback.get(), .usage = Usage::HostRead } } },
        };
        if (!m_device->execute(count_passes))
        {
            throw DeviceLost("the GPU device was lost while listing the Wireframe lines");
        }
        std::vector<uint32_t> block_counts(blocks);
        std::memcpy(block_counts.data(), m_device->mapped(readback.get()).data(), count_bytes);

        // Indirect draws take the vertex offset, four per segment, as int32.
        constexpr uint64_t MAX_SEGMENTS = uint64_t{ std::numeric_limits<int32_t>::max() } / QUAD_CORNERS;
        const uint64_t total = std::accumulate(block_counts.begin(), block_counts.end(), uint64_t{ m_segment_count });
        if (total > MAX_SEGMENTS || total * sizeof(uint32_t) > m_device->info().max_buffer_bytes)
        {
            throw std::runtime_error("the scene has more Wireframe lines than the GPU draws");
        }
        uint32_t offset = m_segment_count;
        for (size_t b = 0; b < jobs.size(); ++b)
        {
            jobs[b].offset = offset;
            offset += block_counts[b];
        }

        // Primitives without a marked edge add nothing to write.
        if (total > m_segment_count)
        {
            const BufferHandle previous = m_segments;
            const uint64_t previous_bytes = uint64_t{ m_segment_count } * sizeof(uint32_t);
            BufferHandle target = m_segments;
            uint64_t capacity = m_segment_capacity;
            if (total * sizeof(uint32_t) > capacity)
            {
                capacity = std::max({ total * sizeof(uint32_t), capacity * 2, FIRST_CAPACITY });
                target = m_device->create_buffer(
                    { .size = capacity, .usage = { .storage = true, .transfer_src = true }, .name = "wire segments" }
                );
            }
            m_device->write_buffer(job_buffer.get(), 0, std::as_bytes(std::span(jobs)));
            m_device->bind_storage_buffer(WIRE_SEGMENTS_BINDING, target);
            std::vector<Pass> write_passes;
            if (target != previous && previous_bytes > 0)
            {
                write_passes.push_back(Pass{ .name = "wire segment move",
                                             .accesses = { { .buffer = previous, .usage = Usage::TransferSrc },
                                                           { .buffer = target, .usage = Usage::TransferDst } },
                                             .record = [previous, target, previous_bytes](Commands &c)
                                             { c.copy_buffer(previous, 0, target, 0, previous_bytes); } });
            }
            std::vector<Access> writing = masks;
            writing.push_back({ .buffer = target, .usage = Usage::StorageWrite });
            write_passes.push_back(Pass{ .name = "wire segment write",
                                         .accesses = std::move(writing),
                                         .record = [pipeline = m_write_pipeline, blocks](Commands &c)
                                         {
                                             c.bind(pipeline);
                                             c.push_constants(std::as_bytes(std::span(&blocks, 1)));
                                             dispatch_blocks(c, blocks);
                                         } });
            if (!m_device->execute(write_passes))
            {
                throw DeviceLost("the GPU device was lost while listing the Wireframe lines");
            }
            if (target != previous)
            {
                m_device->destroy(previous);
                m_segments = target;
                m_segment_capacity = capacity;
            }
        }

        // Every pending primitive has a triangle, so it starts a run of jobs.
        size_t job = 0;
        for (const Pending &p : m_unbuilt)
        {
            Segments &placed = m_built[p.record];
            placed.first = jobs[job].offset;
            placed.count = 0;
            for (; job < jobs.size() && jobs[job].record == p.record; ++job)
            {
                placed.count += block_counts[job];
            }
        }
        m_segment_count = static_cast<uint32_t>(total);
    }

    bool WireLines::draws(const frame::FrameDesc &frame)
    {
        return frame.look.style == frame::Style::Wireframe && std::ranges::any_of(frame.draws, draws_triangles);
    }

    void WireLines::compile()
    {
        if (m_pipeline.index != 0)
        {
            return;
        }
        m_pipeline = m_device->create_pipeline(RasterPipelineDesc{
            .vertex = shaders::wire_vertex,
            .fragment = shaders::wire_fragment,
            .depth_test = false,
            .depth_write = false,
            .color_formats = { Format::R16Float },
            .depth_format = std::nullopt,
            .premultiplied_over = true,
            .name = "wire lines",
        });
        m_count_pipeline = m_device->create_pipeline(ComputePipelineDesc{
            .shader = shaders::wire_count, .push_constant_bytes = sizeof(uint32_t), .name = "wire count" });
        m_write_pipeline = m_device->create_pipeline(ComputePipelineDesc{
            .shader = shaders::wire_write, .push_constant_bytes = sizeof(uint32_t), .name = "wire write" });
    }

    bool WireLines::prepare(const frame::FrameDesc &frame, const WireInputs &inputs)
    {
        const SceneGeometry &geometry = *inputs.geometry;
        m_command_list.clear();
        m_wire_draws.clear();
        m_unbuilt.clear();
        if (frame.look.style == frame::Style::Wireframe)
        {
            for (size_t d = 0; d < frame.draws.size(); ++d)
            {
                const frame::Draw &draw = frame.draws[d];
                if (!draws_triangles(draw))
                {
                    continue;
                }
                const PrimitiveRange &placed = geometry.range(draw.mesh, draw.primitive);
                const uint32_t triangle_count = placed.index_count / 3;
                if (triangle_count == 0)
                {
                    continue;
                }
                const uint32_t record = geometry.record_index(draw.mesh, draw.primitive);
                if (record >= m_built.size())
                {
                    m_built.resize(size_t{ record } + 1);
                }
                if (m_built[record].first == SceneGeometry::NONE)
                {
                    m_unbuilt.push_back({ .record = record, .triangles = triangle_count });
                }
                m_wire_draws.push_back(static_cast<uint32_t>(d));
            }
        }
        if (m_wire_draws.empty())
        {
            release();
            return false;
        }
        std::ranges::sort(m_unbuilt, {}, &Pending::record);
        const auto repeated = std::ranges::unique(m_unbuilt, {}, &Pending::record);
        m_unbuilt.erase(repeated.begin(), repeated.end());

        compile();
        if (!m_unbuilt.empty())
        {
            build(geometry);
        }
        if (m_quad_indices.index == 0)
        {
            std::vector<uint32_t> pattern(size_t{ WIRE_CHUNK } * QUAD_PATTERN.size());
            for (size_t i = 0; i < pattern.size(); ++i)
            {
                const auto quad = static_cast<uint32_t>(i / QUAD_PATTERN.size());
                pattern[i] = (quad * QUAD_CORNERS) + QUAD_PATTERN[i % QUAD_PATTERN.size()];
            }
            m_quad_indices = m_device->create_buffer(
                { .size = pattern.size() * sizeof(uint32_t), .usage = { .index = true }, .name = "wire quad indices" }
            );
            m_device->write_buffer(m_quad_indices, 0, std::as_bytes(std::span(pattern)));
        }

        // Commands keep the draws' order, every segment of an instance before the next instance's,
        // so a draw split into chunks takes them per instance.
        for (const uint32_t d : m_wire_draws)
        {
            const frame::Draw &draw = frame.draws[d];
            const Segments &placed = m_built[geometry.record_index(draw.mesh, draw.primitive)];
            if (placed.count == 0)
            {
                continue;
            }
            // Index values stay below WIRE_CHUNK quads and the segment rides in the vertex offset.
            // maxDrawIndexedIndexValue bounds the index fetched before the offset is added, so
            // devices without fullDrawIndexUint32 draw these too.
            const auto command = [&](uint32_t from, uint32_t instance, uint32_t instances)
            {
                m_command_list.push_back({ .index_count = std::min(WIRE_CHUNK, placed.count - from) *
                                                          static_cast<uint32_t>(QUAD_PATTERN.size()),
                                           .instance_count = instances,
                                           .first_index = 0,
                                           .vertex_offset = static_cast<int32_t>((placed.first + from) * QUAD_CORNERS),
                                           .first_instance = instance });
            };
            if (placed.count <= WIRE_CHUNK)
            {
                command(0, draw.first_instance, draw.instance_count);
                continue;
            }
            for (uint32_t i = 0; i < draw.instance_count; ++i)
            {
                for (uint32_t from = 0; from < placed.count; from += WIRE_CHUNK)
                {
                    command(from, draw.first_instance + i, 1);
                }
            }
        }

        const frame::View &view = frame.view;
        if (view.render_width != m_width || view.render_height != m_height)
        {
            release_coverage();
            m_coverage = m_device->create_texture({ .format = Format::R16Float,
                                                    .width = view.render_width,
                                                    .height = view.render_height,
                                                    .usage = { .storage = true, .color_target = true },
                                                    .name = "wire coverage" });
            m_width = view.render_width;
            m_height = view.render_height;
            m_device->bind_storage_image(WIRE_BINDING, m_coverage, 0);
        }
        if (m_frame.index == 0)
        {
            m_frame = m_device->create_buffer(
                { .size = sizeof(WireFrame), .usage = { .storage = true }, .name = "wire frame" }
            );
        }

        // Line widths are in output pixels, so a supersampled render draws them that many times wider.
        const float width = frame.look.line_width * static_cast<float>(view.supersample);
        WireFrame values;
        const mat4 clip = view.projection * view.view;
        for (size_t r = 0; r < 4; ++r)
        {
            values.clip.at(r) = { clip.m[0][r], clip.m[1][r], clip.m[2][r], clip.m[3][r] };
        }
        values.size = { static_cast<float>(view.render_width), static_cast<float>(view.render_height),
                        (width * 0.5f) + 0.5f, width * 0.5f };
        m_device->write_buffer(m_frame, 0, std::as_bytes(std::span(&values, 1)));

        // Primitives without a marked edge draw nothing, which can leave no command.
        if (!m_command_list.empty())
        {
            const std::span<const Command> commands(m_command_list);
            reserve(m_commands, m_command_capacity, commands.size_bytes(), { .indirect = true }, "wire commands");
            m_device->write_buffer(m_commands, 0, std::as_bytes(commands));
        }

        m_reads = { { .buffer = m_frame, .usage = Usage::StorageRead },
                    { .buffer = m_quad_indices, .usage = Usage::Index },
                    { .buffer = inputs.instances, .usage = Usage::StorageRead },
                    { .buffer = inputs.draws, .usage = Usage::StorageRead },
                    { .buffer = inputs.instance_draws, .usage = Usage::StorageRead },
                    { .buffer = geometry.positions(), .usage = Usage::StorageRead },
                    { .buffer = geometry.indices(), .usage = Usage::StorageRead },
                    { .buffer = geometry.records(), .usage = Usage::StorageRead } };
        m_device->bind_storage_buffer(WIRE_FRAME_BINDING, m_frame);
        m_device->bind_storage_buffer(POSITIONS_BINDING, geometry.positions());
        m_device->bind_storage_buffer(INDICES_BINDING, geometry.indices());
        m_device->bind_storage_buffer(PRIMITIVES_BINDING, geometry.records());
        if (m_segments.index != 0)
        {
            m_device->bind_storage_buffer(WIRE_SEGMENTS_BINDING, m_segments);
            m_reads.push_back({ .buffer = m_segments, .usage = Usage::StorageRead });
        }
        return true;
    }

    Pass WireLines::pass() const
    {
        std::vector<Access> accesses;
        if (!m_command_list.empty())
        {
            accesses.push_back({ .buffer = m_commands, .usage = Usage::Indirect });
            accesses.insert(accesses.end(), m_reads.begin(), m_reads.end());
        }
        return Pass{ .name = "wire lines",
                     .accesses = std::move(accesses),
                     .color_targets = { { .texture = m_coverage, .load = LoadOp::Clear } },
                     .width = m_width,
                     .height = m_height,
                     .record = [pipeline = m_pipeline, commands = m_commands, indices = m_quad_indices,
                                count = static_cast<uint32_t>(m_command_list.size())](Commands &c)
                     {
                         if (count == 0)
                         {
                             return;
                         }
                         c.bind(pipeline);
                         c.bind_index_buffer(indices, 0);
                         c.draw_indexed_indirect(commands, 0, count);
                     } };
    }
} // namespace render::gpu
