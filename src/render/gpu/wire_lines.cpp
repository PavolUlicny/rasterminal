#include "src/render/gpu/wire_lines.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/shading.h"
#include "src/render/gpu/visibility.h"
#include "src/scene/types.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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
        // wire_lines.slang's WireFrame.
        struct WireFrame
        {
            std::array<std::array<float, 4>, 4> clip{}; // rows x, y, z and w of projection times view
            std::array<float, 4> size{};                // render width and height, quad and line half widths
        };
        static_assert(sizeof(WireFrame) == 80);

        constexpr uint64_t FIRST_CAPACITY = 64;

        template <size_t N> Shader shader(const uint32_t (&words)[N])
        {
            return { std::as_bytes(std::span(words)), "main" };
        }
    } // namespace

    WireLines::~WireLines()
    {
        release();
    }

    uint64_t WireLines::bytes() const
    {
        if (m_coverage.index == 0)
        {
            return 0;
        }
        return (uint64_t{ m_width } * m_height * WIRE_BYTES_PER_PIXEL) + sizeof(WireFrame) + m_command_capacity +
               m_draw_capacity + m_deformed_capacity;
    }

    void WireLines::release()
    {
        m_device->destroy(m_coverage);
        for (const BufferHandle buffer : { m_frame, m_commands, m_draws, m_deformed })
        {
            m_device->destroy(buffer);
        }
        m_coverage = {};
        m_frame = {};
        m_commands = {};
        m_draws = {};
        m_deformed = {};
        m_command_capacity = 0;
        m_draw_capacity = 0;
        m_deformed_capacity = 0;
        m_uploaded_first.clear();
        m_width = 0;
        m_height = 0;
    }

    // Grows by doubling, so counts that creep up do not recreate every frame. Returns whether it
    // created a new buffer, whose contents are undefined.
    bool
    WireLines::reserve(BufferHandle &buffer, uint64_t &capacity, uint64_t size, BufferUsage usage, const char *name)
    {
        if (size <= capacity)
        {
            return false;
        }
        const uint64_t grown = std::max({ size, capacity * 2, FIRST_CAPACITY });
        m_device->destroy(buffer);
        buffer = {};
        capacity = 0;
        buffer = m_device->create_buffer({ .size = grown, .usage = usage, .name = name });
        capacity = grown;
        return true;
    }

    bool WireLines::prepare(const frame::FrameDesc &frame, const WireInputs &inputs)
    {
        const SceneGeometry &geometry = *inputs.geometry;
        m_command_list.clear();
        m_draw_list.assign(std::max<size_t>(frame.draws.size(), 1), SceneGeometry::NONE);
        m_deformed_first.assign(frame.deformed.size(), SceneGeometry::NONE);
        uint64_t deformed_count = 0;
        if (frame.look.style == frame::Style::Wireframe)
        {
            for (size_t d = 0; d < frame.draws.size(); ++d)
            {
                const frame::Draw &draw = frame.draws[d];
                const bool triangles = draw.draw_class == frame::DrawClass::Opaque ||
                                       draw.draw_class == frame::DrawClass::Mask ||
                                       draw.draw_class == frame::DrawClass::Blend;
                if (!triangles || draw.instance_count == 0)
                {
                    continue;
                }
                const PrimitiveRange &placed = geometry.range(draw.mesh, draw.primitive);
                const uint64_t count = uint64_t{ placed.index_count } / 3;
                if (count == 0)
                {
                    continue;
                }
                if (count > std::numeric_limits<uint32_t>::max() / WIRE_VERTICES)
                {
                    throw std::runtime_error("a primitive has more triangles than the GPU draws as Wireframe lines");
                }
                if (draw.deformed != scene::NONE)
                {
                    if (draw.deformed >= frame.deformed.size() ||
                        frame.deformed[draw.deformed].positions.size() != placed.vertex_count)
                    {
                        throw std::invalid_argument("a draw's deformed positions are not one per vertex");
                    }
                    uint32_t &first = m_deformed_first[draw.deformed];
                    if (first == SceneGeometry::NONE)
                    {
                        if (deformed_count + placed.vertex_count > std::numeric_limits<uint32_t>::max())
                        {
                            throw std::runtime_error("the deformed positions outgrow the GPU Wireframe lines' buffer");
                        }
                        first = static_cast<uint32_t>(deformed_count);
                        deformed_count += placed.vertex_count;
                    }
                    m_draw_list[d] = first;
                }
                m_command_list.push_back({ .vertex_count = static_cast<uint32_t>(count) * WIRE_VERTICES,
                                           .instance_count = draw.instance_count,
                                           .first_vertex = 0,
                                           .first_instance = draw.first_instance });
            }
        }
        const frame::View &view = frame.view;
        if (m_command_list.empty())
        {
            release();
            return false;
        }
        if (m_pipeline.index == 0)
        {
            m_pipeline = m_device->create_pipeline(RasterPipelineDesc{
                .vertex = shader(shaders::wire_vertex),
                .fragment = shader(shaders::wire_fragment),
                .depth_test = false,
                .depth_write = false,
                .color_formats = { Format::R16Float },
                .depth_format = std::nullopt,
                .premultiplied_over = true,
                .name = "wire lines",
            });
        }
        if (view.render_width != m_width || view.render_height != m_height)
        {
            m_device->destroy(m_coverage);
            m_coverage = {};
            m_width = 0;
            m_height = 0;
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

        const std::span<const DrawCommand> commands(m_command_list);
        reserve(m_commands, m_command_capacity, commands.size_bytes(), { .indirect = true }, "wire commands");
        m_device->write_buffer(m_commands, 0, std::as_bytes(commands));
        const std::span<const uint32_t> draws(m_draw_list);
        reserve(m_draws, m_draw_capacity, draws.size_bytes(), { .storage = true }, "wire draws");
        m_device->write_buffer(m_draws, 0, std::as_bytes(draws));

        m_reads = { { .buffer = m_frame, .usage = Usage::StorageRead },
                    { .buffer = m_draws, .usage = Usage::StorageRead },
                    { .buffer = inputs.instances, .usage = Usage::StorageRead },
                    { .buffer = inputs.draws, .usage = Usage::StorageRead },
                    { .buffer = inputs.instance_draws, .usage = Usage::StorageRead },
                    { .buffer = geometry.positions(), .usage = Usage::StorageRead },
                    { .buffer = geometry.indices(), .usage = Usage::StorageRead },
                    { .buffer = geometry.edge_masks(), .usage = Usage::StorageRead },
                    { .buffer = geometry.records(), .usage = Usage::StorageRead } };
        m_device->bind_storage_buffer(WIRE_FRAME_BINDING, m_frame);
        m_device->bind_storage_buffer(WIRE_DRAWS_BINDING, m_draws);
        m_device->bind_storage_buffer(POSITIONS_BINDING, geometry.positions());
        m_device->bind_storage_buffer(INDICES_BINDING, geometry.indices());
        m_device->bind_storage_buffer(EDGE_MASKS_BINDING, geometry.edge_masks());
        m_device->bind_storage_buffer(PRIMITIVES_BINDING, geometry.records());
        if (deformed_count > 0)
        {
            // The buffer keeps last frame's positions: an entry is written again only when it
            // changed, moved, or the buffer is new.
            const bool grown = reserve(
                m_deformed, m_deformed_capacity, deformed_count * sizeof(vec3), { .storage = true },
                "deformed positions"
            );
            const bool fresh = grown || m_uploaded_first != m_deformed_first;
            for (size_t e = 0; e < m_deformed_first.size(); ++e)
            {
                const uint32_t first = m_deformed_first[e];
                if (first != SceneGeometry::NONE && (fresh || frame.deformed[e].changed))
                {
                    m_device->write_buffer(
                        m_deformed, uint64_t{ first } * sizeof(vec3),
                        std::as_bytes(std::span(frame.deformed[e].positions))
                    );
                }
            }
            m_device->bind_storage_buffer(DEFORMED_POSITIONS_BINDING, m_deformed);
            m_reads.push_back({ .buffer = m_deformed, .usage = Usage::StorageRead });
        }
        m_uploaded_first = m_deformed_first;
        return true;
    }

    Pass WireLines::pass() const
    {
        std::vector<Access> accesses = { { .buffer = m_commands, .usage = Usage::Indirect } };
        accesses.insert(accesses.end(), m_reads.begin(), m_reads.end());
        return Pass{ .name = "wire lines",
                     .accesses = std::move(accesses),
                     .color_targets = { { .texture = m_coverage, .load = LoadOp::Clear } },
                     .width = m_width,
                     .height = m_height,
                     .record = [pipeline = m_pipeline, commands = m_commands,
                                count = static_cast<uint32_t>(m_command_list.size())](Commands &c)
                     {
                         c.bind(pipeline);
                         draw_quads(c, commands, 0, { .first = 0, .count = count });
                     } };
    }
} // namespace render::gpu
