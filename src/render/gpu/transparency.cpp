#include "src/render/gpu/transparency.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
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
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace render::gpu
{
    namespace
    {
        // transparent.slang's State.
        struct State
        {
            uint32_t count = 0;
            uint32_t capacity = 0;
            uint32_t stride = 0; // head pointers per row
            uint32_t unused = 0;
        };

        // visibility.slang's RasterPush, which the append raster's vertex shader reads.
        struct RasterPush
        {
            mat4 view;
            mat4 projection;
        };
        static_assert(sizeof(RasterPush) == MAX_PUSH_CONSTANT_BYTES);

        constexpr uint32_t NO_NODE = 0xFFFFFFFFU;
        // Fills set bytes, and NO_NODE is this byte in every position.
        constexpr uint8_t NO_NODE_BYTE = 0xFF;
        static_assert(NO_NODE == NO_NODE_BYTE * 0x01010101U);
        constexpr uint64_t FIRST_COMMAND_CAPACITY = 16;
        constexpr uint64_t MAX_NODES = COUNT_LIMIT - 1;
        constexpr uint32_t STRIP_ALIGNMENT = 32;

        constexpr size_t group_key(bool cull_back, bool clockwise)
        {
            return (cull_back ? 2U : 0U) + (clockwise ? 1U : 0U);
        }
    } // namespace

    uint64_t grown_capacity(uint64_t needed, uint64_t cap)
    {
        const uint64_t grown = needed + ((needed + 1) / 2);
        return std::min(grown, cap);
    }

    uint32_t strip_rows(uint32_t height, uint64_t capacity, uint64_t needed)
    {
        if (needed == 0 || capacity >= needed)
        {
            return height;
        }
        // capacity < needed, so the share stays below the height.
        const auto share = static_cast<uint32_t>((uint64_t{ height } * capacity) / needed);
        const uint32_t aligned = std::max(share / STRIP_ALIGNMENT * STRIP_ALIGNMENT, STRIP_ALIGNMENT);
        return std::min(aligned, height);
    }

    Transparency::Transparency(Device &device, uint64_t pool_limit) : m_device(&device), m_pool_limit(pool_limit)
    {
        m_state = m_device->create_buffer(
            { .size = sizeof(State), .usage = { .storage = true, .transfer_src = true }, .name = "transparency state" }
        );
        m_count = m_device->create_buffer(
            { .size = sizeof(uint32_t), .usage = { .readback = true }, .name = "transparency count" }
        );
        m_device->bind_storage_buffer(STATE_BINDING, m_state);
    }

    Transparency::~Transparency()
    {
        release();
        m_device->destroy(m_state);
        m_device->destroy(m_count);
        m_device->destroy(m_commands);
    }

    void Transparency::release()
    {
        m_device->destroy(m_pool);
        m_device->destroy(m_extras);
        m_device->destroy(m_heads);
        m_pool = {};
        m_extras = {};
        m_heads = {};
        m_capacity = 0;
        m_head_capacity = 0;
        m_heads_filled = false;
    }

    uint64_t Transparency::cap() const
    {
        const DeviceInfo &info = m_device->info();
        uint64_t limit = info.memory_budget / 4;
        if (m_pool_limit != 0)
        {
            limit = std::min(limit, m_pool_limit);
        }
        const uint64_t node = NODE_BYTES + node_extras_bytes(m_facts);
        // Each buffer stays within the device's largest; the cap counts both.
        const uint64_t buffer_nodes = info.max_buffer_bytes / NODE_BYTES;
        return std::max<uint64_t>(std::min({ limit / node, buffer_nodes, MAX_NODES }), 1);
    }

    uint64_t Transparency::bytes() const
    {
        const uint64_t node = NODE_BYTES + node_extras_bytes(m_facts);
        return (m_capacity * node) + (m_head_capacity * sizeof(uint32_t)) + sizeof(State);
    }

    PipelineHandle Transparency::pipeline_for(const ShadeVariant &variant, size_t key)
    {
        const std::pair<ShadeVariant, size_t> wanted{ variant, key };
        const auto found = std::ranges::find(m_pipelines, wanted, &decltype(m_pipelines)::value_type::first);
        if (found != m_pipelines.end())
        {
            return found->second;
        }
        static constexpr std::array<const char *, 4> names = {
            "transparent cull none ccw",
            "transparent cull none cw",
            "transparent cull back ccw",
            "transparent cull back cw",
        };
        const std::array<SpecConstant, SHADE_CONSTANTS> constants = shade_constants(variant);
        const bool pulled = m_device->info().pulled_triangles;
        const PipelineHandle made = m_device->create_pipeline(RasterPipelineDesc{
            .vertex = pulled ? shaders::visibility_vertex_pulled : shaders::visibility_vertex,
            .fragment = pulled ? shaders::transparent_fragment_pulled : shaders::transparent_fragment,
            .constants = constants,
            .push_constant_bytes = sizeof(RasterPush),
            .cull = (key & 2U) != 0 ? CullMode::Back : CullMode::None,
            .front_face = (key & 1U) != 0 ? FrontFace::Clockwise : FrontFace::CounterClockwise,
            .depth_test = true,
            .depth_write = false,
            .color_formats = {},
            .name = names.at(key),
        });
        m_pipelines.emplace_back(wanted, made);
        return made;
    }

    bool Transparency::compile(const frame::FrameDesc &frame, const ShadeVariant &variant)
    {
        bool any = false;
        for (const frame::Draw &draw : frame.draws)
        {
            if (draw.draw_class == frame::DrawClass::Blend && draw.instance_count > 0)
            {
                static_cast<void>(pipeline_for(variant, group_key(draw.cull_back, draw.flip_winding)));
                any = true;
            }
        }
        return any;
    }

    void Transparency::create_pool(uint64_t nodes)
    {
        m_device->destroy(m_pool);
        m_device->destroy(m_extras);
        m_pool = {};
        m_extras = {};
        m_capacity = 0;
        m_pool = m_device->create_buffer(
            { .size = nodes * NODE_BYTES, .usage = { .storage = true }, .name = "transparent nodes" }
        );
        if (const uint64_t extras = node_extras_bytes(m_facts); extras > 0)
        {
            m_extras = m_device->create_buffer(
                { .size = nodes * extras, .usage = { .storage = true }, .name = "transparent node extras" }
            );
            m_device->bind_storage_buffer(NODE_EXTRAS_BINDING, m_extras);
        }
        m_capacity = nodes;
        m_device->bind_storage_buffer(NODES_BINDING, m_pool);
    }

    bool Transparency::grow_pool(uint64_t needed)
    {
        if (needed <= m_capacity)
        {
            return true;
        }
        const uint64_t nodes = grown_capacity(needed, cap());
        if (nodes > m_capacity)
        {
            create_pool(nodes);
        }
        return m_capacity >= needed;
    }

    bool Transparency::prepare(const frame::FrameDesc &frame, const TransparencyInputs &inputs)
    {
        for (std::vector<IndexedCommand> &bucket : m_buckets)
        {
            bucket.clear();
        }
        const SceneGeometry &geometry = *inputs.geometry;
        for (const frame::Draw &draw : frame.draws)
        {
            if (draw.draw_class != frame::DrawClass::Blend || draw.instance_count == 0)
            {
                continue;
            }
            const PrimitiveRange &placed = geometry.draw_range(draw);
            if (placed.index_count == 0)
            {
                continue;
            }
            // The node keeps the triangle in 30 bits beside the blend mode.
            if (placed.index_count / 3 > prep::MAX_PRIMITIVE_ELEMENTS)
            {
                throw std::invalid_argument("a blend draw's primitive has more triangles than a transparent node holds"
                );
            }
            m_buckets.at(group_key(draw.cull_back, draw.flip_winding))
                .push_back({ .index_count = placed.index_count,
                             .instance_count = draw.instance_count,
                             .first_index = placed.first_index,
                             .vertex_offset = static_cast<int32_t>(placed.first_vertex),
                             .first_instance = draw.first_instance });
        }
        m_command_list.clear();
        for (size_t key = 0; key < m_buckets.size(); ++key)
        {
            const std::vector<IndexedCommand> &bucket = m_buckets.at(key);
            m_groups.at(key) = { .first = static_cast<uint32_t>(m_command_list.size()),
                                 .count = static_cast<uint32_t>(bucket.size()) };
            m_group_pipelines.at(key) = bucket.empty() ? PipelineHandle{} : pipeline_for(inputs.variant, key);
            m_command_list.insert(m_command_list.end(), bucket.begin(), bucket.end());
        }
        if (m_command_list.empty())
        {
            return false;
        }

        const std::span<const std::byte> commands =
            triangle_records(m_command_list, m_device->info().pulled_triangles, m_pulled_list);
        if (commands.size() > m_command_capacity)
        {
            const auto grown = std::max<uint64_t>({ commands.size(), m_command_capacity * 2,
                                                    FIRST_COMMAND_CAPACITY * sizeof(IndexedCommand) });
            m_device->destroy(m_commands);
            m_commands = {};
            m_command_capacity = 0;
            m_commands =
                m_device->create_buffer({ .size = grown, .usage = { .indirect = true }, .name = "transparent commands" }
                );
            m_command_capacity = grown;
        }
        m_device->write_buffer(m_commands, 0, commands);

        const frame::View &view = frame.view;
        m_width = view.render_width;
        m_height = view.render_height;
        m_raster_push = { view.view, view.projection };
        m_positions = geometry.positions();
        m_indices = geometry.indices();
        m_depth = inputs.depth;
        m_append_reads.assign(inputs.reads.begin(), inputs.reads.end());

        const uint64_t pixels = uint64_t{ m_width } * m_height;
        if (pixels > m_head_capacity)
        {
            m_device->destroy(m_heads);
            m_heads = {};
            m_head_capacity = 0;
            m_heads_filled = false;
            m_heads = m_device->create_buffer(
                { .size = pixels * sizeof(uint32_t), .usage = { .storage = true }, .name = "transparent heads" }
            );
            m_head_capacity = pixels;
            m_device->bind_storage_buffer(HEADS_BINDING, m_heads);
        }
        // One node per four render pixels to start; a larger render starts it larger.
        const uint64_t start = std::min((pixels + 3) / 4, cap());
        if (start > m_capacity)
        {
            create_pool(start);
        }
        return true;
    }

    void Transparency::write_state()
    {
        const State state{ .count = 0, .capacity = static_cast<uint32_t>(m_capacity), .stride = m_width };
        m_device->write_buffer(m_state, 0, std::as_bytes(std::span(&state, 1)));
    }

    void Transparency::append_passes(std::vector<Pass> &passes, uint32_t first_row, uint32_t rows)
    {
        write_state();
        if (!m_heads_filled)
        {
            passes.push_back(Pass{ .name = "transparent clear",
                                   .accesses = { { .buffer = m_heads, .usage = Usage::TransferDst } },
                                   .record = [heads = m_heads, size = m_head_capacity * sizeof(uint32_t)](Commands &c)
                                   { c.fill_buffer(heads, 0, size, NO_NODE_BYTE); } });
            m_heads_filled = true;
        }

        Pass append{
            .name = "transparent append",
            .accesses = { { .buffer = m_commands, .usage = Usage::Indirect },
                          { .buffer = m_positions, .usage = Usage::StorageRead },
                          { .buffer = m_state, .usage = Usage::StorageReadWrite },
                          { .buffer = m_heads, .usage = Usage::StorageReadWrite },
                          { .buffer = m_pool, .usage = Usage::StorageWrite } },
            .depth_target = DepthTarget{ .texture = m_depth, .read_only = true },
            .width = m_width,
            .height = m_height,
        };
        // Pulled vertices read the draws, instance draws, primitive records and indices, all in
        // shading's reads.
        const bool pulled = m_device->info().pulled_triangles;
        if (!pulled)
        {
            append.accesses.push_back({ .buffer = m_indices, .usage = Usage::Index });
        }
        if (m_facts.present)
        {
            append.accesses.push_back({ .buffer = m_extras, .usage = Usage::StorageWrite });
        }
        append.accesses.insert(append.accesses.end(), m_append_reads.begin(), m_append_reads.end());
        append.record = [pipelines = m_group_pipelines, groups = m_groups, push = m_raster_push, indices = m_indices,
                         commands = m_commands, width = m_width, pulled, first_row, rows](Commands &c)
        {
            c.set_scissor(0, first_row, width, rows);
            if (!pulled)
            {
                c.bind_index_buffer(indices, 0);
            }
            for (size_t key = 0; key < pipelines.size(); ++key)
            {
                if (groups.at(key).count == 0)
                {
                    continue;
                }
                c.bind(pipelines.at(key));
                c.push_constants(std::as_bytes(std::span(push)));
                draw_triangles(c, commands, groups.at(key), pulled);
            }
        };
        passes.push_back(std::move(append));

        passes.push_back(Pass{ .name = "transparent count",
                               .accesses = { { .buffer = m_state, .usage = Usage::TransferSrc },
                                             { .buffer = m_count, .usage = Usage::TransferDst } },
                               .record = [state = m_state, count = m_count](Commands &c)
                               { c.copy_buffer(state, 0, count, 0, sizeof(uint32_t)); } });
        passes.push_back(Pass{ .name = "transparent count read",
                               .accesses = { { .buffer = m_count, .usage = Usage::HostRead } } });
    }

    std::vector<Access> Transparency::lists() const
    {
        std::vector<Access> out = { { .buffer = m_state, .usage = Usage::StorageRead },
                                    { .buffer = m_heads, .usage = Usage::StorageReadWrite },
                                    { .buffer = m_pool, .usage = Usage::StorageRead } };
        if (m_facts.present)
        {
            out.push_back({ .buffer = m_extras, .usage = Usage::StorageRead });
        }
        return out;
    }

    uint64_t Transparency::counted() const
    {
        uint32_t nodes = 0;
        std::memcpy(&nodes, m_device->mapped(m_count).data(), sizeof(nodes));
        return std::min<uint64_t>(nodes, COUNT_LIMIT);
    }
} // namespace render::gpu
