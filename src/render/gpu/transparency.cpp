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

        struct ResolvePush
        {
            uint32_t width = 0;
            uint32_t first_row = 0;
            uint32_t rows = 0;
            uint32_t unused = 0;
        };

        // visibility.slang's RasterPush, which the append raster's vertex shader reads.
        struct RasterPush
        {
            mat4 view;
            mat4 projection;
        };
        static_assert(sizeof(RasterPush) == MAX_PUSH_CONSTANT_BYTES);
        static_assert(sizeof(IndexedCommand) == 20);

        constexpr uint32_t GROUP_SIZE = 8; // transparent_resolve's numthreads per axis
        constexpr uint32_t NO_NODE = 0xFFFFFFFFU;
        constexpr uint64_t FIRST_COMMAND_CAPACITY = 16;
        // The node index is a uint; NO_NODE marks a list's end.
        constexpr uint64_t MAX_NODES = NO_NODE;
        constexpr uint32_t STRIP_ALIGNMENT = 32;

        template <size_t N> Shader shader(const uint32_t (&words)[N])
        {
            return { std::as_bytes(std::span(words)), "main" };
        }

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
        m_resolve = m_device->create_pipeline(ComputePipelineDesc{ .shader = shader(shaders::transparent_resolve),
                                                                   .push_constant_bytes = sizeof(ResolvePush),
                                                                   .name = "transparent resolve" });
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
        m_device->destroy(m_heads);
        m_device->destroy(m_transmittance);
        m_pool = {};
        m_heads = {};
        m_transmittance = {};
        m_capacity = 0;
        m_head_capacity = 0;
        m_capacity_width = 0;
        m_capacity_height = 0;
    }

    uint64_t Transparency::cap() const
    {
        const DeviceInfo &info = m_device->info();
        uint64_t limit = info.memory_budget / 4;
        if (m_pool_limit != 0)
        {
            limit = std::min(limit, m_pool_limit);
        }
        limit = std::min(limit, info.max_buffer_bytes);
        return std::max<uint64_t>(std::min(limit / NODE_BYTES, MAX_NODES), 1);
    }

    uint64_t Transparency::bytes() const
    {
        return (m_capacity * NODE_BYTES) + (m_head_capacity * sizeof(uint32_t)) +
               (uint64_t{ m_capacity_width } * m_capacity_height * sizeof(uint32_t)) + sizeof(State);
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
        const std::array<SpecConstant, 7> constants = shade_constants(variant);
        const PipelineHandle made = m_device->create_pipeline(RasterPipelineDesc{
            .vertex = shader(shaders::visibility_vertex),
            .fragment = shader(shaders::transparent_fragment),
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

    void Transparency::create_pool(uint64_t nodes)
    {
        m_device->destroy(m_pool);
        m_pool = {};
        m_capacity = 0;
        m_pool = m_device->create_buffer(
            { .size = nodes * NODE_BYTES, .usage = { .storage = true }, .name = "transparent nodes" }
        );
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
            write_state();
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
            const PrimitiveRange &placed = geometry.range(draw.mesh, draw.primitive);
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
        ShadeVariant variant = inputs.variant;
        variant.ground = false; // transparent fragments never shade the ground catcher
        for (size_t key = 0; key < m_buckets.size(); ++key)
        {
            const std::vector<IndexedCommand> &bucket = m_buckets.at(key);
            m_groups.at(key) = { .first = static_cast<uint32_t>(m_command_list.size()),
                                 .count = static_cast<uint32_t>(bucket.size()) };
            m_group_pipelines.at(key) = bucket.empty() ? PipelineHandle{} : pipeline_for(variant, key);
            m_command_list.insert(m_command_list.end(), bucket.begin(), bucket.end());
        }
        if (m_command_list.empty())
        {
            return false;
        }

        const std::span<const IndexedCommand> commands(m_command_list);
        if (commands.size_bytes() > m_command_capacity)
        {
            const auto grown = std::max<uint64_t>({ commands.size_bytes(), m_command_capacity * 2,
                                                    FIRST_COMMAND_CAPACITY * sizeof(IndexedCommand) });
            m_device->destroy(m_commands);
            m_commands = {};
            m_command_capacity = 0;
            m_commands =
                m_device->create_buffer({ .size = grown, .usage = { .indirect = true }, .name = "transparent commands" }
                );
            m_command_capacity = grown;
        }
        m_device->write_buffer(m_commands, 0, std::as_bytes(commands));

        const frame::View &view = frame.view;
        m_width = view.render_width;
        m_height = view.render_height;
        m_raster_push = { view.view, view.projection };
        m_positions = geometry.positions();
        m_indices = geometry.indices();
        m_depth = inputs.depth;
        m_radiance = inputs.radiance;
        m_append_reads.assign(inputs.reads.begin(), inputs.reads.end());

        // The targets keep the largest render size so far, as the visibility targets do.
        if (m_width > m_capacity_width || m_height > m_capacity_height)
        {
            const uint32_t width = std::max(m_width, m_capacity_width);
            const uint32_t height = std::max(m_height, m_capacity_height);
            m_device->destroy(m_transmittance);
            m_transmittance = {};
            m_capacity_width = 0;
            m_capacity_height = 0;
            m_transmittance = m_device->create_texture({ .format = Format::R32Uint,
                                                         .width = width,
                                                         .height = height,
                                                         .usage = { .storage = true },
                                                         .name = "transmittance" });
            m_capacity_width = width;
            m_capacity_height = height;
            m_device->bind_storage_image(TRANSMITTANCE_BINDING, m_transmittance, 0);
        }
        const uint64_t pixels = uint64_t{ m_width } * m_height;
        if (pixels > m_head_capacity)
        {
            m_device->destroy(m_heads);
            m_heads = {};
            m_head_capacity = 0;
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
        write_state();
        return true;
    }

    void Transparency::write_state()
    {
        const State state{ .count = 0, .capacity = static_cast<uint32_t>(m_capacity), .stride = m_width };
        m_device->write_buffer(m_state, 0, std::as_bytes(std::span(&state, 1)));
    }

    Pass Transparency::clear(uint32_t first_row, uint32_t rows) const
    {
        const uint64_t row_bytes = uint64_t{ m_width } * sizeof(uint32_t);
        return Pass{ .name = "transparent clear",
                     .accesses = { { .buffer = m_state, .usage = Usage::TransferDst },
                                   { .buffer = m_heads, .usage = Usage::TransferDst } },
                     .record = [state = m_state, heads = m_heads, offset = first_row * row_bytes,
                                size = rows * row_bytes](Commands &c)
                     {
                         c.fill_buffer(state, 0, sizeof(uint32_t), 0);
                         c.fill_buffer(heads, offset, size, NO_NODE);
                     } };
    }

    Pass Transparency::append(uint32_t first_row, uint32_t rows) const
    {
        Pass pass{
            .name = "transparent append",
            .accesses = { { .buffer = m_commands, .usage = Usage::Indirect },
                          { .buffer = m_positions, .usage = Usage::StorageRead },
                          { .buffer = m_indices, .usage = Usage::Index },
                          { .buffer = m_state, .usage = Usage::StorageReadWrite },
                          { .buffer = m_heads, .usage = Usage::StorageReadWrite },
                          { .buffer = m_pool, .usage = Usage::StorageWrite } },
            .depth_target = DepthTarget{ .texture = m_depth, .read_only = true },
            .width = m_width,
            .height = m_height,
        };
        pass.accesses.insert(pass.accesses.end(), m_append_reads.begin(), m_append_reads.end());
        pass.record = [pipelines = m_group_pipelines, groups = m_groups, push = m_raster_push, indices = m_indices,
                       commands = m_commands, width = m_width, first_row, rows](Commands &c)
        {
            c.set_scissor(0, first_row, width, rows);
            c.bind_index_buffer(indices, 0);
            for (size_t key = 0; key < pipelines.size(); ++key)
            {
                if (groups.at(key).count == 0)
                {
                    continue;
                }
                c.bind(pipelines.at(key));
                c.push_constants(std::as_bytes(std::span(push)));
                draw_commands(c, commands, groups.at(key));
            }
        };
        return pass;
    }

    Pass Transparency::resolve(uint32_t first_row, uint32_t rows) const
    {
        const ResolvePush push{ .width = m_width, .first_row = first_row, .rows = rows };
        return Pass{ .name = "transparent resolve",
                     .accesses = { { .buffer = m_state, .usage = Usage::StorageRead },
                                   { .buffer = m_heads, .usage = Usage::StorageRead },
                                   { .buffer = m_pool, .usage = Usage::StorageRead },
                                   { .texture = m_radiance, .usage = Usage::StorageReadWrite },
                                   { .texture = m_transmittance, .usage = Usage::StorageWrite } },
                     .record = [pipeline = m_resolve, push](Commands &c)
                     {
                         c.bind(pipeline);
                         c.push_constants(std::as_bytes(std::span(&push, 1)));
                         c.dispatch(
                             (push.width + GROUP_SIZE - 1) / GROUP_SIZE, (push.rows + GROUP_SIZE - 1) / GROUP_SIZE, 1
                         );
                     } };
    }

    std::array<Pass, 2> Transparency::count() const
    {
        return { Pass{ .name = "transparent count",
                       .accesses = { { .buffer = m_state, .usage = Usage::TransferSrc },
                                     { .buffer = m_count, .usage = Usage::TransferDst } },
                       .record = [state = m_state, count = m_count](Commands &c)
                       { c.copy_buffer(state, 0, count, 0, sizeof(uint32_t)); } },
                 Pass{ .name = "transparent count read",
                       .accesses = { { .buffer = m_count, .usage = Usage::HostRead } } } };
    }

    uint64_t Transparency::counted() const
    {
        uint32_t nodes = 0;
        std::memcpy(&nodes, m_device->mapped(m_count).data(), sizeof(nodes));
        return nodes;
    }
} // namespace render::gpu
