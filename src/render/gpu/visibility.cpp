#include "src/render/gpu/visibility.h"

#include "src/frame/frame_desc.h"
#include "src/frame/shadows.h"
#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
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
        static_assert(std::is_trivially_copyable_v<frame::InstanceTransform>);
        static_assert(sizeof(ClipRecord) == 64);
        static_assert(sizeof(DrawCommand) == 16);
        static_assert(sizeof(IndexedCommand) == 20);
        constexpr uint64_t DRAW_RECORD_BYTES = 16;
        constexpr uint64_t PROBE_BYTES = 16;
        // visibility.slang's two ground triangles.
        constexpr uint32_t GROUND_VERTICES = 6;
        constexpr uint64_t FIRST_INSTANCE_CAPACITY = 64;

        // surface.slang's DRAW_LIFTED and DRAW_KIND_SHIFT.
        constexpr uint32_t LIFTED = 2;
        constexpr uint32_t KIND_SHIFT = 2;

        // Visibility::m_pipelines: the first masked one, which is also how many each way to cast has.
        constexpr size_t MASKED_PIPELINES = 4;
        // Visibility::m_groups: the first masked one.
        constexpr size_t MASKED_GROUPS = MASKED_PIPELINES * 3;

        size_t group_of(const frame::Draw &draw)
        {
            const bool masked = draw.draw_class == frame::DrawClass::Mask;
            size_t casters = 0;
            if (draw.casters != frame::CasterFaces::Both)
            {
                casters = frame::casters_clockwise(draw, frame::ShadowMapKind::Orthographic) ? 2 : 1;
            }
            return (masked ? MASKED_GROUPS : 0U) + (casters * MASKED_PIPELINES) + (draw.cull_back ? 2U : 0U) +
                   (draw.flip_winding ? 1U : 0U);
        }

        // Of a points or lines draw.
        DrawKind quad_kind(const frame::Draw &draw)
        {
            if (draw.draw_class == frame::DrawClass::Lines)
            {
                return DrawKind::Lines;
            }
            return draw.point_shape == frame::PointShape::Sphere ? DrawKind::Spheres : DrawKind::Circles;
        }

        constexpr size_t pipeline_of(size_t group)
        {
            return (group >= MASKED_GROUPS ? MASKED_PIPELINES : 0U) + (group % MASKED_PIPELINES);
        }
    } // namespace

    std::span<const std::byte>
    triangle_records(std::span<const IndexedCommand> commands, bool pulled_triangles, std::vector<DrawCommand> &pulled)
    {
        if (!pulled_triangles)
        {
            return std::as_bytes(commands);
        }
        pulled.resize(commands.size());
        std::ranges::transform(
            commands, pulled.begin(),
            [](const IndexedCommand &command)
            {
                return DrawCommand{ .vertex_count = command.index_count,
                                    .instance_count = command.instance_count,
                                    .first_vertex = 0,
                                    .first_instance = command.first_instance };
            }
        );
        return std::as_bytes(std::span<const DrawCommand>(pulled));
    }

    void draw_triangles(Commands &c, BufferHandle commands, CommandRange range, bool pulled_triangles)
    {
        if (pulled_triangles)
        {
            draw_non_indexed(c, commands, 0, range);
        }
        else
        {
            c.draw_indexed_indirect(commands, uint64_t{ range.first } * sizeof(IndexedCommand), range.count);
        }
    }

    void draw_non_indexed(Commands &c, BufferHandle commands, uint64_t offset, CommandRange range)
    {
        c.draw_indirect(commands, offset + (uint64_t{ range.first } * sizeof(DrawCommand)), range.count);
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

    Visibility::Visibility(Device &device) : m_device(&device), m_pulled(device.info().pulled_triangles)
    {
        static_assert(sizeof(Texel) == 12);
        for (size_t pipeline = 0; pipeline < MASKED_PIPELINES; ++pipeline)
        {
            need_pipeline(pipeline);
        }
        m_probe_pipeline = m_device->create_pipeline(ComputePipelineDesc{
            .shader = shaders::visibility_probe, .push_constant_bytes = sizeof(ProbePush), .name = "probe" });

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
            m_commands, m_command_capacity, FIRST_INSTANCE_CAPACITY * sizeof(IndexedCommand), { .indirect = true },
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
    }

    Visibility::~Visibility()
    {
        for (const BufferHandle buffer :
             { m_instances, m_commands, m_draws, m_instance_draws, m_clip, m_ground, m_probe, m_probe_readback })
        {
            m_device->destroy(buffer);
        }
        m_device->destroy(m_depth);
        m_device->destroy(m_ids);
    }

    void Visibility::need_pipeline(size_t pipeline)
    {
        if (m_pipelines.at(pipeline).index != 0)
        {
            return;
        }
        static constexpr std::array<const char *, PIPELINES> names = {
            "visibility cull none ccw",        "visibility cull none cw",         "visibility cull back ccw",
            "visibility cull back cw",         "visibility masked cull none ccw", "visibility masked cull none cw",
            "visibility masked cull back ccw", "visibility masked cull back cw",
        };
        const bool masked = pipeline >= MASKED_PIPELINES;
        const RasterPipelineDesc desc{
            .vertex = m_pulled ? shaders::visibility_vertex_pulled : shaders::visibility_vertex,
            .fragment = masked ? (m_pulled ? shaders::visibility_masked_pulled : shaders::visibility_masked)
                               : (m_pulled ? shaders::visibility_fragment_pulled : shaders::visibility_fragment),
            .push_constant_bytes = sizeof(RasterPush),
            .cull = (pipeline & 2U) != 0 ? CullMode::Back : CullMode::None,
            .front_face = (pipeline & 1U) != 0 ? FrontFace::Clockwise : FrontFace::CounterClockwise,
            .color_formats = { Format::RG32Uint },
            .name = names.at(pipeline),
        };
        m_pipelines.at(pipeline) = m_device->create_pipeline(desc);
    }

    // `kind` is DrawKind::Circles, Spheres or Lines less one. Quads face either way, so nothing is
    // culled.
    void Visibility::need_quad_pipeline(size_t kind)
    {
        if (m_quad_pipelines.at(kind).index != 0)
        {
            return;
        }
        static constexpr std::array<const char *, 3> names = { "visibility circles", "visibility spheres",
                                                               "visibility lines" };
        const bool lines = kind == 2;
        const RasterPipelineDesc desc{
            .vertex = lines ? shaders::visibility_lines : shaders::visibility_points,
            .fragment = kind == 0   ? shaders::visibility_circle
                        : kind == 1 ? shaders::visibility_sphere
                                    : shaders::visibility_impostor,
            .push_constant_bytes = sizeof(RasterPush),
            .color_formats = { Format::RG32Uint },
            .name = names.at(kind),
        };
        m_quad_pipelines.at(kind) = m_device->create_pipeline(desc);
    }

    void Visibility::need_ground_pipeline()
    {
        if (m_ground_pipeline.index != 0)
        {
            return;
        }
        m_ground_pipeline = m_device->create_pipeline(RasterPipelineDesc{
            .vertex = m_pulled ? shaders::visibility_ground_pulled : shaders::visibility_ground,
            .fragment = m_pulled ? shaders::visibility_fragment_pulled : shaders::visibility_fragment,
            .push_constant_bytes = sizeof(RasterPush),
            .cull = CullMode::Back,
            .front_face = FrontFace::CounterClockwise,
            .color_formats = { Format::RG32Uint },
            .name = "visibility ground",
        });
    }

    void Visibility::compile(const frame::FrameDesc &frame)
    {
        const bool wireframe = frame.look.style == frame::Style::Wireframe;
        for (const frame::Draw &draw : frame.draws)
        {
            if (draw.instance_count == 0)
            {
                continue;
            }
            switch (draw.draw_class)
            {
            case frame::DrawClass::Points:
            case frame::DrawClass::Lines:
                need_quad_pipeline(static_cast<size_t>(quad_kind(draw)) - 1);
                break;
            case frame::DrawClass::Opaque:
            case frame::DrawClass::Mask:
                if (!wireframe)
                {
                    need_pipeline(pipeline_of(group_of(draw)));
                }
                break;
            case frame::DrawClass::Blend:
                break;
            }
        }
        if (frame.ground.on && !wireframe)
        {
            need_ground_pipeline();
        }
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
        release_targets();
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

    void Visibility::release_targets()
    {
        m_device->destroy(m_depth);
        m_device->destroy(m_ids);
        m_depth = {};
        m_ids = {};
        m_capacity_width = 0;
        m_capacity_height = 0;
        clear_frame();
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

        for (std::vector<IndexedCommand> &bucket : m_buckets)
        {
            bucket.clear();
        }
        for (std::vector<DrawCommand> &bucket : m_quad_buckets)
        {
            bucket.clear();
        }
        m_lines = false;
        // The Wireframe style draws its triangles as lines only: they keep their tables for the
        // lines pass but stay out of the raster.
        const bool wireframe = frame.look.style == frame::Style::Wireframe;
        // The table lists every draw, so the index in it is the frame's draw index.
        m_draw_records.clear();
        m_instance_draw_list.assign(instances.size(), 0);
        for (size_t d = 0; d < frame.draws.size(); ++d)
        {
            const frame::Draw &draw = frame.draws[d];
            std::array<uint32_t, 4> &record = m_draw_records.emplace_back(std::array<uint32_t, 4>{
                SceneGeometry::NONE, draw.material,
                (draw.flip_winding ? 1U : 0U) | (draw.casters != frame::CasterFaces::Both ? LIFTED : 0U), 0 });
            if (draw.instance_count == 0)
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
            record[0] = geometry.draw_record(draw);
            std::fill_n(
                m_instance_draw_list.begin() + static_cast<ptrdiff_t>(draw.first_instance), draw.instance_count,
                static_cast<uint32_t>(d)
            );
            const PrimitiveRange &placed = geometry.draw_range(draw);
            if (draw.draw_class == frame::DrawClass::Points || draw.draw_class == frame::DrawClass::Lines)
            {
                // Points and lines are opaque whatever their material. Their sizes are output
                // pixels, so a supersampled render draws them that many times larger.
                const bool points = draw.draw_class == frame::DrawClass::Points;
                const DrawKind kind = quad_kind(draw);
                record[2] |= static_cast<uint32_t>(kind) << KIND_SHIFT;
                record[3] = std::bit_cast<uint32_t>(draw.size * static_cast<float>(view.supersample));
                // The stream limits keep six vertices per element within 32 bits: a point is a
                // 12-byte position and a segment two 4-byte indices.
                const uint32_t elements = points ? placed.vertex_count : placed.index_count / 2;
                if (elements > 0)
                {
                    m_quad_buckets.at(static_cast<size_t>(kind) - 1)
                        .push_back({ .vertex_count = elements * QUAD_VERTICES,
                                     .instance_count = draw.instance_count,
                                     .first_vertex = 0,
                                     .first_instance = draw.first_instance });
                    m_lines = m_lines || !points;
                }
                continue;
            }
            // Blend draws get their tables here for transparent fragments to shade with, and
            // raster in the transparency passes.
            const bool blended = draw.draw_class == frame::DrawClass::Blend;
            if (placed.index_count == 0 || blended || wireframe)
            {
                continue;
            }
            m_buckets.at(group_of(draw))
                .push_back({ .index_count = placed.index_count,
                             .instance_count = draw.instance_count,
                             .first_index = placed.first_index,
                             .vertex_offset = static_cast<int32_t>(placed.first_vertex),
                             .first_instance = draw.first_instance });
        }

        m_command_list.clear();
        bool any_masked = false;
        for (size_t group = 0; group < m_buckets.size(); ++group)
        {
            const std::vector<IndexedCommand> &bucket = m_buckets.at(group);
            if (!bucket.empty())
            {
                need_pipeline(pipeline_of(group));
            }
            any_masked = any_masked || (group >= MASKED_GROUPS && !bucket.empty());
            m_groups.at(group) = { static_cast<uint32_t>(m_command_list.size()), static_cast<uint32_t>(bucket.size()) };
            m_command_list.insert(m_command_list.end(), bucket.begin(), bucket.end());
        }
        m_ground_on = frame.ground.on && !wireframe;
        if (m_ground_on)
        {
            need_ground_pipeline();
            const frame::GroundPlane &plane = frame.ground;
            const std::array<float, 4> values = { plane.center.x, plane.center.y, plane.center.z, plane.half_extent };
            m_device->write_buffer(m_ground, 0, std::as_bytes(std::span(values)));
        }
        m_quad_list.clear();
        for (size_t kind = 0; kind < m_quad_buckets.size(); ++kind)
        {
            const std::vector<DrawCommand> &bucket = m_quad_buckets.at(kind);
            if (!bucket.empty())
            {
                need_quad_pipeline(kind);
            }
            m_quad_groups.at(kind) = { static_cast<uint32_t>(m_quad_list.size()),
                                       static_cast<uint32_t>(bucket.size()) };
            m_quad_list.insert(m_quad_list.end(), bucket.begin(), bucket.end());
        }
        const std::span<const std::byte> triangles = triangle_records(m_command_list, m_pulled, m_pulled_list);
        const std::span<const DrawCommand> quads(m_quad_list);
        constexpr DrawCommand ground{ .vertex_count = GROUND_VERTICES, .instance_count = 1 };
        m_quad_offset = triangles.size();
        reserve_buffer(
            m_commands, m_command_capacity, triangles.size() + quads.size_bytes() + sizeof(ground),
            { .indirect = true }, "indirect commands"
        );
        m_device->write_buffer(m_commands, 0, triangles);
        m_device->write_buffer(m_commands, m_quad_offset, std::as_bytes(quads));
        if (m_ground_on)
        {
            m_device->write_buffer(
                m_commands, m_quad_offset + quads.size_bytes(), std::as_bytes(std::span(&ground, 1))
            );
        }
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

        m_triangle_reads.clear();
        m_masked_reads.clear();
        m_quad_reads.clear();
        if (!m_command_list.empty())
        {
            if (m_pulled)
            {
                // A triangle draw names an uploaded primitive with indices.
                m_device->bind_storage_buffer(PRIMITIVES_BINDING, geometry.records());
                m_device->bind_storage_buffer(INDICES_BINDING, m_indices);
                m_triangle_reads = { { .buffer = m_draws, .usage = Usage::StorageRead },
                                     { .buffer = m_instance_draws, .usage = Usage::StorageRead },
                                     { .buffer = geometry.records(), .usage = Usage::StorageRead },
                                     { .buffer = m_indices, .usage = Usage::StorageRead } };
            }
            else
            {
                m_triangle_reads = { { .buffer = m_indices, .usage = Usage::Index } };
            }
        }
        if (!any_masked && m_quad_list.empty())
        {
            return;
        }
        const ClipRecord clip{ .rows = clip_rows(view),
                               .size = { static_cast<float>(view.render_width), static_cast<float>(view.render_height),
                                         0.0f, 0.0f } };
        m_device->write_buffer(m_clip, 0, std::as_bytes(std::span(&clip, 1)));
        const std::array<Access, 3> tables = { { { .buffer = m_clip, .usage = Usage::StorageRead },
                                                 { .buffer = m_draws, .usage = Usage::StorageRead },
                                                 { .buffer = m_instance_draws, .usage = Usage::StorageRead } } };
        if (!m_quad_list.empty())
        {
            // A point or line draw names an uploaded primitive, so its scene buffers exist.
            m_device->bind_storage_buffer(PRIMITIVES_BINDING, geometry.records());
            m_quad_reads.assign(tables.begin(), tables.end());
            m_quad_reads.push_back({ .buffer = geometry.records(), .usage = Usage::StorageRead });
            if (m_lines)
            {
                m_device->bind_storage_buffer(INDICES_BINDING, m_indices);
                m_quad_reads.push_back({ .buffer = m_indices, .usage = Usage::StorageRead });
            }
        }
        if (!any_masked)
        {
            return;
        }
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
        m_masked_reads.assign(tables.begin(), tables.end());
        for (const auto &[binding, buffer] : buffers)
        {
            m_device->bind_storage_buffer(binding, buffer);
            m_masked_reads.push_back({ .buffer = buffer, .usage = Usage::StorageRead });
        }
    }

    CommandRange Visibility::commands_of(size_t first_group, size_t last_group) const
    {
        uint32_t count = 0;
        for (size_t group = first_group; group < last_group; ++group)
        {
            count += m_groups.at(group).count;
        }
        return { .first = m_groups.at(first_group).first, .count = count };
    }

    CasterDraws Visibility::caster_draws() const
    {
        const auto casting = [this](size_t first_group)
        { return commands_of(first_group, first_group + MASKED_PIPELINES); };
        std::array<CommandRange, 4> lifted;
        for (const bool masked : { false, true })
        {
            for (const bool clockwise : { false, true })
            {
                lifted.at(CasterDraws::lifted_key(masked, clockwise)) =
                    casting((masked ? MASKED_GROUPS : 0U) + ((clockwise ? 2U : 1U) * MASKED_PIPELINES));
            }
        }
        return { .positions = m_positions,
                 .instances = m_instances,
                 .indices = m_indices,
                 .commands = m_commands,
                 .opaque = casting(0),
                 .masked = casting(MASKED_GROUPS),
                 .lifted = lifted,
                 .triangle_reads = m_triangle_reads,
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
        if (!rasters())
        {
            return pass;
        }
        pass.accesses = { { .buffer = m_commands, .usage = Usage::Indirect } };
        const CommandRange scene = commands_of(0, m_groups.size());
        if (scene.count > 0 || !m_quad_list.empty())
        {
            pass.accesses.push_back({ .buffer = m_positions, .usage = Usage::StorageRead });
            pass.accesses.push_back({ .buffer = m_instances, .usage = Usage::StorageRead });
        }
        if (scene.count > 0)
        {
            pass.accesses.insert(pass.accesses.end(), m_triangle_reads.begin(), m_triangle_reads.end());
            pass.accesses.insert(pass.accesses.end(), m_masked_reads.begin(), m_masked_reads.end());
        }
        pass.accesses.insert(pass.accesses.end(), m_quad_reads.begin(), m_quad_reads.end());
        if (m_ground_on)
        {
            pass.accesses.push_back({ .buffer = m_ground, .usage = Usage::StorageRead });
        }
        pass.record = [pipelines = m_pipelines, groups = m_groups, quad_pipelines = m_quad_pipelines,
                       quad_groups = m_quad_groups, quad_offset = m_quad_offset, push = m_raster_push,
                       indices = m_indices, commands = m_commands, scene, pulled = m_pulled,
                       ground = m_ground_on ? m_ground_pipeline : PipelineHandle{},
                       ground_command = static_cast<uint32_t>(m_quad_list.size())](Commands &c)
        {
            if (scene.count > 0 && !pulled)
            {
                c.bind_index_buffer(indices, 0);
            }
            for (size_t group = 0; group < groups.size(); ++group)
            {
                if (groups.at(group).count == 0)
                {
                    continue;
                }
                c.bind(pipelines.at(pipeline_of(group)));
                c.push_constants(std::as_bytes(std::span(push)));
                draw_triangles(c, commands, groups.at(group), pulled);
            }
            for (size_t kind = 0; kind < quad_pipelines.size(); ++kind)
            {
                const CommandRange &group = quad_groups.at(kind);
                if (group.count == 0)
                {
                    continue;
                }
                c.bind(quad_pipelines.at(kind));
                c.push_constants(std::as_bytes(std::span(push)));
                draw_non_indexed(c, commands, quad_offset, group);
            }
            // After the scene, so the plane's hidden pixels fail the depth test early.
            if (ground.index != 0)
            {
                c.bind(ground);
                c.push_constants(std::as_bytes(std::span(push)));
                draw_non_indexed(c, commands, quad_offset, { .first = ground_command, .count = 1 });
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
