#pragma once

// The visibility raster on the GPU: depth and a 64-bit id per render pixel for the frame's opaque
// and masked triangles, its points and line segments as screen-aligned quads, and the ground
// catcher, the frame's draw tables and indirect commands that shading, the shadow maps and the
// Wireframe lines read too, and the one-texel reads behind Backend::id_at and depth_at. Blend draws
// are in the tables but not in the raster: transparency draws them against the depth target. The
// Wireframe style keeps every triangle draw and the ground out of the raster.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/queries.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace render::gpu
{
    // Set 0 storage buffers of visibility.slang and surface.slang; shading.h has those only shading
    // reads.
    inline constexpr uint32_t POSITIONS_BINDING = 0;
    inline constexpr uint32_t INSTANCES_BINDING = 1;
    inline constexpr uint32_t PROBE_BINDING = 2;
    inline constexpr uint32_t INDICES_BINDING = 3;
    inline constexpr uint32_t COLORS_BINDING = 5;
    inline constexpr uint32_t UVS_BINDING = 6;
    inline constexpr uint32_t PRIMITIVES_BINDING = 7;
    inline constexpr uint32_t UV_SETS_BINDING = 8;
    inline constexpr uint32_t DRAWS_BINDING = 9;
    inline constexpr uint32_t INSTANCE_DRAWS_BINDING = 10;
    inline constexpr uint32_t MATERIALS_BINDING = 11;
    inline constexpr uint32_t CLIP_BINDING = 17;
    inline constexpr uint32_t GROUND_BINDING = 18; // frame::GroundPlane's center and half extent
    // The id target as a storage image, for the composite and the probe.
    inline constexpr uint32_t ID_BINDING = FIRST_STORAGE_IMAGE_BINDING + 1;
    // The bindless slot holding the depth target.
    inline constexpr uint32_t DEPTH_SLOT = 0;
    // Id x of a pixel no geometry covers, and of a ground catcher pixel, whose id y is its
    // triangle.
    inline constexpr uint32_t NO_GEOMETRY = 0xFFFFFFFFU;
    inline constexpr uint32_t GROUND = 0xFFFFFFFEU;

    // What a draw-table entry draws, in its flags above DRAW_LIFTED (surface.slang's DRAW_).
    enum class DrawKind : uint8_t
    {
        Triangles,
        Circles,
        Spheres,
        Lines,
    };

    // Vertices each point or segment draws as a quad.
    inline constexpr uint32_t QUAD_VERTICES = 6;
    // VkDrawIndirectCommand: vertex count, instance count, first vertex, first instance.
    struct DrawCommand
    {
        uint32_t vertex_count = 0;
        uint32_t instance_count = 0;
        uint32_t first_vertex = 0;
        uint32_t first_instance = 0;
    };

    // Rows x, y and w of the view's projection times view, which take camera-relative points to
    // the homogeneous 2D clip space the masked raster and shading reconstruct triangles in.
    [[nodiscard]] std::array<std::array<float, 4>, 3> clip_rows(const frame::View &view);

    // A range of the prepared frame's indirect commands.
    struct CommandRange
    {
        uint32_t first = 0;
        uint32_t count = 0;
    };

    // VkDrawIndexedIndirectCommand: a triangle draw's indirect command.
    struct IndexedCommand
    {
        uint32_t index_count = 0;
        uint32_t instance_count = 0;
        uint32_t first_index = 0;
        int32_t vertex_offset = 0;
        uint32_t first_instance = 0;
    };

    // The indirect records a device draws `commands` from: the commands themselves, or with
    // DeviceInfo::pulled_triangles a DrawCommand of index_count vertices from vertex 0 for each,
    // built in `pulled`.
    [[nodiscard]] std::span<const std::byte>
    triangle_records(std::span<const IndexedCommand> commands, bool pulled_triangles, std::vector<DrawCommand> &pulled);
    // Records the triangle draws of `range` from triangle_records' records at byte 0 of `commands`.
    void draw_triangles(Commands &c, BufferHandle commands, CommandRange range, bool pulled_triangles);
    // Records non-indexed draws of `range` from the DrawCommand records at byte `offset` of
    // `commands`.
    void draw_non_indexed(Commands &c, BufferHandle commands, uint64_t offset, CommandRange range);

    // The prepared frame's opaque and masked draws, as the shadow map raster draws them, and by
    // `lifted_key` those with frame::CasterFaces other than Both, which `opaque` and `masked` leave out. Their
    // vertices read `triangle_reads` besides positions and instances, and the masked ones'
    // fragments `masked_reads`.
    struct CasterDraws
    {
        BufferHandle positions;
        BufferHandle instances;
        BufferHandle indices;
        BufferHandle commands;
        CommandRange opaque;
        CommandRange masked;
        std::array<CommandRange, 4> lifted;
        std::span<const Access> triangle_reads;
        std::span<const Access> masked_reads;

        // `clockwise` is frame::casters_clockwise in an orthographic map.
        [[nodiscard]] static constexpr size_t lifted_key(bool masked, bool clockwise)
        {
            return (masked ? 2U : 0U) + (clockwise ? 1U : 0U);
        }
        [[nodiscard]] uint32_t masked_count() const { return masked.count + lifted[2].count + lifted[3].count; }
        [[nodiscard]] uint32_t count() const
        {
            return opaque.count + lifted[0].count + lifted[1].count + masked_count();
        }
    };

    class Visibility
    {
      public:
        // Creates the opaque raster pipelines for every cull mode and front face, and the probe.
        // The masked, point and line ones are created on first use.
        explicit Visibility(Device &device);
        ~Visibility();

        Visibility(const Visibility &) = delete;
        Visibility &operator=(const Visibility &) = delete;
        Visibility(Visibility &&) = delete;
        Visibility &operator=(Visibility &&) = delete;

        // The targets keep the largest size since release_targets; a smaller frame uses their top-left
        // corner. Binds the id target and the depth slot when they are recreated.
        void grow(uint32_t width, uint32_t height);
        // Destroys the targets, which the next grow() creates at its size, and clears the frame.
        void release_targets();

        // Starts compiling what the raster pass of `frame` runs.
        void compile(const frame::FrameDesc &frame);

        // Writes the instance and draw tables, the indirect commands of `frame`'s opaque, masked,
        // point and line draws and the ground catcher's plane, and keeps what id_at and depth_at
        // need. Call after grow() with the frame's render size. Throws std::invalid_argument for a
        // draw naming a material the scene does not have or instances past the frame's.
        void prepare(const frame::FrameDesc &frame, const SceneGeometry &geometry, const SceneMaterials &materials);

        // The raster pass of the prepared frame.
        [[nodiscard]] Pass raster() const;
        // Whether the prepared frame's raster draws anything.
        [[nodiscard]] bool rasters() const { return !m_command_list.empty() || !m_quad_list.empty() || m_ground_on; }

        // A frame of zero pixels: id_at and depth_at answer nothing.
        void clear_frame();

        [[nodiscard]] TextureHandle id_target() const { return m_ids; }
        // Transparent draws test against it read-only.
        [[nodiscard]] TextureHandle depth_target() const { return m_depth; }
        // The prepared frame's tables, which shading reads too: the instance transforms, per draw
        // its primitive record (SceneGeometry::NONE for draws neither the raster, transparency nor
        // the Wireframe lines draw), material, kind with whether its instances mirror and point
        // size or line width, and per instance its draw.
        [[nodiscard]] BufferHandle instance_buffer() const { return m_instances; }
        [[nodiscard]] BufferHandle draw_buffer() const { return m_draws; }
        [[nodiscard]] BufferHandle instance_draw_buffer() const { return m_instance_draws; }
        [[nodiscard]] BufferHandle ground_buffer() const { return m_ground; }
        [[nodiscard]] CasterDraws caster_draws() const;

        // Each call executes on the device: one texel of each target is copied to the host.
        [[nodiscard]] std::optional<Hit> id_at(uint32_t x, uint32_t y) const;
        [[nodiscard]] float depth_at(uint32_t x, uint32_t y) const;

      private:
        // One texel of the targets as the probe writes it.
        struct Texel
        {
            uint32_t id_x = NO_GEOMETRY;
            uint32_t id_y = 0;
            float stored = 0.0f; // reverse-Z depth
        };

        [[nodiscard]] std::optional<Texel> probe(uint32_t x, uint32_t y) const;
        void
        reserve_buffer(BufferHandle &buffer, uint64_t &capacity, uint64_t size, BufferUsage usage, const char *name);
        // Each creates its pipeline the first time.
        void need_pipeline(size_t pipeline);
        void need_quad_pipeline(size_t kind);
        void need_ground_pipeline();
        [[nodiscard]] CommandRange commands_of(size_t first_group, size_t last_group) const;

        Device *m_device;
        bool m_pulled; // DeviceInfo::pulled_triangles
        // Index: masked * 4 + cull back * 2 + clockwise front face; masked pipelines stay null
        // until a frame draws with them.
        static constexpr size_t PIPELINES = 8;
        std::array<PipelineHandle, PIPELINES> m_pipelines;
        // Circles, spheres and lines, created on the first frame that draws each.
        std::array<PipelineHandle, 3> m_quad_pipelines;
        PipelineHandle m_ground_pipeline; // created on the first frame with the ground on
        PipelineHandle m_probe_pipeline;

        TextureHandle m_depth;
        TextureHandle m_ids;
        uint32_t m_capacity_width = 0;
        uint32_t m_capacity_height = 0;

        BufferHandle m_instances;
        uint64_t m_instance_capacity = 0; // bytes
        BufferHandle m_commands;
        uint64_t m_command_capacity = 0; // bytes
        BufferHandle m_draws;
        uint64_t m_draw_capacity = 0; // bytes
        BufferHandle m_instance_draws;
        uint64_t m_instance_draw_capacity = 0; // bytes
        BufferHandle m_clip;
        BufferHandle m_ground;
        BufferHandle m_probe;
        BufferHandle m_probe_readback;

        // The prepared frame.
        BufferHandle m_positions;
        BufferHandle m_indices;
        std::vector<Access> m_triangle_reads; // what triangle vertices read besides positions and instances
        std::vector<Access> m_masked_reads;   // what masked fragments read besides the raster's own
        // Triangle commands, the opaque ones first, so masked fragments behind opaque surfaces fail the
        // depth test before their shader runs where the driver allows it. Within both, by how the draws
        // cast shadows: from both faces, or from those that wind counterclockwise or clockwise on an
        // orthographic map. Then in m_pipelines order.
        static constexpr size_t GROUPS = PIPELINES * 3;
        std::array<CommandRange, GROUPS> m_groups{};
        // Point and line commands per m_quad_pipelines entry, then the ground's when it is
        // on, after the triangle ones in the same buffer at byte m_quad_offset.
        std::array<CommandRange, 3> m_quad_groups{};
        uint64_t m_quad_offset = 0;
        bool m_lines = false; // the frame draws segments, which read the index buffer as storage
        bool m_ground_on = false;
        std::array<mat4, 2> m_raster_push{}; // view, then projection
        FrameQueries m_queries;              // the render size, and what id_at and depth_at need
        std::array<std::vector<IndexedCommand>, GROUPS> m_buckets;
        std::vector<IndexedCommand> m_command_list;
        std::vector<DrawCommand> m_pulled_list; // m_command_list as a pulled device draws it
        std::array<std::vector<DrawCommand>, 3> m_quad_buckets;
        std::vector<DrawCommand> m_quad_list;
        std::vector<std::array<uint32_t, 4>> m_draw_records;
        std::vector<Access> m_quad_reads; // what point and line vertices read besides positions and instances
        std::vector<uint32_t> m_instance_draw_list;
    };
} // namespace render::gpu
