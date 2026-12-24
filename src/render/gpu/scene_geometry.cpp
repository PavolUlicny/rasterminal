#include "src/render/gpu/scene_geometry.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace render::gpu
{
    namespace
    {
        constexpr uint64_t MEBIBYTE = uint64_t{ 1 } << 20U;
        // Well under the staging ring's 16 MiB, so the ring never grows for geometry.
        constexpr uint64_t CHUNK_BYTES = 4 * MEBIBYTE;
        // The shaders address a stream element as its index times its size, in 32 bits.
        constexpr uint64_t POSITION_BYTES = 12;
        constexpr uint64_t TANGENT_BYTES = 16;
        constexpr uint64_t COLOR_BYTES = 8;
        constexpr uint64_t UV_BYTES = 8;
        constexpr uint64_t INDEX_BYTES = 4;
        // Shaders read an edge mask as the 32-bit word holding it, so the buffer ends on a whole word.
        constexpr uint64_t EDGE_WORD_BYTES = 4;
        static_assert(sizeof(vec3) == POSITION_BYTES);
        static_assert(sizeof(vec4) == TANGENT_BYTES);
        static_assert(sizeof(prep::Color16) == COLOR_BYTES);
        static_assert(sizeof(vec2) == UV_BYTES);
        static_assert(sizeof(PrimitiveRecord) == 32);
        constexpr uint64_t ADDRESSABLE = std::numeric_limits<uint32_t>::max();
        constexpr const char *POSITION_NAME = "scene positions";
        constexpr const char *NORMAL_NAME = "scene normals";
        constexpr const char *TANGENT_NAME = "scene tangents";

        enum class Placed : uint8_t
        {
            None,
            Triangles,
            Points,
            Lines,
        };

        Placed placed_as(const prep::PreparedPrimitive &primitive)
        {
            switch (primitive.topology)
            {
            case scene::Topology::Triangles:
                return primitive.indices.empty() ? Placed::None : Placed::Triangles;
            case scene::Topology::Points:
                return primitive.positions.empty() ? Placed::None : Placed::Points;
            case scene::Topology::Lines:
                return primitive.indices.empty() ? Placed::None : Placed::Lines;
            }
            return Placed::None;
        }

        // Streams are empty or have one element per vertex. Normals may be empty in scenes built
        // by hand; shading then uses the geometric normal. Edge masks are empty or one per
        // triangle; without them no edge is drawn.
        void check_streams(const prep::PreparedPrimitive &primitive)
        {
            const size_t n = primitive.positions.size();
            const auto fits = [n](size_t size) { return size == 0 || size == n; };
            if (!fits(primitive.normals.size()) || !fits(primitive.tangents.size()) || !fits(primitive.colors.size()) ||
                !std::ranges::all_of(primitive.uvs, [&](const std::vector<vec2> &set) { return fits(set.size()); }))
            {
                throw std::invalid_argument("a primitive's vertex streams differ in length");
            }
            if (primitive.topology == scene::Topology::Lines && primitive.indices.size() % 2 != 0)
            {
                throw std::invalid_argument("a line primitive's indices are not pairs");
            }
            if (primitive.topology == scene::Topology::Triangles && !primitive.edge_masks.empty() &&
                primitive.edge_masks.size() * 3 != primitive.indices.size())
            {
                throw std::invalid_argument("a primitive's edge masks are not one per triangle");
            }
        }

        // Writes in chunks the staging ring holds and reports each mebibyte to `progress`.
        class Writer
        {
          public:
            Writer(Device &device, platform::Progress &progress) : m_device(&device), m_progress(&progress) {}

            void write(BufferHandle buffer, uint64_t offset, std::span<const std::byte> bytes)
            {
                while (!bytes.empty())
                {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(bytes.size(), CHUNK_BYTES));
                    m_device->write_buffer(buffer, offset, bytes.first(n));
                    offset += n;
                    bytes = bytes.subspan(n);
                    count(n);
                }
            }

            void zero(BufferHandle buffer, uint64_t offset, uint64_t size)
            {
                if (m_zeros.size() < std::min(size, CHUNK_BYTES))
                {
                    m_zeros.resize(static_cast<size_t>(std::min(size, CHUNK_BYTES)));
                }
                while (size > 0)
                {
                    const auto n = static_cast<size_t>(std::min(size, CHUNK_BYTES));
                    m_device->write_buffer(buffer, offset, std::span<const std::byte>(m_zeros).first(n));
                    offset += n;
                    size -= n;
                    count(n);
                }
            }

            // Brings the count to `units`, which counts the last partial mebibyte.
            void finish(uint64_t units) { m_progress->advance(units - m_reported); }

          private:
            void count(uint64_t n)
            {
                m_written += n;
                const uint64_t done = m_written / MEBIBYTE;
                m_progress->advance(done - m_reported);
                m_reported = done;
            }

            Device *m_device;
            platform::Progress *m_progress;
            std::vector<std::byte> m_zeros;
            uint64_t m_written = 0;
            uint64_t m_reported = 0;
        };

        // Element totals of every stream, and the bytes they take. `vertices` counts the
        // triangle lists' vertices, which have normals, and `impostor_vertices` the point and line
        // lists', which follow them.
        struct Totals
        {
            uint64_t vertices = 0;
            uint64_t impostor_vertices = 0;
            uint64_t indices = 0;
            uint64_t triangles = 0;
            uint64_t tangents = 0;
            uint64_t colors = 0;
            uint64_t uvs = 0;
            uint64_t uv_sets = 0;
            uint64_t records = 0;

            [[nodiscard]] uint64_t edge_bytes() const
            {
                return (triangles + EDGE_WORD_BYTES - 1) / EDGE_WORD_BYTES * EDGE_WORD_BYTES;
            }

            [[nodiscard]] uint64_t bytes() const
            {
                return ((vertices + impostor_vertices) * POSITION_BYTES) + (vertices * POSITION_BYTES) +
                       (indices * INDEX_BYTES) + edge_bytes() + (tangents * TANGENT_BYTES) + (colors * COLOR_BYTES) +
                       (uvs * UV_BYTES) + (uv_sets * 4) + (records * sizeof(PrimitiveRecord));
            }
        };

        Totals totals_of(const prep::PreparedScene &scene)
        {
            Totals t;
            for (const prep::PreparedMesh &mesh : scene.meshes)
            {
                t.records += mesh.primitives.size();
                for (const prep::PreparedPrimitive &primitive : mesh.primitives)
                {
                    const Placed placed = placed_as(primitive);
                    if (placed == Placed::None)
                    {
                        continue;
                    }
                    if (placed == Placed::Triangles)
                    {
                        t.vertices += primitive.positions.size();
                        t.triangles += primitive.indices.size() / 3;
                        t.tangents += primitive.tangents.size();
                    }
                    else
                    {
                        t.impostor_vertices += primitive.positions.size();
                    }
                    if (placed != Placed::Points)
                    {
                        t.indices += primitive.indices.size();
                    }
                    t.colors += primitive.colors.size();
                    t.uv_sets += primitive.uvs.size() + 1; // and the UV checker's
                    for (const std::vector<vec2> &set : primitive.uvs)
                    {
                        t.uvs += set.size();
                    }
                }
            }
            return t;
        }
    } // namespace

    SceneGeometry::~SceneGeometry()
    {
        release();
    }

    uint64_t SceneGeometry::bytes_needed(const prep::PreparedScene &scene)
    {
        return totals_of(scene).bytes();
    }

    uint64_t SceneGeometry::progress_units(const prep::PreparedScene &scene)
    {
        return (bytes_needed(scene) + MEBIBYTE - 1) / MEBIBYTE;
    }

    void SceneGeometry::release()
    {
        for (BufferHandle *buffer : { &m_positions, &m_normals, &m_tangents, &m_colors, &m_uvs, &m_indices,
                                      &m_edge_masks, &m_records, &m_uv_sets })
        {
            m_device->destroy(*buffer);
            *buffer = {};
        }
        m_bytes = 0;
    }

    void SceneGeometry::upload(const prep::PreparedScene &scene, platform::Progress &progress)
    {
        release();
        m_mesh_first.clear();
        m_ranges.clear();
        m_records_list.clear();
        m_slots.clear();
        m_counts = {};
        std::vector<PrimitiveRecord> &primitive_records = m_records_list;
        std::vector<uint32_t> first_uvs;
        Totals placed_total;
        // Point and line vertices start after every triangle list's.
        placed_total.impostor_vertices = totals_of(scene).vertices;
        // Indirect draws take the vertex offset as int32 and the first index as uint32, and the
        // shaders address every stream in 32 bits. Each stream is bound whole.
        const uint64_t limit = std::min(ADDRESSABLE, m_device->info().max_buffer_bytes);
        const auto check_limit = [limit](std::initializer_list<uint64_t> sizes)
        {
            if (std::ranges::any_of(sizes, [limit](uint64_t size) { return size > limit; }))
            {
                throw std::runtime_error(
                    "the scene has more geometry than the GPU binds in one buffer (" +
                    std::to_string(limit / MEBIBYTE) + " MiB)"
                );
            }
        };
        for (const prep::PreparedMesh &mesh : scene.meshes)
        {
            m_mesh_first.push_back(static_cast<uint32_t>(m_ranges.size()));
            for (const prep::PreparedPrimitive &primitive : mesh.primitives)
            {
                PrimitiveRange placed;
                PrimitiveRecord record{ .first_color = NONE, .first_tangent = NONE, .first_normal = NONE };
                const Placed kind = placed_as(primitive);
                if (kind != Placed::None)
                {
                    check_streams(primitive);
                    const bool triangles = kind == Placed::Triangles;
                    uint64_t &vertices = triangles ? placed_total.vertices : placed_total.impostor_vertices;
                    placed.first_vertex = static_cast<uint32_t>(vertices);
                    placed.first_index = static_cast<uint32_t>(placed_total.indices);
                    placed.vertex_count = static_cast<uint32_t>(primitive.positions.size());
                    if (kind != Placed::Points)
                    {
                        placed.index_count = static_cast<uint32_t>(primitive.indices.size());
                    }
                    record.first_vertex = placed.first_vertex;
                    if (triangles)
                    {
                        record.first_normal = placed.first_vertex;
                    }
                    record.first_index = placed.first_index;
                    record.first_edge = static_cast<uint32_t>(placed_total.triangles);
                    if (!primitive.colors.empty())
                    {
                        record.first_color = static_cast<uint32_t>(placed_total.colors);
                    }
                    if (triangles && !primitive.tangents.empty())
                    {
                        record.first_tangent = static_cast<uint32_t>(placed_total.tangents);
                    }
                    record.first_uv_set = static_cast<uint32_t>(first_uvs.size());
                    record.uv_set_count = static_cast<uint32_t>(primitive.uvs.size());
                    for (const std::vector<vec2> &set : primitive.uvs)
                    {
                        first_uvs.push_back(set.empty() ? NONE : static_cast<uint32_t>(placed_total.uvs));
                        placed_total.uvs += set.size();
                    }
                    first_uvs.push_back(
                        primitive.checker_uv < record.uv_set_count
                            ? first_uvs[size_t{ record.first_uv_set } + primitive.checker_uv]
                            : NONE
                    );
                    vertices += primitive.positions.size();
                    placed_total.indices += placed.index_count;
                    if (triangles)
                    {
                        placed_total.triangles += primitive.indices.size() / 3;
                        placed_total.tangents += primitive.tangents.size();
                    }
                    placed_total.colors += primitive.colors.size();
                    check_limit({ placed_total.impostor_vertices * POSITION_BYTES, placed_total.indices * INDEX_BYTES,
                                  placed_total.tangents * TANGENT_BYTES, placed_total.colors * COLOR_BYTES,
                                  placed_total.uvs * UV_BYTES });
                }
                m_ranges.push_back(placed);
                primitive_records.push_back(record);
            }
        }
        m_mesh_first.push_back(static_cast<uint32_t>(m_ranges.size()));
        // impostor_vertices counted from the triangle lists' total; the totals count them apart.
        placed_total.impostor_vertices -= placed_total.vertices;
        placed_total.uv_sets = first_uvs.size();
        placed_total.records = primitive_records.size();
        check_limit({ placed_total.records * sizeof(PrimitiveRecord), placed_total.uv_sets * 4 });

        // The streams deformed entries extend are copied into larger buffers on the device.
        const auto storage = [&](uint64_t size, const char *name, bool index = false, bool deformable = false)
        {
            return m_device->create_buffer(
                { .size = size, .usage = { .storage = true, .index = index, .transfer_src = deformable }, .name = name }
            );
        };
        m_counts = { .positions = placed_total.vertices + placed_total.impostor_vertices,
                     .normals = placed_total.vertices,
                     .tangents = placed_total.tangents };
        m_positions = storage(m_counts.positions * POSITION_BYTES, POSITION_NAME, false, true);
        m_normals = storage(m_counts.normals * POSITION_BYTES, NORMAL_NAME, false, true);
        m_tangents = storage(m_counts.tangents * TANGENT_BYTES, TANGENT_NAME, false, true);
        m_colors = storage(placed_total.colors * COLOR_BYTES, "scene colors");
        m_uvs = storage(placed_total.uvs * UV_BYTES, "scene uvs");
        m_indices = storage(placed_total.indices * INDEX_BYTES, "scene indices", true);
        m_edge_masks = storage(placed_total.edge_bytes(), "scene edge masks");
        m_records = storage(primitive_records.size() * sizeof(PrimitiveRecord), "scene primitives");
        m_uv_sets = storage(first_uvs.size() * 4, "scene uv sets");
        m_bytes = placed_total.bytes();

        Writer writer(*m_device, progress);
        size_t next = 0;
        for (const prep::PreparedMesh &mesh : scene.meshes)
        {
            for (const prep::PreparedPrimitive &primitive : mesh.primitives)
            {
                const PrimitiveRecord &record = primitive_records[next++];
                const Placed kind = placed_as(primitive);
                if (kind == Placed::None)
                {
                    continue;
                }
                const uint64_t vertex_offset = uint64_t{ record.first_vertex } * POSITION_BYTES;
                writer.write(m_positions, vertex_offset, std::as_bytes(std::span(primitive.positions)));
                if (kind == Placed::Triangles && primitive.normals.empty())
                {
                    writer.zero(m_normals, vertex_offset, primitive.positions.size() * POSITION_BYTES);
                }
                else if (kind == Placed::Triangles)
                {
                    writer.write(m_normals, vertex_offset, std::as_bytes(std::span(primitive.normals)));
                }
                if (record.first_tangent != NONE)
                {
                    writer.write(
                        m_tangents, uint64_t{ record.first_tangent } * TANGENT_BYTES,
                        std::as_bytes(std::span(primitive.tangents))
                    );
                }
                if (record.first_color != NONE)
                {
                    writer.write(
                        m_colors, uint64_t{ record.first_color } * COLOR_BYTES,
                        std::as_bytes(std::span(primitive.colors))
                    );
                }
                for (uint32_t set = 0; set < record.uv_set_count; ++set)
                {
                    const uint32_t first = first_uvs[record.first_uv_set + set];
                    if (first != NONE)
                    {
                        writer.write(m_uvs, uint64_t{ first } * UV_BYTES, std::as_bytes(std::span(primitive.uvs[set])));
                    }
                }
                if (kind == Placed::Points)
                {
                    continue;
                }
                writer.write(
                    m_indices, uint64_t{ record.first_index } * INDEX_BYTES, std::as_bytes(std::span(primitive.indices))
                );
                if (kind == Placed::Lines)
                {
                    continue;
                }
                if (primitive.edge_masks.empty())
                {
                    writer.zero(m_edge_masks, record.first_edge, primitive.indices.size() / 3);
                }
                else
                {
                    writer.write(m_edge_masks, record.first_edge, std::as_bytes(std::span(primitive.edge_masks)));
                }
            }
        }
        writer.write(m_records, 0, std::as_bytes(std::span(primitive_records)));
        writer.write(m_uv_sets, 0, std::as_bytes(std::span(first_uvs)));
        writer.finish((m_bytes + MEBIBYTE - 1) / MEBIBYTE);
    }

    void SceneGeometry::place_deformed(const frame::FrameDesc &frame)
    {
        m_deformed_written = 0;
        const size_t entries = frame.deformed.size();
        if (m_slots.size() < entries)
        {
            m_slots.resize(entries);
        }
        m_drawn_primitive.assign(entries, NONE);
        m_drawn.clear();
        m_unplaced.clear();
        StreamCounts added;
        for (const frame::Draw &draw : frame.draws)
        {
            if (draw.deformed == scene::NONE || draw.instance_count == 0)
            {
                continue;
            }
            if (draw.deformed >= entries)
            {
                throw std::invalid_argument("a draw names a deformed entry the frame does not have");
            }
            const uint32_t primitive = record_index(draw.mesh, draw.primitive);
            const uint32_t n = m_ranges[primitive].vertex_count;
            uint32_t &drawn = m_drawn_primitive[draw.deformed];
            const Slot &slot = m_slots[draw.deformed];
            const uint32_t expected = drawn != NONE ? drawn : slot.primitive;
            if (expected != NONE && expected != primitive)
            {
                throw std::invalid_argument("a deformed entry is drawn with two primitives");
            }
            // A primitive with nothing to draw has no streams to place.
            if (drawn != NONE || n == 0)
            {
                continue;
            }
            const frame::Deformed &streams = frame.deformed[draw.deformed];
            // Once placed, an entry's own normals and tangents must keep coming.
            const PrimitiveRecord &rest = m_records_list[primitive];
            const PrimitiveRecord &own = m_records_list[slot.record != NONE ? slot.record : primitive];
            const auto fits = [n](size_t size, bool own_stream) { return size == n || (size == 0 && !own_stream); };
            if (streams.positions.size() != n || !fits(streams.normals.size(), own.first_normal != rest.first_normal) ||
                !fits(streams.tangents.size(), own.first_tangent != rest.first_tangent))
            {
                throw std::invalid_argument("a draw's deformed streams are not one per vertex");
            }
            drawn = primitive;
            m_drawn.push_back(draw.deformed);
            if (slot.record != NONE)
            {
                continue;
            }
            m_unplaced.push_back(draw.deformed);
            added.positions += n;
            if (rest.first_normal != NONE)
            {
                added.normals += streams.normals.empty() ? 0 : n;
                added.tangents += streams.tangents.empty() ? 0 : n;
            }
        }

        const auto placed_before = static_cast<uint32_t>(m_records_list.size());
        if (!m_unplaced.empty())
        {
            StreamCounts next = m_counts;
            grow(added);
            for (const uint32_t e : m_unplaced)
            {
                const uint32_t primitive = m_drawn_primitive[e];
                const frame::Deformed &streams = frame.deformed[e];
                PrimitiveRange placed = m_ranges[primitive];
                PrimitiveRecord record = m_records_list[primitive];
                placed.first_vertex = static_cast<uint32_t>(next.positions);
                record.first_vertex = placed.first_vertex;
                next.positions += placed.vertex_count;
                if (record.first_normal != NONE && !streams.normals.empty())
                {
                    record.first_normal = static_cast<uint32_t>(next.normals);
                    next.normals += placed.vertex_count;
                }
                if (record.first_normal != NONE && !streams.tangents.empty())
                {
                    record.first_tangent = static_cast<uint32_t>(next.tangents);
                    next.tangents += placed.vertex_count;
                }
                m_slots[e] = { .record = static_cast<uint32_t>(m_records_list.size()), .primitive = primitive };
                m_ranges.push_back(placed);
                m_records_list.push_back(record);
            }
            const std::span<const PrimitiveRecord> list(m_records_list);
            m_device->destroy(m_records);
            m_records = {};
            m_records = m_device->create_buffer(
                { .size = list.size_bytes(), .usage = { .storage = true }, .name = "scene primitives" }
            );
            m_device->write_buffer(m_records, 0, std::as_bytes(list));
            m_bytes += uint64_t{ m_unplaced.size() } * sizeof(PrimitiveRecord);
        }

        // An entry placed by this frame has no streams on the device yet.
        for (const uint32_t e : m_drawn)
        {
            const uint32_t record = m_slots[e].record;
            if (record >= placed_before || frame.deformed[e].changed)
            {
                write_deformed(frame.deformed[e], m_records_list[record], m_records_list[m_slots[e].primitive]);
            }
        }
    }

    // Recreates the streams that gain elements with room for `added`, copying what they hold on the
    // device: one execute, with the old and new buffers both alive until it finishes.
    void SceneGeometry::grow(const StreamCounts &added)
    {
        const StreamCounts total{ .positions = m_counts.positions + added.positions,
                                  .normals = m_counts.normals + added.normals,
                                  .tangents = m_counts.tangents + added.tangents };
        const uint64_t limit = std::min(ADDRESSABLE, m_device->info().max_buffer_bytes);
        const uint64_t record_bytes = (m_records_list.size() + m_unplaced.size()) * sizeof(PrimitiveRecord);
        if (total.positions * POSITION_BYTES > limit || total.normals * POSITION_BYTES > limit ||
            total.tangents * TANGENT_BYTES > limit || record_bytes > limit)
        {
            throw std::runtime_error(
                "the deformed streams outgrow what the GPU binds in one buffer (" + std::to_string(limit / MEBIBYTE) +
                " MiB)"
            );
        }
        struct Stream
        {
            BufferHandle *buffer;
            uint64_t used;  // bytes
            uint64_t grown; // bytes
            const char *name;
        };
        const std::array<Stream, 3> streams = { {
            { &m_positions, m_counts.positions * POSITION_BYTES, total.positions * POSITION_BYTES, POSITION_NAME },
            { &m_normals, m_counts.normals * POSITION_BYTES, total.normals * POSITION_BYTES, NORMAL_NAME },
            { &m_tangents, m_counts.tangents * TANGENT_BYTES, total.tangents * TANGENT_BYTES, TANGENT_NAME },
        } };
        struct Copy
        {
            BufferHandle source;
            BufferHandle target;
            uint64_t bytes = 0;
        };
        std::array<Copy, 3> copies{};
        Pass move{ .name = "deformed streams move" };
        try
        {
            for (size_t i = 0; i < streams.size(); ++i)
            {
                const Stream &stream = streams.at(i);
                if (stream.grown == stream.used)
                {
                    continue;
                }
                Copy &copy = copies.at(i);
                copy.source = *stream.buffer;
                copy.target = m_device->create_buffer(
                    { .size = stream.grown, .usage = { .storage = true, .transfer_src = true }, .name = stream.name }
                );
                copy.bytes = stream.used;
                if (copy.bytes > 0)
                {
                    move.accesses.push_back({ .buffer = copy.source, .usage = Usage::TransferSrc });
                    move.accesses.push_back({ .buffer = copy.target, .usage = Usage::TransferDst });
                }
            }
            if (!move.accesses.empty())
            {
                move.record = [copies](Commands &c)
                {
                    for (const Copy &copy : copies)
                    {
                        if (copy.bytes > 0)
                        {
                            c.copy_buffer(copy.source, 0, copy.target, 0, copy.bytes);
                        }
                    }
                };
                if (!m_device->execute(std::span(&move, 1)))
                {
                    throw DeviceLost("the GPU device was lost while placing deformed streams");
                }
            }
        }
        catch (...)
        {
            for (const Copy &copy : copies)
            {
                m_device->destroy(copy.target);
            }
            throw;
        }
        for (size_t i = 0; i < streams.size(); ++i)
        {
            if (copies.at(i).target.index != 0)
            {
                m_device->destroy(*streams.at(i).buffer);
                *streams.at(i).buffer = copies.at(i).target;
            }
        }
        m_bytes +=
            (added.positions * POSITION_BYTES) + (added.normals * POSITION_BYTES) + (added.tangents * TANGENT_BYTES);
        m_counts = total;
    }

    // Normals and tangents are written where the entry has its own.
    void SceneGeometry::write_deformed(
        const frame::Deformed &streams, const PrimitiveRecord &record, const PrimitiveRecord &rest
    )
    {
        const auto write = [this](BufferHandle buffer, uint64_t offset, std::span<const std::byte> bytes)
        {
            m_device->write_buffer(buffer, offset, bytes);
            m_deformed_written += bytes.size();
        };
        write(
            m_positions, uint64_t{ record.first_vertex } * POSITION_BYTES, std::as_bytes(std::span(streams.positions))
        );
        if (record.first_normal != rest.first_normal)
        {
            write(
                m_normals, uint64_t{ record.first_normal } * POSITION_BYTES, std::as_bytes(std::span(streams.normals))
            );
        }
        if (record.first_tangent != rest.first_tangent)
        {
            write(
                m_tangents, uint64_t{ record.first_tangent } * TANGENT_BYTES, std::as_bytes(std::span(streams.tangents))
            );
        }
    }

    uint32_t SceneGeometry::draw_record(const frame::Draw &draw) const
    {
        if (draw.deformed < m_slots.size() && m_slots[draw.deformed].record != NONE)
        {
            return m_slots[draw.deformed].record;
        }
        return record_index(draw.mesh, draw.primitive);
    }

    const PrimitiveRange &SceneGeometry::draw_range(const frame::Draw &draw) const
    {
        return m_ranges[draw_record(draw)];
    }

    const PrimitiveRange &SceneGeometry::range(uint32_t mesh, uint32_t primitive) const
    {
        return m_ranges[record_index(mesh, primitive)];
    }

    uint32_t SceneGeometry::record_index(uint32_t mesh, uint32_t primitive) const
    {
        if (m_mesh_first.empty() || mesh >= m_mesh_first.size() - 1)
        {
            throw std::out_of_range("a draw names a mesh the uploaded scene does not have");
        }
        if (primitive >= m_mesh_first[mesh + 1] - m_mesh_first[mesh])
        {
            throw std::out_of_range("a draw names a primitive the uploaded scene does not have");
        }
        return m_mesh_first[mesh] + primitive;
    }
} // namespace render::gpu
