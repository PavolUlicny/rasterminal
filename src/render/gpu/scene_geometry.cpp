#include "src/render/gpu/scene_geometry.h"

#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/gpu/layer.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace render::gpu
{
    namespace
    {
        constexpr uint64_t MEBIBYTE = uint64_t{ 1 } << 20U;
        // Well under the staging ring's 16 MiB, so the ring never grows for geometry.
        constexpr uint64_t CHUNK_BYTES = 4 * MEBIBYTE;
        // visibility.slang addresses a position as vertex * 12 in 32 bits.
        constexpr uint64_t POSITION_BYTES = 12;
        static_assert(sizeof(vec3) == POSITION_BYTES);
        constexpr uint64_t MAX_VERTICES = std::numeric_limits<uint32_t>::max() / POSITION_BYTES;

        bool drawn(const prep::PreparedPrimitive &primitive)
        {
            return primitive.topology == scene::Topology::Triangles && !primitive.indices.empty();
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
                    m_written += n;
                    const uint64_t done = m_written / MEBIBYTE;
                    m_progress->advance(done - m_reported);
                    m_reported = done;
                }
            }

            // Brings the count to `units`, which counts the last partial mebibyte.
            void finish(uint64_t units) { m_progress->advance(units - m_reported); }

          private:
            Device *m_device;
            platform::Progress *m_progress;
            uint64_t m_written = 0;
            uint64_t m_reported = 0;
        };

        uint64_t geometry_bytes(const prep::PreparedScene &scene)
        {
            const auto add_primitive = [](uint64_t sum, const prep::PreparedPrimitive &primitive)
            {
                return drawn(primitive)
                           ? sum + (primitive.positions.size() * POSITION_BYTES) + (primitive.indices.size() * 4)
                           : sum;
            };
            const auto add_mesh = [&](uint64_t sum, const prep::PreparedMesh &mesh)
            { return std::accumulate(mesh.primitives.begin(), mesh.primitives.end(), sum, add_primitive); };
            return std::accumulate(scene.meshes.begin(), scene.meshes.end(), uint64_t{ 0 }, add_mesh);
        }
    } // namespace

    SceneGeometry::~SceneGeometry()
    {
        release();
    }

    uint64_t SceneGeometry::progress_units(const prep::PreparedScene &scene)
    {
        return (geometry_bytes(scene) + MEBIBYTE - 1) / MEBIBYTE;
    }

    void SceneGeometry::release()
    {
        m_device->destroy(m_positions);
        m_device->destroy(m_indices);
        m_positions = {};
        m_indices = {};
        m_bytes = 0;
    }

    void SceneGeometry::upload(const prep::PreparedScene &scene, platform::Progress &progress)
    {
        release();
        m_mesh_first.clear();
        m_ranges.clear();
        uint64_t vertex_total = 0;
        uint64_t index_total = 0;
        for (const prep::PreparedMesh &mesh : scene.meshes)
        {
            m_mesh_first.push_back(static_cast<uint32_t>(m_ranges.size()));
            for (const prep::PreparedPrimitive &primitive : mesh.primitives)
            {
                PrimitiveRange placed;
                if (drawn(primitive))
                {
                    placed.first_vertex = static_cast<uint32_t>(vertex_total);
                    placed.first_index = static_cast<uint32_t>(index_total);
                    placed.index_count = static_cast<uint32_t>(primitive.indices.size());
                    vertex_total += primitive.positions.size();
                    index_total += primitive.indices.size();
                    // Indirect draws take the vertex offset as int32 and the first index as uint32.
                    if (vertex_total > MAX_VERTICES || index_total > std::numeric_limits<uint32_t>::max())
                    {
                        throw std::runtime_error("the scene has more triangle geometry than the GPU backend addresses");
                    }
                }
                m_ranges.push_back(placed);
            }
        }

        m_positions = m_device->create_buffer(
            { .size = vertex_total * POSITION_BYTES, .usage = { .storage = true }, .name = "scene positions" }
        );
        m_indices = m_device->create_buffer(
            { .size = index_total * 4, .usage = { .storage = true, .index = true }, .name = "scene indices" }
        );
        m_bytes = (vertex_total * POSITION_BYTES) + (index_total * 4);

        Writer writer(*m_device, progress);
        size_t next = 0;
        for (const prep::PreparedMesh &mesh : scene.meshes)
        {
            for (const prep::PreparedPrimitive &primitive : mesh.primitives)
            {
                const PrimitiveRange &placed = m_ranges[next++];
                if (!drawn(primitive))
                {
                    continue;
                }
                writer.write(
                    m_positions, uint64_t{ placed.first_vertex } * POSITION_BYTES,
                    std::as_bytes(std::span(primitive.positions))
                );
                writer.write(
                    m_indices, uint64_t{ placed.first_index } * 4, std::as_bytes(std::span(primitive.indices))
                );
            }
        }
        writer.finish((m_bytes + MEBIBYTE - 1) / MEBIBYTE);
    }

    const PrimitiveRange &SceneGeometry::range(uint32_t mesh, uint32_t primitive) const
    {
        if (mesh >= m_mesh_first.size())
        {
            throw std::out_of_range("a draw names a mesh the uploaded scene does not have");
        }
        const uint32_t end =
            mesh + 1 < m_mesh_first.size() ? m_mesh_first[mesh + 1] : static_cast<uint32_t>(m_ranges.size());
        if (primitive >= end - m_mesh_first[mesh])
        {
            throw std::out_of_range("a draw names a primitive the uploaded scene does not have");
        }
        return m_ranges[m_mesh_first[mesh] + primitive];
    }
} // namespace render::gpu
