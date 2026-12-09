#include "src/render/cpu/cpu_backend.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/platform/memory.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/background.h"
#include "src/render/cpu/front_end.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shade_inputs.h"
#include "src/render/cpu/shading.h"
#include "src/render/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ratio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace render
{
    namespace
    {
        constexpr uint32_t MAX_DIMENSION = 16384;
        // What the targets hold per render pixel: the RGBA8 image. Depth and the id live per tile.
        constexpr uint32_t TARGET_BYTES_PER_PIXEL = 4;
        // The budget when the OS does not report the physical memory.
        constexpr uint64_t FALLBACK_MEMORY = uint64_t{ 8 } << 30U;
        // A 32-bit process has 2 to 4 GiB of address space, which the binary, its libraries, the
        // thread stacks and the scene share and fragment, so half of a larger machine's memory
        // passes the fit check and then fails to allocate.
        constexpr uint64_t ADDRESS_SPACE_BUDGET_32 = uint64_t{ 1 } << 30U;

        using Clock = std::chrono::steady_clock;

        // One tile's visibility targets, row-major with a stride of TILE_SIZE.
        struct TileTargets
        {
            std::array<float, cpu::TILE_PIXELS> depth{};
            std::array<uint32_t, cpu::TILE_PIXELS> instance{};
            std::array<uint32_t, cpu::TILE_PIXELS> primitive{};
        };

        cpu::TileJob
        tile_job(const std::vector<cpu::BinChunk> &chunks, size_t tile, uint32_t tiles_x, TileTargets &targets)
        {
            return { .chunks = chunks.data(),
                     .chunk_count = chunks.size(),
                     .tile = static_cast<uint32_t>(tile),
                     .x = static_cast<uint32_t>(tile % tiles_x) * cpu::TILE_SIZE,
                     .y = static_cast<uint32_t>(tile / tiles_x) * cpu::TILE_SIZE,
                     .depth = targets.depth.data(),
                     .instance = targets.instance.data(),
                     .primitive = targets.primitive.data() };
        }

        double ms_between(Clock::time_point from, Clock::time_point to)
        {
            return std::chrono::duration<double, std::milli>(to - from).count();
        }

        // What one pool slot keeps between the passes of its tiles, a cache line apart from the
        // next slot. MSVC warns that the alignment pads the struct, which is its purpose.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
        struct alignas(64) SlotScratch
        {
            std::vector<float> radiance; // four planes of TILE_PIXELS: r, g, b, t
            TileTargets targets;
            std::array<double, 3> ms{}; // raster, shading and composite of this frame
        };
#ifdef _MSC_VER
#pragma warning(pop)
#endif

        class CpuBackend final : public Backend
        {
          public:
            CpuBackend(platform::ThreadPool &pool, const cpu::Kernels &kernels) : m_pool(pool), m_kernels(kernels)
            {
                m_kernels.fill_encode_table(m_encode_table.data());
            }
            ~CpuBackend() override = default;

            CpuBackend(const CpuBackend &) = delete;
            CpuBackend &operator=(const CpuBackend &) = delete;
            CpuBackend(CpuBackend &&) = delete;
            CpuBackend &operator=(CpuBackend &&) = delete;

            void upload(const prep::PreparedScene &scene, platform::Progress &progress) override
            {
                if (scene.upload_data_dropped)
                {
                    throw std::logic_error("the scene's upload data was already dropped");
                }
                m_scene = nullptr;
                m_shade.upload(scene, cpu::memory_budget(platform::physical_memory()), m_pool, progress);
                m_scene = &scene;
            }

            // Renders from the scene in place but for the specular cubes, which upload converted.
            void release_uploaded(prep::PreparedScene &scene) override
            {
                for (prep::Environment &environment : scene.environments)
                {
                    // Assigning {} would keep the buffer.
                    std::vector<uint8_t>().swap(environment.specular.texels);
                }
                scene.upload_data_dropped = true;
            }

            const Image &render(const frame::FrameDesc &frame) override
            {
                const Clock::time_point start = Clock::now();
                const frame::View &view = frame.view;
                if (view.supersample != 1)
                {
                    throw std::invalid_argument("the CPU backend renders without supersampling");
                }
                if (view.output_width > MAX_DIMENSION || view.output_height > MAX_DIMENSION)
                {
                    throw std::invalid_argument("render size above the CPU backend's limit");
                }
                if (frame.instance_nodes.size() != frame.instances.size())
                {
                    throw std::invalid_argument("FrameDesc::instance_nodes needs one node per instance");
                }

                const uint32_t width = view.output_width;
                const uint32_t height = view.output_height;
                const size_t stride = size_t{ width } * 4;
                m_pixels.resize(stride * height);
                // A frame that throws from here on leaves nothing for id_at and depth_at; one rejected
                // above keeps the last frame queryable, as on the GPU backend.
                m_width = 0;
                m_height = 0;
                m_query_tile = NO_TILE;

                EnvironmentSource source = EnvironmentSource::None;
                float intensity = 1.0f;
                if (m_scene != nullptr && frame.look.environment < m_scene->environments.size())
                {
                    const prep::Environment &env = m_scene->environments[frame.look.environment];
                    source = environment_source(env);
                    intensity = env.intensity;
                }
                const Background background = background_of(frame, source, intensity);

                // The tables do not read the bins, so they build beside the front end, which hides
                // the waits of both for the pool's workers. Its errors still come first.
                cpu::ShadeFrame shade;
                m_pool.parallel_for(
                    2, 1,
                    [&](size_t first, size_t /*end*/, size_t /*slot*/)
                    {
                        if (first == 0)
                        {
                            m_front_end.run(frame, m_scene, width, height, m_kernels, m_pool);
                        }
                        else
                        {
                            shade = m_tables.build(frame, m_scene, m_shade, background, m_pool);
                        }
                    }
                );
                shade.pixels = m_pixels.data();
                shade.stride = stride;
                shade.encode_table = m_encode_table.data();
                const Clock::time_point binned = Clock::now();
                const std::vector<cpu::BinChunk> &chunks = m_front_end.chunks();
                const uint32_t tiles_x = m_front_end.tiles_x();
                const size_t tiles = size_t{ tiles_x } * m_front_end.tiles_y();
                m_slots.resize(m_pool.concurrency());
                for (SlotScratch &slot : m_slots)
                {
                    slot.radiance.resize(size_t{ 4 } * cpu::TILE_PIXELS);
                    slot.ms = {};
                }
                // Each tile runs its passes back to back on one thread, so its radiance stays in
                // that thread's cache between them.
                m_pool.parallel_for(
                    tiles, 1,
                    [this, &shade, &chunks, tiles_x](size_t first, size_t end, size_t slot)
                    {
                        SlotScratch &scratch = m_slots[slot];
                        float *planes = scratch.radiance.data();
                        const cpu::TileRadiance radiance{ .r = planes,
                                                          .g = planes + cpu::TILE_PIXELS,
                                                          .b = planes + (size_t{ 2 } * cpu::TILE_PIXELS),
                                                          .t = planes + (size_t{ 3 } * cpu::TILE_PIXELS) };
                        for (size_t t = first; t < end; ++t)
                        {
                            const cpu::TileJob tile = tile_job(chunks, t, tiles_x, scratch.targets);
                            const Clock::time_point begin = Clock::now();
                            m_kernels.raster_tile(tile);
                            const Clock::time_point rastered = Clock::now();
                            m_kernels.shade_tile(shade, tile, radiance);
                            const Clock::time_point shaded = Clock::now();
                            m_kernels.composite_tile(shade, tile, radiance);
                            const Clock::time_point composited = Clock::now();
                            scratch.ms[0] += ms_between(begin, rastered);
                            scratch.ms[1] += ms_between(rastered, shaded);
                            scratch.ms[2] += ms_between(shaded, composited);
                        }
                    }
                );

                keep_for_queries(frame, tiles_x);
                m_image.width = width;
                m_image.height = height;
                m_image.stride = stride;
                m_image.pixels = m_pixels.data();
                m_image.has_alpha = background.mode == BackgroundMode::Transparent;
                const Clock::time_point done = Clock::now();
                record_stats(start, binned, done);
                return m_image;
            }

            [[nodiscard]] std::optional<Hit> id_at(uint32_t x, uint32_t y) const override
            {
                const std::optional<size_t> at = target_index(x, y);
                if (!at || m_query.instance.at(*at) == cpu::NO_GEOMETRY ||
                    m_query.instance.at(*at) >= m_instance_nodes.size())
                {
                    return std::nullopt;
                }
                const uint32_t instance = m_query.instance.at(*at);
                // Draws list their instances in order, so the draw is the last one starting at or before it.
                const auto after = std::ranges::upper_bound(m_draws, instance, {}, &DrawRecord::first_instance);
                if (after == m_draws.begin())
                {
                    return std::nullopt;
                }
                const auto draw = std::prev(after);
                if (instance - draw->first_instance >= draw->instance_count)
                {
                    return std::nullopt;
                }
                return Hit{ .draw = static_cast<uint32_t>(draw - m_draws.begin()),
                            .instance = instance,
                            .primitive = m_query.primitive.at(*at),
                            .node = m_instance_nodes[instance],
                            .material = draw->material };
            }

            [[nodiscard]] float depth_at(uint32_t x, uint32_t y) const override
            {
                constexpr float none = std::numeric_limits<float>::infinity();
                const std::optional<size_t> at = target_index(x, y);
                if (!at || m_query.instance.at(*at) == cpu::NO_GEOMETRY || !(m_query.depth.at(*at) > 0.0f))
                {
                    return none;
                }
                // The pixel center in NDC, +y up with row 0 at the top.
                const std::array<double, 4> ndc = {
                    ((2.0 * (x + 0.5)) / m_width) - 1.0,
                    1.0 - ((2.0 * (y + 0.5)) / m_height),
                    static_cast<double>(m_query.depth.at(*at)),
                    1.0,
                };
                std::array<double, 4> eye{};
                for (size_t r = 0; r < 4; ++r)
                {
                    for (size_t c = 0; c < 4; ++c)
                    {
                        eye.at(r) += static_cast<double>(m_inverse_projection.m[c][r]) * ndc.at(c);
                    }
                }
                if (eye[3] == 0.0)
                {
                    return none;
                }
                const double ex = eye[0] / eye[3];
                const double ey = eye[1] / eye[3];
                const double ez = eye[2] / eye[3];
                // Orthographic rays start on the eye plane and run down -Z; perspective ones at the eye.
                return static_cast<float>(m_orthographic ? -ez : std::sqrt((ex * ex) + (ey * ey) + (ez * ez)));
            }

            // The memory budget less what the uploaded scene's converted textures and
            // environments take.
            [[nodiscard]] Limits limits() const override
            {
                const uint64_t budget = cpu::memory_budget(platform::physical_memory());
                const uint64_t used = std::min(budget, m_shade.bytes());
                return { .max_dimension = MAX_DIMENSION,
                         .target_budget = budget - used,
                         .target_bytes_per_pixel = TARGET_BYTES_PER_PIXEL };
            }

            [[nodiscard]] Info info() const override
            {
                return { .kind = BackendKind::Cpu,
                         .device = std::string(cpu::level_name(m_kernels.level)),
                         .threads = static_cast<uint32_t>(m_pool.concurrency()) };
            }

            [[nodiscard]] const FrameStats &stats() const override { return m_stats; }

          private:
            // What id_at needs of a draw in the last frame.
            struct DrawRecord
            {
                uint32_t first_instance = 0;
                uint32_t instance_count = 0;
                uint32_t material = 0;
            };

            void keep_for_queries(const frame::FrameDesc &frame, uint32_t tiles_x)
            {
                const frame::View &view = frame.view;
                m_tiles_x = tiles_x;
                m_width = view.output_width;
                m_height = view.output_height;
                m_inverse_projection = view.inverse_projection;
                m_orthographic = view.projection_kind == scene::Projection::Orthographic;
                m_instance_nodes.assign(frame.instance_nodes.begin(), frame.instance_nodes.end());
                m_draws.resize(frame.draws.size());
                std::ranges::transform(
                    frame.draws, m_draws.begin(), [](const frame::Draw &draw)
                    { return DrawRecord{ draw.first_instance, draw.instance_count, draw.material }; }
                );
            }

            // Where m_query holds render pixel (x, y) of the last frame, after drawing the tile it
            // lies in again from the front end's bins. The raster is deterministic, so the targets
            // are the ones the frame shaded.
            [[nodiscard]] std::optional<size_t> target_index(uint32_t x, uint32_t y) const
            {
                if (x >= m_width || y >= m_height)
                {
                    return std::nullopt;
                }
                const size_t tile = (size_t{ y / cpu::TILE_SIZE } * m_tiles_x) + (x / cpu::TILE_SIZE);
                if (tile != m_query_tile)
                {
                    m_kernels.raster_tile(tile_job(m_front_end.chunks(), tile, m_tiles_x, m_query));
                    m_query_tile = tile;
                }
                return (size_t{ y % cpu::TILE_SIZE } * cpu::TILE_SIZE) + (x % cpu::TILE_SIZE);
            }

            // The front end's wall time, then the back end's split between raster, shading and
            // composite in proportion to the thread time each took, so the passes add up to the
            // frame.
            void record_stats(Clock::time_point start, Clock::time_point binned, Clock::time_point done)
            {
                std::array<double, 3> sums{};
                for (const SlotScratch &slot : m_slots)
                {
                    for (size_t p = 0; p < sums.size(); ++p)
                    {
                        sums.at(p) += slot.ms.at(p);
                    }
                }
                const double total = sums[0] + sums[1] + sums[2];
                const double back_end = ms_between(binned, done);
                const double share = total > 0.0 ? back_end / total : 0.0;
                m_stats.render_ms = ms_between(start, done);
                m_stats.passes.clear();
                m_stats.passes.push_back({ .pass = "front end", .ms = ms_between(start, binned) });
                m_stats.passes.push_back({ .pass = "raster", .ms = sums[0] * share });
                m_stats.passes.push_back({ .pass = "shading", .ms = sums[1] * share });
                m_stats.passes.push_back({ .pass = "composite", .ms = sums[2] * share });
            }

            platform::ThreadPool &m_pool;
            const cpu::Kernels &m_kernels;
            const prep::PreparedScene *m_scene = nullptr;
            cpu::ShadeScene m_shade;
            cpu::ShadeFrameTables m_tables;
            cpu::FrontEnd m_front_end;
            std::vector<uint8_t> m_pixels;
            std::array<int32_t, cpu::ENCODE_BUCKETS> m_encode_table{};
            std::vector<SlotScratch> m_slots; // per pool slot
            Image m_image;
            FrameStats m_stats;

            // The last frame, for id_at and depth_at.
            uint32_t m_width = 0;
            uint32_t m_height = 0;
            uint32_t m_tiles_x = 0;
            mat4 m_inverse_projection;
            bool m_orthographic = false;
            std::vector<DrawRecord> m_draws;
            std::vector<uint32_t> m_instance_nodes;
            // The tile the queries last read, drawn on demand: a full-frame copy of the targets
            // would cost 12 bytes per pixel to answer the occasional query. Queries run between
            // frames on the thread that renders.
            static constexpr size_t NO_TILE = std::numeric_limits<size_t>::max();
            mutable TileTargets m_query;
            mutable size_t m_query_tile = NO_TILE;
        };
    } // namespace

    // Half the physical memory: the scene, the presenter and the rest of the system keep the
    // other half.
    uint64_t cpu::memory_budget(uint64_t physical_memory, size_t pointer_bytes) noexcept
    {
        const uint64_t half = (physical_memory != 0 ? physical_memory : FALLBACK_MEMORY) / 2;
        return pointer_bytes <= 4 ? std::min(half, ADDRESS_SPACE_BUDGET_32) : half;
    }

    platform::Expected<std::unique_ptr<Backend>, std::string>
    create_cpu_backend(platform::ThreadPool &pool, const CpuOptions &options)
    {
        platform::Expected<const cpu::Kernels *, std::string> kernels = cpu::select_kernels(options.isa);
        if (!kernels)
        {
            return platform::Unexpected{ std::move(kernels.error()) };
        }
        return std::unique_ptr<Backend>(std::make_unique<CpuBackend>(pool, **kernels));
    }
} // namespace render
