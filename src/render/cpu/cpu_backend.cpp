#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/platform/memory.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/cube_map.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
#include "src/render/background.h"
#include "src/render/cpu/front_end.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/render/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
        // What the targets hold per render pixel: the RGBA8 image, float depth and the two
        // 32-bit halves of the id.
        constexpr uint32_t TARGET_BYTES_PER_PIXEL = 16;
        // The budget when the OS does not report the physical memory.
        constexpr uint64_t FALLBACK_MEMORY = uint64_t{ 8 } << 30U;

        using Clock = std::chrono::steady_clock;

        // `count` RGBA16F texels from byte `offset` on, as linear RGB without alpha.
        void decode_half(const prep::PreparedImage &image, size_t offset, size_t count, std::vector<vec3> &out)
        {
            out.resize(count);
            for (size_t i = 0; i < count; ++i)
            {
                std::array<uint16_t, 3> half{};
                std::memcpy(half.data(), image.texels.data() + offset + (i * 8), sizeof(half));
                out[i] = { prep::half_to_float(half[0]), prep::half_to_float(half[1]), prep::half_to_float(half[2]) };
            }
        }

        // Level 0 of an environment's background source in float, sampled per pixel for the kernels.
        struct FloatEnvironment
        {
            bool ready = false;
            prep::Equirect equirect;
            prep::FloatCube cube;
        };

        class CpuBackend final : public Backend
        {
          public:
            CpuBackend(platform::ThreadPool &pool, const cpu::Kernels &kernels) : m_pool(pool), m_kernels(kernels) {}
            ~CpuBackend() override = default;

            CpuBackend(const CpuBackend &) = delete;
            CpuBackend &operator=(const CpuBackend &) = delete;
            CpuBackend(CpuBackend &&) = delete;
            CpuBackend &operator=(CpuBackend &&) = delete;

            void upload(const prep::PreparedScene &scene, platform::Progress &progress) override
            {
                progress.begin("upload", 1);
                m_scene = &scene;
                m_environments.clear();
                m_environments.resize(scene.environments.size());
                progress.advance();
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

                cpu::BackgroundJob job;
                job.width = view.output_width;
                job.height = view.output_height;
                job.stride = size_t{ job.width } * 4;
                m_pixels.resize(job.stride * job.height);
                job.pixels = m_pixels.data();
                // A frame that throws leaves nothing for id_at and depth_at.
                m_width = 0;
                m_height = 0;

                const uint32_t chosen = frame.look.environment;
                EnvironmentSource source = EnvironmentSource::None;
                float intensity = 1.0f;
                if (m_scene != nullptr && chosen < m_scene->environments.size())
                {
                    const prep::Environment &env = m_scene->environments[chosen];
                    source = environment_source(env);
                    intensity = env.intensity;
                }
                job.background = background_of(frame, source, intensity);
                const bool sampled = job.background.mode == BackgroundMode::Environment;
                const FloatEnvironment *env =
                    sampled && source != EnvironmentSource::None ? &environment(chosen) : nullptr;

                m_front_end.run(frame, m_scene, job.width, job.height, m_pool);
                const Clock::time_point binned = Clock::now();
                const std::vector<cpu::BinChunk> &chunks = m_front_end.chunks();
                const uint32_t tiles_x = m_front_end.tiles_x();
                const size_t tiles = size_t{ tiles_x } * m_front_end.tiles_y();
                m_depth.resize(tiles * cpu::TILE_PIXELS);
                m_instance.resize(tiles * cpu::TILE_PIXELS);
                m_primitive.resize(tiles * cpu::TILE_PIXELS);
                m_radiance.resize(m_pool.concurrency());
                m_pool.parallel_for(
                    tiles, 1,
                    [this, &job, &chunks, tiles_x, sampled, env](size_t first, size_t end, size_t slot)
                    {
                        for (size_t t = first; t < end; ++t)
                        {
                            const size_t offset = t * cpu::TILE_PIXELS;
                            const cpu::TileJob tile{ .chunks = chunks.data(),
                                                     .chunk_count = chunks.size(),
                                                     .tile = static_cast<uint32_t>(t),
                                                     .x = static_cast<uint32_t>(t % tiles_x) * cpu::TILE_SIZE,
                                                     .y = static_cast<uint32_t>(t / tiles_x) * cpu::TILE_SIZE,
                                                     .depth = m_depth.data() + offset,
                                                     .instance = m_instance.data() + offset,
                                                     .primitive = m_primitive.data() + offset };
                            m_kernels.raster_tile(tile);
                            const vec3 *radiance = nullptr;
                            if (sampled)
                            {
                                std::vector<vec3> &samples = m_radiance[slot];
                                sample_tile(job, env, tile.x, tile.y, tile.instance, samples);
                                radiance = samples.data();
                            }
                            m_kernels.composite_tile(job, tile.x, tile.y, tile.instance, radiance);
                        }
                    }
                );

                keep_for_queries(frame, tiles_x);
                m_image.width = job.width;
                m_image.height = job.height;
                m_image.stride = job.stride;
                m_image.pixels = m_pixels.data();
                m_image.has_alpha = job.background.mode == BackgroundMode::Transparent;
                const Clock::time_point done = Clock::now();
                m_stats.render_ms = std::chrono::duration<double, std::milli>(done - start).count();
                m_stats.passes.clear();
                m_stats.passes.push_back({ .pass = "front end",
                                           .ms = std::chrono::duration<double, std::milli>(binned - start).count() });
                m_stats.passes.push_back({ .pass = "back end",
                                           .ms = std::chrono::duration<double, std::milli>(done - binned).count() });
                return m_image;
            }

            [[nodiscard]] std::optional<Hit> id_at(uint32_t x, uint32_t y) const override
            {
                const std::optional<size_t> at = target_index(x, y);
                if (!at || m_instance[*at] == cpu::NO_GEOMETRY || m_instance[*at] >= m_instance_nodes.size())
                {
                    return std::nullopt;
                }
                const uint32_t instance = m_instance[*at];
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
                            .primitive = m_primitive[*at],
                            .node = m_instance_nodes[instance],
                            .material = draw->material };
            }

            [[nodiscard]] float depth_at(uint32_t x, uint32_t y) const override
            {
                constexpr float none = std::numeric_limits<float>::infinity();
                const std::optional<size_t> at = target_index(x, y);
                if (!at || m_instance[*at] == cpu::NO_GEOMETRY || !(m_depth[*at] > 0.0f))
                {
                    return none;
                }
                // The pixel center in NDC, +y up with row 0 at the top.
                const std::array<double, 4> ndc = {
                    ((2.0 * (x + 0.5)) / m_width) - 1.0,
                    1.0 - ((2.0 * (y + 0.5)) / m_height),
                    static_cast<double>(m_depth[*at]),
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

            // Half the physical memory: the scene, the presenter and the rest of the system keep
            // the other half.
            [[nodiscard]] Limits limits() const override
            {
                const uint64_t memory = platform::physical_memory();
                return { .max_dimension = MAX_DIMENSION,
                         .target_budget = (memory != 0 ? memory : FALLBACK_MEMORY) / 2,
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

            // Where the targets hold render pixel (x, y): tile by tile, each tile row-major.
            [[nodiscard]] std::optional<size_t> target_index(uint32_t x, uint32_t y) const
            {
                if (x >= m_width || y >= m_height)
                {
                    return std::nullopt;
                }
                const size_t tile = (size_t{ y / cpu::TILE_SIZE } * m_tiles_x) + (x / cpu::TILE_SIZE);
                return (tile * cpu::TILE_PIXELS) + (size_t{ y % cpu::TILE_SIZE } * cpu::TILE_SIZE) +
                       (x % cpu::TILE_SIZE);
            }

            // The exposed environment radiance through the centers of the tile's uncovered pixels,
            // row-major with a stride of TILE_SIZE; zero without an environment.
            static void sample_tile(
                const cpu::BackgroundJob &job,
                const FloatEnvironment *env,
                uint32_t x0,
                uint32_t y0,
                const uint32_t *instance,
                std::vector<vec3> &out
            )
            {
                const Background &bg = job.background;
                out.assign(cpu::TILE_PIXELS, vec3{ 0.0f, 0.0f, 0.0f });
                if (env == nullptr)
                {
                    return;
                }
                const uint32_t end_x = std::min(x0 + cpu::TILE_SIZE, job.width);
                const uint32_t end_y = std::min(y0 + cpu::TILE_SIZE, job.height);
                for (uint32_t y = y0; y < end_y; ++y)
                {
                    const vec3 row_origin = bg.ray_origin + (bg.ray_y * (static_cast<float>(y) + 0.5f));
                    for (uint32_t x = x0; x < end_x; ++x)
                    {
                        const size_t i = (size_t{ y - y0 } * cpu::TILE_SIZE) + (x - x0);
                        if (instance[i] != cpu::NO_GEOMETRY)
                        {
                            continue;
                        }
                        const vec3 d = row_origin + (bg.ray_x * (static_cast<float>(x) + 0.5f));
                        const vec3 radiance =
                            bg.source == EnvironmentSource::Equirect
                                ? prep::sample_equirect(env->equirect, prep::equirect_uv(normalize(d)))
                                : prep::sample_cube(env->cube, 0, d);
                        out[i] = radiance * bg.scale;
                    }
                }
            }

            // Converted on first use and kept until the next upload.
            const FloatEnvironment &environment(uint32_t index)
            {
                FloatEnvironment &env = m_environments[index];
                if (env.ready)
                {
                    return env;
                }
                const prep::Environment &source = m_scene->environments[index];
                if (!source.background.levels.empty())
                {
                    const prep::MipLevel &level = source.background.levels[0];
                    env.equirect.width = level.width;
                    env.equirect.height = level.height;
                    decode_half(
                        source.background, level.offset, size_t{ level.width } * level.height, env.equirect.texels
                    );
                }
                else
                {
                    const prep::MipLevel &level = source.specular.levels[0];
                    env.cube.size = level.width;
                    env.cube.levels.resize(1);
                    decode_half(
                        source.specular, level.offset, size_t{ level.width } * level.width * 6, env.cube.levels[0]
                    );
                }
                env.ready = true;
                return env;
            }

            platform::ThreadPool &m_pool;
            const cpu::Kernels &m_kernels;
            const prep::PreparedScene *m_scene = nullptr;
            std::vector<FloatEnvironment> m_environments; // per scene environment
            cpu::FrontEnd m_front_end;
            // The visibility targets, tile-major (target_index).
            std::vector<float> m_depth;
            std::vector<uint32_t> m_instance;
            std::vector<uint32_t> m_primitive;
            std::vector<uint8_t> m_pixels;
            std::vector<std::vector<vec3>> m_radiance; // per pool slot, the tile it samples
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
        };
    } // namespace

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
