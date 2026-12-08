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
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/image.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
        // What the targets hold per render pixel: the RGBA8 image. Task 3.2 adds the visibility,
        // depth and HDR targets.
        constexpr uint32_t TARGET_BYTES_PER_PIXEL = 4;
        // The budget when the OS does not report the physical memory.
        constexpr uint64_t FALLBACK_MEMORY = uint64_t{ 8 } << 30U;
        // Pixels per pool range when rows render in parallel.
        constexpr size_t GRAIN_PIXELS = 16384;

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

                cpu::BackgroundJob job;
                job.width = view.output_width;
                job.height = view.output_height;
                job.stride = size_t{ job.width } * 4;
                m_pixels.resize(job.stride * job.height);
                job.pixels = m_pixels.data();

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

                const size_t grain = std::max<size_t>(1, GRAIN_PIXELS / std::max<size_t>(1, job.width));
                m_radiance.resize(m_pool.concurrency());
                m_pool.parallel_for(
                    job.height, grain,
                    [this, &job, sampled, env](size_t first, size_t end, size_t slot)
                    {
                        const vec3 *radiance = nullptr;
                        if (sampled)
                        {
                            std::vector<vec3> &rows = m_radiance[slot];
                            sample_rows(job.background, env, job.width, first, end, rows);
                            radiance = rows.data();
                        }
                        m_kernels.background_rows(
                            job, static_cast<uint32_t>(first), static_cast<uint32_t>(end), radiance
                        );
                    }
                );

                m_image.width = job.width;
                m_image.height = job.height;
                m_image.stride = job.stride;
                m_image.pixels = m_pixels.data();
                m_image.has_alpha = job.background.mode == BackgroundMode::Transparent;
                m_stats.render_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                return m_image;
            }

            [[nodiscard]] std::optional<Hit> id_at(uint32_t /*x*/, uint32_t /*y*/) const override
            {
                return std::nullopt;
            }

            [[nodiscard]] float depth_at(uint32_t /*x*/, uint32_t /*y*/) const override
            {
                return std::numeric_limits<float>::infinity();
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
            // The exposed environment radiance of rows [first, end) through each pixel center;
            // zero without an environment.
            static void sample_rows(
                const Background &bg,
                const FloatEnvironment *env,
                uint32_t width,
                size_t first,
                size_t end,
                std::vector<vec3> &out
            )
            {
                out.resize((end - first) * width);
                for (size_t y = first; y < end; ++y)
                {
                    const vec3 row_origin = bg.ray_origin + (bg.ray_y * (static_cast<float>(y) + 0.5f));
                    vec3 *row = out.data() + ((y - first) * width);
                    for (uint32_t x = 0; x < width; ++x)
                    {
                        const vec3 d = row_origin + (bg.ray_x * (static_cast<float>(x) + 0.5f));
                        vec3 radiance = { 0.0f, 0.0f, 0.0f };
                        if (env != nullptr)
                        {
                            radiance = bg.source == EnvironmentSource::Equirect
                                           ? prep::sample_equirect(env->equirect, prep::equirect_uv(normalize(d)))
                                           : prep::sample_cube(env->cube, 0, d);
                        }
                        row[x] = radiance * bg.scale;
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
            std::vector<uint8_t> m_pixels;
            std::vector<std::vector<vec3>> m_radiance; // per pool slot, the rows its range samples
            Image m_image;
            FrameStats m_stats;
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
