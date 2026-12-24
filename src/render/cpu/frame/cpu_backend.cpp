#include "src/render/cpu/frame/cpu_backend.h"

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/platform/expected.h"
#include "src/platform/limits.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/ao.h"
#include "src/render/backdrop.h"
#include "src/render/backend.h"
#include "src/render/background.h"
#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/output.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/frame/frame_plan.h"
#include "src/render/cpu/frame/matcap.h"
#include "src/render/cpu/frame/scratch.h"
#include "src/render/cpu/frame/targets.h"
#include "src/render/cpu/frame/tile_runner.h"
#include "src/render/cpu/front/front_end.h"
#include "src/render/cpu/front/shadows.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"
#include "src/render/cpu/scene/shade_inputs.h"
#include "src/render/image.h"
#include "src/render/queries.h"

#include "rasterminal_render_assets.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace render
{
    namespace
    {
        constexpr uint32_t MAX_DIMENSION = 16384;
        // What the targets hold per render pixel, at most, at any factor: the RGBA8 image and FXAA's
        // encoded and alpha planes take 9 bytes per output pixel, the most at factor 1. At factor 3
        // the seam planes (cpu::Output) add about 1.5 bytes per render pixel, 2 with a transparent
        // background, to the output's 1. Depth and the id live per tile.
        constexpr uint32_t TARGET_BYTES_PER_PIXEL = 9;
        // The tables of FXAA's encoded word, red and green then blue (cpu::Output).
        constexpr size_t WORD_TABLE_ENTRIES = cpu::WORD_RG_TABLE.buckets() + cpu::WORD_B_TABLE.buckets();
        // The ambient occlusion planes while frames render with AO: depth, normal and raw value.
        constexpr uint32_t AO_BYTES_PER_PIXEL = 9;
        // The budget when the OS does not report the physical memory.
        constexpr uint64_t FALLBACK_MEMORY = uint64_t{ 8 } << 30U;
        // A 32-bit process has 2 to 4 GiB of address space, which the binary, its libraries, the
        // thread stacks and the scene share and fragment, so half of a larger machine's memory
        // passes the fit check and then fails to allocate.
        constexpr uint64_t ADDRESS_SPACE_BUDGET_32 = uint64_t{ 1 } << 30U;
        // The refracting fragment's depth per render pixel beside the backdrop (cpu::Backdrop).
        constexpr uint32_t REFRACTING_DEPTH_BYTES = sizeof(float);

        // The bytes of transparent fragments one slot may hold: the slots together take at most a
        // quarter of the memory budget, as the GPU's transparency pool does, and each at most
        // `cap` when that is not 0.
        uint64_t arena_share(size_t slots, uint64_t cap)
        {
            const uint64_t share = cpu::memory_budget(platform::memory_limit()) / 4 / std::max<size_t>(slots, 1);
            return cap != 0 ? std::min(share, cap) : share;
        }

        using Clock = std::chrono::steady_clock;

        // Whether the front end binned any record of the visibility raster: a frame without one
        // covers no pixel.
        bool binned_any(const std::vector<cpu::BinChunk> &chunks, size_t tiles)
        {
            return std::ranges::any_of(
                chunks, [tiles](const cpu::BinChunk &chunk) { return chunk.tile_start[tiles] != chunk.tile_start[0]; }
            );
        }

        class CpuBackend final : public Backend
        {
          public:
            CpuBackend(platform::ThreadPool &pool, const cpu::Kernels &kernels, uint64_t arena_bytes)
                : m_pool(pool), m_kernels(kernels), m_arena_bytes(arena_bytes), m_tiles(pool, kernels)
            {
                m_kernels.fill_encode_table(m_encode_table.data());
                static_assert(std::size(assets::blue_noise_rgba) == size_t{ cpu::NOISE_SIZE } * cpu::NOISE_SIZE * 4);
                const uint8_t *texel = assets::blue_noise_rgba;
                for (int32_t &word : m_noise)
                {
                    word = static_cast<int32_t>(
                        uint32_t{ texel[0] } | (uint32_t{ texel[1] } << 8U) | (uint32_t{ texel[2] } << 16U) |
                        (uint32_t{ texel[3] } << 24U)
                    );
                    texel += 4;
                }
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
                // The bins keep the largest frame's storage between frames; a new scene starts
                // without the old one's.
                m_front_end = cpu::FrontEnd{};
                m_shadows.clear();
                m_queries.clear();
                m_query_tile = NO_TILE;
                m_shade.upload(scene, cpu::memory_budget(platform::memory_limit()), m_pool, progress);
                m_tiles.new_scene(
                    arena_share(m_pool.concurrency(), m_arena_bytes),
                    std::ranges::any_of(
                        scene.materials,
                        [](const prep::Material &m) { return m.blend_mode == prep::BlendMode::Transmission; }
                    )
                );
                m_can_refract = scene.transmission.can_refract();
                release_backdrop();
                m_scene = &scene;
            }

            // Renders from the scene in place but for the specular cubes, which upload converted.
            void release_uploaded(prep::PreparedScene &scene) override
            {
                for (prep::Environment &environment : scene.environments)
                {
                    // Assigning {} would keep the buffer.
                    cpu::release(environment.specular.texels);
                }
                scene.upload_data_dropped = true;
            }

            void release_targets() override
            {
                m_front_end = cpu::FrontEnd{};
                m_tiles.release_memory();
                m_ao.release();
                cpu::release(m_pixels);
                cpu::release(m_encoded);
                cpu::release(m_alpha);
                cpu::release(m_seams);
                release_backdrop();
                m_image = Image{};
                m_queries.clear();
                m_query_tile = NO_TILE;
            }

            const Image &render(const frame::FrameDesc &frame) override
            {
                const Clock::time_point start = Clock::now();
                const frame::View &view = frame.view;
                const uint32_t factor = view.supersample;
                if (factor == 0 || factor > cpu::MAX_SUPERSAMPLE)
                {
                    throw std::invalid_argument("the CPU backend supersamples by 1 to 4");
                }
                if (uint64_t{ view.output_width } * factor != view.render_width ||
                    uint64_t{ view.output_height } * factor != view.render_height)
                {
                    throw std::invalid_argument("FrameDesc::view's render size is not its output size times the factor"
                    );
                }
                if (view.render_width > MAX_DIMENSION || view.render_height > MAX_DIMENSION)
                {
                    throw std::invalid_argument("render size above the CPU backend's limit");
                }
                if (frame.instance_nodes.size() != frame.instances.size())
                {
                    throw std::invalid_argument("FrameDesc::instance_nodes needs one node per instance");
                }

                const uint32_t width = view.render_width;
                const uint32_t height = view.render_height;
                const uint32_t output_width = view.output_width;
                const uint32_t output_height = view.output_height;
                const size_t stride = size_t{ output_width } * 4;
                m_pixels.resize(stride * output_height);
                // A frame that throws from here on leaves nothing for id_at and depth_at; one rejected
                // above keeps the last frame queryable, as on the GPU backend.
                m_queries.clear();
                m_query_tile = NO_TILE;

                EnvironmentSource source = EnvironmentSource::None;
                float intensity = 1.0f;
                uint32_t equirect_height = 0;
                if (m_scene != nullptr && frame.look.environment < m_scene->environments.size())
                {
                    const prep::Environment &env = m_scene->environments[frame.look.environment];
                    source = environment_source(env);
                    intensity = env.intensity;
                    equirect_height = env.background.levels.empty() ? 0 : env.background.levels[0].height;
                }
                const Background background = background_of(frame, source, intensity, equirect_height);
                if (!frame.look.textures)
                {
                    m_shade.build_untextured();
                }

                // The tables do not read the bins, so they build beside the front end, which hides
                // the waits of both for the pool's workers. Its errors still come first.
                cpu::FrameInputs &inputs = m_inputs;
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
                            inputs = m_tables.build(frame, m_scene, m_shade, background, m_pool);
                        }
                    }
                );
                const Clock::time_point binned = Clock::now();
                if (inputs.style.shading == cpu::ShadeStyle::SolidMatcap)
                {
                    if (m_matcap.empty())
                    {
                        m_matcap = cpu::matcap_image(m_kernels);
                    }
                    inputs.style.matcap = m_matcap.data();
                }
                bool mapped = false;
                if (cpu::reads_shadows(inputs, !m_front_end.blend_chunks().empty()))
                {
                    mapped = m_shadows.update(frame, m_scene, inputs, m_kernels, m_pool);
                    for (size_t map = 0; map < frame.shadow_maps.size(); ++map)
                    {
                        m_tables.attach_shadow_depth(map, m_shadows.depth(map));
                    }
                }
                else if (frame.shadow_maps.empty() || frame.dirty.shadow_casters_changed())
                {
                    // A skipped map stays cached only while it stays valid: a later frame's dirty
                    // flags do not cover what changed in this one.
                    m_shadows.clear();
                }
                const Clock::time_point shadowed = Clock::now();
                const uint32_t tiles_x = m_front_end.tiles_x();
                const size_t tiles = size_t{ tiles_x } * m_front_end.tiles_y();
                inputs.output = fit_output(frame, background, tiles_x, m_front_end.tiles_y());
                const BackdropPlan backdrop =
                    m_scene != nullptr ? plan_backdrop(m_scene->transmission, width, height) : BackdropPlan{};
                const cpu::FramePlan plan = cpu::plan_frame(
                    inputs, frame.look, frame.ao_radius,
                    { .any = binned_any(m_front_end.chunks(), tiles), .blended = !m_front_end.blend_chunks().empty() },
                    { .refracts = backdrop.refract }
                );
                if (plan.refracts)
                {
                    fit_backdrop(frame, backdrop, background.scale / inputs.display.exposure);
                }
                inputs.backdrop = plan.refracts ? &m_backdrop : nullptr;
                if (!cpu::reads_ao(inputs, frame.look, frame.ao_radius))
                {
                    m_ao.release();
                }
                cpu::AoFrame occlusion;
                if (plan.occluded)
                {
                    occlusion = m_ao.fit(frame, tiles_x, AO_SLICES, AO_STEPS);
                }
                const cpu::FrameJob job{ .plan = &plan,
                                         .inputs = &inputs,
                                         .front_end = &m_front_end,
                                         .ao = plan.occluded ? &occlusion : nullptr };
                m_tiles.run(job);

                m_tiles_x = tiles_x;
                m_factor = factor;
                m_queries.keep(frame, width, height);
                m_image.width = output_width;
                m_image.height = output_height;
                m_image.stride = stride;
                m_image.pixels = m_pixels.data();
                m_image.has_alpha = background.mode == BackgroundMode::Transparent;
                // The shadow maps have a time when the frame rendered one; the back end takes the
                // rest, so the passes add up to the frame.
                const Clock::time_point done = Clock::now();
                m_stats.render_ms = cpu::ms_between(start, done);
                m_stats.passes.clear();
                m_stats.passes.push_back({ .pass = "front end", .ms = cpu::ms_between(start, binned) });
                if (mapped)
                {
                    m_stats.passes.push_back({ .pass = "shadow maps", .ms = cpu::ms_between(binned, shadowed) });
                }
                m_tiles.report(job, cpu::ms_between(mapped ? shadowed : binned, done), m_stats);
                return m_image;
            }

            [[nodiscard]] std::optional<Hit> id_at(uint32_t x, uint32_t y) const override
            {
                const std::optional<size_t> at = target_index(x, y);
                // The ground catcher is background to the queries.
                if (!at || m_query.instance.at(*at) == cpu::GROUND_INSTANCE)
                {
                    return std::nullopt;
                }
                return m_queries.hit(m_query.instance.at(*at), m_query.primitive.at(*at) & ~cpu::ELEMENT_PRIMITIVE);
            }

            [[nodiscard]] float depth_at(uint32_t x, uint32_t y) const override
            {
                const std::optional<size_t> at = target_index(x, y);
                if (!at || m_query.instance.at(*at) == cpu::NO_GEOMETRY ||
                    m_query.instance.at(*at) == cpu::GROUND_INSTANCE)
                {
                    return std::numeric_limits<float>::infinity();
                }
                return m_queries.distance(sample_of(x), sample_of(y), m_query.depth.at(*at));
            }

            // The memory budget less what the uploaded scene's converted textures and
            // environments take.
            [[nodiscard]] Limits limits() const override
            {
                const uint64_t budget = cpu::memory_budget(platform::memory_limit());
                const uint64_t used = std::min(budget, m_shade.bytes());
                return { .max_dimension = MAX_DIMENSION,
                         .target_budget = budget - used,
                         .target_bytes_per_pixel =
                             TARGET_BYTES_PER_PIXEL + (m_ao.capacity_bytes() > 0 ? AO_BYTES_PER_PIXEL : 0) +
                             (m_can_refract ? BACKDROP_BYTES_PER_PIXEL + REFRACTING_DEPTH_BYTES : 0),
                         .max_supersample = cpu::MAX_SUPERSAMPLE };
            }

            [[nodiscard]] Info info() const override
            {
                return { .kind = BackendKind::Cpu,
                         .device = std::string(cpu::level_name(m_kernels)),
                         .threads = static_cast<uint32_t>(m_pool.concurrency()),
                         .software = false };
            }

            [[nodiscard]] const FrameStats &stats() const override { return m_stats; }

            [[nodiscard]] std::span<const std::string> upload_notes() const override { return {}; }

          private:
            // Fits m_backdrop to a frame that refracts.
            void fit_backdrop(const frame::FrameDesc &frame, const BackdropPlan &plan, float environment_scale)
            {
                const frame::View &view = frame.view;
                const uint32_t width = view.render_width;
                const uint32_t height = view.render_height;
                const BackdropLayout layout = backdrop_layout(width, height, width, height, plan.built_top + 1);
                const auto texels = static_cast<size_t>(layout.texels) * 2;
                const size_t pixels = size_t{ width } * height;
                if (texels > m_backdrop_texels.capacity() || pixels > m_backdrop_depth.capacity())
                {
                    // Freed first: the old contents need not survive, and holding both would add the
                    // old buffers to the peak.
                    release_backdrop();
                }
                cpu::fit(m_backdrop_texels, texels);
                cpu::fit(m_backdrop_depth, pixels);
                cpu::fit(m_refracting_depth, pixels);
                m_backdrop = cpu::Backdrop{ .texels = m_backdrop_texels.data(),
                                            .depth = m_backdrop_depth.data(),
                                            .refracting_depth = m_refracting_depth.data(),
                                            .depth_stride = width,
                                            .levels = layout.levels,
                                            .guard = backdrop_guard(view.projection, frame.scene_diameter),
                                            .width_scale = plan.width_scale,
                                            .r_min = plan.r_min,
                                            .chain_top = plan.chain_top,
                                            .built_top = plan.built_top,
                                            .environment_scale = environment_scale };
            }

            void release_backdrop()
            {
                cpu::release(m_backdrop_texels);
                cpu::release(m_backdrop_depth);
                cpu::release(m_refracting_depth);
                m_backdrop = {};
            }

            // The output planes of a frame (cpu::Output), sized to its output, its factor and its
            // look; those it does not use are freed.
            cpu::Output
            fit_output(const frame::FrameDesc &frame, const Background &background, uint32_t tiles_x, uint32_t tiles_y)
            {
                const frame::View &view = frame.view;
                cpu::Output o;
                o.supersample = view.supersample;
                o.width = view.output_width;
                o.height = view.output_height;
                o.pixels = m_pixels.data();
                o.stride = size_t{ o.width } * 4;
                o.encode_table = m_encode_table.data();
                o.noise = frame.look.dither ? m_noise.data() : nullptr;
                o.transparent = background.mode == BackgroundMode::Transparent;
                const size_t pixels = size_t{ o.width } * o.height;
                cpu::fit(m_encoded, frame.look.fxaa ? pixels : 0);
                cpu::fit(m_alpha, frame.look.fxaa && o.transparent ? pixels : 0);
                const bool tables_built = !m_word_tables.empty();
                cpu::fit(m_word_tables, frame.look.fxaa ? WORD_TABLE_ENTRIES : 0);
                if (frame.look.fxaa)
                {
                    int32_t *rg = m_word_tables.data();
                    int32_t *b = rg + cpu::WORD_RG_TABLE.buckets();
                    if (!tables_built)
                    {
                        m_kernels.fill_word_tables(rg, b);
                    }
                    o.encoded = m_encoded.data();
                    o.alpha = o.transparent ? m_alpha.data() : nullptr;
                    o.word_rg_table = rg;
                    o.word_b_table = b;
                }
                size_t columns = 0;
                size_t rows = 0;
                if (o.supersample == cpu::SEAM_FACTOR)
                {
                    const size_t floats = size_t{ o.transparent ? 4U : 3U } * cpu::SEAM_SAMPLES;
                    columns = cpu::seam_count(tiles_x) * floats * o.height;
                    rows = cpu::seam_count(tiles_y) * floats * o.width;
                }
                cpu::fit(m_seams, columns + rows);
                if (!m_seams.empty())
                {
                    o.seam_columns = m_seams.data();
                    o.seam_rows = m_seams.data() + columns;
                }
                return o;
            }

            // The render sample at the center of output pixel coordinate v's block, past every
            // render size when v is outside.
            [[nodiscard]] uint32_t sample_of(uint32_t v) const
            {
                const uint64_t sample = (uint64_t{ v } * m_factor) + (m_factor / 2);
                return sample < MAX_DIMENSION ? static_cast<uint32_t>(sample) : MAX_DIMENSION;
            }

            // Where m_query holds the sample of output pixel (x, y) of the last frame, after drawing
            // the tile it lies in again from the front end's bins. The raster is deterministic, so
            // the targets are the ones the frame shaded.
            [[nodiscard]] std::optional<size_t> target_index(uint32_t output_x, uint32_t output_y) const
            {
                const uint32_t x = sample_of(output_x);
                const uint32_t y = sample_of(output_y);
                if (x >= m_queries.width() || y >= m_queries.height())
                {
                    return std::nullopt;
                }
                const size_t tile = (size_t{ y / cpu::TILE_SIZE } * m_tiles_x) + (x / cpu::TILE_SIZE);
                if (tile != m_query_tile)
                {
                    m_kernels.raster_tile(cpu::tile_job(m_front_end, tile, m_query, m_inputs));
                    m_query_tile = tile;
                }
                return (size_t{ y % cpu::TILE_SIZE } * cpu::TILE_SIZE) + (x % cpu::TILE_SIZE);
            }

            platform::ThreadPool &m_pool;
            const cpu::Kernels &m_kernels;
            uint64_t m_arena_bytes; // create_cpu_backend's cap, 0 for none
            // Some fragment of the uploaded scene can refract (prep::TransmissionFacts::can_refract).
            bool m_can_refract = false;
            const prep::PreparedScene *m_scene = nullptr;
            cpu::ShadeScene m_shade;
            cpu::FrameTables m_tables;
            // The last frame's shading inputs, which the raster's masked records read, for the
            // frame and for the queries after it.
            cpu::FrameInputs m_inputs;
            cpu::FrontEnd m_front_end;
            cpu::ShadowMaps m_shadows;
            cpu::AoTargets m_ao;
            // The Solid matcap (cpu::matcap_image), from the first frame that reads it on.
            std::vector<float> m_matcap;
            std::vector<uint8_t> m_pixels; // the output image
            // FXAA's encoded and alpha planes and its word's tables, then the seam planes
            // (cpu::Output), only while a frame uses them.
            std::vector<int32_t> m_encoded;
            std::vector<uint8_t> m_alpha;
            std::vector<int32_t> m_word_tables;
            std::vector<float> m_seams;
            std::array<int32_t, cpu::ENCODE_BUCKETS> m_encode_table{};
            std::array<int32_t, size_t{ cpu::NOISE_SIZE } * cpu::NOISE_SIZE> m_noise{};
            cpu::TileRunner m_tiles;
            // The refraction backdrop (cpu::Backdrop) of refracting frames: every level's texels
            // (backdrop_layout), the depth of each render pixel's nearest content behind its
            // refracting fragment, and the refracting fragment's depth. They keep the largest
            // frame's allocation since release_targets, and are empty in other scenes.
            std::vector<uint32_t> m_backdrop_texels;
            std::vector<float> m_backdrop_depth;
            std::vector<float> m_refracting_depth;
            cpu::Backdrop m_backdrop; // the last refracting frame's
            Image m_image;
            FrameStats m_stats;

            // The last frame, for id_at and depth_at.
            FrameQueries m_queries;
            uint32_t m_tiles_x = 0;
            uint32_t m_factor = 1;
            // The tile the queries last read, drawn on demand: a full-frame copy of the targets
            // would cost 12 bytes per pixel to answer the occasional query. Queries run between
            // frames on the thread that renders.
            static constexpr size_t NO_TILE = std::numeric_limits<size_t>::max();
            mutable cpu::TileTargets m_query;
            mutable size_t m_query_tile = NO_TILE;
        };
    } // namespace

    // Half the memory: the scene, the presenter and the rest of the system keep the other half.
    uint64_t cpu::memory_budget(uint64_t memory, size_t pointer_bytes) noexcept
    {
        const uint64_t half = (memory != 0 ? memory : FALLBACK_MEMORY) / 2;
        return pointer_bytes <= 4 ? std::min(half, ADDRESS_SPACE_BUDGET_32) : half;
    }

    platform::Expected<std::unique_ptr<Backend>, std::string>
    cpu::create_cpu_backend(platform::ThreadPool &pool, const CpuOptions &options, uint64_t arena_bytes)
    {
        platform::Expected<const Kernels *, std::string> kernels = select_kernels(options.isa);
        if (!kernels)
        {
            return platform::Unexpected{ std::move(kernels.error()) };
        }
        return std::unique_ptr<Backend>(std::make_unique<CpuBackend>(pool, **kernels, arena_bytes));
    }

    platform::Expected<std::unique_ptr<Backend>, std::string>
    create_cpu_backend(platform::ThreadPool &pool, const CpuOptions &options)
    {
        return cpu::create_cpu_backend(pool, options, 0);
    }
} // namespace render
