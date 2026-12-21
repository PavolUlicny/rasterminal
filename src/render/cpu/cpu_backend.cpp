#include "src/render/cpu/cpu_backend.h"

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
#include "src/render/cpu/front_end.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shade_inputs.h"
#include "src/render/cpu/shading.h"
#include "src/render/cpu/shadows.h"
#include "src/render/image.h"
#include "src/render/queries.h"

#include "rasterminal_render_assets.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ratio>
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
        // A transparent fragment and its index in the composite's order, and in scenes with
        // transmission its extras.
        constexpr uint64_t FRAGMENT_BYTES = sizeof(cpu::Fragment) + sizeof(uint32_t);
        // Rows of a backdrop level one mip range fills.
        constexpr size_t MIP_ROWS = 8;
        // The refracting fragment's depth per render pixel beside the backdrop (cpu::Backdrop).
        constexpr uint32_t REFRACTING_DEPTH_BYTES = sizeof(float);

        // The fragments one slot's arena may hold: the slots' arenas together take at most a
        // quarter of the memory budget, as the GPU's transparency pool does, and each at most
        // `arena_bytes` when that is not 0.
        size_t arena_limit(size_t slots, uint64_t arena_bytes, bool transmission)
        {
            uint64_t bytes = cpu::memory_budget(platform::memory_limit()) / 4 / std::max<size_t>(slots, 1);
            if (arena_bytes != 0)
            {
                bytes = std::min(bytes, arena_bytes);
            }
            const uint64_t fragment = FRAGMENT_BYTES + (transmission ? sizeof(cpu::FragmentExtras) : 0);
            return static_cast<size_t>(std::max<uint64_t>(bytes / fragment, 1));
        }

        using Clock = std::chrono::steady_clock;

        // The back end's passes, which each pool slot times, in the order of the frame stats.
        constexpr size_t RASTER = 0;
        constexpr size_t AO_PREPASS = 1;
        constexpr size_t AO_MAIN = 2;
        constexpr size_t AO_RASTER = 3; // the tile's raster again before shading it
        constexpr size_t AO_DENOISE = 4;
        constexpr size_t SHADING = 5;
        constexpr size_t TRANSPARENCY = 6;
        constexpr size_t BACKDROP = 7;
        constexpr size_t BACKDROP_MIPS = 8;
        constexpr size_t COMPOSITE = 9;
        constexpr size_t AVERAGE = 10;
        constexpr size_t FXAA = 11;
        constexpr std::array<const char *, 12> PASS_NAMES = { "raster",       "ao prepass", "ao",
                                                              "ao raster",    "ao denoise", "shading",
                                                              "transparency", "backdrop",   "backdrop mips",
                                                              "composite",    "average",    "fxaa" };

        // Which run over the tiles a tile's passes belong to. A frame without refraction runs every
        // tile once. A refracting frame's first run stores every tile's backdrop and finishes the
        // tiles where no fragment refracts; after the mips, the second run draws the others again.
        enum class TileRun : uint8_t
        {
            Only,
            First,
            Second,
        };

        // One tile's visibility targets, row-major with a stride of TILE_SIZE.
        struct TileTargets
        {
            std::array<float, cpu::TILE_PIXELS> depth{};
            std::array<uint32_t, cpu::TILE_PIXELS> instance{};
            std::array<uint32_t, cpu::TILE_PIXELS> primitive{};
        };

        // Tile `tile` of the front end's last run.
        cpu::TileJob
        tile_job(const cpu::FrontEnd &front_end, size_t tile, TileTargets &targets, const cpu::ShadeFrame &shade)
        {
            const uint32_t tiles_x = front_end.tiles_x();
            return { .chunks = front_end.chunks().data(),
                     .chunk_count = front_end.chunks().size(),
                     .blend_chunks = front_end.blend_chunks().data(),
                     .blend_chunk_count = front_end.blend_chunks().size(),
                     .tile = static_cast<uint32_t>(tile),
                     .x = static_cast<uint32_t>(tile % tiles_x) * cpu::TILE_SIZE,
                     .y = static_cast<uint32_t>(tile / tiles_x) * cpu::TILE_SIZE,
                     .depth = targets.depth.data(),
                     .instance = targets.instance.data(),
                     .primitive = targets.primitive.data(),
                     .shade = &shade,
                     .element_draws = front_end.element_draws().data(),
                     .element_draw_count = front_end.element_draws().size(),
                     .wire_chunks = front_end.wire_chunks().data(),
                     .wire_chunk_count = front_end.wire_chunks().size(),
                     .wire_draws = front_end.wire_draws().data(),
                     .wire_draw_count = front_end.wire_draws().size() };
        }

        // Whether a Wireframe segment reaches the tile, without which a Wireframe frame's tile
        // neither draws nor composites an overlay.
        bool reaches_wire(const cpu::TileJob &tile)
        {
            return std::any_of(
                tile.wire_chunks, tile.wire_chunks + tile.wire_chunk_count, [&tile](const cpu::BinChunk &chunk)
                { return chunk.tile_start[tile.tile + 1] != chunk.tile_start[tile.tile]; }
            );
        }

        // Frees a vector's buffer: assigning {} would keep it.
        template <class T> void release(std::vector<T> &values)
        {
            std::vector<T>().swap(values);
        }

        // Sizes `values` to `count` elements, allocating no more than that, or frees the buffer for 0.
        template <class T> void fit(std::vector<T> &values, size_t count)
        {
            if (count == 0)
            {
                release(values);
                return;
            }
            values.reserve(count);
            values.resize(count);
        }

        double ms_between(Clock::time_point from, Clock::time_point to)
        {
            return std::chrono::duration<double, std::milli>(to - from).count();
        }

        // Whether the front end binned any record of the visibility raster: a frame without one
        // covers no pixel.
        bool binned_any(const std::vector<cpu::BinChunk> &chunks, size_t tiles)
        {
            return std::ranges::any_of(
                chunks, [tiles](const cpu::BinChunk &chunk) { return chunk.tile_start[tiles] != chunk.tile_start[0]; }
            );
        }

        // Whether shading reads the shadow maps, and the ambient occlusion: PBR surfaces read both,
        // Solid studio surfaces AO alone, Solid matcap and Unlit surfaces and inspection views
        // neither, and the ground catcher both. Transparent fragments (`blended`) shade in the
        // frame's style even under a view, and read no AO.
        bool reads_shadows(const cpu::ShadeFrame &shade, bool blended)
        {
            const bool pbr = shade.style == cpu::ShadeStyle::Pbr;
            return shade.ground != nullptr || (pbr && (shade.inspect == frame::Inspect::None || blended));
        }

        bool reads_ao(const cpu::ShadeFrame &shade)
        {
            const bool lit = shade.style == cpu::ShadeStyle::Pbr || shade.style == cpu::ShadeStyle::SolidStudio;
            return shade.ground != nullptr || (lit && shade.inspect == frame::Inspect::None);
        }

        // What one pool slot keeps between the passes of its tiles, a cache line apart from the
        // next slot. MSVC warns that the alignment pads the struct, which is its purpose.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
        struct alignas(64) SlotScratch
        {
            // Planes of TILE_PIXELS: r, g, b and tr, then tg and tb in frames with blend draws, then
            // in refracting frames two depths: the backdrop's and the refracting fragment's in the
            // first run, the floor of the blend raster in the second.
            std::vector<float> radiance;
            TileTargets targets;
            // The transparent fragments of one tile and their order, and in scenes with
            // transmission their extras, sized to the most any tile has had since the scene was
            // uploaded, up to the cap; empty while no frame had blend draws.
            std::vector<cpu::Fragment> fragments;
            std::vector<uint32_t> order;
            std::vector<cpu::FragmentExtras> extras;
            bool truncated = false; // this frame dropped fragments of a row past the cap
            // The denoise's scratch (cpu::AO_HALO_FLOATS), while frames render with AO.
            std::vector<float> ao_halo;
            // The overlay's four planes of TILE_PIXELS (cpu::TileRadiance::overlay), while frames
            // have one.
            std::vector<float> overlay;
            std::array<double, PASS_NAMES.size()> ms{}; // this frame's, by pass

            // Exactly `records` long: resize alone may allocate up to twice what it is asked for.
            void fit_arena(size_t records, bool transmission)
            {
                fragments.reserve(records);
                fragments.resize(records);
                order.reserve(records);
                order.resize(records);
                if (transmission)
                {
                    extras.reserve(records);
                    extras.resize(records);
                }
            }

            [[nodiscard]] cpu::FragmentArena arena(uint32_t row_begin, uint32_t row_end)
            {
                return { .fragments = fragments.data(),
                         .order = order.data(),
                         .capacity = fragments.size(),
                         .row_begin = row_begin,
                         .row_end = row_end,
                         .extras = extras.empty() ? nullptr : extras.data() };
            }
        };
#ifdef _MSC_VER
#pragma warning(pop)
#endif

        class CpuBackend final : public Backend
        {
          public:
            CpuBackend(platform::ThreadPool &pool, const cpu::Kernels &kernels, uint64_t arena_bytes)
                : m_pool(pool), m_kernels(kernels), m_arena_bytes(arena_bytes),
                  m_arena_limit(arena_limit(pool.concurrency(), arena_bytes, false))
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
                // So are the fragment arenas, which hold the old scene's deepest tile.
                std::vector<SlotScratch>().swap(m_slots);
                m_shadows.clear();
                m_queries.clear();
                m_query_tile = NO_TILE;
                m_shade.upload(scene, cpu::memory_budget(platform::memory_limit()), m_pool, progress);
                m_transmission = std::ranges::any_of(
                    scene.materials,
                    [](const prep::Material &m) { return m.blend_mode == prep::BlendMode::Transmission; }
                );
                m_arena_limit = arena_limit(m_pool.concurrency(), m_arena_bytes, m_transmission);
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
                    std::vector<uint8_t>().swap(environment.specular.texels);
                }
                scene.upload_data_dropped = true;
            }

            void release_targets() override
            {
                m_front_end = cpu::FrontEnd{};
                std::vector<SlotScratch>().swap(m_slots);
                m_ao.release();
                release(m_pixels);
                release(m_encoded);
                release(m_alpha);
                release(m_seams);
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
                if (m_scene != nullptr && frame.look.environment < m_scene->environments.size())
                {
                    const prep::Environment &env = m_scene->environments[frame.look.environment];
                    source = environment_source(env);
                    intensity = env.intensity;
                }
                const Background background = background_of(frame, source, intensity);
                if (!frame.look.textures)
                {
                    m_shade.build_untextured();
                }

                // The tables do not read the bins, so they build beside the front end, which hides
                // the waits of both for the pool's workers. Its errors still come first.
                cpu::ShadeFrame &shade = m_shade_frame;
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
                const Clock::time_point binned = Clock::now();
                if (shade.style == cpu::ShadeStyle::SolidMatcap)
                {
                    if (m_matcap.empty())
                    {
                        m_matcap = cpu::matcap_image(m_kernels);
                    }
                    shade.matcap = m_matcap.data();
                }
                bool mapped = false;
                if (reads_shadows(shade, !m_front_end.blend_chunks().empty()))
                {
                    mapped = m_shadows.update(frame, m_scene, shade, m_kernels, m_pool);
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
                const std::vector<cpu::BinChunk> &chunks = m_front_end.chunks();
                const uint32_t tiles_x = m_front_end.tiles_x();
                const size_t tiles = size_t{ tiles_x } * m_front_end.tiles_y();
                shade.output = fit_output(frame, background, tiles_x, m_front_end.tiles_y());
                m_direct = factor == 1 && shade.output.alpha == nullptr;
                m_blended = !m_front_end.blend_chunks().empty();
                // A frame refracts only where PBR shades its glass; other styles composite every
                // transmission fragment as a layer.
                m_refract = m_blended && shade.style == cpu::ShadeStyle::Pbr && shade.inspect == frame::Inspect::None &&
                            prepare_backdrop(frame, shade, background, tiles);
                shade.backdrop = m_refract ? &m_backdrop : nullptr;
                m_slots.resize(m_pool.concurrency());
                for (SlotScratch &slot : m_slots)
                {
                    slot.radiance.resize(size_t{ m_refract ? 8U : m_blended ? 6U : 4U } * cpu::TILE_PIXELS);
                    fit(slot.overlay, shade.overlay ? size_t{ 4 } * cpu::TILE_PIXELS : 0);
                    slot.ms = {};
                    slot.truncated = false;
                }
                const bool ao = frame.look.ao && reads_ao(shade);
                const bool occluded = ao && binned_any(chunks, tiles);
                if (!ao)
                {
                    m_ao.release();
                    for (SlotScratch &slot : m_slots)
                    {
                        // Swapped: assigning {} would keep the buffer.
                        std::vector<float>().swap(slot.ao_halo);
                    }
                }
                std::optional<cpu::AoFrame> occlusion;
                if (occluded)
                {
                    occlusion = occlude(frame, shade, tiles_x, tiles);
                }
                const cpu::AoFrame *ao_frame = occlusion ? &*occlusion : nullptr;
                run_tiles(shade, ao_frame, tiles, m_refract ? TileRun::First : TileRun::Only);
                if (m_refract)
                {
                    build_mips();
                    m_refracting.clear();
                    for (size_t t = 0; t < tiles; ++t)
                    {
                        if (m_tile_refracts[t] != 0)
                        {
                            m_refracting.push_back(static_cast<uint32_t>(t));
                        }
                    }
                    run_tiles(shade, ao_frame, m_refracting.size(), TileRun::Second);
                }
                post(shade.output, tiles_x, m_front_end.tiles_y());
                if (m_blended)
                {
                    // The pool hands tiles to slots in no fixed order, so every slot keeps the
                    // largest arena any slot needed, at most the cap; otherwise the next frame could
                    // still grow one.
                    const size_t arena = std::ranges::max_element(
                                             m_slots, {}, [](const SlotScratch &s) { return s.fragments.size(); }
                    )->fragments.size();
                    for (SlotScratch &slot : m_slots)
                    {
                        slot.fit_arena(arena, m_transmission);
                    }
                }

                m_tiles_x = tiles_x;
                m_factor = factor;
                m_queries.keep(frame, width, height);
                m_image.width = output_width;
                m_image.height = output_height;
                m_image.stride = stride;
                m_image.pixels = m_pixels.data();
                m_image.has_alpha = background.mode == BackgroundMode::Transparent;
                const Clock::time_point done = Clock::now();
                record_stats(start, binned, mapped, shadowed, done, occluded, frame.look.fxaa);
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
                         .device = std::string(cpu::level_name(m_kernels.level)),
                         .threads = static_cast<uint32_t>(m_pool.concurrency()),
                         .software = false };
            }

            [[nodiscard]] const FrameStats &stats() const override { return m_stats; }

            [[nodiscard]] std::span<const std::string> upload_notes() const override { return {}; }

          private:
            // The first two of a frame's three passes over the tiles with ambient occlusion, since a
            // pixel's AO reads its neighbors' depth and normal and its denoise their AO: the raster
            // and the normal prepass of every tile, then the main pass of every tile. The tile runs
            // then draw each tile again (a pool slot keeps one tile's targets) and denoise it.
            cpu::AoFrame
            occlude(const frame::FrameDesc &frame, const cpu::ShadeFrame &shade, uint32_t tiles_x, size_t tiles)
            {
                const cpu::AoFrame ao = m_ao.fit(frame, tiles_x, m_slots.size(), AO_SLICES, AO_STEPS);
                for (SlotScratch &slot : m_slots)
                {
                    slot.ao_halo.resize(cpu::AO_HALO_FLOATS);
                }
                m_pool.parallel_for(
                    tiles, 1,
                    [this, &shade, &ao](size_t first, size_t end, size_t slot)
                    {
                        SlotScratch &scratch = m_slots[slot];
                        for (size_t t = first; t < end; ++t)
                        {
                            const cpu::TileJob tile = tile_job(m_front_end, t, scratch.targets, shade);
                            const Clock::time_point begin = Clock::now();
                            m_kernels.raster_tile(tile);
                            const Clock::time_point rastered = Clock::now();
                            m_kernels.ao_prepass_tile(shade, ao, tile);
                            const Clock::time_point prepassed = Clock::now();
                            scratch.ms[RASTER] += ms_between(begin, rastered);
                            scratch.ms[AO_PREPASS] += ms_between(rastered, prepassed);
                        }
                    }
                );
                m_pool.parallel_for(
                    tiles, 1,
                    [this, &shade, &ao](size_t first, size_t end, size_t slot)
                    {
                        SlotScratch &scratch = m_slots[slot];
                        for (size_t t = first; t < end; ++t)
                        {
                            const cpu::TileJob tile = tile_job(m_front_end, t, scratch.targets, shade);
                            const Clock::time_point begin = Clock::now();
                            m_kernels.ao_tile(ao, tile);
                            scratch.ms[AO_MAIN] += ms_between(begin, Clock::now());
                        }
                    }
                );
                return ao;
            }

            // Runs `count` tiles through `run`: every tile of the frame, or in the second run those
            // in m_refracting. Each tile runs its passes back to back on one thread, so its radiance
            // stays in that thread's cache between them. With `ao`, the main pass has run over
            // every tile.
            void run_tiles(const cpu::ShadeFrame &shade, const cpu::AoFrame *ao, size_t count, TileRun run)
            {
                m_pool.parallel_for(
                    count, 1,
                    [this, &shade, ao, run](size_t first, size_t end, size_t slot)
                    {
                        for (size_t i = first; i < end; ++i)
                        {
                            run_tile(shade, ao, run == TileRun::Second ? m_refracting[i] : i, slot, run);
                        }
                    }
                );
            }

            void run_tile(const cpu::ShadeFrame &shade, const cpu::AoFrame *ao, size_t t, size_t slot, TileRun run)
            {
                SlotScratch &scratch = m_slots[slot];
                cpu::TileJob tile = tile_job(m_front_end, t, scratch.targets, shade);
                uint8_t *codes = ao != nullptr ? m_ao.codes(slot) : nullptr;
                tile.ao = codes;
                const Clock::time_point begin = Clock::now();
                m_kernels.raster_tile(tile);
                const Clock::time_point rastered = Clock::now();
                if (ao == nullptr)
                {
                    scratch.ms[RASTER] += ms_between(begin, rastered);
                    finish_tile(shade, tile, scratch, rastered, run);
                    return;
                }
                m_kernels.ao_denoise_tile(*ao, tile, scratch.ao_halo.data(), codes);
                const Clock::time_point denoised = Clock::now();
                scratch.ms[AO_RASTER] += ms_between(begin, rastered);
                scratch.ms[AO_DENOISE] += ms_between(rastered, denoised);
                finish_tile(shade, tile, scratch, denoised, run);
            }

            // The passes after the tile's visibility targets are drawn, timed from `ready`:
            // shading, transparency and the composite. The first run of a refracting frame stores
            // the tile's backdrop between transparency and the composite, and leaves a tile with a
            // refracting fragment for the second run.
            void finish_tile(
                const cpu::ShadeFrame &shade,
                const cpu::TileJob &tile,
                SlotScratch &scratch,
                Clock::time_point ready,
                TileRun run
            )
            {
                float *planes = scratch.radiance.data();
                const bool overlaid = shade.overlay && (!shade.wire || reaches_wire(tile));
                const cpu::TileRadiance gray{ .r = planes,
                                              .g = planes + cpu::TILE_PIXELS,
                                              .b = planes + (size_t{ 2 } * cpu::TILE_PIXELS),
                                              .tr = planes + (size_t{ 3 } * cpu::TILE_PIXELS),
                                              .overlay = overlaid ? scratch.overlay.data() : nullptr };
                m_kernels.shade_tile(shade, tile, gray);
                const Clock::time_point shaded = Clock::now();
                cpu::Resolve resolve = cpu::Resolve::Layers;
                if (run != TileRun::Only)
                {
                    resolve = run == TileRun::First ? cpu::Resolve::Backdrop : cpu::Resolve::Refract;
                }
                bool refracting = false;
                const bool tinted =
                    m_blended && transparency(
                                     shade, run == TileRun::Second ? refracting_floor(shade, tile, scratch) : tile,
                                     scratch, resolve, refracting
                                 );
                Clock::time_point resolved = Clock::now();
                cpu::TileRadiance radiance = gray;
                if (tinted)
                {
                    radiance.tg = planes + (size_t{ 4 } * cpu::TILE_PIXELS);
                    radiance.tb = planes + (size_t{ 5 } * cpu::TILE_PIXELS);
                    if (run == TileRun::First)
                    {
                        radiance.backdrop_depth = planes + (size_t{ 6 } * cpu::TILE_PIXELS);
                        radiance.refracting_depth = planes + (size_t{ 7 } * cpu::TILE_PIXELS);
                    }
                }
                scratch.ms[SHADING] += ms_between(ready, shaded);
                scratch.ms[TRANSPARENCY] += ms_between(shaded, resolved);
                if (run == TileRun::First)
                {
                    m_kernels.store_backdrop(shade, tile, radiance);
                    const Clock::time_point stored = Clock::now();
                    scratch.ms[BACKDROP] += ms_between(resolved, stored);
                    resolved = stored;
                    if (refracting)
                    {
                        m_tile_refracts[tile.tile] = 1;
                        return;
                    }
                }
                m_kernels.composite_tile(shade, tile, radiance);
                const Clock::time_point composited = Clock::now();
                scratch.ms[COMPOSITE] += ms_between(resolved, composited);
                if (!m_direct)
                {
                    m_kernels.average_tile(shade, tile, radiance);
                    scratch.ms[AVERAGE] += ms_between(composited, Clock::now());
                }
            }

            // The tile's job for the second run's transparency: its depth raised at each refracting
            // pixel to just behind the refracting fragment, in the slot's seventh plane. The
            // fragments behind it are in the backdrop, so the blend raster leaves them out, and the
            // fragments in front and the refracting one stay as the first run found them.
            cpu::TileJob
            refracting_floor(const cpu::ShadeFrame &shade, const cpu::TileJob &tile, SlotScratch &scratch) const
            {
                float *floor = scratch.radiance.data() + (size_t{ 6 } * cpu::TILE_PIXELS);
                std::copy_n(tile.depth, cpu::TILE_PIXELS, floor);
                const uint32_t columns = std::min(cpu::TILE_SIZE, shade.width - tile.x);
                const uint32_t rows = std::min(cpu::TILE_SIZE, shade.height - tile.y);
                for (uint32_t y = 0; y < rows; ++y)
                {
                    const float *refracting =
                        m_backdrop.refracting_depth + (size_t{ tile.y + y } * m_backdrop.depth_stride) + tile.x;
                    for (uint32_t x = 0; x < columns; ++x)
                    {
                        const float j = refracting[x];
                        float &d = floor[(size_t{ y } * cpu::TILE_SIZE) + x];
                        if (j > 0.0f)
                        {
                            d = std::max(d, std::nextafter(j, 0.0f));
                        }
                    }
                }
                cpu::TileJob blend = tile;
                blend.depth = floor;
                return blend;
            }

            // Fits the backdrop to a frame whose transmission fragments can refract and fills
            // m_backdrop, or returns false when none can at its render size.
            bool prepare_backdrop(
                const frame::FrameDesc &frame, const cpu::ShadeFrame &shade, const Background &background, size_t tiles
            )
            {
                const frame::View &view = frame.view;
                const BackdropPlan plan = plan_backdrop(m_scene->transmission, view.render_width, view.render_height);
                if (!plan.refract)
                {
                    return false;
                }
                // The capacity chain is at least as tall as the frame's, so the frame's levels fit it.
                const uint32_t levels = plan.built_top + 1;
                const uint32_t width = std::max(view.render_width, m_backdrop_width);
                const uint32_t height = std::max(view.render_height, m_backdrop_height);
                const uint32_t room = std::max(levels, m_backdrop_levels);
                if (width != m_backdrop_width || height != m_backdrop_height || room != m_backdrop_levels)
                {
                    // Freed first: the old contents need not survive, and holding both would add the
                    // old buffer to the peak.
                    release_backdrop();
                    const BackdropLayout capacity = backdrop_layout(width, height, width, height, room);
                    fit(m_backdrop_texels, static_cast<size_t>(capacity.texels) * 2);
                    fit(m_backdrop_depth, size_t{ width } * height);
                    fit(m_refracting_depth, size_t{ width } * height);
                    m_backdrop_width = width;
                    m_backdrop_height = height;
                    m_backdrop_levels = room;
                }
                const BackdropLayout layout =
                    backdrop_layout(view.render_width, view.render_height, width, height, levels);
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
                                            .environment_scale = background.scale / shade.exposure };
                m_tile_refracts.assign(tiles, 0);
                return true;
            }

            void release_backdrop()
            {
                release(m_backdrop_texels);
                release(m_backdrop_depth);
                release(m_refracting_depth);
                release(m_tile_refracts);
                release(m_refracting);
                m_backdrop_width = 0;
                m_backdrop_height = 0;
                m_backdrop_levels = 0;
                m_backdrop = {};
            }

            // The backdrop's levels above 0, each from the one below once every row of it is done.
            void build_mips()
            {
                for (uint32_t k = 1; k <= m_backdrop.built_top; ++k)
                {
                    m_pool.parallel_for(
                        m_backdrop.levels.at(k).height, MIP_ROWS,
                        [this, k](size_t first, size_t end, size_t slot)
                        {
                            const Clock::time_point begin = Clock::now();
                            m_kernels.backdrop_mip_rows(
                                m_backdrop, k, static_cast<uint32_t>(first), static_cast<uint32_t>(end)
                            );
                            m_slots[slot].ms[BACKDROP_MIPS] += ms_between(begin, Clock::now());
                        }
                    );
                }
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
                fit(m_encoded, frame.look.fxaa ? pixels : 0);
                fit(m_alpha, frame.look.fxaa && o.transparent ? pixels : 0);
                const bool tables_built = !m_word_tables.empty();
                fit(m_word_tables, frame.look.fxaa ? WORD_TABLE_ENTRIES : 0);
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
                fit(m_seams, columns + rows);
                if (!m_seams.empty())
                {
                    o.seam_columns = m_seams.data();
                    o.seam_rows = m_seams.data() + columns;
                }
                return o;
            }

            // The output passes after every tile: the blocks across tile edges, then FXAA.
            void post(const cpu::Output &o, uint32_t tiles_x, uint32_t tiles_y)
            {
                if (o.seam_columns != nullptr)
                {
                    const uint32_t columns = cpu::seam_count(tiles_x);
                    m_pool.parallel_for(
                        size_t{ columns } + cpu::seam_count(tiles_y), 1,
                        [this, &o, columns](size_t first, size_t end, size_t slot)
                        {
                            const Clock::time_point begin = Clock::now();
                            for (size_t j = first; j < end; ++j)
                            {
                                const bool row = j >= columns;
                                m_kernels.average_seam(o, static_cast<uint32_t>(row ? j - columns : j), row);
                            }
                            m_slots[slot].ms[AVERAGE] += ms_between(begin, Clock::now());
                        }
                    );
                }
                if (o.encoded != nullptr)
                {
                    const uint32_t across = (o.width + cpu::TILE_SIZE - 1) / cpu::TILE_SIZE;
                    const uint32_t down = (o.height + cpu::TILE_SIZE - 1) / cpu::TILE_SIZE;
                    m_pool.parallel_for(
                        size_t{ across } * down, 1,
                        [this, &o, across](size_t first, size_t end, size_t slot)
                        {
                            const Clock::time_point begin = Clock::now();
                            for (size_t t = first; t < end; ++t)
                            {
                                m_kernels.fxaa_tile(
                                    o, static_cast<uint32_t>(t % across) * cpu::TILE_SIZE,
                                    static_cast<uint32_t>(t / across) * cpu::TILE_SIZE
                                );
                            }
                            m_slots[slot].ms[FXAA] += ms_between(begin, Clock::now());
                        }
                    );
                }
            }

            // The tile's transparent fragments, rastered against the depth raster_tile left,
            // shaded and resolved as `resolve` says over the radiance shade_tile wrote, which then
            // holds per-channel transmittance in planes 3 to 5, and in the backdrop resolve the
            // backdrop's depth in plane 6. False when the tile has none, which leaves the radiance
            // as it was. Sets `refracting` when a pixel has a refracting fragment.
            bool transparency(
                const cpu::ShadeFrame &shade,
                const cpu::TileJob &tile,
                SlotScratch &scratch,
                cpu::Resolve resolve,
                bool &refracting
            ) const
            {
                cpu::FragmentArena arena = scratch.arena(0, cpu::TILE_SIZE);
                m_kernels.raster_blend_tile(tile, arena);
                if (arena.count == 0)
                {
                    return false;
                }
                float *planes = scratch.radiance.data();
                const cpu::TileRadiance radiance{ .r = planes,
                                                  .g = planes + cpu::TILE_PIXELS,
                                                  .b = planes + (size_t{ 2 } * cpu::TILE_PIXELS),
                                                  .tr = planes + (size_t{ 3 } * cpu::TILE_PIXELS),
                                                  .tg = planes + (size_t{ 4 } * cpu::TILE_PIXELS),
                                                  .tb = planes + (size_t{ 5 } * cpu::TILE_PIXELS),
                                                  .overlay = shade.overlay ? scratch.overlay.data() : nullptr,
                                                  .backdrop_depth = resolve == cpu::Resolve::Backdrop
                                                                        ? planes + (size_t{ 6 } * cpu::TILE_PIXELS)
                                                                        : nullptr,
                                                  .refracting_depth = resolve == cpu::Resolve::Backdrop
                                                                          ? planes + (size_t{ 7 } * cpu::TILE_PIXELS)
                                                                          : nullptr };
                // Bands of rows still to composite, depth first. A band with more fragments than
                // the cap splits in two; a single row keeps the fragments that fit.
                struct Band
                {
                    uint32_t begin = 0;
                    uint32_t end = 0;
                };
                std::array<Band, cpu::TILE_SIZE> bands{};
                size_t pending = 0;
                bands.at(pending++) = { .begin = 0, .end = cpu::TILE_SIZE };
                bool rastered = true;
                while (pending > 0)
                {
                    const Band band = bands.at(--pending);
                    if (!rastered)
                    {
                        arena = scratch.arena(band.begin, band.end);
                        m_kernels.raster_blend_tile(tile, arena);
                    }
                    rastered = false;
                    if (arena.count > arena.capacity)
                    {
                        if (arena.count > m_arena_limit && band.end - band.begin > 1)
                        {
                            const uint32_t middle = band.begin + ((band.end - band.begin) / 2);
                            bands.at(pending++) = { .begin = middle, .end = band.end };
                            bands.at(pending++) = { .begin = band.begin, .end = middle };
                            continue;
                        }
                        const size_t room = std::min(arena.count, m_arena_limit);
                        if (room > arena.capacity)
                        {
                            scratch.fit_arena(room, m_transmission);
                            arena = scratch.arena(band.begin, band.end);
                            m_kernels.raster_blend_tile(tile, arena);
                        }
                        if (arena.count > arena.capacity)
                        {
                            scratch.truncated = true;
                            arena.count = arena.capacity;
                        }
                    }
                    if (arena.count > 0)
                    {
                        m_kernels.shade_fragments(shade, tile, arena);
                    }
                    // A band without fragments still sets its rows' transmittance planes.
                    refracting = m_kernels.resolve_fragments(shade, tile, arena, radiance, resolve) || refracting;
                }
                return true;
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
                    m_kernels.raster_tile(tile_job(m_front_end, tile, m_query, m_shade_frame));
                    m_query_tile = tile;
                }
                return (size_t{ y % cpu::TILE_SIZE } * cpu::TILE_SIZE) + (x % cpu::TILE_SIZE);
            }

            // The front end's wall time, the shadow maps' from `binned` to `shadowed` when the frame
            // rendered one, then the back end's split between its passes in proportion to the
            // thread time each took, so the passes add up to the frame. Transparency is listed in
            // frames with blend draws, the AO passes in frames that ran them, the backdrop in
            // refracting frames and its mips in those that built any, the average in frames that
            // supersample or run FXAA, and FXAA in frames with it.
            void record_stats(
                Clock::time_point start,
                Clock::time_point binned,
                bool mapped,
                Clock::time_point shadowed,
                Clock::time_point done,
                bool occluded,
                bool fxaa
            )
            {
                std::array<double, PASS_NAMES.size()> sums{};
                for (const SlotScratch &slot : m_slots)
                {
                    for (size_t p = 0; p < sums.size(); ++p)
                    {
                        sums.at(p) += slot.ms.at(p);
                    }
                }
                const double total = std::accumulate(sums.begin(), sums.end(), 0.0);
                const double back_end = ms_between(mapped ? shadowed : binned, done);
                const double share = total > 0.0 ? back_end / total : 0.0;
                m_stats.render_ms = ms_between(start, done);
                m_stats.truncated = std::ranges::any_of(m_slots, &SlotScratch::truncated);
                m_stats.passes.clear();
                m_stats.passes.push_back({ .pass = "front end", .ms = ms_between(start, binned) });
                if (mapped)
                {
                    m_stats.passes.push_back({ .pass = "shadow maps", .ms = ms_between(binned, shadowed) });
                }
                for (size_t p = 0; p < sums.size(); ++p)
                {
                    const bool ao = p >= AO_PREPASS && p <= AO_DENOISE;
                    const bool backdrop = p == BACKDROP || p == BACKDROP_MIPS;
                    if ((ao && !occluded) || (p == TRANSPARENCY && !m_blended) || (backdrop && !m_refract) ||
                        (p == BACKDROP_MIPS && m_backdrop.built_top == 0) || (p == AVERAGE && m_direct) ||
                        (p == FXAA && !fxaa))
                    {
                        continue;
                    }
                    m_stats.passes.push_back({ .pass = PASS_NAMES.at(p), .ms = sums.at(p) * share });
                }
            }

            platform::ThreadPool &m_pool;
            const cpu::Kernels &m_kernels;
            uint64_t m_arena_bytes; // create_cpu_backend's cap, 0 for none
            size_t m_arena_limit;   // fragments per slot
            // A material of the uploaded scene is transmissive, whose fragments keep extras.
            bool m_transmission = false;
            // Some fragment of the uploaded scene can refract (prep::TransmissionFacts::can_refract).
            bool m_can_refract = false;
            const prep::PreparedScene *m_scene = nullptr;
            cpu::ShadeScene m_shade;
            cpu::ShadeFrameTables m_tables;
            // The last frame's shading inputs, which the raster's masked records read, for the
            // frame and for the queries after it.
            cpu::ShadeFrame m_shade_frame;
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
            // The last frame composited straight to the output, or to FXAA's encoded plane when
            // opaque: factor 1 without FXAA's alpha plane.
            bool m_direct = true;
            std::array<int32_t, cpu::ENCODE_BUCKETS> m_encode_table{};
            std::array<int32_t, size_t{ cpu::NOISE_SIZE } * cpu::NOISE_SIZE> m_noise{};
            std::vector<SlotScratch> m_slots; // per pool slot
            bool m_blended = false;           // the last frame had blend draws
            // The refraction backdrop (cpu::Backdrop) of refracting frames: every level's texels,
            // then one depth per render pixel, sized to the largest render since release_targets
            // and the most levels a frame built, as a capacity chain (backdrop_layout); empty in
            // other scenes.
            std::vector<uint32_t> m_backdrop_texels;
            std::vector<float> m_backdrop_depth;
            std::vector<float> m_refracting_depth;
            uint32_t m_backdrop_width = 0;
            uint32_t m_backdrop_height = 0;
            uint32_t m_backdrop_levels = 0;
            cpu::Backdrop m_backdrop; // the last refracting frame's
            bool m_refract = false;   // the last frame built the backdrop
            // Per tile of a refracting frame, whether a pixel has a refracting fragment, and those
            // tiles, which the second run draws again.
            std::vector<uint8_t> m_tile_refracts;
            std::vector<uint32_t> m_refracting;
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
            mutable TileTargets m_query;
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
