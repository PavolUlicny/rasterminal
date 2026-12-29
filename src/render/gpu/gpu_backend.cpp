#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <memory>
#include <string>
#include <vector>

#ifdef RASTERMINAL_GPU
#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/frame/shadows.h"
#include "src/platform/progress.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/gpu/ao.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/memory_plan.h"
#include "src/render/gpu/post.h"
#include "src/render/gpu/refraction.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/gpu/selection.h"
#include "src/render/gpu/shading.h"
#include "src/render/gpu/shadows.h"
#include "src/render/gpu/transparency.h"
#include "src/render/gpu/visibility.h"
#include "src/render/gpu/wire_lines.h"
#include "src/render/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <ratio>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#endif

namespace render
{
#ifdef RASTERMINAL_GPU
    namespace
    {
        // Per render pixel: D32 depth, RG32 ids and RGBA16F radiance. Scenes with blend draws add
        // gpu::transparency_bytes_per_pixel, scenes that can refract BACKDROP_BYTES_PER_PIXEL,
        // frames with ambient occlusion gpu::AO_BYTES_PER_PIXEL and Wireframe frames
        // gpu::WIRE_BYTES_PER_PIXEL.
        constexpr uint32_t RENDER_BYTES_PER_PIXEL = 20;
        // Per output pixel: the packed pixel image and its readback copy, four bytes each, and
        // gpu::FXAA_BYTES_PER_PIXEL while FXAA is on.
        constexpr uint32_t OUTPUT_BYTES_PER_PIXEL = 8;
        // What Limits states per render pixel. An output pixel's bytes count as a render pixel's,
        // which bounds them at every factor.
        constexpr uint32_t TARGET_BYTES_PER_PIXEL = RENDER_BYTES_PER_PIXEL + OUTPUT_BYTES_PER_PIXEL;
        // The upload does not know the first frame's look, so its reserve counts every target a
        // look can add.
        constexpr uint32_t RESERVE_BYTES_PER_PIXEL =
            TARGET_BYTES_PER_PIXEL + gpu::AO_BYTES_PER_PIXEL + gpu::FXAA_BYTES_PER_PIXEL + gpu::WIRE_BYTES_PER_PIXEL;
        // The most a frame's shadow maps take (frame::Runtime::fill_shadows): the largest maps of
        // the lights that cast, at most MAX_SHADOW_CASTERS of them, or the derived light's
        // orthographic map, whichever is more, since scene lights can be turned off. D32 depth; a
        // spot takes a perspective or a cube map.
        uint64_t shadow_bytes(const prep::PreparedScene &scene)
        {
            constexpr uint64_t orthographic =
                uint64_t{ frame::ORTHOGRAPHIC_MAP_SIZE } * frame::ORTHOGRAPHIC_MAP_SIZE * sizeof(float);
            constexpr uint64_t cube = uint64_t{ 6 } * frame::CUBE_FACE_SIZE * frame::CUBE_FACE_SIZE * sizeof(float);
            constexpr uint64_t perspective =
                uint64_t{ frame::PERSPECTIVE_MAP_SIZE } * frame::PERSPECTIVE_MAP_SIZE * sizeof(float);
            const scene::Scene &meta = scene.metadata;
            std::vector<uint64_t> maps;
            for (const scene::Node &node : meta.nodes)
            {
                if (node.light >= meta.lights.size())
                {
                    continue;
                }
                const scene::Light &light = meta.lights[node.light];
                if (!light.casts_shadows || light.type == scene::LightType::Ambient)
                {
                    continue;
                }
                maps.push_back(
                    light.type == scene::LightType::Directional ? orthographic : std::max(cube, perspective)
                );
            }
            const size_t kept = std::min<size_t>(maps.size(), frame::MAX_SHADOW_CASTERS);
            std::ranges::partial_sort(maps, maps.begin() + static_cast<std::ptrdiff_t>(kept), std::greater{});
            return std::max(
                std::accumulate(maps.begin(), maps.begin() + static_cast<std::ptrdiff_t>(kept), uint64_t{ 0 }),
                orthographic
            );
        }

        constexpr const char *READBACK_PASS = "readback";

        using Clock = std::chrono::steady_clock;

        // The RASTERMINAL_GPU_LOSE_AFTER* hooks: the frames and uploads a backend completes before
        // it acts lost.
        struct LossHooks
        {
            std::optional<uint64_t> frames;
            std::optional<uint64_t> uploads;
        };

        // Counts one call against `left`, throwing the hook's loss when none are left.
        void spend(std::optional<uint64_t> &left, const char *hook)
        {
            if (!left)
            {
                return;
            }
            if (*left == 0)
            {
                throw DeviceLost(std::string("the GPU device was lost (") + hook + ")");
            }
            left = *left - 1;
        }

        // Assigning {} to a vector keeps its buffer; a swap with an empty one frees it.
        template <class T> void release(std::vector<T> &values)
        {
            std::vector<T>().swap(values);
        }

        class GpuBackend final : public Backend
        {
          public:
            GpuBackend(
                std::unique_ptr<gpu::Device> device,
                const gpu::TransparencyOptions &transparency,
                const gpu::AoOptions &ao,
                const LossHooks &losses
            )
                : m_device(std::move(device)), m_geometry(*m_device), m_materials(*m_device), m_environments(*m_device),
                  m_visibility(*m_device), m_shadows(*m_device), m_ao(*m_device, ao), m_shading(*m_device),
                  m_transparency(*m_device, transparency.pool_limit), m_wire(*m_device), m_post(*m_device),
                  m_refraction(*m_device), m_report(transparency.report), m_loss_hooks(losses)
            {
            }

            ~GpuBackend() override = default;

            GpuBackend(const GpuBackend &) = delete;
            GpuBackend &operator=(const GpuBackend &) = delete;
            GpuBackend(GpuBackend &&) = delete;
            GpuBackend &operator=(GpuBackend &&) = delete;

            // Geometry, materials with their textures, and the environments.
            void upload(const prep::PreparedScene &scene, platform::Progress &progress) override
            {
                guarded(
                    [&]
                    {
                        spend(m_loss_hooks.uploads, "RASTERMINAL_GPU_LOSE_AFTER_UPLOADS");
                        upload_scene(scene, progress);
                    }
                );
            }

            void release_uploaded(prep::PreparedScene &scene) override
            {
                for (prep::PreparedMesh &mesh : scene.meshes)
                {
                    for (prep::PreparedPrimitive &primitive : mesh.primitives)
                    {
                        if (!frame::deformable(primitive))
                        {
                            release(primitive.positions);
                            release(primitive.normals);
                            release(primitive.tangents);
                        }
                        release(primitive.uvs);
                        release(primitive.colors);
                        release(primitive.indices);
                        release(primitive.edge_masks);
                    }
                }
                release(scene.layer_table);
                release(scene.images);
                release(scene.samplers);
                release(scene.textures);
                for (prep::Environment &environment : scene.environments)
                {
                    release(environment.specular.texels);
                    release(environment.background.texels);
                }
                scene.brdf_table = nullptr;
                scene.upload_data_dropped = true;
            }

            [[nodiscard]] bool ready(const frame::FrameDesc &frame, std::chrono::milliseconds wait) override
            {
                return guarded(
                    [&]
                    {
                        compile(frame);
                        return m_device->pipelines_compiled(Clock::now() + wait);
                    }
                );
            }

            [[nodiscard]] bool compiling() override { return !m_device->pipelines_compiled(Clock::now()); }

            const Image &render(const frame::FrameDesc &frame) override
            {
                guarded(
                    [&]
                    {
                        spend(m_loss_hooks.frames, "RASTERMINAL_GPU_LOSE_AFTER");
                        render_frame(frame);
                    }
                );
                return m_image;
            }

            void release_targets() override
            {
                release_output();
                m_render_capacity_width = 0;
                m_render_capacity_height = 0;
                m_visibility.release_targets();
                m_shading.release_target();
                m_transparency.release();
                m_refraction.release();
                // The large frame's count would exceed the next frame's starting pool and send it
                // straight to strips.
                m_needed = 0;
                m_ao.release();
                m_post.release_planes();
                m_wire.release_coverage();
                m_image = Image{};
            }

            [[nodiscard]] std::optional<Hit> id_at(uint32_t x, uint32_t y) const override
            {
                return guarded(
                    [&]() -> std::optional<Hit>
                    {
                        const std::optional<std::array<uint32_t, 2>> at = sample_at(x, y);
                        return at ? m_visibility.id_at((*at)[0], (*at)[1]) : std::nullopt;
                    }
                );
            }

            [[nodiscard]] float depth_at(uint32_t x, uint32_t y) const override
            {
                return guarded(
                    [&]
                    {
                        const std::optional<std::array<uint32_t, 2>> at = sample_at(x, y);
                        return at ? m_visibility.depth_at((*at)[0], (*at)[1]) : std::numeric_limits<float>::infinity();
                    }
                );
            }

            [[nodiscard]] Limits limits(const frame::Look &look) const override
            {
                const gpu::DeviceInfo &device = m_device->info();
                const uint64_t used =
                    m_geometry.bytes() + m_materials.bytes() + m_environments.bytes() + m_shadows.bytes();
                return { .max_dimension = device.max_texture_size,
                         .target_budget = device.memory_budget > used ? device.memory_budget - used : 0,
                         .target_bytes_per_pixel =
                             TARGET_BYTES_PER_PIXEL + (m_blend_scene ? m_transparency.bytes_per_pixel() : 0) +
                             m_refraction.bytes_per_pixel() + (look.ao ? gpu::AO_BYTES_PER_PIXEL : 0) +
                             (look.style == frame::Style::Wireframe ? gpu::WIRE_BYTES_PER_PIXEL : 0) +
                             (look.fxaa ? gpu::FXAA_BYTES_PER_PIXEL : 0),
                         .target_bytes = target_bytes(),
                         .max_supersample = gpu::MAX_SUPERSAMPLE,
                         .max_render_pixels = max_render_pixels() };
            }

            [[nodiscard]] Info info() const override
            {
                return { .kind = BackendKind::Gpu,
                         .device = m_device->info().name + " (" + m_device->info().api + ")",
                         .threads = 0,
                         .software = m_device->info().type == gpu::DeviceType::Cpu };
            }

            [[nodiscard]] const FrameStats &stats() const override { return m_stats; }

            [[nodiscard]] std::span<const std::string> upload_notes() const override { return m_upload_notes; }

          private:
            void upload_scene(const prep::PreparedScene &scene, platform::Progress &progress)
            {
                if (scene.upload_data_dropped)
                {
                    throw std::logic_error("the scene's upload data was already dropped");
                }
                m_visibility.clear_frame();
                m_shadows.release();
                m_transparency.release();
                m_transmission = scene.transmission;
                m_transparency.set_scene(m_transmission);
                m_refraction.release();
                m_refraction.set_scene(m_transmission);
                m_wire.release();
                m_growths = 0;
                m_needed = 0;
                m_blend_scene = std::ranges::any_of(
                    scene.materials, [](const prep::Material &m) { return m.alpha_class == prep::AlphaClass::Blend; }
                );
                m_upload_notes.clear();
                const gpu::MemoryPlan plan = plan_memory(scene);
                // One unit per mebibyte of geometry and of uploaded texels, and one more.
                progress.begin(
                    "upload", gpu::SceneGeometry::progress_units(scene) +
                                  gpu::SceneMaterials::progress_units(plan.textures) +
                                  gpu::Environments::progress_units(plan.environments)
                );
                // The plan gives the new scene the whole budget, so the old one's texels go first.
                m_materials.release();
                m_environments.release();
                m_geometry.upload(scene, progress);
                m_materials.upload(scene, plan.textures, gpu::Environments::slots_used(scene), progress);
                m_environments.upload(scene, plan.environments, progress);
                // The constructors' pipelines compiled meanwhile. A driver that refuses one fails the
                // upload, which --backend auto answers with the CPU backend.
                m_device->finish_pipelines();
            }

            // What reads a frame's shadow maps and AO, which run only for that. PBR surfaces read
            // both, and so does the ground catcher; the Solid style's studio lighting reads AO. An
            // inspection view lights no surface. The Wireframe style has no surfaces and no ground:
            // its points and lines shade as Unlit, its triangles draw as lines only.
            struct Reads
            {
                explicit Reads(const frame::FrameDesc &frame)
                    : wireframe(frame.look.style == frame::Style::Wireframe),
                      lit(frame.look.inspect == frame::Inspect::None && frame.look.style == frame::Style::Pbr),
                      shadows(lit || (frame.ground.on && !wireframe)),
                      ao(shadows ||
                         (frame.look.inspect == frame::Inspect::None && frame.look.style == frame::Style::Solid &&
                          frame.look.solid_lighting == frame::SolidLighting::Studio))
                {
                }

                bool wireframe;
                bool lit;
                bool shadows;
                bool ao;
            };

            // Starts compiling every pipeline render_frame would create for `frame`. One it misses
            // compiles in render_frame, which waits for it.
            void compile(const frame::FrameDesc &frame)
            {
                const frame::View &view = frame.view;
                if (view.output_width == 0 || view.output_height == 0 || view.supersample < 1 ||
                    view.supersample > gpu::MAX_SUPERSAMPLE)
                {
                    return; // nothing to draw, or for render to refuse
                }
                const Reads reads(frame);
                m_visibility.compile(frame);
                if (reads.shadows)
                {
                    m_shadows.compile(frame);
                }
                const bool ao = gpu::Ao::runs(frame, reads.ao);
                if (ao)
                {
                    m_ao.compile(frame.look);
                }
                const gpu::ShadeVariants variants =
                    gpu::shade_variants(frame, m_materials, reads.shadows && !frame.shadow_maps.empty(), ao);
                const bool shaded = !reads.wireframe || variants.opaque.impostors;
                if (shaded)
                {
                    m_shading.compile(variants.opaque);
                }
                const bool blend = !reads.wireframe && m_transparency.compile(frame, variants.fragments);
                const bool refract = blend && reads.lit && m_refraction.compile(frame);
                const bool lines = gpu::WireLines::draws(frame);
                if (lines)
                {
                    m_wire.compile();
                }
                m_post.compile({ .supersample = view.supersample,
                                 .fxaa = frame.look.fxaa,
                                 .lists = blend,
                                 .overlay = gpu::overlay_of(variants.opaque),
                                 .wire = lines,
                                 .shaded = shaded,
                                 .transmission = blend && m_transmission.present,
                                 .refract = refract,
                                 .disperse = refract && m_transmission.dispersion });
            }

            // Fills m_image and m_stats.
            void render_frame(const frame::FrameDesc &frame)
            {
                const Clock::time_point start = Clock::now();
                const size_t pipelines = m_device->pipeline_count();
                const frame::View &view = frame.view;
                const uint32_t n = view.supersample;
                if (n < 1 || n > gpu::MAX_SUPERSAMPLE)
                {
                    throw std::invalid_argument("supersample factor outside the GPU backend's range");
                }
                const uint32_t width = view.output_width;
                const uint32_t height = view.output_height;
                if (uint64_t{ view.render_width } != uint64_t{ width } * n ||
                    uint64_t{ view.render_height } != uint64_t{ height } * n)
                {
                    throw std::invalid_argument("render size is not the output size times the supersample factor");
                }
                const uint32_t limit = m_device->info().max_texture_size;
                if (view.render_width > limit || view.render_height > limit)
                {
                    throw std::invalid_argument("render size above the GPU's limit");
                }
                // Before the size check, as what else reads the frame's changes there: an entry that changed must
                // reach the buffers even when nothing is drawn, since the next frame does not mark it changed again.
                m_geometry.place_deformed(frame);
                m_materials.mark(frame.materials);
                if (width == 0 || height == 0)
                {
                    if (frame.dirty.shadow_casters_changed())
                    {
                        m_shadows.release();
                    }
                    m_image = Image{};
                    m_stats = FrameStats{};
                    m_visibility.clear_frame();
                    return;
                }
                m_materials.write_marked(frame.materials);
                m_supersample = n;
                drop_oversized_targets(frame);
                grow_targets(width, height);
                m_render_capacity_width = std::max(m_render_capacity_width, view.render_width);
                m_render_capacity_height = std::max(m_render_capacity_height, view.render_height);
                m_visibility.grow(view.render_width, view.render_height);
                m_shading.grow(view.render_width, view.render_height);
                m_visibility.prepare(frame, m_geometry, m_materials);
                const Reads reads(frame);
                if (reads.shadows || frame.shadow_maps.empty())
                {
                    // Without maps this frees the cached ones.
                    m_shadows.prepare(frame, m_visibility, m_environments);
                }
                else if (frame.dirty.shadow_casters_changed())
                {
                    // Skipped maps stay cached, but the cache sees only the frame it prepares.
                    m_shadows.release();
                }
                const bool ao = m_ao.prepare(
                    frame, { .needed = reads.ao,
                             .geometry = &m_geometry,
                             .instances = m_visibility.instance_buffer(),
                             .draws = m_visibility.draw_buffer(),
                             .instance_draws = m_visibility.instance_draw_buffer(),
                             .ids = m_visibility.id_target(),
                             .depth = m_visibility.depth_target() }
                );
                m_shading.prepare(
                    frame, { .geometry = &m_geometry,
                             .materials = &m_materials,
                             .environments = &m_environments,
                             .shadows = reads.shadows ? &m_shadows : nullptr,
                             .instances = m_visibility.instance_buffer(),
                             .draws = m_visibility.draw_buffer(),
                             .instance_draws = m_visibility.instance_draw_buffer(),
                             .ground = m_visibility.ground_buffer(),
                             .ids = m_visibility.id_target(),
                             .ao = ao ? m_ao.result() : gpu::TextureHandle{} }
                );

                const bool blend = !reads.wireframe && m_transparency.prepare(
                                                           frame, { .geometry = &m_geometry,
                                                                    .variant = m_shading.fragments(),
                                                                    .reads = m_shading.reads(),
                                                                    .instances = m_visibility.instance_buffer(),
                                                                    .depth = m_visibility.depth_target() }
                                                       );
                // A frame refracts only where PBR shades its glass; other styles composite every
                // transmission node as a layer.
                const bool refract = blend && reads.lit &&
                                     m_refraction.prepare(frame, m_render_capacity_width, m_render_capacity_height);
                const bool lines = m_wire.prepare(
                    frame, { .geometry = &m_geometry,
                             .instances = m_visibility.instance_buffer(),
                             .draws = m_visibility.draw_buffer(),
                             .instance_draws = m_visibility.instance_draw_buffer() }
                );
                // A Wireframe frame without points or lines has nothing to shade, and nothing to pick.
                const bool shaded = !reads.wireframe || m_visibility.rasters();
                if (!shaded)
                {
                    m_visibility.clear_frame();
                }

                const uint32_t chosen = frame.look.environment;
                const gpu::UploadedEnvironment &env = m_environments.at(chosen);
                const std::vector<gpu::Access> lists = m_transparency.lists();
                const gpu::PostFrame post{
                    .background = background_of(frame, env.source, env.intensity, env.background_height),
                    .exposure = static_cast<float>(std::exp2(static_cast<double>(frame.look.exposure))),
                    .width = view.render_width,
                    .height = view.render_height,
                    .supersample = n,
                    .environment = chosen,
                    .dither = frame.look.dither,
                    .fxaa = frame.look.fxaa,
                    .uploaded = &env,
                    .radiance = m_shading.radiance(),
                    .overlay = m_shading.overlay(),
                    .overlay_color = reads.wireframe ? frame.look.wire_color : frame.look.edge_color,
                    .wire = lines ? m_wire.coverage() : gpu::TextureHandle{},
                    .shaded = shaded,
                    .pixels = m_pixels,
                    .lists = blend ? std::span<const gpu::Access>(lists) : std::span<const gpu::Access>(),
                    .first_row = 0,
                    .rows = view.render_height,
                    .transmission = m_transmission.present,
                    .refract = refract,
                    .disperse = m_transmission.dispersion,
                    .backdrop = m_refraction.buffer(),
                };
                m_post.prepare(width, height, post.fxaa, post.background.mode == BackgroundMode::Transparent);
                const gpu::TextureHandle pixels = m_pixels;
                const gpu::BufferHandle readback = m_readback;
                // FXAA reads neighbors across strips, so it runs once every post pass is done.
                std::vector<gpu::Pass> output;
                if (post.fxaa)
                {
                    output.push_back(m_post.fxaa_pass(post));
                }
                output.push_back(gpu::Pass{ .name = READBACK_PASS,
                                            .accesses = { { .texture = pixels, .usage = gpu::Usage::TransferSrc },
                                                          { .buffer = readback, .usage = gpu::Usage::TransferDst } },
                                            .record = [pixels, readback](gpu::Commands &c)
                                            { c.copy_texture_to_buffer(pixels, 0, readback, 0); } });
                output.push_back(gpu::Pass{ .name = "host read",
                                            .accesses = { { .buffer = readback, .usage = gpu::Usage::HostRead } } });
                m_device->bind_storage_image(gpu::PIXEL_BINDING, m_pixels, 0);

                m_stats.passes.clear();
                m_stats.readback_ms = 0.0;
                m_passes.clear();
                if (reads.shadows)
                {
                    m_shadows.append_passes(m_passes);
                }
                if (shaded)
                {
                    m_passes.push_back(m_visibility.raster());
                    if (ao)
                    {
                        m_ao.append_passes(m_passes);
                    }
                    m_shading.append_passes(m_passes);
                }
                if (lines)
                {
                    m_passes.push_back(m_wire.pass());
                }
                gpu::PoolReport report{ .growths = m_growths };
                if (!blend)
                {
                    m_passes.push_back(m_post.pass(post));
                    m_passes.insert(m_passes.end(), output.begin(), output.end());
                    execute();
                }
                else
                {
                    render_transparent(post, output, report);
                }
                m_shading.executed();
                m_ao.report(ao);
                m_stats.strips = report.strips;
                m_stats.pool_growths = report.growths - m_growths;
                m_stats.transparent_nodes = blend ? m_needed : 0;
                m_stats.truncated = report.truncated;
                m_stats.new_pipelines = m_device->pipeline_count() - pipelines;
                m_growths = report.growths;
                if (m_report != nullptr)
                {
                    report.capacity = m_transparency.capacity();
                    report.needed = blend ? m_needed : 0;
                    *m_report = report;
                }

                m_image.width = width;
                m_image.height = height;
                m_image.stride = size_t{ m_capacity_width } * 4;
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): byte view of the same mapping
                m_image.pixels = reinterpret_cast<const uint8_t *>(m_device->mapped(m_readback).data());
                m_image.has_alpha = post.background.mode == BackgroundMode::Transparent;

                m_stats.render_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }

            // The levels each background and material texture uploads, and the notes when they are fewer
            // than prepared. They fit what the budget leaves after the geometry and a reserve for
            // render targets: the shadow maps, and the current targets or a 1920 by 1080 frame at factor
            // 1 with every look's targets, whichever is more, so the first frame and a default
            // screenshot fit. Current targets that leave the scene no room are released, and the next
            // frame makes them again. Call once the upload has released the shadow maps and the
            // targets that depend on the scene.
            gpu::MemoryPlan plan_memory(const prep::PreparedScene &scene)
            {
                constexpr uint64_t mebibyte = uint64_t{ 1 } << 20U;
                constexpr uint64_t reserve_pixels = uint64_t{ 1920 } * 1080;
                const gpu::DeviceInfo &device = m_device->info();
                const uint64_t geometry = gpu::SceneGeometry::bytes_needed(scene);
                const uint64_t per_pixel = RESERVE_BYTES_PER_PIXEL +
                                           (m_blend_scene ? m_transparency.bytes_per_pixel() : 0) +
                                           m_refraction.bytes_per_pixel();
                const uint64_t least_targets = reserve_pixels * per_pixel;
                const uint64_t shadows = shadow_bytes(scene);
                const uint64_t budget = device.memory_budget;
                const auto plan_beside = [&](uint64_t reserve)
                {
                    const uint64_t fixed = geometry + reserve;
                    return gpu::plan_memory(scene, device.max_texture_size, budget > fixed ? budget - fixed : 0);
                };
                uint64_t reserve = std::max(target_bytes(), least_targets) + shadows;
                gpu::MemoryPlan out = plan_beside(reserve);
                if (!out.fits && target_bytes() > least_targets)
                {
                    release_targets();
                    reserve = least_targets + shadows;
                    out = plan_beside(reserve);
                }
                const gpu::TexturePlan &plan = out.textures;
                const uint64_t materials = plan.texel_bytes + plan.table_bytes;
                if (!out.fits)
                {
                    // Each part rounds up, and the total is their sum, so the message adds up.
                    const auto mib = [](uint64_t bytes) { return (bytes + mebibyte - 1) / mebibyte; };
                    const std::array<uint64_t, 4> parts = { mib(geometry), mib(out.environments.bytes), mib(materials),
                                                            mib(reserve) };
                    throw std::runtime_error(
                        "the scene needs " + std::to_string(parts[0] + parts[1] + parts[2] + parts[3]) +
                        " MiB of GPU memory with its textures at their smallest (geometry " + std::to_string(parts[0]) +
                        " MiB, environments " + std::to_string(parts[1]) + " MiB, materials " +
                        std::to_string(parts[2]) + " MiB, render targets " + std::to_string(parts[3]) +
                        " MiB) and the GPU memory budget is " + std::to_string(budget / mebibyte) + " MiB"
                    );
                }
                if (plan.oversized > 0)
                {
                    const std::string limit = std::to_string(device.max_texture_size);
                    m_upload_notes.push_back(
                        plan.oversized == 1
                            ? "a texture larger than the GPU's limit of " + limit + " texels loads at a smaller size"
                            : std::to_string(plan.oversized) + " textures larger than the GPU's limit of " + limit +
                                  " texels load at a smaller size"
                    );
                }
                if (plan.dropped > 0)
                {
                    m_upload_notes.push_back(
                        "textures at 1/" + std::to_string(uint64_t{ 1 } << std::min(plan.dropped, 63U)) +
                        " size to fit the GPU memory budget (" + std::to_string(budget / mebibyte) + " MiB)"
                    );
                }
                note_backgrounds(scene, out.environments, budget / mebibyte);
                return out;
            }

            void
            note_backgrounds(const prep::PreparedScene &scene, const gpu::EnvironmentPlan &plan, uint64_t budget_mib)
            {
                for (size_t i = 0; i < scene.environments.size(); ++i)
                {
                    const uint32_t first = plan.first_levels[i];
                    if (first == 0)
                    {
                        continue;
                    }
                    const std::vector<prep::Panorama::Level> &levels = scene.environments[i].background.levels;
                    const uint32_t limit = m_device->info().max_texture_size;
                    const bool oversized = levels[first - 1].width > limit;
                    m_upload_notes.push_back(
                        "the environment background loads at " + std::to_string(levels[first].width) + " by " +
                        std::to_string(levels[first].height) + " to fit the GPU" +
                        (oversized ? "'s limit of " + std::to_string(limit) + " texels"
                                   : " memory budget (" + std::to_string(budget_mib) + " MiB)")
                    );
                }
            }

            // Runs `body`, reporting a loss the layer found as DeviceLost. A loss is final: every
            // later call throws it again without touching the device.
            template <class F> std::invoke_result_t<F> guarded(F &&body) const
            {
                if (m_lost)
                {
                    throw DeviceLost(*m_lost);
                }
                try
                {
                    return std::forward<F>(body)();
                }
                catch (const DeviceLost &e)
                {
                    m_lost = e.what();
                    throw;
                }
                catch (const gpu::DeviceLostError &e)
                {
                    m_lost = e.what();
                    throw DeviceLost(e.what());
                }
            }

            [[nodiscard]] uint64_t target_bytes() const
            {
                return (uint64_t{ m_render_capacity_width } * m_render_capacity_height * RENDER_BYTES_PER_PIXEL) +
                       (uint64_t{ m_capacity_width } * m_capacity_height * OUTPUT_BYTES_PER_PIXEL) + m_post.bytes() +
                       m_transparency.bytes() + m_refraction.bytes() + m_ao.bytes() + m_wire.bytes();
            }

            // The largest render whose per-pixel buffers fit the device's largest buffer: the head
            // pointers in scenes with blend draws and the backdrop in scenes that can refract.
            [[nodiscard]] uint64_t max_render_pixels() const
            {
                const uint64_t max_buffer = m_device->info().max_buffer_bytes;
                uint64_t pixels = std::numeric_limits<uint64_t>::max();
                if (m_blend_scene)
                {
                    pixels = max_buffer / sizeof(uint32_t);
                }
                if (m_refraction.bytes_per_pixel() > 0)
                {
                    pixels = std::min(pixels, gpu::Refraction::max_render_pixels(max_buffer));
                }
                return pixels;
            }

            // The render pixel at the center of output pixel (x, y)'s block in the last frame.
            [[nodiscard]] std::optional<std::array<uint32_t, 2>> sample_at(uint32_t x, uint32_t y) const
            {
                const uint64_t sx = (uint64_t{ x } * m_supersample) + (m_supersample / 2);
                const uint64_t sy = (uint64_t{ y } * m_supersample) + (m_supersample / 2);
                if (sx > std::numeric_limits<uint32_t>::max() || sy > std::numeric_limits<uint32_t>::max())
                {
                    return std::nullopt;
                }
                return std::array<uint32_t, 2>{ static_cast<uint32_t>(sx), static_cast<uint32_t>(sy) };
            }

            // Executes m_passes and adds their times to the frame's stats, one entry per pass
            // name: a map's faces, the maps and the strips of a frame report as one.
            void execute()
            {
                if (!m_device->execute(m_passes))
                {
                    throw DeviceLost("the GPU device was lost while rendering");
                }
                m_passes.clear();
                for (const gpu::PassTiming &timing : m_device->timings())
                {
                    const auto same = [&timing](const PassTime &p) { return std::string_view(p.pass) == timing.pass; };
                    const auto found = std::ranges::find_if(m_stats.passes, same);
                    if (found != m_stats.passes.end())
                    {
                        found->ms += timing.ms;
                    }
                    else
                    {
                        m_stats.passes.push_back({ .pass = timing.pass, .ms = timing.ms });
                    }
                    if (std::string_view(timing.pass) == READBACK_PASS)
                    {
                        m_stats.readback_ms += timing.ms;
                    }
                }
            }

            // Adds the transparent passes over `post`'s rows and the post pass that composites
            // and empties the lists they fill, with the backdrop between them in refracting frames.
            void append_transparent(const gpu::PostFrame &post)
            {
                m_transparency.append_passes(m_passes, post.first_row, post.rows);
                if (post.refract)
                {
                    m_passes.push_back(m_refraction.resolve_pass(post, m_visibility.depth_target()));
                    m_refraction.append_mips(m_passes);
                }
                m_passes.push_back(m_post.pass(post));
            }

            // Runs m_passes, which hold the frame's opaque passes, then the transparent ones, post
            // and `output`. The node count is read after each fence. A frame that needed more nodes
            // than the pool holds grows the pool and renders the transparent passes and post again
            // over the same radiance; past the pool's cap they run in strips of rows, each with its
            // own fence and count.
            void render_transparent(gpu::PostFrame post, std::span<const gpu::Pass> output, gpu::PoolReport &report)
            {
                // Growing the pool replaces the buffers the lists name.
                std::vector<gpu::Access> lists;
                if (m_needed <= m_transparency.capacity())
                {
                    for (;;)
                    {
                        append_transparent(post);
                        m_passes.insert(m_passes.end(), output.begin(), output.end());
                        execute();
                        m_needed = m_transparency.counted();
                        if (m_needed <= m_transparency.capacity())
                        {
                            return;
                        }
                        const uint64_t before = m_transparency.capacity();
                        const bool fits = m_transparency.grow_pool(m_needed);
                        report.growths += m_transparency.capacity() > before ? 1U : 0U;
                        lists = m_transparency.lists();
                        post.lists = lists;
                        if (!fits)
                        {
                            break;
                        }
                    }
                }
                render_strips(post, output, report);
            }

            // m_passes holds what must run before the strips: the opaque passes, or nothing after
            // a frame that overflowed. Each strip's post runs in its strip's execute, so a strip
            // that overflows and is retried with fewer rows leaves no list behind, and the strips
            // that follow draw its rows again. `output` joins the strip that reaches the last row.
            // Strips cover whole blocks of supersample rows, so each post writes whole output rows.
            // A refracting frame's post samples the backdrop beyond its strip: a first sweep
            // resolves every strip's backdrop, emptying the lists, then the mips run and a second
            // sweep appends the same strips again for post.
            void render_strips(const gpu::PostFrame &post, std::span<const gpu::Pass> output, gpu::PoolReport &report)
            {
                const uint64_t capacity = m_transparency.capacity();
                const uint32_t height = post.height;
                const uint32_t n = post.supersample;
                const uint32_t base = std::max(gpu::strip_rows(height, capacity, m_needed) / n * n, n);
                if (post.refract)
                {
                    m_refraction.set_empty_lists(true);
                }
                std::vector<std::array<uint32_t, 2>> strips;
                uint64_t total = 0;
                gpu::PostFrame strip = post;
                for (uint32_t first = 0; first < height;)
                {
                    strip.first_row = first;
                    strip.rows = std::min(base, height - first);
                    uint64_t needed = 0;
                    for (;;)
                    {
                        m_transparency.append_passes(m_passes, strip.first_row, strip.rows);
                        if (post.refract)
                        {
                            m_passes.push_back(m_refraction.resolve_pass(strip, m_visibility.depth_target()));
                        }
                        else
                        {
                            m_passes.push_back(m_post.pass(strip));
                            if (first + strip.rows == height)
                            {
                                m_passes.insert(m_passes.end(), output.begin(), output.end());
                            }
                        }
                        execute();
                        needed = m_transparency.counted();
                        if (needed <= capacity || strip.rows == n)
                        {
                            break;
                        }
                        strip.rows = std::max(strip.rows / 2 / n * n, n);
                    }
                    report.truncated = report.truncated || needed > capacity;
                    total += needed;
                    strips.push_back({ strip.first_row, strip.rows });
                    first += strip.rows;
                    ++report.strips;
                }
                m_needed = total;
                if (!post.refract)
                {
                    return;
                }
                m_refraction.append_mips(m_passes);
                for (const auto &[first, rows] : strips)
                {
                    strip.first_row = first;
                    strip.rows = rows;
                    m_transparency.append_passes(m_passes, first, rows);
                    m_passes.push_back(m_post.pass(strip));
                    if (first + rows == height)
                    {
                        m_passes.insert(m_passes.end(), output.begin(), output.end());
                    }
                    execute();
                    // The same fragments as the first sweep's, so a strip overflows again only
                    // where a truncated one keeps a different subset.
                    report.truncated = report.truncated || m_transparency.counted() > capacity;
                }
            }

            // The targets' sides grow apart, so a tall frame after a wide one would make them far larger
            // than either. Past the budget they start again at the frame's size.
            void drop_oversized_targets(const frame::FrameDesc &frame)
            {
                const frame::View &view = frame.view;
                const uint64_t grown = uint64_t{ std::max(m_render_capacity_width, view.render_width) } *
                                       std::max(m_render_capacity_height, view.render_height);
                const Limits fits = limits(frame.look);
                if (grown > uint64_t{ view.render_width } * view.render_height &&
                    grown * fits.target_bytes_per_pixel > fits.target_budget)
                {
                    release_targets();
                }
            }

            // The targets keep the largest size rendered since release_targets; a smaller frame
            // uses their top-left corner, with the capacity's row stride.
            void grow_targets(uint32_t width, uint32_t height)
            {
                if (width <= m_capacity_width && height <= m_capacity_height)
                {
                    return;
                }
                const uint32_t new_width = std::max(width, m_capacity_width);
                const uint32_t new_height = std::max(height, m_capacity_height);
                release_output();
                m_pixels = m_device->create_texture({ .format = gpu::Format::R32Uint,
                                                      .width = new_width,
                                                      .height = new_height,
                                                      .usage = { .storage = true, .transfer_src = true },
                                                      .name = "packed pixels" });
                m_readback = m_device->create_buffer({ .size = uint64_t{ new_width } * new_height * 4,
                                                       .usage = { .readback = true },
                                                       .name = "frame readback" });
                m_capacity_width = new_width;
                m_capacity_height = new_height;
            }

            void release_output()
            {
                m_device->destroy(m_pixels);
                m_device->destroy(m_readback);
                m_pixels = {};
                m_readback = {};
                m_capacity_width = 0;
                m_capacity_height = 0;
            }

            std::unique_ptr<gpu::Device> m_device;
            gpu::SceneGeometry m_geometry;
            gpu::SceneMaterials m_materials;
            gpu::Environments m_environments;
            gpu::Visibility m_visibility;
            gpu::Shadows m_shadows;
            gpu::Ao m_ao;
            gpu::Shading m_shading;
            gpu::Transparency m_transparency;
            gpu::WireLines m_wire;
            gpu::Post m_post;
            gpu::Refraction m_refraction;
            gpu::PoolReport *m_report;
            bool m_blend_scene = false;             // a material of the uploaded scene is blend class
            prep::TransmissionFacts m_transmission; // of those that are transmissive
            uint64_t m_needed = 0;                  // nodes the last frame needed
            uint32_t m_growths = 0;                 // of the pool since the upload
            gpu::TextureHandle m_pixels;
            gpu::BufferHandle m_readback;
            uint32_t m_capacity_width = 0; // of the output-size images
            uint32_t m_capacity_height = 0;
            uint32_t m_render_capacity_width = 0; // the largest render size, which the targets keep
            uint32_t m_render_capacity_height = 0;
            uint32_t m_supersample = 1; // of the last frame
            LossHooks m_loss_hooks;     // what is left of them
            // Why the device is lost; the const pixel queries find losses too.
            mutable std::optional<std::string> m_lost;
            std::vector<gpu::Pass> m_passes;
            Image m_image;
            FrameStats m_stats;
            std::vector<std::string> m_upload_notes;
        };

        gpu::DeviceRequest request_of(const GpuOptions &options)
        {
            gpu::DeviceRequest request;
            request.selector = options.device;
            request.validation = options.validation;
            request.on_message = options.on_message;
            return request;
        }

        platform::Expected<std::unique_ptr<Backend>, FallbackReason> make_backend(
            gpu::DeviceRequest request,
            const gpu::TransparencyOptions &transparency,
            const gpu::AoOptions &ao,
            const LossHooks &losses
        )
        {
            if (std::optional<std::string> hook_error = gpu::apply_device_hooks(request))
            {
                return platform::Unexpected{ FallbackReason{ .message = std::move(*hook_error), .devices = {} } };
            }
            platform::Expected<std::unique_ptr<gpu::Device>, gpu::DeviceError> device = gpu::create_device(request);
            if (!device)
            {
                return platform::Unexpected{ FallbackReason{ .message = std::move(device.error().message),
                                                             .devices = std::move(device.error().devices),
                                                             .unmatched = device.error().unmatched } };
            }
            const std::string name = (*device)->info().name;
            try
            {
                return std::unique_ptr<Backend>(
                    std::make_unique<GpuBackend>(std::move(*device), transparency, ao, losses)
                );
            }
            catch (const std::exception &e)
            {
                return platform::Unexpected{ FallbackReason{ .message = name + ": " + e.what(), .devices = { name } } };
            }
        }

        // A test hook's value as a decimal integer of at least `least`, unset when the variable is
        // unset or empty (Windows cannot tell the two apart), or a message naming the variable
        // and its value.
        platform::Expected<std::optional<uint64_t>, std::string> hook(const char *name, uint64_t least)
        {
            // Read when the backend is created, and no thread changes the environment.
            const char *value = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
            if (value == nullptr || *value == '\0')
            {
                return std::optional<uint64_t>{};
            }
            const std::string_view text(value);
            uint64_t number = 0;
            const std::from_chars_result parsed = std::from_chars(text.data(), text.data() + text.size(), number);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || number < least)
            {
                return platform::Unexpected{ std::string(name) + "=" + value + " is not " +
                                             (least == 0 ? "a whole number" : "a positive whole number") };
            }
            return std::optional<uint64_t>{ number };
        }
    } // namespace

    platform::Expected<std::unique_ptr<Backend>, FallbackReason>
    gpu::create_gpu_backend(const GpuOptions &options, const TransparencyOptions &transparency)
    {
        return create_gpu_backend(options, transparency, {});
    }

    platform::Expected<std::unique_ptr<Backend>, FallbackReason>
    gpu::create_gpu_backend(const GpuOptions &options, const TransparencyOptions &transparency, const AoOptions &ao)
    {
        return make_backend(request_of(options), transparency, ao, {});
    }

    // The memory, pool, compile delay and loss test hooks (docs/testing.md) apply only here, to the backends the
    // program makes. The device hooks (RASTERMINAL_GPU_HIDE_METAL, RASTERMINAL_GPU_METAL_RESIDENCY
    // and RASTERMINAL_GPU_VULKAN_FALLBACKS) apply to every overload through make_backend.
    platform::Expected<std::unique_ptr<Backend>, FallbackReason> create_gpu_backend(const GpuOptions &options)
    {
        const auto budget = hook("RASTERMINAL_GPU_MEMORY_BUDGET", 1);
        const auto pool = hook("RASTERMINAL_GPU_POOL_LIMIT", 1);
        const auto compile_delay = hook("RASTERMINAL_GPU_COMPILE_DELAY", 0);
        const auto lose_after = hook("RASTERMINAL_GPU_LOSE_AFTER", 0);
        const auto lose_after_uploads = hook("RASTERMINAL_GPU_LOSE_AFTER_UPLOADS", 0);
        for (const auto *parsed : { &budget, &pool, &compile_delay, &lose_after, &lose_after_uploads })
        {
            if (!*parsed)
            {
                return platform::Unexpected{ FallbackReason{ .message = parsed->error(), .devices = {} } };
            }
        }
        gpu::DeviceRequest request = request_of(options);
        request.memory_budget = budget->value_or(0);
        request.compile_delay = std::chrono::milliseconds(compile_delay->value_or(0));
        gpu::TransparencyOptions transparency;
        transparency.pool_limit = pool->value_or(0);
        return make_backend(
            request, transparency, {}, LossHooks{ .frames = *lose_after, .uploads = *lose_after_uploads }
        );
    }
#else
    platform::Expected<std::unique_ptr<Backend>, FallbackReason> create_gpu_backend(const GpuOptions & /*options*/)
    {
        return platform::Unexpected{ FallbackReason{
            .message = "this build has no GPU backend (configured with -DRASTERMINAL_GPU=OFF)", .devices = {} } };
    }
#endif

    std::string device_listing(const std::vector<std::string> &devices)
    {
        std::string out = "GPU devices, by --gpu index:";
        for (const std::string &device : devices)
        {
            out += "\n  " + device;
        }
        return out;
    }
} // namespace render
