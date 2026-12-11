#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <memory>
#include <string>
#include <vector>

#ifdef RASTERMINAL_GPU
#include "src/frame/frame_desc.h"
#include "src/frame/runtime.h"
#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/post.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/gpu/shading.h"
#include "src/render/gpu/shadows.h"
#include "src/render/gpu/visibility.h"
#include "src/render/image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <ratio>
#include <stdexcept>
#include <string_view>
#include <utility>
#endif

namespace render
{
#ifdef RASTERMINAL_GPU
    namespace
    {
        // Per render pixel: the packed pixel image and its readback copy, four bytes each, D32
        // depth, RG32 ids and RGBA16F radiance.
        constexpr uint32_t TARGET_BYTES_PER_PIXEL = 28;
        // TODO(4.7): raise to 4 when this backend supersamples.
        constexpr uint32_t MAX_SUPERSAMPLE = 1;
        constexpr const char *READBACK_PASS = "readback";

        using Clock = std::chrono::steady_clock;

        // Assigning {} to a vector keeps its buffer; a swap with an empty one frees it.
        template <class T> void release(std::vector<T> &values)
        {
            std::vector<T>().swap(values);
        }

        class GpuBackend final : public Backend
        {
          public:
            explicit GpuBackend(std::unique_ptr<gpu::Device> device)
                : m_device(std::move(device)), m_geometry(*m_device), m_materials(*m_device), m_environments(*m_device),
                  m_visibility(*m_device), m_shadows(*m_device), m_shading(*m_device), m_post(*m_device)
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
                if (scene.upload_data_dropped)
                {
                    throw std::logic_error("the scene's upload data was already dropped");
                }
                m_visibility.clear_frame();
                m_shadows.release();
                // TODO(7.1): drop the top mip of every texture until the scene fits (PLAN 5.11.1).
                const uint64_t needed = gpu::SceneGeometry::bytes_needed(scene) +
                                        gpu::SceneMaterials::bytes_needed(scene) +
                                        gpu::Environments::bytes_needed(scene);
                const uint64_t budget = m_device->info().memory_budget;
                const uint64_t available = budget > target_bytes() ? budget - target_bytes() : 0;
                if (needed > available)
                {
                    constexpr uint64_t mebibyte = uint64_t{ 1 } << 20U;
                    throw std::runtime_error(
                        "the scene needs " + std::to_string(needed / mebibyte) + " MiB of GPU memory and " +
                        std::to_string(available / mebibyte) + " MiB are available"
                    );
                }
                // One unit per mebibyte of geometry and of texels, and one for the environments.
                progress.begin(
                    "upload", gpu::SceneGeometry::progress_units(scene) + gpu::SceneMaterials::progress_units(scene) + 1
                );
                m_geometry.upload(scene, progress);
                m_materials.upload(scene, gpu::Environments::slots_used(scene), progress);
                m_environments.upload(scene);
                progress.advance();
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

            const Image &render(const frame::FrameDesc &frame) override
            {
                const Clock::time_point start = Clock::now();
                const frame::View &view = frame.view;
                if (view.supersample != 1)
                {
                    throw std::invalid_argument("the GPU backend renders without supersampling");
                }
                const uint32_t width = view.output_width;
                const uint32_t height = view.output_height;
                const uint32_t limit = m_device->info().max_texture_size;
                if (width > limit || height > limit)
                {
                    throw std::invalid_argument("render size above the GPU's limit");
                }
                if (width == 0 || height == 0)
                {
                    m_image = Image{};
                    m_stats = FrameStats{};
                    m_visibility.clear_frame();
                    return m_image;
                }
                grow_targets(width, height);
                m_visibility.grow(width, height);
                m_shading.grow(width, height);
                m_visibility.prepare(frame, m_geometry, m_materials);
                m_shadows.prepare(frame, m_visibility, m_environments);
                m_shading.prepare(
                    frame, { .geometry = &m_geometry,
                             .materials = &m_materials,
                             .environments = &m_environments,
                             .shadows = &m_shadows,
                             .instances = m_visibility.instance_buffer(),
                             .draws = m_visibility.draw_buffer(),
                             .instance_draws = m_visibility.instance_draw_buffer(),
                             .ground = m_visibility.ground_buffer(),
                             .ids = m_visibility.id_target() }
                );

                const uint32_t chosen = frame.look.environment;
                const gpu::UploadedEnvironment &env = m_environments.at(chosen);
                const gpu::PostFrame post{
                    .background = background_of(frame, env.source, env.intensity),
                    .exposure = static_cast<float>(std::exp2(static_cast<double>(frame.look.exposure))),
                    .width = width,
                    .height = height,
                    .environment = chosen,
                    .dither = frame.look.dither,
                    .uploaded = &env,
                    .radiance = m_shading.radiance(),
                    .pixels = m_pixels,
                };
                const gpu::TextureHandle pixels = m_pixels;
                const gpu::BufferHandle readback = m_readback;
                m_passes.clear();
                m_shadows.append_passes(m_passes);
                m_passes.push_back(m_visibility.raster());
                m_passes.push_back(m_shading.pass());
                m_passes.push_back(m_post.pass(post));
                m_passes.push_back(gpu::Pass{ .name = READBACK_PASS,
                                              .accesses = { { .texture = pixels, .usage = gpu::Usage::TransferSrc },
                                                            { .buffer = readback, .usage = gpu::Usage::TransferDst } },
                                              .record = [pixels, readback](gpu::Commands &c)
                                              { c.copy_texture_to_buffer(pixels, 0, readback, 0); } });
                m_passes.push_back(gpu::Pass{ .name = "host read",
                                              .accesses = { { .buffer = readback, .usage = gpu::Usage::HostRead } } });
                m_device->bind_storage_image(gpu::PIXEL_BINDING, m_pixels, 0);
                if (!m_device->execute(m_passes))
                {
                    throw DeviceLost("the GPU device was lost while rendering");
                }

                m_image.width = width;
                m_image.height = height;
                m_image.stride = size_t{ m_capacity_width } * 4;
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): byte view of the same mapping
                m_image.pixels = reinterpret_cast<const uint8_t *>(m_device->mapped(m_readback).data());
                m_image.has_alpha = post.background.mode == BackgroundMode::Transparent;

                m_stats.render_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                m_stats.readback_ms = 0.0;
                m_stats.passes.clear();
                for (const gpu::PassTiming &timing : m_device->timings())
                {
                    // A map's faces and the maps are passes of one name, reported as one.
                    if (!m_stats.passes.empty() && std::string_view(m_stats.passes.back().pass) == timing.pass)
                    {
                        m_stats.passes.back().ms += timing.ms;
                        continue;
                    }
                    m_stats.passes.push_back({ .pass = timing.pass, .ms = timing.ms });
                    if (std::string_view(timing.pass) == READBACK_PASS)
                    {
                        m_stats.readback_ms = timing.ms;
                    }
                }
                return m_image;
            }

            [[nodiscard]] std::optional<Hit> id_at(uint32_t x, uint32_t y) const override
            {
                return m_visibility.id_at(x, y);
            }

            [[nodiscard]] float depth_at(uint32_t x, uint32_t y) const override { return m_visibility.depth_at(x, y); }

            [[nodiscard]] Limits limits() const override
            {
                const gpu::DeviceInfo &device = m_device->info();
                const uint64_t used = target_bytes() + m_geometry.bytes() + m_materials.bytes() +
                                      m_environments.bytes() + m_shadows.bytes();
                return { .max_dimension = device.max_texture_size,
                         .target_budget = device.memory_budget > used ? device.memory_budget - used : 0,
                         .target_bytes_per_pixel = TARGET_BYTES_PER_PIXEL,
                         .max_supersample = MAX_SUPERSAMPLE };
            }

            [[nodiscard]] Info info() const override
            {
                return { .kind = BackendKind::Gpu, .device = m_device->info().name, .threads = 0 };
            }

            [[nodiscard]] const FrameStats &stats() const override { return m_stats; }

          private:
            [[nodiscard]] uint64_t target_bytes() const
            {
                return uint64_t{ m_capacity_width } * m_capacity_height * TARGET_BYTES_PER_PIXEL;
            }

            // The targets keep the largest size rendered so far; a smaller frame uses their
            // top-left corner, with the capacity's row stride.
            void grow_targets(uint32_t width, uint32_t height)
            {
                if (width <= m_capacity_width && height <= m_capacity_height)
                {
                    return;
                }
                const uint32_t new_width = std::max(width, m_capacity_width);
                const uint32_t new_height = std::max(height, m_capacity_height);
                if (m_pixels.index != 0)
                {
                    m_device->destroy(m_pixels);
                    m_device->destroy(m_readback);
                    m_pixels = {};
                    m_readback = {};
                    m_capacity_width = 0;
                    m_capacity_height = 0;
                }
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

            std::unique_ptr<gpu::Device> m_device;
            gpu::SceneGeometry m_geometry;
            gpu::SceneMaterials m_materials;
            gpu::Environments m_environments;
            gpu::Visibility m_visibility;
            gpu::Shadows m_shadows;
            gpu::Shading m_shading;
            gpu::Post m_post;
            gpu::TextureHandle m_pixels;
            gpu::BufferHandle m_readback;
            uint32_t m_capacity_width = 0;
            uint32_t m_capacity_height = 0;
            std::vector<gpu::Pass> m_passes;
            Image m_image;
            FrameStats m_stats;
        };
    } // namespace

    platform::Expected<std::unique_ptr<Backend>, FallbackReason> create_gpu_backend(const GpuOptions &options)
    {
        gpu::DeviceRequest request;
        request.selector = options.device;
        request.validation = options.validation;
        request.on_message = options.on_message;
        platform::Expected<std::unique_ptr<gpu::Device>, gpu::DeviceError> device = gpu::create_vulkan_device(request);
        if (!device)
        {
            return platform::Unexpected{ FallbackReason{ .message = std::move(device.error().message),
                                                         .devices = std::move(device.error().devices) } };
        }
        const std::string name = (*device)->info().name;
        try
        {
            return std::unique_ptr<Backend>(std::make_unique<GpuBackend>(std::move(*device)));
        }
        catch (const std::exception &e)
        {
            return platform::Unexpected{ FallbackReason{ .message = name + ": " + e.what(), .devices = { name } } };
        }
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
        if (devices.empty())
        {
            return "no Vulkan devices found";
        }
        std::string out = "Vulkan devices, by --gpu index:";
        for (const std::string &device : devices)
        {
            out += "\n  " + device;
        }
        return out;
    }
} // namespace render
