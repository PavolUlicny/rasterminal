#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <memory>

#ifdef RASTERMINAL_GPU
#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/visibility.h"
#include "src/render/image.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <optional>
#include <ratio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#endif

namespace render
{
#ifdef RASTERMINAL_GPU
    namespace
    {
        // The push constants of src/render/shaders/background.slang.
        struct BackgroundPush
        {
            std::array<float, 4> top{};
            std::array<float, 4> bottom{};
            std::array<float, 4> ray_origin{};
            std::array<float, 4> ray_x{};
            std::array<float, 4> ray_y{};
            uint32_t width = 0;
            uint32_t height = 0;
            uint32_t mode = 0;
            uint32_t tone_mapper = 0;
            uint32_t source = 0;
            uint32_t texture = 0;
            uint32_t sampler = 0;
            float scale = 1.0f;
        };
        // No padding: the shader lays the members out back to back.
        static_assert(sizeof(BackgroundPush) == (5 * 16) + (8 * 4));
        static_assert(sizeof(BackgroundPush) <= gpu::MAX_PUSH_CONSTANT_BYTES);

        // Per render pixel: the packed pixel image and its readback copy, four bytes each, D32
        // depth and RG32 ids.
        constexpr uint32_t TARGET_BYTES_PER_PIXEL = 20;
        constexpr uint32_t GROUP_SIZE = 8; // the shader's numthreads per axis
        constexpr uint32_t PIXEL_BINDING = gpu::FIRST_STORAGE_IMAGE_BINDING;
        constexpr uint32_t EQUIRECT_SAMPLER = 0;
        constexpr uint32_t CUBE_SAMPLER = 1;
        // Environment i takes texture slot FIRST_ENVIRONMENT_SLOT + i.
        constexpr uint32_t FIRST_ENVIRONMENT_SLOT = gpu::DEPTH_SLOT + 1;
        constexpr const char *BACKGROUND_PASS = "background";
        constexpr const char *READBACK_PASS = "readback";

        using Clock = std::chrono::steady_clock;

        std::array<float, 4> padded(const vec3 &v)
        {
            return { v.x, v.y, v.z, 0.0f };
        }

        template <size_t N> gpu::Shader shader(const uint32_t (&words)[N])
        {
            return { std::as_bytes(std::span(words)), "main" };
        }

        // An uploaded environment's background source (prep::Environment, PLAN 6.4).
        struct EnvironmentTexture
        {
            gpu::TextureHandle texture;
            EnvironmentSource source = EnvironmentSource::None;
            float intensity = 1.0f;
        };

        class GpuBackend final : public Backend
        {
          public:
            explicit GpuBackend(std::unique_ptr<gpu::Device> device)
                : m_device(std::move(device)), m_geometry(*m_device), m_visibility(*m_device)
            {
                const gpu::ComputePipelineDesc equirect{ .shader = shader(shaders::background_equirect),
                                                         .push_constant_bytes = sizeof(BackgroundPush),
                                                         .name = "background equirect" };
                const gpu::ComputePipelineDesc cube{ .shader = shader(shaders::background_cube),
                                                     .push_constant_bytes = sizeof(BackgroundPush),
                                                     .name = "background cube" };
                m_equirect_pipeline = m_device->create_pipeline(equirect);
                m_cube_pipeline = m_device->create_pipeline(cube);
                // The panorama wraps around and clamps at the poles (prep::sample_equirect).
                m_device->set_sampler_slot(
                    EQUIRECT_SAMPLER, m_device->create_sampler({ .mip = gpu::Filter::Nearest,
                                                                 .wrap_u = gpu::Wrap::Repeat,
                                                                 .wrap_v = gpu::Wrap::ClampToEdge })
                );
                m_device->set_sampler_slot(
                    CUBE_SAMPLER, m_device->create_sampler({ .mip = gpu::Filter::Nearest,
                                                             .wrap_u = gpu::Wrap::ClampToEdge,
                                                             .wrap_v = gpu::Wrap::ClampToEdge })
                );
            }

            ~GpuBackend() override = default;

            GpuBackend(const GpuBackend &) = delete;
            GpuBackend &operator=(const GpuBackend &) = delete;
            GpuBackend(GpuBackend &&) = delete;
            GpuBackend &operator=(GpuBackend &&) = delete;

            // Triangle positions and indices, and the environments' background sources.
            void upload(const prep::PreparedScene &scene, platform::Progress &progress) override
            {
                // One unit per mebibyte of geometry, and one for the environments.
                progress.begin("upload", gpu::SceneGeometry::progress_units(scene) + 1);
                m_geometry.upload(scene, progress);
                for (const EnvironmentTexture &env : m_environments)
                {
                    if (env.texture.index != 0)
                    {
                        m_device->destroy(env.texture);
                    }
                }
                m_environments.clear();
                m_environment_bytes = 0;
                for (size_t i = 0; i < scene.environments.size(); ++i)
                {
                    const prep::Environment &source = scene.environments[i];
                    EnvironmentTexture env;
                    env.source = environment_source(source);
                    env.intensity = source.intensity;
                    if (env.source == EnvironmentSource::Equirect)
                    {
                        env.texture = upload_level(source.background, gpu::TextureKind::Flat, "environment background");
                    }
                    else if (env.source == EnvironmentSource::Cube)
                    {
                        env.texture = upload_level(source.specular, gpu::TextureKind::Cube, "environment specular");
                    }
                    if (env.texture.index != 0)
                    {
                        m_device->set_texture_slot(
                            FIRST_ENVIRONMENT_SLOT + static_cast<uint32_t>(i), env.texture, gpu::View::Default
                        );
                    }
                    m_environments.push_back(env);
                }
                progress.advance();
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
                m_visibility.prepare(frame, m_geometry);

                const uint32_t chosen = frame.look.environment;
                const EnvironmentTexture env =
                    chosen < m_environments.size() ? m_environments[chosen] : EnvironmentTexture{};
                const Background background = background_of(frame, env.source, env.intensity);
                const bool sampling = background.mode == BackgroundMode::Environment && env.texture.index != 0;
                const bool cube = sampling && env.source == EnvironmentSource::Cube;

                BackgroundPush push;
                push.top = padded(background.top);
                push.bottom = padded(background.bottom);
                push.ray_origin = padded(background.ray_origin);
                push.ray_x = padded(background.ray_x);
                push.ray_y = padded(background.ray_y);
                push.width = width;
                push.height = height;
                push.mode = static_cast<uint32_t>(background.mode);
                push.tone_mapper = static_cast<uint32_t>(background.tone_mapper);
                push.source = sampling ? static_cast<uint32_t>(env.source) : 0;
                push.texture = FIRST_ENVIRONMENT_SLOT + chosen;
                push.sampler = cube ? CUBE_SAMPLER : EQUIRECT_SAMPLER;
                push.scale = background.scale;

                std::vector<gpu::Access> accesses = {
                    { .texture = m_pixels, .usage = gpu::Usage::StorageWrite },
                    { .texture = m_visibility.id_target(), .usage = gpu::Usage::StorageRead },
                };
                if (sampling)
                {
                    accesses.push_back({ .texture = env.texture, .usage = gpu::Usage::Sampled });
                }
                const gpu::PipelineHandle pipeline = cube ? m_cube_pipeline : m_equirect_pipeline;
                const gpu::TextureHandle pixels = m_pixels;
                const gpu::BufferHandle readback = m_readback;
                const std::array<gpu::Pass, 4> passes = {
                    m_visibility.raster(),
                    gpu::Pass{ .name = BACKGROUND_PASS,
                               .accesses = std::move(accesses),
                               .record =
                                   [&](gpu::Commands &c)
                               {
                                   c.bind(pipeline);
                                   c.push_constants(std::as_bytes(std::span(&push, 1)));
                                   c.dispatch(
                                       (width + GROUP_SIZE - 1) / GROUP_SIZE, (height + GROUP_SIZE - 1) / GROUP_SIZE, 1
                                   );
                               } },
                    gpu::Pass{ .name = READBACK_PASS,
                               .accesses = { { .texture = pixels, .usage = gpu::Usage::TransferSrc },
                                             { .buffer = readback, .usage = gpu::Usage::TransferDst } },
                               .record = [pixels, readback](gpu::Commands &c)
                               { c.copy_texture_to_buffer(pixels, 0, readback, 0); } },
                    gpu::Pass{ .name = "host read",
                               .accesses = { { .buffer = readback, .usage = gpu::Usage::HostRead } } },
                };
                m_device->bind_storage_image(PIXEL_BINDING, m_pixels, 0);
                if (!m_device->execute(passes))
                {
                    throw DeviceLost("the GPU device was lost while rendering");
                }

                m_image.width = width;
                m_image.height = height;
                m_image.stride = size_t{ m_capacity_width } * 4;
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): byte view of the same mapping
                m_image.pixels = reinterpret_cast<const uint8_t *>(m_device->mapped(m_readback).data());
                m_image.has_alpha = background.mode == BackgroundMode::Transparent;

                m_stats.render_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                m_stats.readback_ms = 0.0;
                m_stats.passes.clear();
                for (const gpu::PassTiming &timing : m_device->timings())
                {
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
                const uint64_t used = target_bytes() + m_environment_bytes + m_geometry.bytes();
                return { .max_dimension = device.max_texture_size,
                         .target_budget = device.memory_budget > used ? device.memory_budget - used : 0,
                         .target_bytes_per_pixel = TARGET_BYTES_PER_PIXEL };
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

            // Level 0 of an RGBA16F environment image as a one-level texture.
            gpu::TextureHandle upload_level(const prep::PreparedImage &image, gpu::TextureKind kind, const char *name)
            {
                const prep::MipLevel &level = image.levels[0];
                const gpu::TextureHandle texture = m_device->create_texture({ .kind = kind,
                                                                              .format = gpu::Format::RGBA16Float,
                                                                              .width = level.width,
                                                                              .height = level.height,
                                                                              .usage = { .sampled = true },
                                                                              .name = name });
                const size_t face = size_t{ level.width } * level.height * 8;
                for (uint32_t layer = 0; layer < image.layers; ++layer)
                {
                    const auto first = static_cast<ptrdiff_t>(level.offset + (layer * face));
                    m_device->write_texture(
                        texture, 0, layer, std::as_bytes(std::span(image.texels.begin() + first, face))
                    );
                }
                m_environment_bytes += face * image.layers;
                return texture;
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
                                                      .name = "background pixels" });
                m_readback = m_device->create_buffer({ .size = uint64_t{ new_width } * new_height * 4,
                                                       .usage = { .readback = true },
                                                       .name = "frame readback" });
                m_capacity_width = new_width;
                m_capacity_height = new_height;
            }

            std::unique_ptr<gpu::Device> m_device;
            gpu::SceneGeometry m_geometry;
            gpu::Visibility m_visibility;
            gpu::PipelineHandle m_equirect_pipeline;
            gpu::PipelineHandle m_cube_pipeline;
            std::vector<EnvironmentTexture> m_environments; // per scene environment, slot = index
            uint64_t m_environment_bytes = 0;
            gpu::TextureHandle m_pixels;
            gpu::BufferHandle m_readback;
            uint32_t m_capacity_width = 0;
            uint32_t m_capacity_height = 0;
            Image m_image;
            FrameStats m_stats;
        };
    } // namespace

    platform::Expected<std::unique_ptr<Backend>, FallbackReason> create_gpu_backend(const GpuOptions &options)
    {
        gpu::DeviceRequest request;
        request.selector = options.device;
        request.validation = options.validation;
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
} // namespace render
