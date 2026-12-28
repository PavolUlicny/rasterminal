#include "src/render/gpu/post.h"

#include "src/math/linalg.h"
#include "src/render/background.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"

#include "rasterminal_render_assets.h"
#include "rasterminal_render_shaders.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

namespace render::gpu
{
    namespace
    {
        // The push constants of src/render/shaders/post.slang.
        struct PostPush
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
            float exposure = 1.0f;
            uint32_t dither = 0;
            uint32_t first_row = 0;
            uint32_t rows = 0;
        };
        // No padding: the shader lays the members out back to back.
        static_assert(sizeof(PostPush) == (5 * 16) + (12 * 4));
        static_assert(sizeof(PostPush) <= MAX_PUSH_CONSTANT_BYTES);

        // The push constants of src/render/shaders/fxaa.slang.
        struct FxaaPush
        {
            uint32_t width = 0;
            uint32_t height = 0;
            uint32_t dither = 0;
            uint32_t alpha = 0;
        };

        // post.slang's constant_id values.
        constexpr uint32_t SUPERSAMPLE_CONSTANT = 0;
        constexpr uint32_t FXAA_CONSTANT = 1;
        constexpr uint32_t OVERLAY_CONSTANT = 2;
        constexpr uint32_t WIRE_CONSTANT = 3;
        constexpr uint32_t SHADED_CONSTANT = 4;
        constexpr uint32_t TRANSMISSION_CONSTANT = 5;
        constexpr uint32_t REFRACT_CONSTANT = 6;
        constexpr uint32_t DISPERSE_CONSTANT = 7;

        constexpr uint32_t GROUP_SIZE = 8;  // post.slang's and fxaa.slang's numthreads per axis
        constexpr uint32_t NOISE_SIZE = 64; // post.slang's NOISE_SIZE
        static_assert(std::size(assets::blue_noise_rgba) == size_t{ NOISE_SIZE } * NOISE_SIZE * 4);

        std::array<float, 4> padded(const vec3 &v, float w)
        {
            return { v.x, v.y, v.z, w };
        }
    } // namespace

    Post::Post(Device &device)
        : m_device(&device), m_noise(device.create_texture({ .format = Format::RGBA8Unorm,
                                                             .width = NOISE_SIZE,
                                                             .height = NOISE_SIZE,
                                                             .usage = { .sampled = true },
                                                             .name = "blue noise" }))
    {
        device.write_texture(m_noise, 0, 0, std::as_bytes(std::span(assets::blue_noise_rgba)));
        device.set_texture_slot(NOISE_SLOT, m_noise, View::Default);
    }

    Post::~Post()
    {
        release_planes();
        m_device->destroy(m_noise);
    }

    PipelineHandle Post::pipeline(const PostVariant &variant)
    {
        const auto kind = static_cast<uint32_t>(variant.overlay);
        size_t key =
            ((((((size_t{ variant.supersample } - 1) * 2) + (variant.fxaa ? 1 : 0)) * 2) + (variant.lists ? 1 : 0)) * 3
            ) +
            kind;
        key = (((((key * 2) + (variant.wire ? 1 : 0)) * 2) + (variant.shaded ? 1 : 0)) * 2) +
              (variant.transmission ? 1 : 0);
        key = (((key * 2) + (variant.refract ? 1 : 0)) * 2) + (variant.disperse ? 1 : 0);
        PipelineHandle &made = m_pipelines.at(key);
        if (made.index == 0)
        {
            const std::array<SpecConstant, 8> constants = {
                SpecConstant{ .id = SUPERSAMPLE_CONSTANT, .value = variant.supersample },
                SpecConstant{ .id = FXAA_CONSTANT, .value = variant.fxaa ? 1U : 0U },
                SpecConstant{ .id = OVERLAY_CONSTANT, .value = kind },
                SpecConstant{ .id = WIRE_CONSTANT, .value = variant.wire ? 1U : 0U },
                SpecConstant{ .id = SHADED_CONSTANT, .value = variant.shaded ? 1U : 0U },
                SpecConstant{ .id = TRANSMISSION_CONSTANT, .value = variant.transmission ? 1U : 0U },
                SpecConstant{ .id = REFRACT_CONSTANT, .value = variant.refract ? 1U : 0U },
                SpecConstant{ .id = DISPERSE_CONSTANT, .value = variant.disperse ? 1U : 0U },
            };
            made = m_device->create_pipeline(ComputePipelineDesc{
                .shader = variant.lists ? shaders::post_transparent : shaders::post,
                .constants = constants,
                .push_constant_bytes = sizeof(PostPush),
                .name = variant.lists ? "post transparent" : "post" });
        }
        return made;
    }

    PipelineHandle Post::fxaa_pipeline()
    {
        if (m_fxaa.index == 0)
        {
            m_fxaa = m_device->create_pipeline(ComputePipelineDesc{
                .shader = shaders::fxaa, .push_constant_bytes = sizeof(FxaaPush), .name = "fxaa" });
        }
        return m_fxaa;
    }

    void Post::compile(const PostVariant &variant)
    {
        static_cast<void>(pipeline(variant));
        if (variant.fxaa)
        {
            static_cast<void>(fxaa_pipeline());
        }
    }

    void Post::release_planes()
    {
        m_device->destroy(m_plane);
        m_device->destroy(m_alpha);
        m_plane = {};
        m_alpha = {};
        m_plane_width = 0;
        m_plane_height = 0;
    }

    void Post::prepare(uint32_t width, uint32_t height, bool fxaa, bool alpha)
    {
        if (!fxaa || width != m_plane_width || height != m_plane_height)
        {
            release_planes();
        }
        if (!fxaa)
        {
            return;
        }
        if (!alpha && m_alpha.index != 0)
        {
            m_device->destroy(m_alpha);
            m_alpha = {};
        }
        if (m_plane.index == 0)
        {
            m_plane = m_device->create_texture({ .format = Format::R32Uint,
                                                 .width = width,
                                                 .height = height,
                                                 .usage = { .storage = true },
                                                 .name = "fxaa plane" });
            m_plane_width = width;
            m_plane_height = height;
            m_device->bind_storage_image(FXAA_PLANE_BINDING, m_plane, 0);
        }
        if (alpha && m_alpha.index == 0)
        {
            m_alpha = m_device->create_texture({ .format = Format::R8Uint,
                                                 .width = width,
                                                 .height = height,
                                                 .usage = { .storage = true },
                                                 .name = "fxaa alpha" });
            m_device->bind_storage_image(FXAA_ALPHA_BINDING, m_alpha, 0);
        }
    }

    uint64_t Post::bytes() const
    {
        const uint64_t pixels = uint64_t{ m_plane_width } * m_plane_height;
        return (m_plane.index != 0 ? pixels * 4 : 0) + (m_alpha.index != 0 ? pixels : 0);
    }

    Pass Post::pass(const PostFrame &frame)
    {
        const Background &background = frame.background;
        const UploadedEnvironment &env = *frame.uploaded;
        // Empty pixels sample the environment only when it is the background; an
        // EXT_lights_image_based environment shows its specular cube's level 0.
        const bool sampling = background.mode == BackgroundMode::Environment && env.source != EnvironmentSource::None;
        const bool cube = env.source == EnvironmentSource::Cube;

        PostPush push;
        // post.slang's Push holds the overlay color in these three w.
        push.top = padded(background.top, frame.overlay_color.x);
        push.bottom = padded(background.bottom, frame.overlay_color.y);
        push.ray_origin = padded(background.ray_origin, frame.overlay_color.z);
        push.ray_x = padded(background.ray_x, background.equirect_level);
        push.ray_y = padded(background.ray_y, 0.0f);
        push.width = frame.width;
        push.height = frame.height;
        push.mode = static_cast<uint32_t>(background.mode);
        push.tone_mapper = static_cast<uint32_t>(background.tone_mapper);
        push.source = sampling ? static_cast<uint32_t>(env.source) : 0;
        push.texture =
            cube ? Environments::specular_slot(frame.environment) : Environments::background_slot(frame.environment);
        push.sampler = cube ? CUBE_SAMPLER : EQUIRECT_SAMPLER;
        push.scale = background.scale;
        push.exposure = frame.exposure;
        push.dither = frame.dither ? 1 : 0;
        // The shader takes output rows.
        const uint32_t n = frame.supersample;
        const bool lists = !frame.lists.empty();
        push.first_row = lists ? frame.first_row / n : 0;
        push.rows = (lists ? frame.rows : frame.height) / n;

        // Wireframe frames have no blend draws, so only the plain entry point composites lines.
        const bool wire = frame.wire.index != 0 && !lists;
        std::vector<Access> accesses;
        if (frame.shaded)
        {
            accesses.push_back({ .texture = frame.radiance, .usage = Usage::StorageRead });
        }
        if (wire)
        {
            accesses.push_back({ .texture = frame.wire, .usage = Usage::StorageRead });
        }
        if (frame.fxaa)
        {
            // The FXAA constant skips the shader's store to the pixels, but older validation layers
            // (1.3.275, Ubuntu 24.04) count every image a shader names as written.
            accesses.push_back({ .texture = frame.pixels, .usage = Usage::StorageWrite });
            accesses.push_back({ .texture = m_plane, .usage = Usage::StorageWrite });
            if (m_alpha.index != 0)
            {
                accesses.push_back({ .texture = m_alpha, .usage = Usage::StorageWrite });
            }
        }
        else
        {
            accesses.push_back({ .texture = frame.pixels, .usage = Usage::StorageWrite });
            if (frame.dither)
            {
                accesses.push_back({ .texture = m_noise, .usage = Usage::Sampled });
            }
        }
        if (sampling)
        {
            accesses.push_back({ .texture = cube ? env.specular : env.background, .usage = Usage::Sampled });
        }
        accesses.insert(accesses.end(), frame.lists.begin(), frame.lists.end());
        const bool refract = lists && frame.refract;
        if (refract)
        {
            accesses.push_back({ .buffer = frame.backdrop, .usage = Usage::StorageRead });
        }
        const PipelineHandle chosen = pipeline({ .supersample = n,
                                                 .fxaa = frame.fxaa,
                                                 .lists = lists,
                                                 .overlay = frame.overlay,
                                                 .wire = wire,
                                                 .shaded = frame.shaded,
                                                 .transmission = lists && frame.transmission,
                                                 .refract = refract,
                                                 .disperse = refract && frame.disperse });
        return Pass{ .name = "post",
                     .accesses = std::move(accesses),
                     .record = [pipeline = chosen, push, columns = frame.width / n](Commands &c)
                     {
                         c.bind(pipeline);
                         c.push_constants(std::as_bytes(std::span(&push, 1)));
                         c.dispatch(
                             (columns + GROUP_SIZE - 1) / GROUP_SIZE, (push.rows + GROUP_SIZE - 1) / GROUP_SIZE, 1
                         );
                     } };
    }

    Pass Post::fxaa_pass(const PostFrame &frame)
    {
        const FxaaPush push{ .width = m_plane_width,
                             .height = m_plane_height,
                             .dither = frame.dither ? 1U : 0U,
                             .alpha = m_alpha.index != 0 ? 1U : 0U };
        std::vector<Access> accesses = { { .texture = m_plane, .usage = Usage::StorageRead },
                                         { .texture = frame.pixels, .usage = Usage::StorageWrite } };
        if (m_alpha.index != 0)
        {
            accesses.push_back({ .texture = m_alpha, .usage = Usage::StorageRead });
        }
        if (frame.dither)
        {
            accesses.push_back({ .texture = m_noise, .usage = Usage::Sampled });
        }
        return Pass{ .name = "fxaa",
                     .accesses = std::move(accesses),
                     .record = [pipeline = fxaa_pipeline(), push](Commands &c)
                     {
                         c.bind(pipeline);
                         c.push_constants(std::as_bytes(std::span(&push, 1)));
                         c.dispatch(
                             (push.width + GROUP_SIZE - 1) / GROUP_SIZE, (push.height + GROUP_SIZE - 1) / GROUP_SIZE, 1
                         );
                     } };
    }
} // namespace render::gpu
