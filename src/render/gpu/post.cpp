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

        constexpr uint32_t GROUP_SIZE = 8;  // post.slang's numthreads per axis
        constexpr uint32_t NOISE_SIZE = 64; // post.slang's NOISE_SIZE
        static_assert(std::size(assets::blue_noise_rgba) == size_t{ NOISE_SIZE } * NOISE_SIZE * 4);

        template <size_t N> Shader shader(const uint32_t (&words)[N])
        {
            return { std::as_bytes(std::span(words)), "main" };
        }

        std::array<float, 4> padded(const vec3 &v)
        {
            return { v.x, v.y, v.z, 0.0f };
        }
    } // namespace

    Post::Post(Device &device)
        : m_device(&device),
          m_pipeline(device.create_pipeline(ComputePipelineDesc{
              .shader = shader(shaders::post), .push_constant_bytes = sizeof(PostPush), .name = "post" })),
          m_transparent(device.create_pipeline(ComputePipelineDesc{ .shader = shader(shaders::post_transparent),
                                                                    .push_constant_bytes = sizeof(PostPush),
                                                                    .name = "post transparent" })),
          m_noise(device.create_texture({ .format = Format::RGBA8Unorm,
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
        m_device->destroy(m_noise);
    }

    Pass Post::pass(const PostFrame &frame) const
    {
        const Background &background = frame.background;
        const UploadedEnvironment &env = *frame.uploaded;
        // Empty pixels sample the environment only when it is the background; an
        // EXT_lights_image_based environment shows its specular cube's level 0.
        const bool sampling = background.mode == BackgroundMode::Environment && env.source != EnvironmentSource::None;
        const bool cube = env.source == EnvironmentSource::Cube;

        PostPush push;
        push.top = padded(background.top);
        push.bottom = padded(background.bottom);
        push.ray_origin = padded(background.ray_origin);
        push.ray_x = padded(background.ray_x);
        push.ray_y = padded(background.ray_y);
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
        const bool lists = !frame.lists.empty();
        push.first_row = lists ? frame.first_row : 0;
        push.rows = lists ? frame.rows : frame.height;

        std::vector<Access> accesses = { { .texture = frame.pixels, .usage = Usage::StorageWrite },
                                         { .texture = frame.radiance, .usage = Usage::StorageRead } };
        if (sampling)
        {
            accesses.push_back({ .texture = cube ? env.specular : env.background, .usage = Usage::Sampled });
        }
        if (frame.dither)
        {
            accesses.push_back({ .texture = m_noise, .usage = Usage::Sampled });
        }
        accesses.insert(accesses.end(), frame.lists.begin(), frame.lists.end());
        return Pass{ .name = "post",
                     .accesses = std::move(accesses),
                     .record = [pipeline = lists ? m_transparent : m_pipeline, push](Commands &c)
                     {
                         c.bind(pipeline);
                         c.push_constants(std::as_bytes(std::span(&push, 1)));
                         c.dispatch(
                             (push.width + GROUP_SIZE - 1) / GROUP_SIZE, (push.rows + GROUP_SIZE - 1) / GROUP_SIZE, 1
                         );
                     } };
    }
} // namespace render::gpu
