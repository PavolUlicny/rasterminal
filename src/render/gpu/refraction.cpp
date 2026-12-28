#include "src/render/gpu/refraction.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/material.h"
#include "src/render/backdrop.h"
#include "src/render/background.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/post.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace render::gpu
{
    namespace
    {
        // The push constants of src/render/shaders/refraction.slang.
        struct BackdropPush
        {
            std::array<float, 4> ray_origin{};
            std::array<float, 4> ray_x{};
            std::array<float, 4> ray_y{};
            uint32_t width = 0;
            uint32_t first_row = 0;
            uint32_t rows = 0;
            uint32_t mode = 0;
            uint32_t source = 0;
            uint32_t texture = 0;
            uint32_t sampler = 0;
            float scale = 1.0f;
            uint32_t packed_overlay = 0;
            uint32_t level = 0;
        };
        static_assert(sizeof(BackdropPush) == (3 * 16) + (10 * 4));
        static_assert(sizeof(BackdropPush) <= MAX_PUSH_CONSTANT_BYTES);

        constexpr uint32_t GROUP_SIZE = 8; // refraction.slang's numthreads per axis
        constexpr uint64_t TEXEL_BYTES = 8;
        constexpr uint64_t DEPTH_BYTES = 4;
        // Shader byte offsets are 32-bit.
        constexpr uint64_t MAX_OFFSET_BYTES = std::numeric_limits<uint32_t>::max();

        std::array<float, 4> padded(const vec3 &v, float w = 0.0f)
        {
            return { v.x, v.y, v.z, w };
        }

        // The buffer's bytes for a capacity chain of `levels` levels.
        uint64_t buffer_bytes(uint32_t width, uint32_t height, uint32_t levels)
        {
            const BackdropLayout layout = backdrop_layout(width, height, width, height, levels);
            return sizeof(BackdropBlock) + (layout.texels * TEXEL_BYTES) + (uint64_t{ width } * height * DEPTH_BYTES);
        }
    } // namespace

    Refraction::Refraction(Device &device) : m_device(&device) {}

    Refraction::~Refraction()
    {
        release();
    }

    void Refraction::set_scene(const prep::TransmissionFacts &facts)
    {
        m_facts = facts;
    }

    void Refraction::release()
    {
        m_device->destroy(m_buffer);
        m_buffer = {};
        m_bytes = 0;
        m_capacity_width = 0;
        m_capacity_height = 0;
        m_capacity_levels = 0;
    }

    uint32_t Refraction::bytes_per_pixel() const
    {
        return m_facts.can_refract() ? BACKDROP_BYTES_PER_PIXEL : 0;
    }

    uint64_t Refraction::bytes() const
    {
        return m_bytes;
    }

    uint64_t Refraction::max_render_pixels(uint64_t max_buffer_bytes)
    {
        const uint64_t limit = std::min(max_buffer_bytes, MAX_OFFSET_BYTES);
        return limit > sizeof(BackdropBlock) ? (limit - sizeof(BackdropBlock)) / BACKDROP_BYTES_PER_PIXEL : 0;
    }

    PipelineHandle Refraction::resolve_pipeline()
    {
        if (m_resolve.index == 0)
        {
            m_resolve = m_device->create_pipeline(ComputePipelineDesc{ .shader = shaders::backdrop_resolve,
                                                                       .push_constant_bytes = sizeof(BackdropPush),
                                                                       .name = "backdrop resolve" });
        }
        return m_resolve;
    }

    PipelineHandle Refraction::mip_pipeline()
    {
        if (m_mip.index == 0)
        {
            m_mip = m_device->create_pipeline(ComputePipelineDesc{
                .shader = shaders::backdrop_mip, .push_constant_bytes = sizeof(BackdropPush), .name = "backdrop mip" });
        }
        return m_mip;
    }

    bool Refraction::compile(const frame::FrameDesc &frame)
    {
        const frame::View &view = frame.view;
        const BackdropPlan plan = plan_backdrop(m_facts, frame.look.textures, view.render_width, view.render_height);
        if (plan.refract)
        {
            static_cast<void>(resolve_pipeline());
            if (plan.built_top > 0)
            {
                static_cast<void>(mip_pipeline());
            }
        }
        return plan.refract;
    }

    bool Refraction::prepare(const frame::FrameDesc &frame, uint32_t capacity_width, uint32_t capacity_height)
    {
        const frame::View &view = frame.view;
        const BackdropPlan plan = plan_backdrop(m_facts, frame.look.textures, view.render_width, view.render_height);
        if (!plan.refract)
        {
            return false;
        }
        // The capacity chain is at least as tall as the frame's, so the frame's levels fit it.
        const uint32_t levels = plan.built_top + 1;
        uint32_t width = std::max(capacity_width, m_capacity_width);
        uint32_t height = std::max(capacity_height, m_capacity_height);
        uint32_t room = std::max(levels, m_capacity_levels);
        // The capacity's sides grow apart, so their product can pass the pixel limit every frame
        // keeps to. Then the buffer holds the frame alone.
        if (buffer_bytes(width, height, room) > std::min(m_device->info().max_buffer_bytes, MAX_OFFSET_BYTES))
        {
            width = view.render_width;
            height = view.render_height;
            room = levels;
        }
        if (width != m_capacity_width || height != m_capacity_height || room != m_capacity_levels)
        {
            release();
            m_bytes = buffer_bytes(width, height, room);
            m_buffer =
                m_device->create_buffer({ .size = m_bytes, .usage = { .storage = true }, .name = "refraction backdrop" }
                );
            m_device->bind_storage_buffer(BACKDROP_BINDING, m_buffer);
            m_capacity_width = width;
            m_capacity_height = height;
            m_capacity_levels = room;
        }

        const BackdropLayout layout = backdrop_layout(view.render_width, view.render_height, width, height, levels);
        const BackdropGuard guard = backdrop_guard(view.projection, frame.scene_diameter);
        m_block = BackdropBlock{
            .terms = guard.terms,
            .eps_scale = guard.eps_scale,
            .eps_offset = guard.eps_offset,
            .width_scale = plan.width_scale,
            .r_min = plan.r_min,
            .chain_top = plan.chain_top,
            .built_top = plan.built_top,
            .empty_lists = 0,
            .depth_stride = width,
            // Past the capacity chain's texels, so it stays put as the frame's chain changes.
            .depth_base = static_cast<uint32_t>(
                sizeof(BackdropBlock) + (backdrop_layout(width, height, width, height, room).texels * TEXEL_BYTES)
            ),
            .unused = {},
            .levels = layout.levels,
        };
        m_block_dirty = true;
        return true;
    }

    void Refraction::set_empty_lists(bool empty)
    {
        m_block.empty_lists = empty ? 1 : 0;
        m_block_dirty = true;
    }

    Pass Refraction::resolve_pass(const PostFrame &frame, TextureHandle depth)
    {
        // Written here rather than in prepare or set_empty_lists, which may both run before one
        // execute, and writes between two executes must not overlap.
        if (m_block_dirty)
        {
            m_device->write_buffer(m_buffer, 0, std::as_bytes(std::span(&m_block, 1)));
            m_block_dirty = false;
        }
        const Background &background = frame.background;
        const UploadedEnvironment &env = *frame.uploaded;
        // As post samples the environment background.
        const bool sampling = background.mode == BackgroundMode::Environment && env.source != EnvironmentSource::None;
        const bool cube = env.source == EnvironmentSource::Cube;
        BackdropPush push;
        push.ray_origin = padded(background.ray_origin);
        push.ray_x = padded(background.ray_x, background.equirect_level);
        push.ray_y = padded(background.ray_y);
        push.width = frame.width;
        push.first_row = frame.first_row;
        push.rows = frame.rows;
        push.mode = static_cast<uint32_t>(background.mode);
        push.source = sampling ? static_cast<uint32_t>(env.source) : 0;
        push.texture =
            cube ? Environments::specular_slot(frame.environment) : Environments::background_slot(frame.environment);
        push.sampler = cube ? CUBE_SAMPLER : EQUIRECT_SAMPLER;
        // The backdrop holds unexposed radiance; post exposes it with the rest.
        push.scale = background.scale / frame.exposure;
        push.packed_overlay = frame.overlay == Overlay::Packed ? 1 : 0;

        std::vector<Access> accesses = { { .texture = frame.radiance, .usage = Usage::StorageRead },
                                         { .texture = depth, .usage = Usage::Sampled },
                                         { .buffer = m_buffer, .usage = Usage::StorageReadWrite } };
        if (sampling)
        {
            accesses.push_back({ .texture = cube ? env.specular : env.background, .usage = Usage::Sampled });
        }
        accesses.insert(accesses.end(), frame.lists.begin(), frame.lists.end());
        return Pass{ .name = "backdrop",
                     .accesses = std::move(accesses),
                     .record = [pipeline = resolve_pipeline(), push](Commands &c)
                     {
                         c.bind(pipeline);
                         c.push_constants(std::as_bytes(std::span(&push, 1)));
                         c.dispatch(
                             (push.width + GROUP_SIZE - 1) / GROUP_SIZE, (push.rows + GROUP_SIZE - 1) / GROUP_SIZE, 1
                         );
                     } };
    }

    void Refraction::append_mips(std::vector<Pass> &passes)
    {
        if (m_block.built_top == 0)
        {
            return;
        }
        // One pass per level: each reads the one before, which needs its barrier.
        for (uint32_t k = 1; k <= m_block.built_top; ++k)
        {
            BackdropPush push;
            push.level = k;
            const BackdropLevel &level = m_block.levels.at(k);
            passes.push_back(Pass{
                .name = "backdrop mips",
                .accesses = { { .buffer = m_buffer, .usage = Usage::StorageReadWrite } },
                .record = [pipeline = mip_pipeline(), push, width = level.width, height = level.height](Commands &c)
                {
                    c.bind(pipeline);
                    c.push_constants(std::as_bytes(std::span(&push, 1)));
                    c.dispatch((width + GROUP_SIZE - 1) / GROUP_SIZE, (height + GROUP_SIZE - 1) / GROUP_SIZE, 1);
                } });
        }
    }
} // namespace render::gpu
