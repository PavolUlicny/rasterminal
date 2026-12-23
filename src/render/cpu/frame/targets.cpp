#include "src/render/cpu/frame/targets.h"

#include "src/frame/frame_desc.h"
#include "src/render/ao.h"
#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/tile.h"
#include "src/scene/scene.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace render::cpu
{
    AoFrame
    AoTargets::fit(const frame::FrameDesc &frame, uint32_t tiles_x, size_t slots, uint32_t slices, uint32_t steps)
    {
        if (slices == 0 || slices > AO_MAX_SLICES)
        {
            throw std::invalid_argument("ambient occlusion takes 1 to 4 slices");
        }
        static_assert(AO_NOISE_SIZE == 4, "AoFrame's noise tables hold a 4 x 4 pattern");
        const frame::View &view = frame.view;
        const size_t stride = (size_t{ tiles_x } * TILE_SIZE) + (size_t{ AO_MARGIN } * 2);
        const uint32_t height = view.render_height;
        if (stride != m_stride || height != m_height)
        {
            // The margins must hold no surface; the kernels write every other pixel each frame.
            m_depth.assign(stride * height, 0.0f);
            m_normal.assign(stride * height, 0U);
            m_raw.assign(stride * height, uint8_t{ 0 });
            m_stride = stride;
            m_height = height;
        }
        m_codes.resize(slots * TILE_PIXELS);
        if (slices != m_slices)
        {
            m_directions = ao_directions(slices);
            m_slices = slices;
        }

        AoFrame ao;
        ao.depth = m_depth.data();
        ao.normal = m_normal.data();
        ao.raw = m_raw.data();
        ao.stride = stride;
        ao.width = view.render_width;
        ao.height = height;
        ao.ndc_x = ao.width != 0 ? 2.0f / static_cast<float>(ao.width) : 0.0f;
        ao.ndc_y = ao.height != 0 ? 2.0f / static_cast<float>(ao.height) : 0.0f;
        for (size_t r = 0; r < 3; ++r)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                ao.view_rows[r][c] = view.view.m[c][r];
            }
        }
        for (size_t r = 0; r < 4; ++r)
        {
            for (size_t c = 0; c < 4; ++c)
            {
                ao.inverse_projection[r][c] = view.inverse_projection.m[c][r];
            }
        }
        ao.projection_x = view.projection.m[0][0];
        ao.radius = frame.ao_radius;
        ao.orthographic = view.projection_kind == scene::Projection::Orthographic;
        ao.slices = slices;
        ao.steps = steps;
        for (uint32_t y = 0; y < AO_NOISE_SIZE; ++y)
        {
            for (uint32_t lane = 0; lane < 8; ++lane)
            {
                const uint32_t index = ao_noise_index(lane % AO_NOISE_SIZE, y);
                ao.sample_noise[y][lane] = ao_noise(index)[1];
                for (uint32_t slice = 0; slice < slices; ++slice)
                {
                    const std::array<float, 2> &direction = m_directions[(size_t{ index } * slices) + slice];
                    ao.slice_cos[y][slice][lane] = direction[0];
                    ao.slice_sin[y][slice][lane] = direction[1];
                }
            }
        }
        return ao;
    }

    void AoTargets::release()
    {
        // Swapped: assigning {} would keep the buffers.
        std::vector<float>().swap(m_depth);
        std::vector<uint32_t>().swap(m_normal);
        std::vector<uint8_t>().swap(m_raw);
        std::vector<uint8_t>().swap(m_codes);
        std::vector<std::array<float, 2>>().swap(m_directions);
        m_stride = 0;
        m_height = 0;
        m_slices = 0;
    }

    size_t AoTargets::capacity_bytes() const
    {
        return (m_depth.capacity() * sizeof(float)) + (m_normal.capacity() * sizeof(uint32_t)) + m_raw.capacity() +
               m_codes.capacity() + (m_directions.capacity() * sizeof(std::array<float, 2>));
    }
} // namespace render::cpu
