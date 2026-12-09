#include "src/render/queries.h"

#include "src/frame/frame_desc.h"
#include "src/render/backend.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>

namespace render
{
    void FrameQueries::keep(const frame::FrameDesc &frame, uint32_t width, uint32_t height)
    {
        const frame::View &view = frame.view;
        m_width = width;
        m_height = height;
        m_inverse_projection = view.inverse_projection;
        m_orthographic = view.projection_kind == scene::Projection::Orthographic;
        m_instance_nodes.assign(frame.instance_nodes.begin(), frame.instance_nodes.end());
        m_draws.resize(frame.draws.size());
        std::ranges::transform(
            frame.draws, m_draws.begin(), [](const frame::Draw &draw)
            { return DrawRecord{ draw.first_instance, draw.instance_count, draw.material }; }
        );
    }

    void FrameQueries::clear()
    {
        m_width = 0;
        m_height = 0;
        m_draws.clear();
        m_instance_nodes.clear();
    }

    std::optional<Hit> FrameQueries::hit(uint32_t instance, uint32_t primitive) const
    {
        if (instance >= m_instance_nodes.size())
        {
            return std::nullopt;
        }
        // Draws list their instances in order, so the draw is the last one starting at or before it.
        const auto after = std::ranges::upper_bound(m_draws, instance, {}, &DrawRecord::first_instance);
        if (after == m_draws.begin())
        {
            return std::nullopt;
        }
        const auto draw = std::prev(after);
        if (instance - draw->first_instance >= draw->instance_count)
        {
            return std::nullopt;
        }
        return Hit{ .draw = static_cast<uint32_t>(draw - m_draws.begin()),
                    .instance = instance,
                    .primitive = primitive,
                    .node = m_instance_nodes[instance],
                    .material = draw->material };
    }

    float FrameQueries::distance(uint32_t x, uint32_t y, float depth) const
    {
        constexpr float none = std::numeric_limits<float>::infinity();
        if (!(depth > 0.0f))
        {
            return none;
        }
        // The pixel center in NDC, +y up with row 0 at the top.
        const std::array<double, 4> ndc = {
            ((2.0 * (x + 0.5)) / m_width) - 1.0,
            1.0 - ((2.0 * (y + 0.5)) / m_height),
            static_cast<double>(depth),
            1.0,
        };
        std::array<double, 4> eye{};
        for (size_t r = 0; r < 4; ++r)
        {
            for (size_t c = 0; c < 4; ++c)
            {
                eye.at(r) += static_cast<double>(m_inverse_projection.m[c][r]) * ndc.at(c);
            }
        }
        if (eye[3] == 0.0)
        {
            return none;
        }
        const double ex = eye[0] / eye[3];
        const double ey = eye[1] / eye[3];
        const double ez = eye[2] / eye[3];
        // Orthographic rays start on the eye plane and run down -Z; perspective ones at the eye.
        return static_cast<float>(m_orthographic ? -ez : std::sqrt((ex * ex) + (ey * ey) + (ez * ez)));
    }
} // namespace render
