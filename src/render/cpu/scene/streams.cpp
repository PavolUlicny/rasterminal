#include "src/render/cpu/scene/streams.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/types.h"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace render::cpu
{
    std::array<vec3, 4> ground_corners(const frame::GroundPlane &ground)
    {
        const vec3 &c = ground.center;
        const float e = ground.half_extent;
        return { vec3{ c.x - e, c.y, c.z - e }, vec3{ c.x - e, c.y, c.z + e }, vec3{ c.x + e, c.y, c.z + e },
                 vec3{ c.x + e, c.y, c.z - e } };
    }

    VertexStreams
    vertex_streams(const frame::FrameDesc &frame, const frame::Draw &draw, const prep::PreparedPrimitive &primitive)
    {
        const size_t vertices = primitive.positions.size();
        const bool normals = primitive.normals.size() == vertices;
        const bool tangents = primitive.tangents.size() == vertices;
        if (draw.deformed == scene::NONE)
        {
            return { .positions = primitive.positions.data(),
                     .normals = normals ? primitive.normals.data() : nullptr,
                     .tangents = tangents ? primitive.tangents.data() : nullptr };
        }
        if (draw.deformed >= frame.deformed.size())
        {
            throw std::invalid_argument("a draw names a deformed entry the frame does not have");
        }
        const frame::Deformed &d = frame.deformed[draw.deformed];
        if (d.positions.size() != vertices || (normals && d.normals.size() != vertices) ||
            (tangents && d.tangents.size() != vertices))
        {
            throw std::invalid_argument("a draw's deformed streams are not one per vertex");
        }
        return { .positions = d.positions.data(),
                 .normals = normals ? d.normals.data() : nullptr,
                 .tangents = tangents ? d.tangents.data() : nullptr };
    }
} // namespace render::cpu
