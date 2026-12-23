#pragma once

// The vertex streams a draw renders from, and the ground catcher's triangles: what the front end and
// the shading inputs must read alike.

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"

#include <array>
#include <cstdint>

namespace render::cpu
{
    // The ground catcher's corners, camera-relative, and its two triangles, counterclockwise seen
    // from +Y.
    [[nodiscard]] std::array<vec3, 4> ground_corners(const frame::GroundPlane &ground);
    inline constexpr std::array<uint32_t, 6> GROUND_INDICES = { 0, 1, 2, 0, 2, 3 };

    // The vertex streams a draw renders its primitive from: the primitive's, or a deformed draw's
    // FrameDesc::deformed entry's, which the caller keeps until its next frame. Normals and
    // tangents are null where the primitive lacks one per vertex.
    struct VertexStreams
    {
        const vec3 *positions = nullptr;
        const vec3 *normals = nullptr;
        const vec4 *tangents = nullptr;
    };

    // Throws std::invalid_argument for a deformed draw whose entry the frame lacks, or whose
    // positions, or normals and tangents where the primitive has them, are not one per vertex.
    [[nodiscard]] VertexStreams
    vertex_streams(const frame::FrameDesc &frame, const frame::Draw &draw, const prep::PreparedPrimitive &primitive);
} // namespace render::cpu
