#pragma once

// Turns every scene::Mesh into a PreparedMesh (PLAN 6.1): generated normals, MikkTSpace
// tangents, the UV sets materials read, color set 0, edge masks and lists, cache-ordered
// indices over vertices in first-use order, bounds, and morph targets and joint sets remapped to
// the output vertices.

#include "src/math/linalg.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace platform
{
    class Progress;
    class ThreadPool;
} // namespace platform

namespace prep
{
    struct GeometryOptions
    {
        float smooth_angle_degrees = 60.0f; // --smooth-angle
    };

    // Seconds per stage, summed over primitives. Primitives run in parallel, so the sum can
    // exceed the wall time; the bench reads these, nothing else does.
    struct GeometryTimes
    {
        double normals = 0.0;     // welding, face normals, smoothing
        double tangents = 0.0;    // MikkTSpace and the vertex split it causes
        double cache_order = 0.0; // vertex cache and fetch order, and moving the edge masks with it
        double total = 0.0;
    };

    struct GeometryResult
    {
        std::vector<PreparedMesh> meshes; // same index as scene::Scene::meshes
        std::vector<std::string> notes;   // load notes, deterministic, one per kind
        GeometryTimes times;
    };

    // `scene` must have passed scene::validate and `materials` must come from it. The pool runs
    // primitives in parallel and splits the large stages of one primitive; null runs everything
    // on the caller. The result does not depend on the pool's size. With `progress`, reports one
    // unit per primitive under the stage "geometry" and returns an empty result once it is
    // cancelled.
    [[nodiscard]] GeometryResult prepare_geometry(
        const scene::Scene &scene,
        const MaterialResult &materials,
        const GeometryOptions &options,
        platform::ThreadPool *pool,
        platform::Progress *progress
    );

    namespace detail
    {
        // prepare_geometry with the element limit of one prepared primitive as a parameter, so
        // tests reach the split without 2^30 triangles. `max_elements` is at least 1.
        [[nodiscard]] GeometryResult prepare_geometry(
            const scene::Scene &scene,
            const MaterialResult &materials,
            const GeometryOptions &options,
            platform::ThreadPool *pool,
            platform::Progress *progress,
            uint32_t max_elements
        );

        // MikkTSpace tangents of a triangle list, one per corner, in the convention of
        // scene::VertexData::tangents. At most 2^30 - 1 triangles, MikkTSpace's own limit.
        void mikktspace_tangents(
            std::span<const uint32_t> indices,
            std::span<const vec3> positions,
            std::span<const vec3> normals,
            std::span<const vec2> uvs,
            std::span<vec4> corner_tangents
        );
    } // namespace detail
} // namespace prep
