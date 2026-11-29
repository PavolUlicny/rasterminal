#pragma once

#include "src/scene/scene.h"

#include <string>

namespace scene
{
    // Structural check run on every imported scene, so renderers can index without bounds
    // checks, TextureRef::uv_set excepted (see material.h). Returns an empty string when the scene is valid, otherwise
    // the first problem found, naming its path ("meshes[2].primitives[0].indices[7]: 912 >= 640 vertices").
    //
    // It rejects:
    // - Any index that is neither NONE nor inside its target array, including texture, image,
    //   sampler, material, variant, joint and LOD references.
    // - default_scene out of range, or NONE while scenes is non-empty.
    // - Hierarchy faults: a child whose parent field disagrees, a node listed as a child twice,
    //   a cycle, a scene root with a parent, a node listed twice among one scene's roots, a LOD
    //   level that is an ancestor of its group's node.
    // - Vertex arrays (normals, tangents, each UV, color and joint set, source_position) whose
    //   size differs from positions; custom attributes whose size is not count * components,
    //   or with zero components; joint sets whose two arrays differ in size.
    // - Index counts that are not a multiple of the topology's corner count, or indices past
    //   the vertex count; polygon sizes below 3, or whose n - 2 sum differs from the triangle
    //   count; polygon sizes on a non-triangle primitive.
    // - Face arrays whose size differs from the face count.
    // - Non-finite positions, UVs, vertex normals, tangents, morph position, normal, tangent
    //   and UV deltas, primitive origins, node transforms and instances, texture transforms,
    //   inverse bind matrices or LOD thresholds, and an infinite LOD cull. Colors and STL facet
    //   normals stay as authored: they do not affect indexing or geometry, and facet normals
    //   are often junk in files whose triangles are fine.
    // - Morph shapes whose arrays match neither the vertex count nor their `vertices` list, or
    //   whose `vertices` entries are out of range; targets with no shapes, or whose shape
    //   weights are not finite and strictly increasing; primitives of one mesh with different
    //   target counts; morph weights whose count differs from the mesh's target count.
    // - Joint indices past the skin's joint count for any node that binds the mesh, and inverse
    //   bind matrices whose count is neither zero nor the joint count.
    // - Animation samplers with unsorted or non-finite times, zero components, or a value count
    //   other than times * components (times three for CubicSpline); channels with a node path
    //   but no node, or a pointer path with an empty pointer; translation and scale channels
    //   whose sampler does not have 3 components, rotation 4, weights the target count of the
    //   node's mesh; translation, rotation and scale channels on a node whose transform is a
    //   matrix.
    // - Decoded image levels with a zero dimension, or whose pixel size differs from
    //   width * height * texel size.
    // - LOD groups whose thresholds are neither empty nor one fewer than the levels.
    [[nodiscard]] std::string validate(const Scene &scene);
} // namespace scene
