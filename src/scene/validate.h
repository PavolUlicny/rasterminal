#pragma once

#include "src/scene/scene.h"

#include <cstdint>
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
    //   a cycle, a scene root with a parent, a node listed twice among one scene's roots, LOD
    //   levels that lead back to their group through their subtrees or their own groups.
    // - Vertex arrays (normals, tangents, each UV, color and joint set, source_position) whose
    //   size differs from positions; tangent_uv_set past the UV sets of a primitive with
    //   tangents and UV sets; custom attributes whose size is not count * components,
    //   or with zero components; joint sets whose two arrays differ in size.
    // - Index counts that are not a multiple of the topology's corner count, or indices past
    //   the vertex count; polygon sizes below 3, or whose n - 2 sum differs from the triangle
    //   count; polygon sizes on a non-triangle primitive.
    // - Face arrays whose size differs from the face count.
    // - Non-finite positions, UVs, vertex normals, tangents, morph position, normal, tangent
    //   and UV deltas, mesh origins, node transforms and instances, texture transforms,
    //   inverse bind matrices, joint weights, mesh and node morph weights or LOD thresholds,
    //   and an infinite LOD cull. A tangent w other than +1 or -1. Colors and STL facet
    //   normals stay as authored: they do not affect indexing or geometry, and facet normals
    //   are often junk in files whose triangles are fine.
    // - Morph shapes whose arrays match neither the vertex count nor their `vertices` list, or
    //   whose `vertices` entries are out of range or not strictly increasing; targets with no
    //   shapes, or whose shape weights are not finite, nonzero and strictly increasing;
    //   primitives of one mesh with different target counts; morph weights whose count differs
    //   from the mesh's target count.
    // - Splat attributes with the wrong component count or non-finite values, a negative
    //   scale, a rotation whose length is more than 1e-4 from 1, or an opacity outside [0, 1].
    // - Joint indices past the skin's joint count for any node that binds the mesh, unless their
    //   weight is zero, and inverse bind matrices whose count is neither zero nor the joint count.
    //   A primitive with joint sets under a Blended skin without a one-component "skin:dq_weight".
    // - Animations with only one end of a playback range, a range that is not finite, or one
    //   that ends before it starts.
    // - Animation samplers with unsorted or non-finite times, zero components, or a value count
    //   other than times * components (times three for CubicSpline); channels with a node path
    //   but no node, or a pointer path with an empty pointer; translation and scale channels
    //   whose sampler does not have 3 components, rotation 4, weights the target count of the
    //   node's mesh; translation, rotation and scale channels on a node whose transform is a
    //   matrix. A pointer channel that names a node property (node_pointer) meets the same
    //   rules as the node path.
    // - Decoded images whose source channels are Unknown, and decoded image levels with a zero
    //   dimension, or whose pixel size differs from width * height * texel size.
    // - LOD groups whose thresholds are neither empty nor one fewer than the levels, that list
    //   a node twice, or whose thresholds are negative or out of order: rising for Distance,
    //   falling for ScreenCoverage, one way or the other for Unspecified. Groups that share levels
    //   in a way that draws more than 65536 nodes and 16 times the scene's count.
    // - Perspective cameras whose field of view is outside (0, pi) or whose aspect ratio is
    //   negative; orthographic ones whose magnifications are not positive; clip planes out of
    //   order. An image-based light with a negative or non-finite intensity.
    // - A Phong or SpecularGlossiness material without its block.
    [[nodiscard]] std::string validate(const Scene &scene);

    // The node and path a pointer drives when it names a node's translation, rotation, scale
    // or weights ("/nodes/3/rotation", index in canonical decimal); false for any other
    // pointer. An index past uint32_t gives NONE.
    [[nodiscard]] bool node_pointer(const std::string &pointer, uint32_t &node, AnimationPath &path);
} // namespace scene
