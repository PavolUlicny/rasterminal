#pragma once

// Morph targets and skinning on the CPU, into FrameDesc::deformed. Internal to src/frame.

#include "src/frame/frame_desc.h"
#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace platform
{
    class ThreadPool;
} // namespace platform

namespace frame::detail
{
    // A shape's deltas scaled by `coefficient`.
    struct MorphTerm
    {
        const scene::MorphShape *shape = nullptr;
        float coefficient = 0.0f;
    };

    // Appends the terms of `target` at `weight` (scene.h, MorphTarget): at most the two shapes
    // around the weight, with the rest pose at weight 0 between them.
    void add_morph_terms(const scene::MorphTarget &target, float weight, std::vector<MorphTerm> &terms);

    // A joint's matrix as a dual quaternion around a stretch: the matrix is
    // translate(dual) * rotate(real) * stretch, and the stretch carries scale and shear.
    struct JointDualQuat
    {
        dquat real;
        dquat dual;
        std::array<double, 9> stretch = { 1, 0, 0, 0, 1, 0, 0, 0, 1 }; // column-major 3x3
    };

    // A skinned node's joints for this frame. Translations are relative to the anchor, the
    // node's world translation, so a model far from the origin keeps its precision.
    struct SkinPose
    {
        scene::SkinningMethod method = scene::SkinningMethod::Linear;
        dvec3 anchor;
        std::vector<dmat4> joints;       // joint_world * inverse_bind, per Skin::joints entry
        std::vector<JointDualQuat> dual; // per joint unless the method is Linear
        dmat4 rest;                      // node_world, for vertices without weights
        bool flip = false;               // most joint matrices mirror, so the winding flips
    };

    // The method the frame module skins `skin` by. Blended needs a dual quaternion share per
    // vertex, which prepared primitives do not carry, so it skins linearly.
    [[nodiscard]] inline scene::SkinningMethod skinning_method(const scene::Skin &skin) noexcept
    {
        return skin.method == scene::SkinningMethod::Blended ? scene::SkinningMethod::Linear : skin.method;
    }

    // Poses `pose` for the skin bound by `node`, with world transforms `world`, skinned by
    // `method`. Returns whether the anchor, the rest matrix or any joint matrix differs from what
    // `pose` held.
    bool pose_skin(
        const scene::Skin &skin,
        std::span<const dmat4> world,
        uint32_t node,
        scene::SkinningMethod method,
        SkinPose &pose
    );

    struct DeformSource
    {
        const prep::PreparedPrimitive *primitive = nullptr;
        std::span<const MorphTerm> terms;
        dvec3 origin; // PreparedMesh::origin
        // Null: morphs only, and the streams stay in the mesh's space (relative to `origin`).
        // Otherwise the streams are in world orientation, relative to the skin's anchor.
        const SkinPose *skin = nullptr;
        std::span<const float> dual_share; // Blended: one per vertex, 1 for dual quaternion
    };

    // Morphs, then skins, the primitive's positions, normals and tangents into `out`, resizing
    // its arrays. Large primitives run in parallel on `pool` (null runs on the caller); the
    // result does not depend on the pool's size.
    void deform(const DeformSource &source, Deformed &out, platform::ThreadPool *pool);
} // namespace frame::detail
