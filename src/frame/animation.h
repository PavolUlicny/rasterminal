#pragma once

// Animation playback (PLAN 4.6): the clock, keyframe sampling and posing node transforms and
// morph weights. The playback range is public for the viewer; the rest is internal to src/frame.

#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace frame
{
    struct PlaybackRange
    {
        double start = 0.0;
        double end = 0.0;
    };

    // The range an animation plays over, in seconds: Animation::start and end when the file
    // states them, else from the earlier of 0 and the first key to the last key of any sampler.
    // ALL_ANIMATIONS gives the union of every animation's range; NONE or an index past the
    // animations gives an empty range at 0.
    [[nodiscard]] PlaybackRange playback_range(const scene::Scene &scene, uint32_t animation);

    // Whether no two animations drive the same node property or pointer. Played together, each then
    // moves its own parts as it would alone, a shorter one holding its last pose; where two
    // overlap, the later one hides the other.
    [[nodiscard]] bool animations_independent(const scene::Scene &scene);
} // namespace frame

namespace frame::detail
{
    // Viewer time mapped into the range, looping both ways: start + mod(time, end - start) with
    // a non-negative modulo. An empty range, or a time that is not finite, gives start.
    [[nodiscard]] double playback_time(const PlaybackRange &range, double time) noexcept;

    // Writes the sampler's value at time t to `out` (Sampler::components values). `key` is the
    // segment found last time, kept by the caller so playback in either direction stays linear
    // time. The sampler needs at least one key.
    void sample(const scene::AnimationSampler &sampler, double t, bool rotation, uint32_t &key, std::span<double> out);

    // A matrix as translation, rotation and scale. Returns false when the matrix has shear,
    // which the result drops.
    bool decompose(const dmat4 &m, scene::Trs &out) noexcept;

    // Plays the scene's animations onto node transforms and morph weights. Channels that drive a
    // node's translation, rotation, scale or weights play, through KHR_animation_pointer too;
    // other pointer channels do not yet.
    class Animator
    {
      public:
        // The scene and meshes must outlive the animator.
        Animator(const scene::Scene &scene, std::span<const prep::PreparedMesh> meshes);

        // Poses the nodes for `animation` (an index, ALL_ANIMATIONS, or NONE for the rest pose)
        // at viewer time `time`. Writes the local transform of every node any animation moves
        // into `local`, from `rest` where the selection leaves it alone, and leaves other entries
        // untouched. Returns false, changing nothing, when the selection and the wrapped time are
        // those of the last call.
        bool update(uint32_t animation, double time, std::span<const dmat4> rest, std::span<dmat4> local);

        // The node's morph weights: animated, else Node::morph_weights, else the mesh's defaults,
        // else zero. Empty when the node's mesh has no morph targets.
        [[nodiscard]] std::span<const float> weights(uint32_t node) const noexcept;

        // Whether the last update changed the node's weights; true for every node on the first.
        [[nodiscard]] bool weights_changed(uint32_t node) const noexcept { return m_weights_changed[node] != 0; }

        // One per animation with pointer channels it cannot play, one for sheared matrices.
        [[nodiscard]] const std::vector<std::string> &notes() const noexcept { return m_notes; }

      private:
        struct Channel
        {
            uint32_t sampler = 0; // index into m_keys after the animation's base
            uint32_t node = 0;
            scene::AnimationPath path = scene::AnimationPath::Translation;
        };

        void apply(uint32_t animation, double t);

        const scene::Scene *m_scene;
        std::vector<PlaybackRange> m_ranges; // per animation
        PlaybackRange m_all;
        std::vector<Channel> m_channels;
        std::vector<uint32_t> m_channel_begin; // per animation, then the end
        std::vector<uint32_t> m_sampler_base;  // per animation, into m_keys
        std::vector<uint32_t> m_keys;          // the last segment of each sampler
        std::vector<double> m_values;          // one sampled value

        std::vector<uint32_t> m_moved;     // nodes any translation, rotation or scale channel drives
        std::vector<scene::Trs> m_rest;    // per node, filled for moved nodes
        std::vector<scene::Trs> m_pose;    // per node, filled for moved nodes
        std::vector<uint8_t> m_posed;      // per node: the selection drives it
        std::vector<uint32_t> m_weight_at; // per node: offset into the weight arrays, or NONE
        std::vector<uint32_t> m_weight_count;
        std::vector<float> m_defaults;
        std::vector<float> m_weights;
        std::vector<float> m_next;
        std::vector<uint8_t> m_weights_changed;

        bool m_started = false;
        uint32_t m_selection = scene::NONE;
        double m_time = 0.0;
        std::vector<std::string> m_notes;
    };
} // namespace frame::detail
