#pragma once

// Animation playback: the clock, keyframe sampling and posing node transforms and morph weights.
// The playback range is public for the viewer; the rest is internal to src/frame.

#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/animation_target.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cstdint>
#include <span>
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

    // Whether no two animations drive the same property. Played together, each then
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

    // Plays the scene's animations onto node transforms, visibility, morph weights, materials, lights
    // and cameras.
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

        // The scene's lights and cameras with the values of the last update.
        [[nodiscard]] const std::vector<scene::Light> &lights() const noexcept
        {
            return m_lights.empty() ? m_scene->lights : m_lights;
        }
        [[nodiscard]] const std::vector<scene::Camera> &cameras() const noexcept
        {
            return m_cameras.empty() ? m_scene->cameras : m_cameras;
        }

        // A material of the scene with the values of the last update.
        [[nodiscard]] const scene::Material &material(uint32_t index) const noexcept
        {
            return m_materials.empty() || m_material_at[index] == scene::NONE ? m_scene->materials[index]
                                                                              : m_materials[m_material_at[index]];
        }

        // Per node, whether it shows apart from its ancestors. Empty when no animation moves it, or
        // before the first update.
        [[nodiscard]] std::span<const uint8_t> visible() const noexcept { return m_visible; }

        // Whether the last update changed a node's visibility, or may have changed a light or a material;
        // true for those that move on the first.
        [[nodiscard]] bool visible_changed() const noexcept { return m_visible_changed; }
        [[nodiscard]] bool lights_changed() const noexcept { return m_lights_changed; }
        [[nodiscard]] bool materials_changed() const noexcept { return m_materials_changed; }

      private:
        struct Channel
        {
            uint32_t sampler = 0; // index into m_keys after the animation's base
            scene::AnimationTarget target;
        };

        void copy_scene();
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
        std::vector<scene::Trs> m_pose;    // per node, filled for moved nodes
        std::vector<uint8_t> m_posed;      // per node: the selection drives it
        std::vector<uint32_t> m_weight_at; // per node: offset into the weight arrays, or NONE
        std::vector<uint32_t> m_weight_count;
        std::vector<float> m_defaults;
        std::vector<float> m_weights;
        std::vector<float> m_next;
        std::vector<uint8_t> m_weights_changed;

        // Copies of what the scene has, empty when nothing animates them.
        std::vector<scene::Light> m_lights;
        std::vector<scene::Camera> m_cameras;
        std::vector<uint8_t> m_visible;
        std::vector<uint8_t> m_next_visible;
        std::vector<uint32_t> m_moved_lights;
        std::vector<uint32_t> m_moved_cameras;
        std::vector<uint32_t> m_moved_visible;
        std::vector<scene::Material> m_materials;              // those that move alone
        std::vector<uint32_t> m_material_at;                   // per scene material: index into m_materials, or NONE
        std::vector<scene::AnimationTarget> m_material_fields; // that move
        bool m_visible_changed = false;
        bool m_lights_changed = false;
        bool m_materials_changed = false;

        bool m_started = false;
        uint32_t m_selection = scene::NONE;
        double m_time = 0.0;
    };
} // namespace frame::detail
