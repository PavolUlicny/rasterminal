#pragma once

// What an animation channel moves: the one table of animated properties, which import, validate,
// prep and frame share. A property the table does not have cannot be animated.

#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <array>
#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace scene
{
    struct AnimationTarget
    {
        enum class Kind : uint8_t
        {
            Translation,
            Rotation,
            Scale,
            Weights, // all of a node's morph weights
            Weight,  // one of them
            Visible, // 0 hides the node
            Material,
            Light,
            Camera,
        };
        Kind kind = Kind::Translation;
        uint32_t index = 0; // the node, material, light or camera
        uint32_t field = 0; // of a material, light or camera; the morph target of a Weight

        auto operator<=>(const AnimationTarget &) const = default;
    };

    struct TargetLookup
    {
        std::optional<AnimationTarget> target;
        std::string problem; // why there is none, as "a node that does not exist"
    };

    // The target of a channel's node path or pointer. Reads the scene's nodes, materials, lights and
    // cameras but not its meshes, so it works on PreparedScene::metadata too: whether a node has the
    // morph targets is up to morph_target_count.
    [[nodiscard]] TargetLookup animation_target(const Scene &scene, const AnimationChannel &channel);

    // How many morph targets the node's mesh has, 0 without a mesh.
    [[nodiscard]] uint32_t morph_target_count(const Scene &scene, uint32_t node) noexcept;

    // The values one key holds for `target`; 0 for Weights, whose mesh decides.
    [[nodiscard]] uint32_t target_components(const AnimationTarget &target) noexcept;

    // The value of a material's `field`, in its first target_components entries.
    [[nodiscard]] std::array<double, 4> animated_value(const Material &material, uint32_t field);

    // Set a field to a sampled value. Curves can overshoot, so what validate refuses in a file is
    // limited here, one field at a time: the result does not depend on the order of the channels.
    // The material conversion limits the rest as it does for a file. The ior of a material whose ior
    // is 0 stays, since KHR_materials_ior gives 0 a meaning of its own that may not be animated.
    void set_animated_value(Material &material, uint32_t field, std::span<const double> value);
    void set_animated_value(Light &light, uint32_t field, std::span<const double> value);
    void set_animated_value(Camera &camera, uint32_t field, std::span<const double> value);

    // Sets the field to what `from` has.
    void copy_animated_value(Material &to, const Material &from, uint32_t field);

    // Which of the values an animation gives a material's field makes the material have the most
    // layers and the most blur. Own is for the fields that decide neither.
    enum class WidestEnd : uint8_t
    {
        Own,
        Largest,
        Smallest,
        FurthestFromOne,
    };

    struct MaterialField
    {
        std::string_view path; // the pointer after "/materials/N/"
        uint32_t components = 1;
        WidestEnd widest = WidestEnd::Own;
        // Where prep::convert_material clamps the value, for the fields with a widest end.
        double low = 0.0;
        double high = 0.0;
    };

    [[nodiscard]] uint32_t material_field_count() noexcept;
    // The row of a factor. Fields past the factors are the parts of texture transforms, whose path is
    // empty.
    [[nodiscard]] MaterialField material_field(uint32_t field);
} // namespace scene
