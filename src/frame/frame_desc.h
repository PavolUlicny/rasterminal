#pragma once

// The per-frame description: the only thing a backend reads each frame besides the scene it
// was given with upload. The frame module owns it and updates it in place, so arrays keep
// their capacity from frame to frame.
//
// Camera-relative: every position here is relative to the eye, in float, except the eye itself
// and the shadow anchor, which are world-space doubles.

#include "src/frame/look.h"
#include "src/math/linalg.h"
#include "src/prep/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace frame
{
    struct View
    {
        mat4 view;       // world rotation into camera space; no translation, the eye is the origin
        mat4 projection; // reverse-Z, infinite far plane unless the scene camera has one
        mat4 inverse_view;
        mat4 inverse_projection;
        scene::dvec3 eye; // world space
        scene::Projection projection_kind = scene::Projection::Perspective;
        float znear = 0.01f;
        uint32_t render_width = 0; // output size times supersample
        uint32_t render_height = 0;
        uint32_t output_width = 0;
        uint32_t output_height = 0;
        uint32_t supersample = 1;
    };

    // A row-major 3x4 affine transform in three rows of four floats, 48 bytes: Slang pads
    // a float3x4 to 64 bytes in a structured buffer.
    struct InstanceTransform
    {
        std::array<vec4, 3> rows;
    };

    enum class DrawClass : uint8_t
    {
        Opaque,
        Mask,
        Blend,
        Points,
        Lines,
    };

    // The faces of a draw that shadow maps show.
    enum class CasterFaces : uint8_t
    {
        Both,
        // Those turned away from the light, of a closed mesh that light passes through: its near wall would
        // otherwise shadow the far one, which the light should reach. Shadow maps show them
        // ShadowMap::lift nearer the light. The fronts of a mesh wound inside out are the far ones.
        Backs,
        Fronts,
    };

    // One primitive drawn over a range of instances. Frame splits ranges so every instance of a
    // draw has the same determinant sign, since front-face winding is pipeline state.
    struct Draw
    {
        uint32_t mesh = 0;           // prep::PreparedScene::meshes
        uint32_t primitive = 0;      // within the mesh
        uint32_t material = 0;       // after variants
        uint32_t first_instance = 0; // FrameDesc::instances
        uint32_t instance_count = 0;
        // FrameDesc::deformed entry whose streams replace the primitive's positions, normals
        // and tangents, or NONE.
        uint32_t deformed = scene::NONE;
        DrawClass draw_class = DrawClass::Opaque;
        bool cull_back = false;    // a single-sided material with back faces culled
        bool flip_winding = false; // the instances' transforms have a negative determinant
        CasterFaces casters = CasterFaces::Both;
        PointShape point_shape = PointShape::Circle;
        float size = 1.0f; // points and lines, in output pixels
    };

    // Positions, normals and tangents of a skinned or morphed primitive for one draw. They are in
    // a space frame chooses; the draw's instance transform takes them to camera space as it does
    // for any other draw.
    struct Deformed
    {
        std::vector<vec3> positions;
        std::vector<vec3> normals;
        std::vector<vec4> tangents; // empty when the primitive has none
        bool changed = true;        // false: same as last frame, nothing to upload
    };

    // What an animated material is in this frame.
    struct MaterialValues
    {
        uint32_t material = 0; // prep::PreparedScene::materials, whose entry it stands for
        prep::Material values; // its layer_offset is a place in `layers`
        // At most as many words as the blocks of the scene's entry.
        std::vector<uint32_t> layers;
        bool changed = true; // false: same as last frame, nothing to upload
    };

    enum class LightType : uint8_t
    {
        Directional,
        Point,
        Spot, // area lights arrive as spots with a 90 degree outer cone
        Ambient,
    };

    // Attenuation is applied as stated: `attenuation` (constant, linear, quadratic) when the
    // file gave it, else `decay` with `range`'s smooth window.
    struct Light
    {
        LightType type = LightType::Point;
        vec3 radiance = { 1.0f, 1.0f, 1.0f };   // color times intensity, in renderer units
        vec3 position = { 0.0f, 0.0f, 0.0f };   // camera-relative
        vec3 direction = { 0.0f, 0.0f, -1.0f }; // the way the light travels
        float range = 0.0f;                     // infinity when unbounded
        scene::LightDecay decay = scene::LightDecay::Quadratic;
        bool has_attenuation = false;
        vec3 attenuation = { 1.0f, 0.0f, 0.0f };
        float inner_cone = 0.0f; // radians from the axis
        float outer_cone = 0.0f;
        uint32_t shadow_map = scene::NONE; // FrameDesc::shadow_maps
    };

    enum class ShadowMapKind : uint8_t
    {
        Orthographic, // directional lights, 2048 square
        Perspective,  // spots with an outer cone up to 60 degrees, 1024 square
        Cube,         // point lights and wider spots, 512 per face
    };

    // Matrices take anchor-relative positions. A receiver's anchor-relative
    // position is its camera-relative position plus FrameDesc::eye_from_anchor. Clip space is the
    // main view's (projection.h): texel row 0 at NDC y = +1 and reverse-Z depth, nearer the light
    // is larger. Orthographic maps cover the scene bounds' corners with a texel to spare on every
    // side; perspective and cube maps reach the farthest corner, with the near plane at far / 4096,
    // and show a few texels beyond the cone and beyond each face for the filter at the edge.
    // Cube faces follow Vulkan's cube map face selection and orientation. That layout mirrors every
    // face, so a face's matrix swaps front and back faces.
    // Receivers beyond the far plane clamp to it and compare as behind every caster. Receivers
    // outside a map's xy range are lit.
    struct ShadowMap
    {
        ShadowMapKind kind = ShadowMapKind::Orthographic;
        uint32_t size = 0;
        std::array<mat4, 6> view_projection; // one, or six cube faces in +X -X +Y -Y +Z -Z order
        // The world size of one texel, of its longer side where they differ: everywhere on an
        // orthographic map, times clip w on the others. Bias and normal offset scale with it.
        float texel = 0.0f;
        // What moves a caster SHADOW_LIFT texels toward the light, added to element [3][2] of the matrix, and
        // its receivers with it, divided by clip w outside orthographic maps. For draws with CasterFaces other
        // than Both; other receivers do not move, so no light shows between such a caster and what it touches.
        // The map does not know who cast a depth, so within that distance a caster on the lit side of such a
        // draw shadows it less, a thin wall it stands on does not shadow it at all, and what touches its lit
        // side is in its shadow. A second map for these draws would tell them apart at twice the lookups.
        float lift = 0.0f;
        uint32_t light = scene::NONE; // FrameDesc::lights; NONE for the derived environment light
    };

    // The ground shadow catcher: a square perpendicular to +Y, which is up after --up,
    // under the scene bounds' center, a little below their lowest y.
    struct GroundPlane
    {
        bool on = false;
        vec3 center = { 0.0f, 0.0f, 0.0f }; // camera-relative
        float half_extent = 0.0f;           // along x and z: four times the bounds' radius
    };

    // What changed since the last frame a backend rendered (Runtime::refill). The view and the
    // per-frame instance matrices change with every camera move and are not tracked.
    struct Dirty
    {
        bool geometry = false;   // primitives or deformed streams, including a new scene
        bool transforms = false; // a node's world transform
        // Which material a draw has, or what shadow maps show of it: its class, the faces it casts with, or
        // a cutout's opacity.
        bool caster_materials = false;
        bool lights = false;
        bool environment = false; // which environment, or its rotation
        bool up_axis = false;

        // A backend's rendered shadow map stays valid while this is false and the map's
        // ShadowMap (same_shadow_map) and Look::textures, which decides masked coverage, are
        // unchanged. Lights, the environment and --up reach a map only through its matrices.
        [[nodiscard]] bool shadow_casters_changed() const noexcept
        {
            return geometry || transforms || caster_materials;
        }

        // What changed over both.
        [[nodiscard]] friend Dirty operator|(const Dirty &a, const Dirty &b) noexcept
        {
            return { .geometry = a.geometry || b.geometry,
                     .transforms = a.transforms || b.transforms,
                     .caster_materials = a.caster_materials || b.caster_materials,
                     .lights = a.lights || b.lights,
                     .environment = a.environment || b.environment,
                     .up_axis = a.up_axis || b.up_axis };
        }
    };

    struct FrameDesc
    {
        View view;
        std::vector<Draw> draws;
        std::vector<InstanceTransform> instances; // camera-relative, in draw order
        std::vector<uint32_t> instance_nodes;     // scene node per instance, for Backend::id_at
        std::vector<Deformed> deformed;
        // One for each of prep::PreparedScene::animated_materials, in the same order.
        std::vector<MaterialValues> materials;

        std::vector<Light> lights; // the file's lights in use, then the headlight when on
        // The derived environment light casts shadows when shadows are on, the file has
        // no shadow casting light in use, and the environment's light_color is not black.
        bool derived_light = false;
        // The file's casting lights' maps, brightest first, then the derived light's.
        std::vector<ShadowMap> shadow_maps;
        scene::dvec3 shadow_anchor;                  // the scene bounds' center
        vec3 eye_from_anchor = { 0.0f, 0.0f, 0.0f }; // eye - shadow_anchor
        GroundPlane ground;
        float scene_diameter = 0.0f; // the scene bounds', in world units
        // Ambient occlusion's world radius: 2% of the scene bounds' diameter.
        float ao_radius = 0.0f;

        Look look;
        // Environment to world rotation: --environment-rotation around up, after the
        // environment's own rotation.
        mat4 environment_rotation = mat4::identity();
        Dirty dirty;
    };

    // Material `index` of a scene with `materials` as `frame` shows it. It has to exist.
    [[nodiscard]] inline const prep::Material &
    material_in(const FrameDesc &frame, std::span<const prep::Material> materials, uint32_t index)
    {
        const auto found = std::ranges::lower_bound(frame.materials, index, {}, &MaterialValues::material);
        return found != frame.materials.end() && found->material == index ? found->values : materials[index];
    }
} // namespace frame
