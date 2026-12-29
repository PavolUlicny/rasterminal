#pragma once

// The universal scene: what a model file says, in one convention, with nothing prepared for a
// particular renderer. Loaders fill it; each renderer prepares its own data from it.
//
// Conventions every loader converts into:
// - Frame: right-handed, +Y up, as glTF. Assets face +Z; cameras and lights look down -Z.
//   SourceInfo records the authored frame and unit. Loaders express a frame conversion as a
//   root transform where they can.
// - Units: as authored. SourceInfo::meters_per_unit when the file states one.
// - Winding: counter-clockwise front faces in the node's local space. A transform with a
//   negative determinant flips the world-space winding; renderers handle that.
// - UVs: v-up, origin bottom-left (glTF's v becomes 1 - v). Texture transforms stay in glTF's
//   own convention (material.h).
// - Indices: uint32_t, NONE when absent. Counts read from files are checked against uint32_t
//   and, on 32-bit hosts, against size_t before any multiplication.
// - glTF keeps its indices: nodes, meshes, materials, textures, images, samplers, cameras,
//   lights, skins and animations sit at the same index as in the file, so KHR_animation_pointer
//   paths address scene objects directly.
// - Hidden data stays: invisible nodes, unused LOD levels, points and lines are all kept.

#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/types.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace scene
{
    // Strips, fans and loops are expanded to lists when loading; the expansion is lossless.
    enum class Topology : uint8_t
    {
        Points,
        Lines,
        Triangles,
    };

    // Deltas added to the base vertex data at full weight. `vertices` lists the vertices the
    // shape moves in increasing order; when it is empty every array has one entry per vertex.
    struct MorphShape
    {
        float weight = 1.0f; // FBX in-between shapes sit below 1; never 0
        std::vector<uint32_t> vertices;
        std::vector<vec3> positions;
        std::vector<vec3> normals;
        std::vector<vec3> tangents;
        std::vector<std::vector<vec2>> uvs;    // indexed like VertexData::uvs
        std::vector<std::vector<vec4>> colors; // indexed like VertexData::colors
    };

    // One morph target, the unit a weight drives. glTF targets have one shape; FBX blend
    // channels can have in-between shapes, sorted by ascending weight. The target's delta at
    // weight w is piecewise linear through the base (no delta) at weight 0 and each shape's
    // deltas at its weight, and continues the outermost segment beyond the first or last
    // shape; with one shape at weight 1 it is w times that shape's deltas, as in glTF. Weights
    // are unbounded. Node::morph_weights or, when empty, Mesh::morph_weights give w, and an
    // empty Mesh::morph_weights means 0 for every target.
    struct MorphTarget
    {
        std::string name;
        std::vector<MorphShape> shapes;
    };

    // KHR_materials_variants: use `material` when any of `variants` is active.
    struct VariantMapping
    {
        uint32_t material = NONE;
        std::vector<uint32_t> variants; // indices into Scene::variants
    };

    struct Primitive
    {
        std::string name; // Assimp mesh name; glTF primitives have none
        Topology topology = Topology::Triangles;
        VertexData vertices;
        std::vector<uint32_t> indices; // empty: vertices in order
        // Corner counts of the source polygons, when the file had polygons. A polygon with n
        // corners became n - 2 consecutive triangles, so its edges can be recovered.
        std::vector<uint32_t> polygon_sizes;
        FaceData faces;
        uint32_t material = NONE; // NONE: the renderer's default material
        std::vector<MorphTarget> targets;
        std::vector<VariantMapping> variants;
        Extras extras;
    };

    struct Mesh
    {
        std::string name;
        // Every primitive's positions are relative to this point. Loaders reading
        // double-precision coordinates (FBX, PLY double properties) set it to the bounding-box
        // center so large coordinates keep their precision in float; one point per mesh keeps
        // the vertices primitives share bit-identical.
        dvec3 origin;
        std::vector<Primitive> primitives;
        std::vector<float> morph_weights; // default weights, one per morph target
        Extras extras;
    };

    enum class LodMetric : uint8_t
    {
        Unspecified,
        // Switch beyond this distance from the camera to the owner's world origin, in world
        // units.
        Distance,
        // Switch below this fraction of the viewport area that the owner's bounding sphere
        // covers (MSFT_lod, FBX percentages). MSFT_lod leaves the measure undefined; Babylon.js
        // uses this one.
        ScreenCoverage,
    };

    // Levels from highest to lowest detail; each level is a node with its subtree. Every level
    // other than the owner itself is drawn only through the group, at its own world transform;
    // a level with no parent takes the owner's place, under the owner's parent. A level may be
    // the owner (MSFT_lod level 0): while another level is selected, the owner's mesh and
    // children are not drawn. Levels never lead back to the group through their subtrees or
    // their own groups.
    struct LodGroup
    {
        std::vector<uint32_t> levels;
        std::vector<double> thresholds; // levels.size() - 1 switch points, or empty
        // Past this point in `metric` (farther, or smaller on screen) the group draws nothing.
        // NaN when the file states none (MSFT_lod's last screen coverage sets it).
        double cull = std::numeric_limits<double>::quiet_NaN();
        LodMetric metric = LodMetric::Unspecified;
    };

    struct Node
    {
        std::string name;
        uint32_t parent = NONE;
        std::vector<uint32_t> children;
        Transform local;
        uint32_t mesh = NONE;
        uint32_t camera = NONE; // looks down the node's -Z, +Y up
        uint32_t light = NONE;  // points down the node's -Z
        uint32_t skin = NONE;
        std::vector<float> morph_weights; // empty: the mesh's defaults
        // EXT_mesh_gpu_instancing and similar: the node's mesh is drawn once per entry, at
        // node_world * instance.
        std::vector<Trs> instances;
        std::optional<LodGroup> lod;
        bool visible = true; // KHR_node_visibility, FBX visibility; hides the subtree
        Extras extras;
    };

    enum class SkinningMethod : uint8_t
    {
        Linear,
        DualQuaternion,
        Blended, // FBX: per-vertex mix, custom attribute "skin:dq_weight" (1 = dual quaternion)
    };

    // A node with a skin draws its mesh through the joints; the node's own world transform and
    // instances do not apply. With p a vertex position plus Mesh::origin, after morph
    // targets, and w its weights divided by their sum over every joint set:
    //   world = sum over sets and slots of w * joint_world(joint) * inverse_bind(joint) * p
    // Normals and tangents take the same blend of matrices (inverse transpose for normals).
    // DualQuaternion and Blended blend the same matrices as dual quaternions. A vertex whose
    // weights sum to zero, and every vertex of a primitive without joint sets, is placed at
    // node_world * p instead.
    struct Skin
    {
        std::string name;
        SkinningMethod method = SkinningMethod::Linear;
        std::vector<uint32_t> joints;             // nodes
        std::vector<dmat4> inverse_bind_matrices; // one per joint; empty means identity
        uint32_t skeleton = NONE;                 // common root, when the file names one
        Extras extras;
    };

    enum class Projection : uint8_t
    {
        Perspective,
        Orthographic,
    };

    // Distances are in world units: the node's scale moves and turns the camera but does not
    // scale znear, zfar, xmag or ymag.
    struct Camera
    {
        std::string name;
        Projection projection = Projection::Perspective;
        double yfov = 0.8;         // perspective: vertical field of view, radians
        double aspect_ratio = 0.0; // perspective: width / height; 0 means the viewport's
        double xmag = 1.0;         // orthographic: half width
        double ymag = 1.0;         // orthographic: half height
        double znear = 0.01;
        double zfar = std::numeric_limits<double>::infinity();
        Extras extras;
    };

    enum class LightType : uint8_t
    {
        Directional,
        Point,
        Spot,
        Area,    // FBX, Assimp
        Ambient, // Assimp, some FBX exporters
    };

    // Photometric: glTF's units, lux for directional lights and candela for the rest.
    // Watts: Blender's light power, watts for point, spot and area lights and watts per square
    // metre for directional ones, as its FBX and Collada exporters write them.
    // Relative: the format's own scale, such as FBX percent intensity divided by 100.
    // Photometric and watt falloff runs in metres: SourceInfo::meters_per_unit converts the
    // distances of a file in other units.
    enum class LightUnit : uint8_t
    {
        Relative,
        Photometric,
        Watts,
    };

    enum class LightDecay : uint8_t
    {
        None,
        Linear,
        Quadratic, // glTF punctual lights
        Cubic,
    };

    // The node's scale does not change range or intensity (KHR_lights_punctual), so range is in
    // world units; area_size alone scales with the node.
    struct Light
    {
        std::string name;
        LightType type = LightType::Point;
        vec3 color = { 1.0f, 1.0f, 1.0f };
        float intensity = 1.0f;
        LightUnit unit = LightUnit::Relative;
        LightDecay decay = LightDecay::Quadratic;
        float range = std::numeric_limits<float>::infinity();
        // Constant, linear and quadratic attenuation terms when the file states them (Assimp,
        // Collada); they take precedence over `decay`.
        std::optional<vec3> attenuation;
        float inner_cone = 0.0f;         // spot, radians from the axis
        float outer_cone = 0.7853982f;   // spot, radians from the axis
        vec2 area_size = { 1.0f, 1.0f }; // area lights, in node units, so it scales with the node
        bool casts_shadows = true;
        Extras extras;
    };

    // EXT_lights_image_based: a prefiltered environment.
    struct ImageBasedLight
    {
        std::string name;
        dquat rotation;
        float intensity = 1.0f;
        // Cube faces per mip level, highest resolution first, in +X -X +Y -Y +Z -Z order, as the
        // file stores them: each flipped about its vertical axis, and a face whose
        // Image::source_channels is RGBA is RGBD-encoded (RGB divided by alpha).
        std::vector<std::array<uint32_t, 6>> specular_images;
        std::array<vec3, 9> irradiance_coefficients = {}; // order-2 spherical harmonics
        Extras extras;
    };

    enum class Interpolation : uint8_t
    {
        Step,
        Linear, // rotations interpolate spherically
        CubicSpline,
    };

    // Values per key: `components` floats, or three such groups (in-tangent, value,
    // out-tangent) for CubicSpline, as glTF lays them out. A boolean is false at 0 and true at
    // anything else. Before the first key and after the last, the sampler holds the first and last
    // value.
    struct AnimationSampler
    {
        std::vector<double> times; // seconds, strictly increasing
        std::vector<float> values; // finite
        uint32_t components = 1;
        Interpolation interpolation = Interpolation::Linear;
        Extras extras;
    };

    enum class AnimationPath : uint8_t
    {
        Translation,
        Rotation, // quaternion x y z w
        Scale,
        Weights, // one value per morph target of the node's mesh
        Pointer, // KHR_animation_pointer
    };

    struct AnimationChannel
    {
        uint32_t sampler = NONE;
        uint32_t node = NONE; // node paths only
        AnimationPath path = AnimationPath::Translation;
        // Pointer path: a glTF JSON pointer over the scene's objects, such as
        // "/materials/2/pbrMetallicRoughness/baseColorFactor". Other formats that animate
        // non-node properties (FBX light intensity, camera field of view) use the same syntax.
        // A path names the glTF property that a scene field carries, extension paths included:
        // "/nodes/3/extensions/KHR_node_visibility/visible" drives Node::visible for any format.
        std::string pointer;
        Extras extras;
    };

    // FBX animation stacks arrive resampled by ufbx_bake_anim; other formats are copied as
    // authored.
    struct Animation
    {
        std::string name;
        // Playback range in seconds when the file states one (FBX stacks); otherwise both are
        // NaN and the range runs from the earlier of 0 and the first key to the last key of any
        // sampler, as glTF players do.
        double start = std::numeric_limits<double>::quiet_NaN();
        double end = std::numeric_limits<double>::quiet_NaN();
        std::vector<AnimationChannel> channels;
        std::vector<AnimationSampler> samplers;
        Extras extras;
    };

    enum class Axis : uint8_t
    {
        Unknown,
        PosX,
        NegX,
        PosY,
        NegY,
        PosZ,
        NegZ,
    };

    enum class Handedness : uint8_t
    {
        Unknown,
        Right,
        Left,
    };

    // What the file said about itself, before conversion into the scene conventions.
    struct SourceInfo
    {
        std::string format;    // registry name, such as "glTF" or "FBX"
        std::string version;   // format version as authored
        std::string generator; // exporting application
        std::string copyright;
        Axis up = Axis::Unknown;
        Axis front = Axis::Unknown; // the direction the asset faces, +Z for glTF
        Handedness handedness = Handedness::Unknown;
        double meters_per_unit = 0.0; // 0: not stated
    };

    struct SceneRoot
    {
        std::string name;
        std::vector<uint32_t> nodes; // root nodes, each with parent NONE
        uint32_t image_based_light = NONE;
        Extras extras;
    };

    struct Scene
    {
        SourceInfo source;
        std::vector<SceneRoot> scenes;
        uint32_t default_scene = NONE; // NONE only when `scenes` is empty
        std::vector<Node> nodes;
        std::vector<Mesh> meshes;
        std::vector<Material> materials;
        std::vector<Texture> textures;
        std::vector<Image> images;
        std::vector<Sampler> samplers;
        std::vector<Camera> cameras;
        std::vector<Light> lights;
        std::vector<ImageBasedLight> image_based_lights;
        std::vector<Skin> skins;
        std::vector<Animation> animations;
        std::vector<std::string> variants; // KHR_materials_variants names
        Extras extras;                     // includes glTF asset extras and KHR_xmp_json_ld packets
    };
} // namespace scene
