#pragma once

// Everything both backends need from a loaded file, built once per load by preparation and
// uploaded with render::Backend::upload. Backend-neutral: no GPU layout and no SIMD layout
// beyond the tail of an RGBA8 image. The frame module reads the scene metadata every frame
// to produce a frame::FrameDesc.

#include "src/math/linalg.h"
#include "src/prep/material.h"
#include "src/scene/scene.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace prep
{
    struct Bounds
    {
        vec3 min = { 0.0f, 0.0f, 0.0f };
        vec3 max = { 0.0f, 0.0f, 0.0f };
        vec3 center = { 0.0f, 0.0f, 0.0f }; // of the bounding sphere
        float radius = 0.0f;
    };

    // World space is double: a CAD or GIS model far from the origin keeps its precision until
    // the frame module makes it camera-relative.
    struct WorldBounds
    {
        scene::dvec3 min;
        scene::dvec3 max;
        scene::dvec3 center; // of the bounding sphere
        double radius = 0.0;
    };

    // Vertex color set 0 as unorm16 per channel, linear (preparation decodes sRGB sources): half
    // the memory of float and exact enough for 8-bit sources.
    struct Color16
    {
        uint16_t r = 0;
        uint16_t g = 0;
        uint16_t b = 0;
        uint16_t a = 0;
    };

    // Primitives at most this many triangles (or points, or segments). The transparent node
    // stores the primitive index in 30 bits beside a 2-bit blend mode.
    inline constexpr uint32_t MAX_PRIMITIVE_ELEMENTS = 1u << 30u;

    // Whether a triangle mesh encloses a volume.
    enum class Closure : uint8_t
    {
        Open,
        Closed,
        InsideOut, // closed, with the triangles' fronts on the inside
    };

    // Separate arrays per stream. Positions are relative to the source scene::Mesh::origin, as
    // the scene stores them.
    struct PreparedPrimitive
    {
        scene::Topology topology = scene::Topology::Triangles;
        // positions.size() as preparation made it. Frame reads this, not the positions, to tell a
        // primitive with vertices, since after a GPU upload the app drops the positions of
        // primitives frame does not deform.
        size_t vertex_count = 0;
        std::vector<vec3> positions;
        std::vector<vec3> normals; // generated where the file had none
        // Filled when any material the primitive can use, through variants too, samples a
        // normal map or has an anisotropy; w is the handedness sign, bitangent = w * cross(normal, xyz). The normals
        // and the xyz are then unit or zero.
        std::vector<vec4> tangents;
        // The UV sets the primitive's reachable materials read, at the indices their
        // TextureSlot::uv_set names. An index none of them reads, or one naming a set the
        // primitive lacks, holds an empty array.
        std::vector<std::vector<vec2>> uvs;
        // The entry of `uvs` the UV checker shows: of the sets it holds, the first in the file's order.
        uint32_t checker_uv = 0;
        std::vector<Color16> colors;   // color set 0, face colors folded in; empty when none
        std::vector<uint32_t> indices; // triangle or segment lists; empty for points
        // Per triangle, bit i set when the edge from corner i to corner (i + 1) % 3 is an edge
        // of the source polygon rather than a diagonal added by triangulation, and bit i + 3 on
        // the one corner that draws such an edge in the wireframe style where triangles share it
        // or a seam splits it.
        std::vector<uint8_t> edge_masks;
        Bounds bounds;
        // Of the whole source primitive in its rest pose, whatever morphs and skins make of it. Worked out
        // where a material the primitive can use transmits diffuse light, Open elsewhere.
        Closure closure = Closure::Open;
        uint32_t material = 0; // index into PreparedScene::materials; 0 is the default material
        // Material per scene variant index, NONE where the variant does not remap this primitive.
        std::vector<uint32_t> variant_materials;

        // Kept for the frame module, which deforms on the CPU: morph targets and joint sets as
        // the scene stores them, remapped to this primitive's vertices. Morph shapes keep no UV
        // or color deltas.
        std::vector<scene::MorphTarget> targets;
        std::vector<scene::JointSet> joints;

        // The scene primitive this one came from. A source above MAX_PRIMITIVE_ELEMENTS becomes
        // several consecutive prepared primitives with the same source.
        uint32_t source_primitive = 0;
    };

    // Same index as scene::Scene::meshes, so nodes keep addressing meshes by their scene index.
    struct PreparedMesh
    {
        std::vector<PreparedPrimitive> primitives;
        scene::dvec3 origin;              // scene::Mesh::origin; primitive positions are relative to it
        std::vector<float> morph_weights; // scene::Mesh::morph_weights, the default target weights
    };

    enum class TexelFormat : uint8_t
    {
        RGBA8,
        RGBA16,
        RGBA16F,
        RGBA32F,
    };

    // The zero bytes after the last level of an RGBA8 image. The CPU backend samples RGBA8
    // images in place and reads texels in pairs, one word past the last texel at most.
    inline constexpr size_t RGBA8_TAIL_BYTES = 4;

    struct MipLevel
    {
        uint32_t width = 0;
        uint32_t height = 0;
        size_t offset = 0; // bytes into PreparedImage::texels, layer 0; layers follow each other
    };

    // A decoded image with its full mip chain, level 0 first. Cube maps have six layers
    // per level, +X -X +Y -Y +Z -Z.
    struct PreparedImage
    {
        TexelFormat format = TexelFormat::RGBA8;
        uint32_t layers = 1;
        std::vector<MipLevel> levels;
        // The levels at their offsets, then RGBA8_TAIL_BYTES for RGBA8. The storage comes from
        // operator new, so it is aligned for the 4-byte words the CPU backend reads.
        std::vector<uint8_t> texels;
        // How materials sample it. RGBA8 can be both, read through two views of one image;
        // 16-bit images sampled as sRGB were decoded to linear RGBA16F by preparation.
        bool srgb = false;
        bool linear = false;
    };

    // An equirectangular image of radiance for the background, with its mip chain down to 1 by 1.
    // Texels are RGB9E5 words, red in the low bits, as rgb9e5_unpack of the shaders reads them.
    struct Panorama
    {
        struct Level
        {
            uint32_t width = 0;
            uint32_t height = 0;
            size_t first = 0; // index of its first texel
        };

        std::vector<Level> levels;
        std::vector<uint32_t> texels;
    };

    enum class Filter : uint8_t
    {
        Nearest,
        Linear,
    };

    enum class Wrap : uint8_t
    {
        Repeat,
        MirroredRepeat,
        ClampToEdge,
    };

    struct Sampler
    {
        Filter mag = Filter::Linear;
        Filter min = Filter::Linear;
        Filter mip = Filter::Linear;
        Wrap wrap_u = Wrap::Repeat;
        Wrap wrap_v = Wrap::Repeat;
        float anisotropy = 8.0f; // 1 turns it off; at most 8 on both backends

        bool operator==(const Sampler &) const = default;
    };

    // An image read through a sampler, as glTF textures are. Several textures may share an
    // image, which is decoded and uploaded once.
    struct Texture
    {
        uint32_t image = 0;
        uint32_t sampler = 0;
    };

    // A prepared environment: the default one, a user's file, or a file's
    // EXT_lights_image_based.
    struct Environment
    {
        // GGX-prefiltered cube, RGBA16F, six levels for roughness level / 5. Level 0 is the
        // unfiltered cube.
        PreparedImage specular;
        // What the background shows, at the file's resolution. Empty for an EXT_lights_image_based
        // environment, which draws the background from specular level 0.
        Panorama background;
        std::array<vec3, 9> irradiance = {}; // order-2 SH of the radiance, linear
        // The derived shadow light: direction toward the light, its color, and the SH of
        // the irradiance with that light removed.
        vec3 light_direction = { 0.0f, 1.0f, 0.0f };
        vec3 light_color = { 0.0f, 0.0f, 0.0f };
        std::array<vec3, 9> ambient = {};
        // EXT_lights_image_based carries its own rotation and intensity; 1 and identity for files.
        scene::dquat rotation;
        float intensity = 1.0f;
    };

    // What preparation made of a texture that a material samples.
    struct ResolvedSlot
    {
        // The scene::TextureRef it answers.
        uint32_t scene_texture = scene::NONE;
        uint32_t scene_uv_set = 0;
        std::string scene_uv_set_name;
        bool srgb = false;
        bool computed = false; // from the image (TextureUse), not the image itself
        bool decoded = false;  // the image, whether or not `slot` has a texture
        TextureSlot slot;      // the transform is that of the file
    };

    // A material whose values some animation moves. frame::FrameDesc::materials holds them for each frame, which
    // convert_animated (animated_materials.h) makes with this.
    struct AnimatedMaterial
    {
        uint32_t material = 0; // index into PreparedScene::materials
        std::vector<ResolvedSlot> slots;
        // What opacity reads instead of its slot's texture: blended materials can have their own.
        uint32_t opacity_texture = NO_TEXTURE;
        AlphaClass texel_class = AlphaClass::Opaque; // SlotSource::coverage
        std::vector<DrawTraits> traits;              // each one it can have
    };

    struct PreparedScene
    {
        std::vector<PreparedMesh> meshes;
        // [0] is the default material. An animated one has every layer and the most blur that it gets at any time, so
        // what is prepared and uploaded by the layers holds for every frame. Its other values are the file's, and
        // nothing may be decided from those.
        std::vector<Material> materials;
        std::vector<AnimatedMaterial> animated_materials; // by material, ascending
        std::vector<uint32_t> layer_table;                // parameter blocks, see Material::layer_offset
        TransmissionFacts transmission;
        std::vector<PreparedImage> images;
        std::vector<Sampler> samplers;
        std::vector<Texture> textures;
        // [0] is the environment chosen with --environment (the built-in default unless
        // `none`, in which case it is all zero). [1] is the EXT_lights_image_based light of the
        // file's default scene, where it names one.
        std::vector<Environment> environments;
        // The split-sum lookup table, 128 by 128, RG as RGBA16F. Computed once per process and
        // shared by every scene.
        std::shared_ptr<const PreparedImage> brdf_table;

        // The imported scene with its meshes, images and textures moved into the arrays above
        // (left empty here): nodes, skins, animations, cameras, lights, LOD groups and variants
        // as the file states them.
        scene::Scene metadata;

        std::vector<std::string> notes; // load notes for the HUD and --info

        // Set once the data an upload copied has been freed. Backends refuse to upload such
        // a scene: its environments keep their level layouts without texels.
        bool upload_data_dropped = false;
    };
} // namespace prep
