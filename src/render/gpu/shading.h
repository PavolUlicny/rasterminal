#pragma once

// The opaque shading pass on the GPU: one compute thread per render pixel reconstructs the
// visibility buffer's surface, evaluates its material and lights it with the frame's punctual
// lights and the environment, shadowed by the frame's shadow maps, and writes HDR radiance L with
// transmittance T in alpha, or the ground catcher's T, with the indirect light occluded by the
// frame's ambient occlusion when it runs. The Solid and Unlit styles replace the material and
// lighting; the Solid style's matcap image is made once, by a compute pass on the first frame that
// reads it, and kept. Frames with an inspection view, edges or the back-face highlight also write
// the overlay, which the radiance target carries as gpu::Overlay says. Points and segments shade
// from their impostor normal, and are all the Wireframe style shades, as Unlit does. Transparent
// fragments run the same material and lighting code with this pass's tables and its variant without
// AO, the overlay and points.

#include "src/frame/frame_desc.h"
#include "src/frame/look.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/post.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/scene_materials.h"
#include "src/render/gpu/shadows.h"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace render::gpu
{
    // Set 0 storage buffers only shade.slang reads; visibility.h has those the raster reads too.
    inline constexpr uint32_t NORMALS_BINDING = 4;
    inline constexpr uint32_t LIGHTS_BINDING = 12;
    inline constexpr uint32_t SHADE_FRAME_BINDING = 13;
    inline constexpr uint32_t TANGENTS_BINDING = 14;
    inline constexpr uint32_t TEXTURE_TABLE_BINDING = 15;
    inline constexpr uint32_t LAYER_TABLE_BINDING = 16;
    // The Solid style's random albedo per draw-instance, while the frame's color is Random.
    inline constexpr uint32_t NODE_COLORS_BINDING = 25;
    // The scene's edge masks, while the frame draws edges.
    inline constexpr uint32_t EDGE_MASKS_BINDING = 26;
    // The radiance target as a storage image, written here and read by the post pass.
    inline constexpr uint32_t RADIANCE_BINDING = FIRST_STORAGE_IMAGE_BINDING + 2;
    // The matcap image as a storage image, written once by its fill pass.
    inline constexpr uint32_t MATCAP_BINDING = FIRST_STORAGE_IMAGE_BINDING + 8;

    // A shading pipeline: the scene's material features, whether the frame has shadow maps, the
    // ground catcher and ambient occlusion, its style, and what it writes to the overlay. Each
    // compiles in only when used. Shading::prepare keeps only what the style and the view read, so
    // one image never compiles twice.
    struct ShadeVariant
    {
        ShadeFeatures features;
        bool shadows = false;
        bool ground = false;
        bool ao = false; // the opaque pass's only, as are inspect, edges and back_faces
        frame::Style style = frame::Style::Pbr;
        frame::SolidLighting solid_lighting = frame::SolidLighting::Studio;
        frame::SolidColor solid_color = frame::SolidColor::Material;
        bool flat_shading = false;
        frame::Inspect inspect = frame::Inspect::None;
        bool edges = false;
        bool back_faces = false; // the back-face highlight
        bool impostors = false;  // the frame draws points or lines; the opaque pass's only

        bool operator==(const ShadeVariant &) const = default;
    };

    // The specialization constants of shade.slang's SCENE_, FRAME_, SOLID_ and FLAT_SHADING values
    // for `variant`, but for those only the opaque pass sets: FRAME_AO, FRAME_INSPECT, FRAME_EDGES,
    // FRAME_BACK_FACES and FRAME_IMPOSTORS.
    inline constexpr size_t SHADE_CONSTANTS = 11;
    [[nodiscard]] std::array<SpecConstant, SHADE_CONSTANTS> shade_constants(const ShadeVariant &variant);

    // A frame's variants, of the opaque pass and of its transparent fragments, which run the same
    // code without the ground, AO, the overlay and points.
    struct ShadeVariants
    {
        ShadeVariant opaque;
        ShadeVariant fragments;
    };
    // `maps` and `ao`: whether the frame reads shadow maps and runs ambient occlusion.
    [[nodiscard]] ShadeVariants
    shade_variants(const frame::FrameDesc &frame, const SceneMaterials &materials, bool maps, bool ao);

    // How the radiance target of a frame shaded by `variant` carries its overlay.
    [[nodiscard]] inline Overlay overlay_of(const ShadeVariant &variant)
    {
        if (variant.inspect != frame::Inspect::None)
        {
            return Overlay::View;
        }
        return variant.edges || variant.back_faces ? Overlay::Packed : Overlay::None;
    }

    // What the shading pass reads besides the frame.
    struct ShadingInputs
    {
        const SceneGeometry *geometry = nullptr;
        const SceneMaterials *materials = nullptr;
        const Environments *environments = nullptr;
        const Shadows *shadows = nullptr; // null when nothing in the frame reads its shadow maps
        // The visibility pass's tables.
        BufferHandle instances;
        BufferHandle draws;
        BufferHandle instance_draws;
        BufferHandle ground;
        TextureHandle ids;
        TextureHandle ao; // the denoised visibility when the frame runs AO, else none
    };

    class Shading
    {
      public:
        explicit Shading(Device &device);
        ~Shading();

        Shading(const Shading &) = delete;
        Shading &operator=(const Shading &) = delete;
        Shading(Shading &&) = delete;
        Shading &operator=(Shading &&) = delete;

        // The radiance target keeps the largest size since release_target, as the visibility targets do.
        void grow(uint32_t width, uint32_t height);
        // Destroys the radiance target, which the next grow() creates at its size.
        void release_target();

        // Starts compiling what a frame of `variant` runs.
        void compile(const ShadeVariant &variant);

        // Writes the frame's tables and binds what the pass reads. Call after the visibility and
        // shadow passes' prepare, which check the draws and the maps. Throws
        // std::invalid_argument for a light naming a map the frame does not have.
        void prepare(const frame::FrameDesc &frame, const ShadingInputs &inputs);

        // The passes of the prepared frame: the matcap's fill on the first frame that reads it,
        // then the shading pass.
        void append_passes(std::vector<Pass> &passes);
        // Records that the prepared frame's passes ran, so a later frame fills no matcap.
        void executed() { m_matcap_filled = m_matcap_filled || m_fill_matcap; }

        [[nodiscard]] TextureHandle radiance() const { return m_radiance; }
        // How the prepared frame's radiance target carries its overlay.
        [[nodiscard]] Overlay overlay() const { return overlay_of(m_variant); }
        // The variant the prepared frame's transparent fragments run, and what a pixel's material and lighting read:
        // the tables, the maps and the environment, without the targets.
        [[nodiscard]] const ShadeVariant &fragments() const { return m_fragments; }
        [[nodiscard]] const std::vector<Access> &reads() const { return m_reads; }

      private:
        void reserve(BufferHandle &buffer, uint64_t &capacity, uint64_t size, const char *name);

        [[nodiscard]] PipelineHandle pipeline_for(const ShadeVariant &variant);
        [[nodiscard]] PipelineHandle matcap_pipeline();
        // Creates the matcap image the first time a frame reads it.
        void prepare_matcap();
        void write_node_colors(const frame::FrameDesc &frame);

        Device *m_device;
        // The device keeps pipelines until it is destroyed, so a variant is created once.
        std::vector<std::pair<ShadeVariant, PipelineHandle>> m_variants;
        ShadeVariant m_variant;
        ShadeVariant m_fragments;
        TextureHandle m_radiance;
        uint32_t m_capacity_width = 0;
        uint32_t m_capacity_height = 0;

        BufferHandle m_frame;
        BufferHandle m_lights;
        uint64_t m_light_capacity = 0;
        BufferHandle m_node_colors; // created on the first frame with random colors
        uint64_t m_node_color_capacity = 0;
        std::vector<uint32_t> m_colored_nodes; // the nodes whose colors m_node_colors holds

        // Kept until the backend is destroyed once a frame made it.
        TextureHandle m_matcap;
        PipelineHandle m_matcap_pipeline;
        bool m_matcap_filled = false; // by a frame whose passes ran
        bool m_fill_matcap = false;   // the prepared frame's passes make the matcap

        // The prepared frame.
        uint32_t m_width = 0;
        uint32_t m_height = 0;
        std::vector<Access> m_reads;
        std::vector<Access> m_accesses;
    };
} // namespace render::gpu
