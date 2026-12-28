#pragma once

// The post passes on the GPU: the composite of the transparent fragment lists in frames with blend
// draws, tone mapping, the composite over the background and of the overlay, the supersample
// average and the 8-bit encode of every output pixel, dithered when the look asks, from the
// radiance target, which carries the overlay too, and the Wireframe lines' coverage, into the
// packed pixel image the readback copies. With FXAA the encode goes to an output-size plane that
// the FXAA pass filters, dithers and quantizes into the packed pixels. Post owns the blue-noise
// texture at NOISE_SLOT and the FXAA planes, which exist only while FXAA is on.

#include "src/math/linalg.h"
#include "src/render/background.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace render::gpu
{
    // The packed RGBA8 pixel image as a storage image.
    inline constexpr uint32_t PIXEL_BINDING = FIRST_STORAGE_IMAGE_BINDING;
    // The FXAA planes: the encoded colors as R32 and, over a transparent background, the alpha
    // codes as R8.
    inline constexpr uint32_t FXAA_PLANE_BINDING = FIRST_STORAGE_IMAGE_BINDING + 6;
    inline constexpr uint32_t FXAA_ALPHA_BINDING = FIRST_STORAGE_IMAGE_BINDING + 7;
    // Per output pixel while FXAA is on.
    inline constexpr uint32_t FXAA_BYTES_PER_PIXEL = 4 + 1;
    // The largest supersample factor the post pass has a variant for.
    inline constexpr uint32_t MAX_SUPERSAMPLE = 4;

    // How the radiance target carries a frame's overlay (shade.slang's shade()): not at all, as a
    // code in covered pixels' alpha for edges and the back-face highlight, or as covered pixels'
    // display color under an inspection view. Values match post.slang's OVERLAY.
    enum class Overlay : uint8_t
    {
        None,
        Packed,
        View,
    };

    struct PostFrame
    {
        Background background;
        float exposure = 1.0f; // 2^EV
        // The render size, `supersample` times the output's in each axis.
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t supersample = 1;
        uint32_t environment = 0; // frame::Look::environment
        bool dither = false;      // frame::Look::dither
        bool fxaa = false;        // frame::Look::fxaa; Post::prepare made the planes for it
        const UploadedEnvironment *uploaded = nullptr;
        TextureHandle radiance;
        Overlay overlay = Overlay::None;
        // frame::Look::edge_color for the Packed overlay, or wire_color in Wireframe frames.
        vec3 overlay_color = { 0.0f, 0.0f, 0.0f };
        // The Wireframe lines' coverage (WireLines::coverage), composited in overlay_color in frames
        // without blend draws; none in frames without lines.
        TextureHandle wire;
        // Whether the shading pass wrote the radiance target. A Wireframe frame with nothing in the
        // visibility raster skips it, and every pixel is empty.
        bool shaded = true;
        TextureHandle pixels;
        // The transparent passes' fragment lists (Transparency::lists), for frames with blend
        // draws: the pass composites each render pixel's list over the radiance and empties it,
        // over render rows [first_row, first_row + rows), whole blocks of `supersample` rows.
        // Empty for frames without, which cover every row.
        std::span<const Access> lists;
        uint32_t first_row = 0;
        uint32_t rows = 0;
        // The lists may hold transmission nodes: the scene has transmissive materials.
        bool transmission = false;
        // The frame built the refraction backdrop (Refraction) in `backdrop`, which refracting
        // nodes show.
        bool refract = false;
        // Some of those disperse: the scene has materials that do.
        bool disperse = false;
        BufferHandle backdrop;
    };

    // What the post pass's pipeline depends on.
    struct PostVariant
    {
        uint32_t supersample = 1;
        bool fxaa = false;
        bool lists = false; // composites fragment lists
        Overlay overlay = Overlay::None;
        bool wire = false;         // composites Wireframe lines
        bool shaded = true;        // PostFrame::shaded
        bool transmission = false; // PostFrame::transmission, refract and disperse; false without lists
        bool refract = false;
        bool disperse = false; // false without refract
    };

    class Post
    {
      public:
        // Uploads the noise.
        explicit Post(Device &device);
        ~Post();

        Post(const Post &) = delete;
        Post &operator=(const Post &) = delete;
        Post(Post &&) = delete;
        Post &operator=(Post &&) = delete;

        // Starts compiling what a frame of `variant` runs, the FXAA pass included.
        void compile(const PostVariant &variant);

        // Creates the FXAA planes for an output of `width` by `height` when `fxaa` is on, the
        // alpha plane only with `alpha`, and frees what the frame does not use. Call before
        // building the frame's passes.
        void prepare(uint32_t width, uint32_t height, bool fxaa, bool alpha);

        // The post pass for `frame`, over its rows.
        [[nodiscard]] Pass pass(const PostFrame &frame);
        // The FXAA pass for `frame`, over the whole output, after every post pass of the frame.
        [[nodiscard]] Pass fxaa_pass(const PostFrame &frame);

        // Device memory of the FXAA planes.
        [[nodiscard]] uint64_t bytes() const;
        // Frees the FXAA planes; the next FXAA frame creates them again.
        void release_planes();

      private:
        // Creates each the first time.
        [[nodiscard]] PipelineHandle pipeline(const PostVariant &variant);
        [[nodiscard]] PipelineHandle fxaa_pipeline();

        Device *m_device;
        // By every field of PostVariant.
        std::array<PipelineHandle, size_t{ MAX_SUPERSAMPLE } * 2 * 2 * 3 * 2 * 2 * 2 * 2 * 2> m_pipelines{};
        PipelineHandle m_fxaa;
        TextureHandle m_noise;
        TextureHandle m_plane;
        TextureHandle m_alpha;
        uint32_t m_plane_width = 0;
        uint32_t m_plane_height = 0;
    };
} // namespace render::gpu
