#pragma once

// One tile of the frame: its size, the ids its pixels hold, the targets the raster draws it into
// and the planes shading leaves for the composite.

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    struct BinChunk;
    struct ElementDraw;
    struct FrameInputs;

    inline constexpr uint32_t TILE_SIZE = 32;
    inline constexpr uint32_t TILE_PIXELS = TILE_SIZE * TILE_SIZE;
    inline constexpr uint32_t BLOCK_SIZE = 8;
    // Pixels of a tile's row that one mask covers, whatever a level's vector width.
    inline constexpr uint32_t RUN_PIXELS = 8;
    static_assert(BLOCK_SIZE == RUN_PIXELS);
    // The most lanes any level may use, for strides, margins and alignment that all levels share.
    inline constexpr size_t MAX_LANES = 16;
    static_assert(TILE_SIZE % MAX_LANES == 0);
    inline constexpr uint32_t TILE_BLOCKS = (TILE_SIZE / BLOCK_SIZE) * (TILE_SIZE / BLOCK_SIZE);
    // Id x of a pixel no geometry covers.
    inline constexpr uint32_t NO_GEOMETRY = 0xFFFFFFFFU;
    // Id x of the ground shadow catcher's pixels; id y is its triangle, 0 or 1.
    inline constexpr uint32_t GROUND_INSTANCE = 0xFFFFFFFEU;
    // Id y of a point or line pixel holds its element index with this bit set, which tells shading
    // and the AO prepass to reconstruct an impostor. Id queries clear it.
    inline constexpr uint32_t ELEMENT_PRIMITIVE = 1U << 31U;

    // One tile of the visibility raster. The targets are the tile's TILE_PIXELS pixels, row-major
    // with a stride of TILE_SIZE, and the raster clears them first. A shadow map's depth-only
    // raster has no id targets.
    struct TileJob
    {
        const BinChunk *chunks = nullptr; // in submission order
        size_t chunk_count = 0;
        const BinChunk *blend_chunks = nullptr; // the frame's blend draws, in submission order
        size_t blend_chunk_count = 0;
        uint32_t tile = 0;
        uint32_t x = 0; // render pixel of the tile's top-left corner
        uint32_t y = 0;
        float *depth = nullptr;
        uint32_t *instance = nullptr;
        uint32_t *primitive = nullptr;
        // The frame's shading inputs, which masked records and element entries read; null when the
        // bins hold neither.
        const FrameInputs *inputs = nullptr;
        // The draws of the chunks' element entries by first element, and the Wireframe style's
        // segments and their draws, which shade_tile composites into the overlay; empty outside the
        // frames that have them.
        const ElementDraw *element_draws = nullptr;
        size_t element_draw_count = 0;
        const BinChunk *wire_chunks = nullptr;
        size_t wire_chunk_count = 0;
        const ElementDraw *wire_draws = nullptr;
        size_t wire_draw_count = 0;
        // The final ambient occlusion codes of the tile's pixels, laid out as the targets, which
        // shading reads; null when AO is off.
        const uint8_t *ao = nullptr;
    };

    // What a tile's passes hand on between shading and the composite: float32 planes of TILE_PIXELS,
    // row-major with a stride of TILE_SIZE.
    enum class Plane : uint8_t
    {
        // HDR radiance.
        Red,
        Green,
        Blue,
        // Transmittance per channel in tiles with transparent fragments. Other tiles have no green
        // and blue ones and keep the gray T of opaque shading in the red one alone, which spares the
        // planes and their traffic in scenes without blend draws.
        TransmittanceR,
        TransmittanceG,
        TransmittanceB,
        // In the backdrop resolve (Resolve::Backdrop), the device depth of the backdrop's nearest
        // content at each pixel, and of its refracting fragment (0 for none).
        BackdropDepth,
        RefractingDepth,
        // In the second run of a refracting frame, the depth its transparent fragments must lie in
        // front of. The kernels read it as TileJob::depth.
        DepthFloor,
        // In frames with an overlay, its premultiplied color and its coverage, linear display values.
        OverlayR,
        OverlayG,
        OverlayB,
        OverlayCoverage,
        Count
    };
    inline constexpr size_t PLANES = static_cast<size_t>(Plane::Count);
    inline constexpr std::array<Plane, 4> OVERLAY_PLANES = { Plane::OverlayR, Plane::OverlayG, Plane::OverlayB,
                                                             Plane::OverlayCoverage };

    // A tile's planes. A null one is a fact about the tile that the kernels act on: null
    // TransmittanceG means gray transmittance, and null OverlayR that the tile has no overlay, as
    // in a Wireframe tile no line reaches.
    struct TilePlanes
    {
        std::array<float *, PLANES> at{};

        [[nodiscard]] constexpr float *operator[](Plane plane) const noexcept { return at[static_cast<size_t>(plane)]; }
        [[nodiscard]] constexpr float *&operator[](Plane plane) noexcept { return at[static_cast<size_t>(plane)]; }
    };
} // namespace render::cpu
