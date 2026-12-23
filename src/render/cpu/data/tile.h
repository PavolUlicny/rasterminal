#pragma once

// One tile of the frame: its size, the ids its pixels hold, the targets the raster draws it into
// and the planes shading leaves for the composite.

#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    struct BinChunk;
    struct ElementDraw;
    struct ShadeFrame;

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
        const ShadeFrame *shade = nullptr;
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

    // A tile's HDR radiance and transmittance between shading and composite, float32 planes of
    // TILE_PIXELS row-major with a stride of TILE_SIZE. The transmittance is per channel in tr, tg
    // and tb for tiles with transparent fragments. Other tiles leave tg and tb null and keep the
    // gray T of opaque shading in tr alone, which spares the planes and their traffic in scenes
    // without blend draws.
    struct TileRadiance
    {
        float *r = nullptr;
        float *g = nullptr;
        float *b = nullptr;
        float *tr = nullptr;
        float *tg = nullptr;
        float *tb = nullptr;
        // In frames with an overlay, four more planes: its premultiplied r, g and b, then its
        // coverage, linear display values. Null otherwise.
        float *overlay = nullptr;
        // In the backdrop resolve (Resolve::Backdrop), the device depth of the backdrop's nearest
        // content at each pixel, and of its refracting fragment (0 for none). Null otherwise.
        float *backdrop_depth = nullptr;
        float *refracting_depth = nullptr;
    };
} // namespace render::cpu
