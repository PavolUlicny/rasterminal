// The shading layer table (PLAN 5.4.5): each layer's hooks in prep::Layer order, by hook kind. A
// hook runs under a test of the material's layer mask, which is uniform per material. Adding a
// layer is its file, its block size in LAYER_WORDS (src/render/gpu/scene_materials.cpp checks the
// sizes and hook kinds against prep::LAYERS), the values it samples in LayerValues and a line
// under each kind of hook it has. Only result hooks have a call site: shade.slang gains the surface
// and lobe ones with the first layer that has such a hook, since even an empty call in the light
// loop raised NVIDIA's register count. Needs shade.slang's LayerInputs, Slot and sample_slot.

bool has_layer(uint mask, uint layer)
{
    return (mask & (1u << layer)) != 0;
}

// A prep::TextureSlot from the layer table's words at `at`, its texture resolved through the
// texture table; a texture index past the table reads as no texture.
Slot layer_slot(LayerInputs in, uint at, bool srgb)
{
    const uint texture = layer_table[at];
    Slot slot;
    slot.info = uint4(NONE, 0, layer_table[at + 1], layer_table[at + 8]);
    if (texture < in.texture_count)
    {
        const uint4 views = texture_table[texture];
        slot.info.x = srgb ? views.x : views.y;
        slot.info.y = views.z;
    }
    slot.u_row = float4(asfloat(layer_table[at + 2]), asfloat(layer_table[at + 3]), asfloat(layer_table[at + 4]), 0.0);
    slot.v_row = float4(asfloat(layer_table[at + 5]), asfloat(layer_table[at + 6]), asfloat(layer_table[at + 7]), 0.0);
    return slot;
}

#include "layers/lightmap.slang"

// What the hooks read: the material's layer mask and what the layers sampled. Every texture read
// happens in fetch_layers, before lighting, so no hook keeps the pixel's triangle live through
// the light loop.
struct LayerValues
{
    uint mask;
    float3 lightmap;
};

// prep::Layer values: a material has layer k when bit k of its mask is set.
static const uint LAYER_LIGHTMAP = 0;
static const uint LAYER_WORDS[1] = { LIGHTMAP_WORDS };

// The first word of `layer`'s block: the blocks of the material's layers follow each other from
// its offset in prep::Layer order, as prep::layer_block finds them.
uint layer_block(LayerInputs in, uint layer)
{
    uint at = in.offset;
    for (uint k = 0; k < layer; ++k)
    {
        at += has_layer(in.mask, k) ? LAYER_WORDS[k] : 0;
    }
    return at;
}

LayerValues fetch_layers(LayerInputs in)
{
    LayerValues values;
    values.mask = in.mask;
    values.lightmap = float3(1.0, 1.0, 1.0);
    if (has_layer(in.mask, LAYER_LIGHTMAP))
    {
        values.lightmap = lightmap_fetch(in, layer_block(in, LAYER_LIGHTMAP));
    }
    return values;
}

// After lighting: may change the lit radiance, emission included.
float3 result_hooks(LayerValues values, float3 lit)
{
    if (has_layer(values.mask, LAYER_LIGHTMAP))
    {
        lit = lightmap_result_hook(values.lightmap, lit);
    }
    return lit;
}
