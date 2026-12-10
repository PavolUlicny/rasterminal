// The shading layer table (PLAN 5.4.5): each layer's hooks in prep::Layer order, by hook kind. A
// hook runs under a test of the material's layer mask, which is uniform per material. Adding a
// layer is its file, its block size in LAYER_WORDS (src/render/gpu/scene_materials.cpp checks the
// sizes against prep::LAYERS) and a line under each kind of hook it has. Needs shade.slang's
// Surface, LayerInputs, Slot, Frame and sample_slot before it.

bool has_layer(LayerInputs in, uint layer)
{
    return (in.mask & (1u << layer)) != 0;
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
        at += has_layer(in, k) ? LAYER_WORDS[k] : 0;
    }
    return at;
}

// Before lighting: may change the surface.
void surface_hooks(inout Surface s, LayerInputs in)
{
}

// Radiance a layer's lobe reflects from light arriving along unit `l` with radiance `incoming`.
float3 light_lobes(Surface s, LayerInputs in, float3 l, float3 incoming)
{
    return float3(0.0, 0.0, 0.0);
}

// Radiance a layer's lobe reflects from the environment, before its intensity and the occlusion.
float3 environment_lobes(Surface s, LayerInputs in, Frame f)
{
    return float3(0.0, 0.0, 0.0);
}

// After lighting: may change the lit radiance, emission included.
float3 result_hooks(Surface s, LayerInputs in, float3 lit)
{
    if (has_layer(in, LAYER_LIGHTMAP))
    {
        lit = lightmap_result_hook(in, layer_block(in, LAYER_LIGHTMAP), lit);
    }
    return lit;
}
