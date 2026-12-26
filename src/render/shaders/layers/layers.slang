// The shading layer table: each layer's hooks in prep::Layer order, by hook kind. A hook runs under
// a test of the material's layer mask, which is uniform per material, and of SCENE_LAYERS, so a
// pipeline whose materials lack a layer compiles none of its code: even an empty call in the light
// loop raised NVIDIA's register count. Adding a layer is its file, its block size in LAYER_WORDS
// (src/render/gpu/scene_materials.cpp checks the sizes and hook kinds against prep::LAYERS), its
// LAYER_ constant, the values it samples in LayerValues and a line under each kind of hook it has,
// with its bit in LOBE_LAYERS for a lobe. Needs shade.slang's LayerInputs, Surface, LayerLight, Sent,
// Slot and sample_slot.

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
        // Alpha reads the same through either view, so preparation asks for neither on its behalf.
        const bool either = slot.info.w == CHANNEL_A && views.y == NONE;
        slot.info.x = srgb || either ? views.x : views.y;
        slot.info.y = views.z;
    }
    slot.u_row = float4(asfloat(layer_table[at + 2]), asfloat(layer_table[at + 3]), asfloat(layer_table[at + 4]), 0.0);
    slot.v_row = float4(asfloat(layer_table[at + 5]), asfloat(layer_table[at + 6]), asfloat(layer_table[at + 7]), 0.0);
    return slot;
}

// The parameter at word `value` times the texel of the slot at word `slot` through its channel.
float layer_scalar(LayerInputs in, uint slot, uint value)
{
    const float factor = asfloat(layer_table[value]);
    const Slot texture = layer_slot(in, slot, false);
    return texture.info.x == NONE ? factor
                                  : factor * channel_of(sample_slot(in.primitive, in.c, texture), texture.info.w);
}

#include "layers/specular.slang"
#include "layers/iridescence.slang"
#include "layers/anisotropy.slang"
#include "layers/diffuse_roughness.slang"
#include "layers/transmission.slang"
#include "layers/volume.slang"
#include "layers/dispersion.slang"
#include "layers/diffuse_transmission.slang"
#include "layers/sheen.slang"
#include "layers/clearcoat.slang"
#include "layers/lightmap.slang"

// What the hooks read: the material's layer mask and what the layers sampled. Every texture read
// happens in fetch_layers, before lighting, so no hook keeps the pixel's triangle live through
// the light loop.
struct LayerValues
{
    uint mask;
    Specular specular;
    Iridescence iridescence;
    Anisotropy anisotropy;
    float diffuse_roughness;
    float transmission;
    float thickness;
    uint volume; // the volume's block
    uint dispersion; // and the dispersion's
    DiffuseTransmission diffuse_transmission;
    Sheen sheen;
    Clearcoat clearcoat;
    float3 lightmap;
};

// prep::Layer values: a material has layer k when bit k of its mask is set.
static const uint LAYER_SPECULAR = 0;
static const uint LAYER_IRIDESCENCE = 1;
static const uint LAYER_ANISOTROPY = 2;
static const uint LAYER_DIFFUSE_ROUGHNESS = 3;
static const uint LAYER_TRANSMISSION = 4;
static const uint LAYER_VOLUME = 5;
static const uint LAYER_DISPERSION = 6;
static const uint LAYER_DIFFUSE_TRANSMISSION = 7;
static const uint LAYER_SHEEN = 8;
static const uint LAYER_CLEARCOAT = 9;
static const uint LAYER_LIGHTMAP = 10;
static const uint LAYER_WORDS[11] = { SPECULAR_WORDS,     IRIDESCENCE_WORDS,
                                      ANISOTROPY_WORDS,   DIFFUSE_ROUGHNESS_WORDS,
                                      TRANSMISSION_WORDS, VOLUME_WORDS,
                                      DISPERSION_WORDS,   DIFFUSE_TRANSMISSION_WORDS,
                                      SHEEN_WORDS,        CLEARCOAT_WORDS,
                                      LIGHTMAP_WORDS };

// The first word of `layer`'s block: the blocks of the material's layers follow each other from
// its offset in prep::Layer order, as prep::layer_block finds them.
uint layer_block(LayerInputs in, uint layer)
{
    uint at = in.offset;
    for (uint k = 0; k < layer; ++k)
    {
        at += has_layer(in.blocks, k) ? LAYER_WORDS[k] : 0;
    }
    return at;
}

LayerValues fetch_layers(LayerInputs in)
{
    LayerValues values;
    values.mask = in.mask;
    values.specular.f0 = float3(0.0, 0.0, 0.0);
    values.specular.weight = 1.0;
    values.iridescence.factor = 0.0;
    values.iridescence.ior = 1.0;
    values.iridescence.thickness = 0.0;
    values.anisotropy = no_anisotropy();
    values.diffuse_roughness = 0.0;
    values.transmission = 0.0;
    values.thickness = 0.0;
    values.volume = 0;
    values.dispersion = 0;
    values.diffuse_transmission.color = float3(0.0, 0.0, 0.0);
    values.diffuse_transmission.factor = 0.0;
    values.sheen.color = float3(0.0, 0.0, 0.0);
    values.sheen.roughness = 0.0;
    values.clearcoat = no_clearcoat();
    values.lightmap = float3(1.0, 1.0, 1.0);
    if (has_layer(in.mask, LAYER_SPECULAR))
    {
        values.specular = specular_fetch(in, layer_block(in, LAYER_SPECULAR));
    }
    if (has_layer(in.mask, LAYER_IRIDESCENCE))
    {
        values.iridescence = iridescence_fetch(in, layer_block(in, LAYER_IRIDESCENCE));
    }
    if (has_layer(in.mask, LAYER_ANISOTROPY))
    {
        values.anisotropy = anisotropy_fetch(in, layer_block(in, LAYER_ANISOTROPY));
    }
    if (has_layer(in.mask, LAYER_DIFFUSE_ROUGHNESS))
    {
        values.diffuse_roughness = diffuse_roughness_fetch(in, layer_block(in, LAYER_DIFFUSE_ROUGHNESS));
    }
    if (has_layer(in.mask, LAYER_TRANSMISSION))
    {
        values.transmission = transmission_fetch(in, layer_block(in, LAYER_TRANSMISSION));
    }
    if (has_layer(in.mask, LAYER_VOLUME))
    {
        values.volume = layer_block(in, LAYER_VOLUME);
        values.thickness = volume_fetch(in, values.volume);
    }
    if (has_layer(in.mask, LAYER_DISPERSION))
    {
        values.dispersion = layer_block(in, LAYER_DISPERSION);
    }
    if (has_layer(in.mask, LAYER_DIFFUSE_TRANSMISSION))
    {
        values.diffuse_transmission = diffuse_transmission_fetch(in, layer_block(in, LAYER_DIFFUSE_TRANSMISSION));
    }
    if (has_layer(in.mask, LAYER_SHEEN))
    {
        values.sheen = sheen_fetch(in, layer_block(in, LAYER_SHEEN));
    }
    if (has_layer(in.mask, LAYER_CLEARCOAT))
    {
        values.clearcoat = clearcoat_fetch(in, layer_block(in, LAYER_CLEARCOAT));
    }
    if (has_layer(in.mask, LAYER_LIGHTMAP))
    {
        values.lightmap = lightmap_fetch(in, layer_block(in, LAYER_LIGHTMAP));
    }
    return values;
}

// Before lighting: may change the surface.
void surface_hooks(LayerValues values, inout Surface s)
{
    if (has_layer(values.mask, LAYER_SPECULAR))
    {
        specular_surface_hook(values.specular, s);
    }
    if (has_layer(values.mask, LAYER_IRIDESCENCE))
    {
        iridescence_surface_hook(values.iridescence, s);
    }
    if (has_layer(values.mask, LAYER_ANISOTROPY))
    {
        anisotropy_surface_hook(values.anisotropy, s);
    }
    if (has_layer(values.mask, LAYER_DIFFUSE_ROUGHNESS))
    {
        diffuse_roughness_surface_hook(values.diffuse_roughness, s);
    }
    if (has_layer(values.mask, LAYER_TRANSMISSION))
    {
        transmission_surface_hook(values.transmission, s);
    }
    if (has_layer(values.mask, LAYER_VOLUME))
    {
        volume_surface_hook(values.volume, values.thickness, s);
    }
    if (has_layer(values.mask, LAYER_DISPERSION))
    {
        dispersion_surface_hook(values.dispersion, s);
    }
    if (has_layer(values.mask, LAYER_DIFFUSE_TRANSMISSION))
    {
        diffuse_transmission_surface_hook(values.diffuse_transmission, s);
    }
    if (has_layer(values.mask, LAYER_SHEEN))
    {
        sheen_surface_hook(values.sheen, s);
    }
    if (has_layer(values.mask, LAYER_CLEARCOAT))
    {
        clearcoat_surface_hook(values.clearcoat, s);
    }
}

// The layers lobe_hooks calls: a material with none of them skips it.
static const uint LOBE_LAYERS = (1u << LAYER_TRANSMISSION) | (1u << LAYER_DIFFUSE_TRANSMISSION) |
                                (1u << LAYER_SHEEN) | (1u << LAYER_CLEARCOAT);

// Per punctual light: adds the light the layers' lobes send to the eye.
void lobe_hooks(LayerValues values, Surface s, LayerLight light, inout Sent sent)
{
    if (has_layer(values.mask, LAYER_TRANSMISSION))
    {
        transmission_lobe_hook(s, light, sent);
    }
    if (has_layer(values.mask, LAYER_DIFFUSE_TRANSMISSION))
    {
        diffuse_transmission_lobe_hook(s, light, sent);
    }
    if (has_layer(values.mask, LAYER_SHEEN))
    {
        sheen_lobe_hook(s, light, sent);
    }
    if (has_layer(values.mask, LAYER_CLEARCOAT))
    {
        clearcoat_lobe_hook(s, light, sent);
    }
}

// Under image light: adds what the layers' lobes reflect of the environment.
void image_hooks(LayerValues values, Frame f, Surface s, float occlusion, inout Sent sent)
{
    if (has_layer(values.mask, LAYER_CLEARCOAT))
    {
        clearcoat_image_hook(f, s, occlusion, sent);
    }
}

// After lighting: may change what the surface sends, emission and the background's weight included.
void result_hooks(LayerValues values, Surface s, inout Sent sent)
{
    if (has_layer(values.mask, LAYER_DIFFUSE_TRANSMISSION))
    {
        diffuse_transmission_result_hook(s, sent);
    }
    if (has_layer(values.mask, LAYER_SHEEN))
    {
        sheen_result_hook(s, sent);
    }
    if (has_layer(values.mask, LAYER_CLEARCOAT))
    {
        clearcoat_result_hook(s, sent);
    }
    if (has_layer(values.mask, LAYER_LIGHTMAP))
    {
        lightmap_result_hook(values.lightmap, sent);
    }
}
