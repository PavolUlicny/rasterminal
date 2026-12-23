// The lightmap layer (prep::Layer::Lightmap): baked lighting as a result hook. Its block is a
// prep::LightmapParams, one texture slot read through the sRGB view.

static const uint LIGHTMAP_WORDS = 10;

float3 lightmap_fetch(LayerInputs in, uint block)
{
    return sample_slot(in.primitive, in.c, layer_slot(in, block, true)).xyz;
}

void lightmap_result_hook(float3 texel, inout Sent sent)
{
    sent.color = lightmap_result(sent.color, texel);
}
