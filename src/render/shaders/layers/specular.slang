// The specular layer (prep::Layer::Specular): KHR_materials_specular. Its block is a
// prep::SpecularParams, the color slot (sRGB), the weight slot (channel A), F0 before the color
// texture, and the weight. The surface hook replaces the dielectric's F0 and weight. Metals ignore both.

static const uint SPECULAR_WORDS = 24;

struct Specular
{
    float3 f0;
    float weight;
};

Specular specular_fetch(LayerInputs in, uint block)
{
    Specular out;
    out.f0 = float3(asfloat(layer_table[block + 20]), asfloat(layer_table[block + 21]),
                    asfloat(layer_table[block + 22])) *
             sample_slot(in.primitive, in.c, layer_slot(in, block, true)).xyz;
    out.weight = layer_scalar(in, block + 10, block + 23);
    return out;
}

void specular_surface_hook(Specular specular, inout Surface s)
{
    s.f0 = min(specular.f0, 1.0);
    s.specular_weight = specular.weight;
}
