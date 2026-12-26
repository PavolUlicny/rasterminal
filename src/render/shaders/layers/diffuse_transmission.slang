// The diffuse transmission layer (prep::Layer::DiffuseTransmission): KHR_materials_diffuse_transmission. Its
// block is a prep::DiffuseTransmissionParams, the color slot (sRGB), the factor slot (channel A), the color,
// and the factor. The surface hook moves that share of the diffuse lobe to the light from the far side, which
// the lobe hook adds up for the punctual lights and shade.slang for the environment, in Sent::behind. The
// result hook puts it into the color.

static const uint DIFFUSE_TRANSMISSION_WORDS = 24;

struct DiffuseTransmission
{
    float3 color;
    float factor;
};

DiffuseTransmission diffuse_transmission_fetch(LayerInputs in, uint block)
{
    DiffuseTransmission out;
    out.color = float3(asfloat(layer_table[block + 20]), asfloat(layer_table[block + 21]),
                       asfloat(layer_table[block + 22])) *
                sample_slot(in.primitive, in.c, layer_slot(in, block, true)).xyz;
    out.factor = layer_scalar(in, block + 10, block + 23);
    return out;
}

void diffuse_transmission_surface_hook(DiffuseTransmission t, inout Surface s)
{
    s.through = t.color * (t.factor * s.diffuse_weight * (1.0 - s.metallic));
    s.diffuse_weight *= 1.0 - t.factor;
}

void diffuse_transmission_lobe_hook(Surface s, LayerLight light, inout Sent sent)
{
    sent.behind += light.either * (saturate(-dot(s.n, light.l)) / PI);
}

void diffuse_transmission_result_hook(Surface s, inout Sent sent)
{
    sent.color += sent.behind * s.through * s.remainder;
}
