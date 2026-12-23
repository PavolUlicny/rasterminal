// The clearcoat layer (prep::Layer::Clearcoat): KHR_materials_clearcoat, a thin dielectric layer over
// everything above it, emission and the background included. Its block is a prep::ClearcoatParams, the
// slots of the factor (channel R), the roughness (channel G) and the normal map with its scale, then
// the factor, the roughness, F0 and the color. The coat has its own normal: the surface's under its own
// map, never under the base's.

static const uint CLEARCOAT_WORDS = 36;

struct Clearcoat
{
    float factor;
    float roughness;
    float f0;
    float3 color;
    float3 n;
};

Clearcoat no_clearcoat()
{
    Clearcoat out;
    out.factor = 0.0;
    out.roughness = 0.0;
    out.f0 = 0.0;
    out.color = float3(1.0, 1.0, 1.0);
    out.n = float3(0.0, 0.0, 0.0);
    return out;
}

Clearcoat clearcoat_fetch(LayerInputs in, uint block)
{
    Clearcoat out;
    out.factor = layer_scalar(in, block, block + 30);
    out.roughness = layer_scalar(in, block + 10, block + 31);
    out.f0 = asfloat(layer_table[block + 32]);
    out.color = float3(asfloat(layer_table[block + 33]), asfloat(layer_table[block + 34]),
                       asfloat(layer_table[block + 35]));
    out.n = mapped_normal(in.frame, in.primitive, in.c, layer_slot(in, block + 20, false),
                          asfloat(layer_table[block + 29]));
    return out;
}

void clearcoat_surface_hook(Clearcoat coat, inout Surface s)
{
    s.coat_n = coat.n;
    s.coat_roughness = coat.roughness;
    s.coat_weight = coat_weight(coat.factor, coat.f0, clamp(dot(coat.n, s.v), 1e-4, 1.0));
    s.coat_transmittance = coat_transmittance(coat.color, coat.factor, s.coat_weight);
}

void clearcoat_lobe_hook(Surface s, LayerLight light, inout Sent sent)
{
    const float3 h = normalize(light.l + s.v);
    sent.coat += light.front * coat_direct(s.coat_roughness, saturate(dot(s.coat_n, light.l)),
                                           clamp(dot(s.coat_n, s.v), 1e-4, 1.0), saturate(dot(s.coat_n, h)));
}

// `occlusion` weighs all indirect light at the pixel.
void clearcoat_image_hook(Frame f, Surface s, float occlusion, inout Sent sent)
{
    // The roughness alpha_of clamps to.
    sent.coat += environment_reflection(f, s.v, s.coat_n, max(s.coat_roughness, 0.03)) * (f.scales.x * occlusion);
}

void clearcoat_result_hook(Surface s, inout Sent sent)
{
    sent.color = (sent.color * s.coat_transmittance) + (sent.coat * s.coat_weight);
    sent.background *= s.coat_transmittance;
}
