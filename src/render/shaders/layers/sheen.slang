// The sheen layer (prep::Layer::Sheen): KHR_materials_sheen, fibers over everything above it, emission and
// the background included. Its block is a prep::SheenParams, the color slot (sRGB), the roughness slot
// (channel A), the color, and the roughness. It has no image hook: its lobe is so wide that it reflects
// the environment as the share `sheen_albedo` of the diffuse light, which shade.slang hands it in
// Sent::arriving.

static const uint SHEEN_WORDS = 24;

struct Sheen
{
    float3 color;
    float roughness;
};

Sheen sheen_fetch(LayerInputs in, uint block)
{
    Sheen out;
    out.color = float3(asfloat(layer_table[block + 20]), asfloat(layer_table[block + 21]),
                       asfloat(layer_table[block + 22])) *
                sample_slot(in.primitive, in.c, layer_slot(in, block, true)).xyz;
    out.roughness = layer_scalar(in, block + 10, block + 23);
    return out;
}

void sheen_surface_hook(Sheen sheen, inout Surface s)
{
    const float n_dot_v = clamp(dot(s.n, s.v), 1e-4, 1.0);
    s.sheen_color = sheen.color;
    s.sheen_lobe = sheen_lobe_of(sheen.roughness, n_dot_v);
    s.sheen_albedo = sheen_albedo(sheen.roughness, n_dot_v);
}

void sheen_lobe_hook(Surface s, LayerLight light, inout Sent sent)
{
    const float3 h = normalize(light.l + s.v);
    sent.sheen += light.front * sheen_direct(s.sheen_lobe, saturate(dot(s.n, light.l)), saturate(dot(s.n, h)));
}

void sheen_result_hook(Surface s, inout Sent sent)
{
    const float under = sheen_transmittance(s.sheen_color, s.sheen_albedo);
    sent.color = (sent.color * under) + ((sent.sheen + (sent.arriving * s.sheen_albedo)) * s.sheen_color);
    sent.background *= under;
}
