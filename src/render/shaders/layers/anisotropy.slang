// The anisotropy layer (prep::Layer::Anisotropy): KHR_materials_anisotropy. Its block is a
// prep::AnisotropyParams, the texture slot, the strength, the cosine and sine of the direction, the rule and
// whether the texture holds a direction. The surface hook stretches the base's specular lobe, which reflected()
// and stretched_reflection() in shade.slang evaluate. The volume's far side and the coat stay round.

static const uint ANISOTROPY_WORDS = 15;

struct Anisotropy
{
    float strength;
    float rule;
    float3 axis; // 0 without tangents
};

Anisotropy no_anisotropy()
{
    Anisotropy out;
    out.strength = 0.0;
    out.rule = 0.0;
    out.axis = float3(0.0, 0.0, 0.0);
    return out;
}

Anisotropy anisotropy_fetch(LayerInputs in, uint block)
{
    Anisotropy out;
    out.strength = asfloat(layer_table[block + 10]);
    out.rule = float(layer_table[block + 13]);
    float2 direction = float2(asfloat(layer_table[block + 11]), asfloat(layer_table[block + 12]));
    const Slot slot = layer_slot(in, block, false);
    if (slot.info.x != NONE)
    {
        const float4 texel = sample_slot(in.primitive, in.c, slot);
        out.strength *= channel_of(texel, slot.info.w);
        if (layer_table[block + 14] != 0)
        {
            direction = turned_direction(direction, texel.x, texel.y);
        }
    }
    out.axis = stretch_axis(in.frame.n, in.frame.t, in.frame.w, direction.x, direction.y);
    return out;
}

void anisotropy_surface_hook(Anisotropy a, inout Surface s)
{
    s.stretched = true;
    s.stretch = stretch_of(s.roughness, a.strength, a.rule, s.n, s.v, clamp(dot(s.n, s.v), 1e-4, 1.0), a.axis);
}
