// The iridescence layer (prep::Layer::Iridescence): KHR_materials_iridescence, a thin film. Its block is a
// prep::IridescenceParams, the factor slot (channel R), the thickness slot (channel G), the factor, the
// film's ior, and its thickness where that texture is 0 and where it is 1 or absent, in nanometers. The
// surface hook replaces the F0 of the dielectric, which the specular layer may have set, and of the metal.

static const uint IRIDESCENCE_WORDS = 24;

struct Iridescence
{
    float factor;
    float ior;
    float thickness;
};

Iridescence iridescence_fetch(LayerInputs in, uint block)
{
    Iridescence out;
    out.factor = layer_scalar(in, block, block + 20);
    out.ior = asfloat(layer_table[block + 21]);
    const Slot slot = layer_slot(in, block + 10, false);
    const float t = slot.info.x == NONE ? 1.0 : channel_of(sample_slot(in.primitive, in.c, slot), slot.info.w);
    out.thickness = lerp(asfloat(layer_table[block + 22]), asfloat(layer_table[block + 23]), t);
    return out;
}

void iridescence_surface_hook(Iridescence i, inout Surface s)
{
    const Film film = film_of(i.ior, i.thickness, s.roughness, clamp(dot(s.n, s.v), 1e-4, 1.0));
    s.f0 = film_dielectric_f0(film, i.factor, s.f0, s.specular_weight);
    s.specular_weight = film_weight(i.factor, s.specular_weight);
    s.metal_f0 = film_f0(film, i.factor, s.metal_f0);
}
