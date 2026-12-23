// The transmission layer (prep::Layer::Transmission): KHR_materials_transmission. Its block is a
// prep::TransmissionParams, the texture slot (channel R) then the factor. The surface hook moves
// the share t of the diffuse lobe into transmission; the lobe hook adds the light a punctual light
// sends through the surface, along the light's direction from the volume's far side.

static const uint TRANSMISSION_WORDS = 11;

float transmission_fetch(LayerInputs in, uint block)
{
    const Slot slot = layer_slot(in, block, false);
    const float factor = asfloat(layer_table[block + 10]);
    return slot.info.x == NONE ? factor : factor * channel_of(sample_slot(in.primitive, in.c, slot), slot.info.w);
}

void transmission_surface_hook(float t, inout Surface s)
{
    s.transmission = t;
    s.diffuse_weight *= 1.0 - t;
}

// `l` is the unit direction toward the light from the volume's far side, `incoming` the light's
// radiance at the surface, shadowed toward the light.
float3 transmission_lobe_hook(Surface s, float3 l, float3 incoming)
{
    const float3 tint = s.albedo * volume_attenuation(s.attenuation_color, s.attenuation_distance, s.path);
    return transmission_btdf(
               tint, s.transmission, s.metallic, s.roughness, s.ior, s.f0, s.specular_weight, s.n, s.v, l) *
           incoming;
}
