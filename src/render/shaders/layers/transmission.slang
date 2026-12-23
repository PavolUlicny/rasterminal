// The transmission layer (prep::Layer::Transmission): KHR_materials_transmission. Its block is a
// prep::TransmissionParams, the texture slot (channel R) then the factor. The surface hook moves
// the share t of the diffuse lobe into transmission; the lobe hook adds the light a punctual light
// sends through the surface, along the light's direction from the volume's far side.

static const uint TRANSMISSION_WORDS = 11;

float transmission_fetch(LayerInputs in, uint block)
{
    return layer_scalar(in, block, block + 10);
}

void transmission_surface_hook(float t, inout Surface s)
{
    s.transmission = t;
    s.diffuse_weight *= 1.0 - t;
}

void transmission_lobe_hook(Surface s, LayerLight light, inout Sent sent)
{
    const float3 tint = s.albedo * volume_attenuation(s.attenuation_color, s.attenuation_distance, s.path);
    sent.color += transmission_btdf(tint, s.transmission, s.metallic, s.roughness, s.ior, s.f0, s.specular_weight,
                                    s.n, s.v, light.shifted) *
                  light.either;
}
