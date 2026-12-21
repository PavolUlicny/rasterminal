// The volume layer (prep::Layer::Volume): KHR_materials_volume. Its block is a prep::VolumeParams,
// the thickness slot (channel G), the thickness in mesh units, the attenuation distance in world
// units (0 for infinity) and the attenuation color. The surface hook hands them to the surface,
// whose transmission they attenuate and refract.

static const uint VOLUME_WORDS = 15;

float volume_fetch(LayerInputs in, uint block)
{
    const Slot slot = layer_slot(in, block, false);
    const float thickness = asfloat(layer_table[block + 10]);
    return slot.info.x == NONE ? thickness
                               : thickness * channel_of(sample_slot(in.primitive, in.c, slot), slot.info.w);
}

void volume_surface_hook(uint block, float thickness, inout Surface s)
{
    s.thickness = thickness;
    s.attenuation_distance = asfloat(layer_table[block + 11]);
    s.attenuation_color = float3(asfloat(layer_table[block + 12]), asfloat(layer_table[block + 13]),
                                 asfloat(layer_table[block + 14]));
}
