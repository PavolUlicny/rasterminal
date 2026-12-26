// The dispersion layer (prep::Layer::Dispersion): KHR_materials_dispersion. Its block is a
// prep::DispersionParams, the strength alone. The surface hook hands the surface how far the iors of its red
// and its blue light lie from its own, and shade.slang gives each a refracted ray of its own.

static const uint DISPERSION_WORDS = 1;

void dispersion_surface_hook(uint block, inout Surface s)
{
    s.spread = dispersion_spread(s.ior, asfloat(layer_table[block]));
}
