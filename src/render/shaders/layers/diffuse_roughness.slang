// The diffuse roughness layer (prep::Layer::DiffuseRoughness). Its block is a prep::DiffuseRoughnessParams,
// the texture slot (channel R) then the factor. The surface hook replaces the base's Lambertian lobe, which
// shade.slang evaluates for the punctual, ambient and image light.

static const uint DIFFUSE_ROUGHNESS_WORDS = 11;

float diffuse_roughness_fetch(LayerInputs in, uint block)
{
    return layer_scalar(in, block, block + 10);
}

void diffuse_roughness_surface_hook(float roughness, inout Surface s)
{
    s.rough = true;
    s.diffuse = rough_diffuse_of(s.albedo, roughness, clamp(dot(s.n, s.v), 1e-4, 1.0));
}
