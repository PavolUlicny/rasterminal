// The lightmap layer (PLAN 5.4.5): baked lighting that modifies the lit result.

// The lit radiance, emission included, times the lightmap texel's linear RGB. Emission is inside
// the product as in Assimp's viewer (assimp_view's material shader multiplies its whole output by
// the lightmap), whose Collada importer is where the "ambient texture as lightmap" convention
// comes from: it maps the ambient texture to aiTextureType_LIGHTMAP.
inline real3 lightmap_result(real3 lit, real3 texel)
{
    return lit * texel;
}
