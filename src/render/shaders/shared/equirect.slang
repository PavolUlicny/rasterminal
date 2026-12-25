// The equirectangular environment along a ray: where it samples the image and at which mip level. Needs
// angles.slang before it.

// prep::equirect_uv for a direction of any nonzero length: u from the azimuth, and v from the polar
// angle written as the arc tangent of the horizontal length and y, which is acos(y / |d|) without
// normalizing and without acos's loss of precision near the poles, a texel of a 16K image. u and v
// are within 2e-7 of the double results, 0.004 texels there.
inline real2 equirect_uv(real3 d)
{
    const sreal inverse_pi = 0.318309886183791f; // NOLINT(modernize-use-std-numbers)
    const real horizontal = sqrt((d.x * d.x) + (d.z * d.z));
    const real2 uv = real2(
        0.5f + (arc_tangent2(d.z, d.x) * (0.5f * inverse_pi)), arc_tangent2(horizontal, d.y) * inverse_pi);
    return uv;
}

// The mip level whose texels match the solid angle of the pixel that `ray` goes through, unclamped.
// `center` is render::Background::equirect_level. That angle falls with the cube of the ray's
// length, and a level's texels grow by 4 in area.
inline real equirect_level(real3 ray, real center)
{
    return center - (0.75f * log2((ray.x * ray.x) + (ray.y * ray.y) + (ray.z * ray.z)));
}
