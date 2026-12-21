// The environment as the background shows it, along a ray: a cube's level 0 or an equirectangular
// image, or black without either. Needs bindless.slang.

// Match render::EnvironmentSource.
static const uint SOURCE_EQUIRECT = 1;
static const uint SOURCE_CUBE = 2;

float3 environment_along(float3 ray, uint source, uint texture, uint sampler)
{
    if (source == SOURCE_CUBE)
    {
        return bindless_cube(texture).SampleLevel(bindless_sampler(sampler), ray, 0.0).xyz;
    }
    if (source == SOURCE_EQUIRECT)
    {
        // prep::equirect_uv: +Y on the top row, +X at the horizontal center.
        const float3 d = normalize(ray);
        const float pi = 3.14159265358979;
        const float2 uv = float2(0.5 + (atan2(d.z, d.x) * (0.5 / pi)), acos(clamp(d.y, -1.0, 1.0)) / pi);
        return bindless_texture(texture).SampleLevel(bindless_sampler(sampler), uv, 0.0).xyz;
    }
    return float3(0.0, 0.0, 0.0);
}
