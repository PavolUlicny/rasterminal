// The environment as the background shows it, along a ray: a cube's level 0 or an equirectangular
// image, or black without either. Needs bindless.slang, shared/angles.slang and
// shared/equirect.slang.

// Match render::EnvironmentSource.
static const uint SOURCE_EQUIRECT = 1;
static const uint SOURCE_CUBE = 2;

float3 environment_along(float3 ray, uint source, uint texture, uint sampler, float center_level)
{
    if (source == SOURCE_CUBE)
    {
        return bindless_cube(texture).SampleLevel(bindless_sampler(sampler), ray, 0.0).xyz;
    }
    if (source == SOURCE_EQUIRECT)
    {
        const float level = max(equirect_level(ray, center_level), 0.0);
        return bindless_texture(texture).SampleLevel(bindless_sampler(sampler), equirect_uv(ray), level).xyz;
    }
    return float3(0.0, 0.0, 0.0);
}
