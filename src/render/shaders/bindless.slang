// The set 1 tables, indexed by the backend's texture and sampler slots: every texture kind at
// binding 0 and the samplers at binding 1. Shaders read them only through the functions here.

#ifdef RASTERMINAL_METAL
// Apple's compiler rejects a buffer of bare texture or sampler handles, which Slang emits for
// StructuredBuffer<Texture2D.Handle>, and accepts the handle as the one field of a struct (Slang
// #11970). Each kind is its own buffer, and the device binds the one table to all of them.
struct BindlessSlot<T>
{
    T handle;
};

[[vk::binding(0, 1)]] StructuredBuffer<BindlessSlot<Texture2D<float4>.Handle> > textures;
[[vk::binding(0, 1)]] StructuredBuffer<BindlessSlot<TextureCube<float4>.Handle> > cubes;
[[vk::binding(0, 1)]] StructuredBuffer<BindlessSlot<Texture2DArray<float>.Handle> > map_textures;
[[vk::binding(0, 1)]] StructuredBuffer<BindlessSlot<Texture2D<float>.Handle> > depth_textures;
[[vk::binding(1, 1)]] StructuredBuffer<BindlessSlot<SamplerState.Handle> > samplers;

Texture2D<float4> bindless_texture(uint slot)
{
    return textures[slot].handle;
}

TextureCube<float4> bindless_cube(uint slot)
{
    return cubes[slot].handle;
}

Texture2DArray<float> bindless_map(uint slot)
{
    return map_textures[slot].handle;
}

Texture2D<float> bindless_depth(uint slot)
{
    return depth_textures[slot].handle;
}

SamplerState bindless_sampler(uint slot)
{
    return samplers[slot].handle;
}
#else
// One array of sampled images, declared once per texture kind at the same binding, which Vulkan
// allows for one descriptor type and the build lets slangc accept (warning 39001, cmake/slang.cmake).
[[vk::binding(0, 1)]] Texture2D<float4> textures[];
[[vk::binding(0, 1)]] TextureCube<float4> cubes[];
[[vk::binding(0, 1)]] Texture2DArray<float> map_textures[];
[[vk::binding(0, 1)]] Texture2D<float> depth_textures[];
[[vk::binding(1, 1)]] SamplerState samplers[];

Texture2D<float4> bindless_texture(uint slot)
{
    return textures[slot];
}

TextureCube<float4> bindless_cube(uint slot)
{
    return cubes[slot];
}

Texture2DArray<float> bindless_map(uint slot)
{
    return map_textures[slot];
}

Texture2D<float> bindless_depth(uint slot)
{
    return depth_textures[slot];
}

SamplerState bindless_sampler(uint slot)
{
    return samplers[slot];
}
#endif
