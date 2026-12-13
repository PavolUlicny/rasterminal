// The surface reconstruction of PLAN 5.4.1 that the visibility raster's masked draws and shading
// both run, so a masked pixel's opacity reads the barycentrics, derivatives and texels shading
// would: a triangle of a draw-instance from its id, and the material slots sampled through it.
// Bindings and layouts match src/render/gpu/visibility.h, scene_geometry.h and
// scene_materials.h.

// SceneGeometry::NONE, and a MaterialSlot without a texture.
static const uint NONE = 0xFFFFFFFF;
// gpu::GROUND: the id x of a ground catcher pixel, whose id y is its triangle.
static const uint GROUND = 0xFFFFFFFE;
// prep::Channel.
static const uint CHANNEL_R = 0;
static const uint CHANNEL_G = 1;
static const uint CHANNEL_B = 2;
static const uint CHANNEL_A = 3;

// frame::InstanceTransform: a row-major 3x4 affine transform to camera-relative space, which
// already includes the mesh origin.
struct Instance
{
    float4 rows[3];
};

struct Primitive
{
    uint first_vertex;
    uint first_index;
    uint first_edge; // the byte of the first triangle's edge mask
    uint first_color;
    uint first_uv_set;
    uint uv_set_count;
    uint first_tangent;
    uint unused;
};

struct Draw
{
    uint primitive;
    uint material;
    uint flip_winding; // 1 when the instances' transforms mirror, frame::Draw::flip_winding
    uint unused;
};

struct Slot
{
    uint4 info; // bindless image (NONE without a texture), sampler slot, UV set, channel
    float4 u_row;
    float4 v_row;
};

struct Material
{
    float4 base_color;
    float4 emissive_ior;
    float4 metallic_roughness; // metallic, roughness, normal scale, occlusion strength
    float4 specular;           // specular-glossiness F0
    uint4 flags;               // MATERIAL_ bits, layer mask, layer offset, prep::BlendMode
    float4 opacity;            // factor, alpha cutoff
    Slot base_color_texture;
    Slot metallic_texture;
    Slot roughness_texture;
    Slot emissive_texture;
    Slot normal_texture;
    Slot occlusion_texture;
    Slot specular_texture;
    Slot glossiness_texture;
    Slot opacity_texture; // the source prep chose; no texture for the factor alone
};

// Rows x, y and w of projection times view for camera-relative points, and the render size in
// pixels.
struct Clip
{
    float4 rows[3];
    float2 size;
};

[[vk::binding(0, 0)]] ByteAddressBuffer positions; // float3 per vertex, relative to the mesh origin
[[vk::binding(1, 0)]] StructuredBuffer<Instance> instances;
[[vk::binding(3, 0)]] ByteAddressBuffer indices;
[[vk::binding(5, 0)]] ByteAddressBuffer colors;
[[vk::binding(6, 0)]] ByteAddressBuffer uvs;
[[vk::binding(7, 0)]] StructuredBuffer<Primitive> primitives;
[[vk::binding(8, 0)]] StructuredBuffer<uint> uv_sets;
[[vk::binding(9, 0)]] StructuredBuffer<Draw> draws;
[[vk::binding(10, 0)]] StructuredBuffer<uint> instance_draws;
[[vk::binding(11, 0)]] StructuredBuffer<Material> materials;
// gpu::GROUND_BINDING: frame::GroundPlane's center and half extent.
[[vk::binding(18, 0)]] StructuredBuffer<float4> ground;
[[vk::binding(0, 1)]] Texture2D<float4> textures[];
[[vk::binding(1, 1)]] SamplerState samplers[];

// A triangle's corners and the pixel's perspective-correct barycentrics with their derivatives
// along the pixel x and y axes (PLAN 5.4.1).
struct Corners
{
    uint3 vertex; // indices into the vertex streams
    float3 b;
    float3 dbdx;
    float3 dbdy;
    float facing; // 1 when the corners wind counterclockwise on screen, else -1
};

float3 position_of(uint vertex)
{
    return asfloat(positions.Load3(vertex * 12));
}

float3 transformed(Instance t, float3 p)
{
    const float4 local = float4(p, 1.0);
    return float3(dot(t.rows[0], local), dot(t.rows[1], local), dot(t.rows[2], local));
}

// Corner `corner` (0 to 3) of the ground catcher `plane` (center, half extent), camera-relative,
// counterclockwise seen from +Y.
float3 ground_corner(float4 plane, uint corner)
{
    const float x = corner >= 2 ? 1.0 : -1.0;
    const float z = corner == 1 || corner == 2 ? 1.0 : -1.0;
    return plane.xyz + float3(x * plane.w, 0.0, z * plane.w);
}

// The homogeneous 2D clip position (x, y, w) of a camera-relative point.
float3 clip_of(Clip clip, float3 p)
{
    const float4 h = float4(p, 1.0);
    return float3(dot(clip.rows[0], h), dot(clip.rows[1], h), dot(clip.rows[2], h));
}

// Barycentrics from the homogeneous edge functions (Olano and Greer 1997): with clip corners c,
// lambda_i = (c_j x c_k) . (ndc x, ndc y, 1), and b = lambda / sum(lambda) is perspective-correct
// without dividing by w. The determinant c_0 . (c_1 x c_2) has the sign of the screen-space area
// for corners in front of the eye and for orthographic views alike.
Corners corners_of(Clip clip, float3 p0, float3 p1, float3 p2, uint2 pixel)
{
    const float3 c0 = clip_of(clip, p0);
    const float3 c1 = clip_of(clip, p1);
    const float3 c2 = clip_of(clip, p2);
    const float3 e0 = cross(c1, c2);
    const float3 e1 = cross(c2, c0);
    const float3 e2 = cross(c0, c1);
    const float2 size = clip.size;
    const float2 center = float2(pixel) + 0.5;
    const float3 ndc = float3((2.0 * center.x / size.x) - 1.0, 1.0 - (2.0 * center.y / size.y), 1.0);
    const float3 lambda = float3(dot(e0, ndc), dot(e1, ndc), dot(e2, ndc));
    const float sum = lambda.x + lambda.y + lambda.z;
    const float3 dlambda_du = float3(e0.x, e1.x, e2.x);
    const float3 dlambda_dv = float3(e0.y, e1.y, e2.y);
    Corners out;
    out.b = lambda / sum;
    const float3 db_du = (dlambda_du - (out.b * (dlambda_du.x + dlambda_du.y + dlambda_du.z))) / sum;
    const float3 db_dv = (dlambda_dv - (out.b * (dlambda_dv.x + dlambda_dv.y + dlambda_dv.z))) / sum;
    // NDC x grows 2 / width per pixel to the right, NDC y shrinks 2 / height per pixel down.
    out.dbdx = db_du * (2.0 / size.x);
    out.dbdy = db_dv * (-2.0 / size.y);
    out.facing = dot(c0, e0) >= 0.0 ? 1.0 : -1.0;
    return out;
}

// A texture coordinate with its pixel derivatives.
struct Uv
{
    float2 uv;
    float2 ddx;
    float2 ddy;
};

// The slot's UV set at the pixel through the slot's transform, as sampling coordinates: the
// scene's UVs are v-up and image rows run top to bottom. A set the primitive lacks reads (0, 0).
Uv uv_of(Primitive primitive, Corners c, Slot slot)
{
    Uv out;
    out.uv = float2(0.0, 0.0);
    out.ddx = float2(0.0, 0.0);
    out.ddy = float2(0.0, 0.0);
    const uint set = slot.info.z;
    const uint first = set < primitive.uv_set_count ? uv_sets[primitive.first_uv_set + set] : NONE;
    if (first != NONE)
    {
        const float2 t0 = asfloat(uvs.Load2((first + c.vertex.x - primitive.first_vertex) * 8));
        const float2 t1 = asfloat(uvs.Load2((first + c.vertex.y - primitive.first_vertex) * 8));
        const float2 t2 = asfloat(uvs.Load2((first + c.vertex.z - primitive.first_vertex) * 8));
        out.uv = (t0 * c.b.x) + (t1 * c.b.y) + (t2 * c.b.z);
        out.ddx = (t0 * c.dbdx.x) + (t1 * c.dbdx.y) + (t2 * c.dbdx.z);
        out.ddy = (t0 * c.dbdy.x) + (t1 * c.dbdy.y) + (t2 * c.dbdy.z);
    }
    const float u = dot(slot.u_row.xyz, float3(out.uv, 1.0));
    const float v = dot(slot.v_row.xyz, float3(out.uv, 1.0));
    Uv mapped;
    mapped.uv = float2(u, 1.0 - v);
    mapped.ddx = float2(dot(slot.u_row.xy, out.ddx), -dot(slot.v_row.xy, out.ddx));
    mapped.ddy = float2(dot(slot.u_row.xy, out.ddy), -dot(slot.v_row.xy, out.ddy));
    return mapped;
}

// The slot's texel at the pixel, with the gradients of the analytic UV derivatives; 1 without a
// texture.
float4 sample_slot(Primitive primitive, Corners c, Slot slot)
{
    if (slot.info.x == NONE)
    {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    const Uv t = uv_of(primitive, c, slot);
    return textures[NonUniformResourceIndex(slot.info.x)].SampleGrad(
        samplers[NonUniformResourceIndex(slot.info.y)], t.uv, t.ddx, t.ddy);
}

float channel_of(float4 texel, uint channel)
{
    switch (channel)
    {
    case CHANNEL_R:
        return texel.x;
    case CHANNEL_G:
        return texel.y;
    case CHANNEL_B:
        return texel.z;
    case CHANNEL_A:
        return texel.w;
    default:
        return dot(texel.xyz, float3(0.2126, 0.7152, 0.0722)); // Rec. 709 luminance
    }
}

float4 color_of(uint index)
{
    const uint2 packed = colors.Load2(index * 8);
    const uint4 unorm = uint4(packed.x & 0xFFFF, packed.x >> 16, packed.y & 0xFFFF, packed.y >> 16);
    return float4(unorm) / 65535.0;
}

// The material's resolved opacity at the pixel (PLAN 5.4.2), `local` the triangle's corners
// within the primitive. Needs shared/material.slang.
float opacity_at(Material m, Primitive primitive, Corners c, uint3 local)
{
    float source = 1.0;
    if (m.opacity_texture.info.x != NONE)
    {
        source = channel_of(sample_slot(primitive, c, m.opacity_texture), m.opacity_texture.info.w);
    }
    float vertex_alpha = 1.0;
    if (primitive.first_color != NONE)
    {
        vertex_alpha = (color_of(primitive.first_color + local.x).w * c.b.x) +
                       (color_of(primitive.first_color + local.y).w * c.b.y) +
                       (color_of(primitive.first_color + local.z).w * c.b.z);
    }
    return resolved_opacity(m.opacity.x, source, vertex_alpha);
}
