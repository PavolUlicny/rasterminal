#include "tests/test.h"
#include "src/import/decode/draco.h"
#include "src/import/byte_reader.h"
#include "src/math/linalg.h"

#include "tests/draco_cube_alpha.h"
#include "tests/draco_cube_bitstream.h"
#include "tests/draco_cube_color.h"
#include "tests/draco_tri_uv1.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace
{
    importer::decode::DracoAttribute request(uint32_t unique_id, uint32_t components, bool integer = false)
    {
        importer::decode::DracoAttribute attribute;
        attribute.unique_id = unique_id;
        attribute.components = components;
        attribute.integer = integer;
        return attribute;
    }

    // The point whose position matches `where`; the fixtures encode the cube corners exactly.
    bool find_point(const std::vector<float> &positions, const float (&where)[3], size_t &out)
    {
        for (size_t i = 0; i < positions.size() / 3; ++i)
        {
            if (std::abs(positions[(i * 3) + 0] - where[0]) <= 1e-3f &&
                std::abs(positions[(i * 3) + 1] - where[1]) <= 1e-3f &&
                std::abs(positions[(i * 3) + 2] - where[2]) <= 1e-3f)
            {
                out = i;
                return true;
            }
        }
        return false;
    }
} // namespace

TEST(draco_decode, cube_positions_normals_uvs)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts; see big_endian_hosts_refuse
    }
    // draco_cube_bitstream.h: POSITION -> 0, TEXCOORD_0 -> 1, NORMAL -> 2.
    std::vector<importer::decode::DracoAttribute> attributes = {
        request(0, 3), // POSITION
        request(1, 2), // TEXCOORD_0
        request(2, 3), // NORMAL
    };
    importer::decode::DracoGeometry geometry;
    std::string error;
    ASSERT_TRUE(importer::decode::decode_draco(draco_cube_drc, draco_cube_drc_len, attributes, geometry, error));
    ASSERT_TRUE(error.empty());

    ASSERT_EQ(geometry.points, 24u);
    ASSERT_EQ(geometry.indices.size(), 36u); // 12 triangles
    for (const uint32_t index : geometry.indices)
    {
        ASSERT_TRUE(index < 24u);
    }
    ASSERT_EQ(attributes[0].floats.size(), 72u);
    ASSERT_EQ(attributes[1].floats.size(), 48u);
    ASSERT_EQ(attributes[2].floats.size(), 72u);
    // Each triangle winds counterclockwise about its corners' normal.
    const auto vector_of = [](const std::vector<float> &floats, uint32_t point) {
        return vec3{ floats[size_t{ point } * 3], floats[(size_t{ point } * 3) + 1],
                     floats[(size_t{ point } * 3) + 2] };
    };
    for (size_t t = 0; t < geometry.indices.size(); t += 3)
    {
        const vec3 a = vector_of(attributes[0].floats, geometry.indices[t]);
        const vec3 b = vector_of(attributes[0].floats, geometry.indices[t + 1]);
        const vec3 c = vector_of(attributes[0].floats, geometry.indices[t + 2]);
        const vec3 face = normalize(cross(b - a, c - a));
        for (size_t corner = 0; corner < 3; corner++)
        {
            ASSERT_TRUE(dot(face, vector_of(attributes[2].floats, geometry.indices[t + corner])) > 0.99f);
        }
    }
    // The fixture header documents positions[0] as (-1, 1, -1) and the cube spanning [-1, 1].
    ASSERT_NEAR(attributes[0].floats[0], -1.0f, 1e-3f);
    ASSERT_NEAR(attributes[0].floats[1], 1.0f, 1e-3f);
    ASSERT_NEAR(attributes[0].floats[2], -1.0f, 1e-3f);
    for (const float v : attributes[0].floats)
    {
        ASSERT_TRUE(v >= -1.001f && v <= 1.001f);
    }
}

TEST(draco_decode, color_rgb_and_rgba)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts; see big_endian_hosts_refuse
    }
    // draco_cube_color.h holds an 8-vertex cube: POSITION has 3 components and COLOR_0 has 4,
    // so one decode serves a 3-component and a 4-component request.
    std::vector<importer::decode::DracoAttribute> attributes = {
        request(0, 3), // POSITION
        request(1, 4), // COLOR_0
    };
    importer::decode::DracoGeometry geometry;
    std::string error;
    ASSERT_TRUE(
        importer::decode::decode_draco(draco_cube_color_drc, draco_cube_color_drc_len, attributes, geometry, error)
    );
    ASSERT_TRUE(error.empty());
    ASSERT_EQ(geometry.points, 8u);

    size_t red = 0;
    size_t cyan = 0;
    ASSERT_TRUE(find_point(attributes[0].floats, { -1.0f, -1.0f, -1.0f }, red));
    ASSERT_TRUE(find_point(attributes[0].floats, { 1.0f, -1.0f, 1.0f }, cyan));
    const float *red_color = attributes[1].floats.data() + (red * 4);
    ASSERT_NEAR(red_color[0], 1.0f, 1e-3f);
    ASSERT_NEAR(red_color[1], 0.0f, 1e-3f);
    ASSERT_NEAR(red_color[2], 0.0f, 1e-3f);
    ASSERT_NEAR(red_color[3], 1.0f, 1e-3f);
    const float *cyan_color = attributes[1].floats.data() + (cyan * 4);
    ASSERT_NEAR(cyan_color[0], 0.0f, 1e-3f);
    ASSERT_NEAR(cyan_color[1], 1.0f, 1e-3f);
    ASSERT_NEAR(cyan_color[2], 1.0f, 1e-3f);
    ASSERT_NEAR(cyan_color[3], 1.0f, 1e-3f);

    // draco_cube_alpha.h: the same 4-component COLOR_0 request, with a varying alpha channel
    // whose anchors the fixture header documents.
    std::vector<importer::decode::DracoAttribute> alpha_attributes = {
        request(0, 3), // POSITION
        request(1, 4), // COLOR_0
    };
    importer::decode::DracoGeometry alpha_geometry;
    error.clear();
    ASSERT_TRUE(importer::decode::decode_draco(
        draco_cube_alpha_drc, draco_cube_alpha_drc_len, alpha_attributes, alpha_geometry, error
    ));
    ASSERT_TRUE(error.empty());

    struct Anchor
    {
        float where[3];
        float alpha;
    };
    const Anchor anchors[] = {
        { { -1.0f, -1.0f, -1.0f }, 64.0f / 255.0f }, { { 1.0f, -1.0f, 1.0f }, 1.0f },
        { { 1.0f, 1.0f, 1.0f }, 192.0f / 255.0f },   { { -1.0f, -1.0f, 1.0f }, 224.0f / 255.0f },
        { { 1.0f, -1.0f, -1.0f }, 96.0f / 255.0f },  { { 1.0f, 1.0f, -1.0f }, 128.0f / 255.0f },
        { { -1.0f, 1.0f, -1.0f }, 160.0f / 255.0f }, { { -1.0f, 1.0f, 1.0f }, 32.0f / 255.0f },
    };
    for (const Anchor &anchor : anchors)
    {
        size_t point = 0;
        ASSERT_TRUE(find_point(alpha_attributes[0].floats, anchor.where, point));
        ASSERT_NEAR(alpha_attributes[1].floats[(point * 4) + 3], anchor.alpha, 2e-3f);
    }
}

TEST(draco_decode, second_uv_set)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts; see big_endian_hosts_refuse
    }
    // draco_tri_uv1.h: a triangle with two UV sets, IDs POSITION=0, TEXCOORD_0=1, TEXCOORD_1=2.
    std::vector<importer::decode::DracoAttribute> attributes = {
        request(0, 3), // POSITION
        request(1, 2), // TEXCOORD_0
        request(2, 2), // TEXCOORD_1
    };
    importer::decode::DracoGeometry geometry;
    std::string error;
    ASSERT_TRUE(importer::decode::decode_draco(kDracoTriUv1, kDracoTriUv1Len, attributes, geometry, error));
    ASSERT_TRUE(error.empty());

    ASSERT_EQ(geometry.points, 3u);
    ASSERT_EQ(geometry.indices.size(), 3u);
    // The fixture header documents both sets; 16-bit quantization keeps them within 1e-3.
    const float uv0[6] = { 0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f };
    const float uv1[6] = { 0.2f, 0.3f, 0.8f, 0.3f, 0.5f, 0.9f };
    for (size_t i = 0; i < 6; ++i)
    {
        ASSERT_NEAR(attributes[1].floats[i], uv0[i], 1e-3f);
        ASSERT_NEAR(attributes[2].floats[i], uv1[i], 1e-3f);
    }
}

TEST(draco_decode, rejects)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts; see big_endian_hosts_refuse
    }
    std::vector<importer::decode::DracoAttribute> attributes = { request(0, 3) };
    importer::decode::DracoGeometry geometry;
    std::string error;

    ASSERT_FALSE(importer::decode::decode_draco(nullptr, 0, attributes, geometry, error));
    ASSERT_TRUE(!error.empty());
    error.clear();
    ASSERT_FALSE(importer::decode::decode_draco(draco_cube_drc, 0, attributes, geometry, error));
    ASSERT_TRUE(!error.empty());
    error.clear();

    const uint8_t garbage[16] = { 'n', 'o', 't', ' ', 'a', ' ', 'd', 'r', 'a', 'c', 'o', ' ', 'f', 'i', 'l', 'e' };
    ASSERT_FALSE(importer::decode::decode_draco(garbage, sizeof(garbage), attributes, geometry, error));
    ASSERT_TRUE(!error.empty());
    error.clear();

    std::vector<importer::decode::DracoAttribute> missing = { request(99, 3) };
    ASSERT_FALSE(importer::decode::decode_draco(draco_cube_drc, draco_cube_drc_len, missing, geometry, error));
    ASSERT_TRUE(error == "draco: no attribute with unique id 99");
    error.clear();

    std::vector<importer::decode::DracoAttribute> mismatch = { request(0, 2) };
    ASSERT_FALSE(importer::decode::decode_draco(draco_cube_drc, draco_cube_drc_len, mismatch, geometry, error));
    ASSERT_TRUE(!error.empty());
}

TEST(draco_decode, integer_request_reads_uints)
{
    if (importer::HOST_ORDER == importer::ByteOrder::Big)
    {
        return; // Draco itself decodes only on little-endian hosts; see big_endian_hosts_refuse
    }
    // No joint fixture exists, so the integer path is pinned through Draco's float to integer
    // conversion: TEXCOORD_0 of the triangle lies in [0, 1] and converts to 0 or 1.
    std::vector<importer::decode::DracoAttribute> uvs = { request(1, 2, true) };
    importer::decode::DracoGeometry geometry;
    std::string error;
    ASSERT_TRUE(importer::decode::decode_draco(kDracoTriUv1, kDracoTriUv1Len, uvs, geometry, error));
    ASSERT_TRUE(error.empty());
    ASSERT_TRUE(uvs[0].uints == (std::vector<uint32_t>{ 0, 0, 1, 0, 0, 1 }));

    // The cube's POSITION holds negative values, which Draco's conversion rejects.
    std::vector<importer::decode::DracoAttribute> positions = { request(0, 3, true) };
    error.clear();
    ASSERT_FALSE(importer::decode::decode_draco(draco_cube_drc, draco_cube_drc_len, positions, geometry, error));
    ASSERT_TRUE(!error.empty());
}

TEST(draco_decode, big_endian_hosts_refuse)
{
    if (importer::HOST_ORDER != importer::ByteOrder::Big)
    {
        return;
    }
    std::vector<importer::decode::DracoAttribute> attributes = { request(0, 3) };
    importer::decode::DracoGeometry geometry;
    std::string error;
    ASSERT_FALSE(importer::decode::decode_draco(draco_cube_drc, draco_cube_drc_len, attributes, geometry, error));
    ASSERT_TRUE(error == "draco: Draco-compressed meshes are not supported on big-endian hosts");
}
