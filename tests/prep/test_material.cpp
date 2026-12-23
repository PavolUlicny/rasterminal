#include "tests/test.h"
#include "src/prep/material.h"

#include <cstdint>
#include <vector>

TEST(prep_material, texture_slot_is_a_block_of_words)
{
    // Layer parameter blocks are copied into the layer table word by word, so a slot must have
    // no padding: ten 32-bit fields.
    ASSERT_EQ(sizeof(prep::TextureSlot), size_t{ 40 });
    ASSERT_EQ(prep::block_words<prep::LightmapParams>(), uint32_t{ 10 });
}

TEST(prep_material, layer_block_reads_the_material_own_block)
{
    // Two materials share a table: the second one's block starts after the first one's.
    std::vector<uint32_t> table(20);
    for (uint32_t i = 0; i < table.size(); ++i)
    {
        table[i] = i;
    }
    prep::Material second;
    second.layer_mask = 1u << static_cast<uint32_t>(prep::Layer::Lightmap);
    second.layer_offset = 10;
    const auto block = prep::layer_block(second, table, prep::Layer::Lightmap);
    ASSERT_EQ(block.size(), size_t{ 10 });
    ASSERT_EQ(block[0], uint32_t{ 10 });

    const prep::Material plain;
    ASSERT_TRUE(prep::layer_block(plain, table, prep::Layer::Lightmap).empty());
}
