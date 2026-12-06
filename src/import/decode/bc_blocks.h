#pragma once

#include <cstdint>

namespace importer::bc
{
    // One 4x4 block into 16 texels, row-major, 4 bytes each in R G B A order on every host.
    void decode_bc1(const uint8_t *block, uint8_t (&texels)[64]);
    void decode_bc2(const uint8_t *block, uint8_t (&texels)[64]);
    void decode_bc3(const uint8_t *block, uint8_t (&texels)[64]);
} // namespace importer::bc
