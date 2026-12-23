#include "tests/render/gpu_test.h"
#include "tests/render/material_layer_cases.h"
#include "tests/test.h"

TEST(gpu_material_layers, specular)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::specular(*backend);
}

TEST(gpu_material_layers, specular_textures)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::specular_textures(*backend);
}

TEST(gpu_material_layers, specular_over_transmission)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::specular_over_transmission(*backend);
}

TEST(gpu_material_layers, transmission_block_after_specular)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::transmission_block_after_specular(*backend);
}
