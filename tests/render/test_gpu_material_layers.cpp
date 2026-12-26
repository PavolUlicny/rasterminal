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

TEST(gpu_material_layers, clearcoat)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::clearcoat(*backend);
}

TEST(gpu_material_layers, clearcoat_over_transmission)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::clearcoat_over_transmission(*backend);
}

TEST(gpu_material_layers, clearcoat_textures)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::clearcoat_textures(*backend);
}

TEST(gpu_material_layers, clearcoat_normals)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::clearcoat_normals(*backend);
}

TEST(gpu_material_layers, level_normal_maps)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::level_normal_maps(*backend);
}

TEST(gpu_material_layers, mixed_handedness)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::mixed_handedness(*backend);
}

TEST(gpu_material_layers, clearcoat_occluded)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::clearcoat_occluded(*backend);
}

TEST(gpu_material_layers, clearcoat_in_shadow)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::clearcoat_in_shadow(*backend);
}

TEST(gpu_material_layers, clearcoat_mirrors_about_its_normal)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::clearcoat_mirrors_about_its_normal(*backend);
}

TEST(gpu_material_layers, iridescence)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::iridescence(*backend);
}

TEST(gpu_material_layers, iridescence_over_transmission)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::iridescence_over_transmission(*backend);
}

TEST(gpu_material_layers, iridescence_textures)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::iridescence_textures(*backend);
}

TEST(gpu_material_layers, anisotropy)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::anisotropy(*backend);
}

TEST(gpu_material_layers, anisotropy_directions)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::anisotropy_directions(*backend);
}

TEST(gpu_material_layers, anisotropy_over_transmission)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::anisotropy_over_transmission(*backend);
}

TEST(gpu_material_layers, anisotropy_textures)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::anisotropy_textures(*backend);
}

TEST(gpu_material_layers, anisotropy_streak)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::anisotropy_streak(*backend);
}

TEST(gpu_material_layers, diffuse_roughness)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::diffuse_roughness(*backend);
}

TEST(gpu_material_layers, diffuse_roughness_environment)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::diffuse_roughness_environment(*backend);
}

TEST(gpu_material_layers, diffuse_roughness_textures)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::diffuse_roughness_textures(*backend);
}

TEST(gpu_material_layers, diffuse_transmission)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::diffuse_transmission(*backend);
}

TEST(gpu_material_layers, diffuse_transmission_keeps_energy)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::diffuse_transmission_keeps_energy(*backend);
}

TEST(gpu_material_layers, diffuse_transmission_normals)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::diffuse_transmission_normals(*backend);
}

TEST(gpu_material_layers, diffuse_transmission_volume)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::diffuse_transmission_volume(*backend);
}

TEST(gpu_material_layers, diffuse_transmission_textures)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::diffuse_transmission_textures(*backend);
}

TEST(gpu_material_layers, sheen)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::sheen(*backend);
}

TEST(gpu_material_layers, sheen_over_transmission)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::sheen_over_transmission(*backend);
}

TEST(gpu_material_layers, sheen_textures)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::sheen_textures(*backend);
}

TEST(gpu_material_layers, sheen_occluded)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::sheen_occluded(*backend);
}

TEST(gpu_material_layers, sheen_keeps_white)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::sheen_keeps_white(*backend);
}

TEST(gpu_material_layers, layers_on_points_and_lines)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::layers_on_points_and_lines(*backend);
}

TEST(gpu_material_layers, layers_over_volume)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::layers_over_volume(*backend);
}

TEST(gpu_material_layers, film_and_anisotropy_under_a_point_light)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::film_and_anisotropy_under_a_point_light(*backend);
}

TEST(gpu_material_layers, clearcoat_roughness_floor)
{
    const gpu_test::GpuBackend backend;
    material_layer_cases::clearcoat_roughness_floor(*backend);
}
