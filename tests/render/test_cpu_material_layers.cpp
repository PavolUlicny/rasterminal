#include "src/platform/expected.h"
#include "src/platform/thread_pool.h"
#include "src/render/backend.h"
#include "tests/render/material_layer_cases.h"
#include "tests/test.h"

#include <memory>
#include <string>

namespace
{
    void run(void (*check)(render::Backend &))
    {
        platform::ThreadPool pool(2);
        const platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::create_cpu_backend(pool, render::CpuOptions{});
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        check(**made);
    }
} // namespace

TEST(cpu_material_layers, specular)
{
    run(material_layer_cases::specular);
}

TEST(cpu_material_layers, specular_textures)
{
    run(material_layer_cases::specular_textures);
}

TEST(cpu_material_layers, specular_over_transmission)
{
    run(material_layer_cases::specular_over_transmission);
}

TEST(cpu_material_layers, transmission_block_after_specular)
{
    run(material_layer_cases::transmission_block_after_specular);
}

TEST(cpu_material_layers, clearcoat)
{
    run(material_layer_cases::clearcoat);
}

TEST(cpu_material_layers, clearcoat_over_transmission)
{
    run(material_layer_cases::clearcoat_over_transmission);
}

TEST(cpu_material_layers, clearcoat_textures)
{
    run(material_layer_cases::clearcoat_textures);
}

TEST(cpu_material_layers, clearcoat_normals)
{
    run(material_layer_cases::clearcoat_normals);
}

TEST(cpu_material_layers, level_normal_maps)
{
    run(material_layer_cases::level_normal_maps);
}

TEST(cpu_material_layers, mixed_handedness)
{
    run(material_layer_cases::mixed_handedness);
}

TEST(cpu_material_layers, clearcoat_occluded)
{
    run(material_layer_cases::clearcoat_occluded);
}

TEST(cpu_material_layers, clearcoat_in_shadow)
{
    run(material_layer_cases::clearcoat_in_shadow);
}

TEST(cpu_material_layers, clearcoat_mirrors_about_its_normal)
{
    run(material_layer_cases::clearcoat_mirrors_about_its_normal);
}

TEST(cpu_material_layers, iridescence)
{
    run(material_layer_cases::iridescence);
}

TEST(cpu_material_layers, iridescence_over_transmission)
{
    run(material_layer_cases::iridescence_over_transmission);
}

TEST(cpu_material_layers, iridescence_textures)
{
    run(material_layer_cases::iridescence_textures);
}

TEST(cpu_material_layers, anisotropy)
{
    run(material_layer_cases::anisotropy);
}

TEST(cpu_material_layers, anisotropy_directions)
{
    run(material_layer_cases::anisotropy_directions);
}

TEST(cpu_material_layers, anisotropy_over_transmission)
{
    run(material_layer_cases::anisotropy_over_transmission);
}

TEST(cpu_material_layers, anisotropy_textures)
{
    run(material_layer_cases::anisotropy_textures);
}

TEST(cpu_material_layers, anisotropy_streak)
{
    run(material_layer_cases::anisotropy_streak);
}

TEST(cpu_material_layers, diffuse_roughness)
{
    run(material_layer_cases::diffuse_roughness);
}

TEST(cpu_material_layers, diffuse_roughness_environment)
{
    run(material_layer_cases::diffuse_roughness_environment);
}

TEST(cpu_material_layers, diffuse_roughness_textures)
{
    run(material_layer_cases::diffuse_roughness_textures);
}

TEST(cpu_material_layers, diffuse_transmission)
{
    run(material_layer_cases::diffuse_transmission);
}

TEST(cpu_material_layers, diffuse_transmission_keeps_energy)
{
    run(material_layer_cases::diffuse_transmission_keeps_energy);
}

TEST(cpu_material_layers, diffuse_transmission_normals)
{
    run(material_layer_cases::diffuse_transmission_normals);
}

TEST(cpu_material_layers, diffuse_transmission_volume)
{
    run(material_layer_cases::diffuse_transmission_volume);
}

TEST(cpu_material_layers, diffuse_transmission_textures)
{
    run(material_layer_cases::diffuse_transmission_textures);
}

TEST(cpu_material_layers, sheen)
{
    run(material_layer_cases::sheen);
}

TEST(cpu_material_layers, sheen_over_transmission)
{
    run(material_layer_cases::sheen_over_transmission);
}

TEST(cpu_material_layers, sheen_textures)
{
    run(material_layer_cases::sheen_textures);
}

TEST(cpu_material_layers, sheen_occluded)
{
    run(material_layer_cases::sheen_occluded);
}

TEST(cpu_material_layers, sheen_keeps_white)
{
    run(material_layer_cases::sheen_keeps_white);
}

TEST(cpu_material_layers, layers_on_points_and_lines)
{
    run(material_layer_cases::layers_on_points_and_lines);
}

TEST(cpu_material_layers, layers_over_volume)
{
    run(material_layer_cases::layers_over_volume);
}

TEST(cpu_material_layers, film_and_anisotropy_under_a_point_light)
{
    run(material_layer_cases::film_and_anisotropy_under_a_point_light);
}

TEST(cpu_material_layers, clearcoat_roughness_floor)
{
    run(material_layer_cases::clearcoat_roughness_floor);
}
