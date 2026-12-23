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
