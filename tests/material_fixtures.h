#pragma once

#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <string>
#include <utility>

namespace fixtures
{
    // A glTF material with every extension and a texture in every slot of the glTF object model. Slot
    // number s reads texture `texture(s)`.
    template <typename Texture> scene::Material full_material(const Texture &texture)
    {
        uint32_t slot = 0;
        const auto next = [&]
        {
            scene::TextureRef ref;
            ref.texture = texture(slot++);
            return ref;
        };
        scene::Material m;
        m.alpha_mode = scene::AlphaMode::Opaque;
        m.sidedness = scene::Sidedness::Single;
        m.base_color_texture = next();
        m.metallic_roughness_texture = next();
        m.normal_texture = next();
        m.occlusion_texture = next();
        m.emissive_texture = next();
        scene::Clearcoat &clearcoat = m.clearcoat.emplace();
        clearcoat.texture = next();
        clearcoat.roughness_texture = next();
        clearcoat.normal_texture = next();
        scene::Sheen &sheen = m.sheen.emplace();
        sheen.color_texture = next();
        sheen.roughness_texture = next();
        m.transmission.emplace().texture = next();
        m.volume.emplace().thickness_texture = next();
        scene::Specular &specular = m.specular.emplace();
        specular.texture = next();
        specular.color_texture = next();
        scene::Iridescence &iridescence = m.iridescence.emplace();
        iridescence.texture = next();
        iridescence.thickness_texture = next();
        m.anisotropy.emplace().texture = next();
        scene::DiffuseTransmission &diffuse = m.diffuse_transmission.emplace();
        diffuse.texture = next();
        diffuse.color_texture = next();
        return m;
    }

    constexpr uint32_t FULL_MATERIAL_SLOTS = 19;

    inline scene::AnimationChannel pointer_channel(std::string pointer, uint32_t sampler = 0)
    {
        scene::AnimationChannel channel;
        channel.sampler = sampler;
        channel.path = scene::AnimationPath::Pointer;
        channel.pointer = std::move(pointer);
        return channel;
    }
} // namespace fixtures
