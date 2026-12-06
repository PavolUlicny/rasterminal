#pragma once

#include "src/render/mesh.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <memory>

// The Mesh material a primitive is drawn with and whether any of its slots samples UV set 1.
struct PrimitiveMaterial
{
    uint32_t index = 0; // index into Mesh::materials
    bool uses_uv1 = false;
};

// Builds Mesh materials and textures from the scene on first use. Each distinct scene
// material and resolved UV-set combination becomes one Mesh material, index 1 onward; index
// 0 is the caller's default and is left alone. The first texture made from an 8-bit image
// takes its pixels: a large model's textures are gigabytes, and the scene is freed after
// the bake.
class MaterialBaker
{
  public:
    MaterialBaker(scene::Scene &scene, Mesh &mesh);
    ~MaterialBaker();
    MaterialBaker(const MaterialBaker &) = delete;
    MaterialBaker(MaterialBaker &&) = delete;
    MaterialBaker &operator=(const MaterialBaker &) = delete;
    MaterialBaker &operator=(MaterialBaker &&) = delete;

    [[nodiscard]] PrimitiveMaterial material_for(const scene::Primitive &primitive);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
