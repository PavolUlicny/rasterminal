#pragma once

#include "src/render/mesh.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// Area-weighted normals, splitting vertices across hard edges and bowties. `weld` groups
// distinct vertices that share a position, such as OBJ UV seams. When present, nonzero
// smoothing groups override crease_cos; group zero stays faceted.
void compute_normals(
    Mesh &mesh,
    float crease_cos,
    const std::vector<uint32_t> *weld = nullptr,
    size_t n_groups = 0,
    const std::vector<uint32_t> *smooth_groups = nullptr
);

// Per-vertex tangents for normal mapping.
void compute_tangents(Mesh &mesh);

// Curvature-based per-vertex ambient occlusion.
void compute_ao(Mesh &mesh, int n_threads = 1);

// meshoptimizer vertex-cache ordering that keeps each triangle with its material.
void optimize_vertex_cache(Mesh &mesh, int n_threads = 1);

// The passes every loaded mesh goes through before rendering: rejects non-finite positions
// and UVs, sets the gate flags, drops all-opaque vertex alpha, then computes tangents, AO
// when `ao` is set, vertex-cache order and the opaque/blend partition. False when the mesh
// holds non-finite data; the caller then discards it.
[[nodiscard]] bool prepare_mesh(Mesh &mesh, bool ao, int n_threads);
