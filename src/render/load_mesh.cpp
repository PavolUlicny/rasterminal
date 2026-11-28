#include "src/render/load_mesh.h"
#include "src/render/mesh.h"
#include "src/render/mesh_prep.h"
#include "src/math/linalg.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>

bool load_render_mesh(const std::string &path, const MeshLoadOptions &options, Mesh &mesh)
{
    mesh.clear();

    const float crease_cos = std::cos(to_radians(options.crease_angle_deg));

    const size_t ext_pos = path.find_last_of('.');
    if (ext_pos == std::string::npos)
    {
        return false;
    }

    std::string ext = path.substr(ext_pos + 1);
    std::transform(
        ext.begin(), ext.end(), ext.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; }
    );

    // Convert allocation, thread and post-processing exceptions into a clean load failure.
    try
    {
        bool ok = false;
        if (ext == "obj")
        {
            ok = mesh.load_obj(path, options.threads, crease_cos);
        }
        else if (ext == "ply")
        {
            ok = mesh.load_ply(path, crease_cos);
        }
        else if (ext == "stl")
        {
            ok = mesh.load_stl(path, crease_cos);
        }
        else if (ext == "gltf" || ext == "glb")
        {
            ok = mesh.load_gltf(path, options.threads, crease_cos);
        }
        else
        {
            ok = mesh.load_assimp(path, options.threads, options.crease_angle_deg);
        }

        if (!ok)
        {
            mesh.clear();
            return false;
        }

        if (!prepare_mesh(mesh, options.ao, options.threads))
        {
            mesh.clear();
            return false;
        }
        return true;
    }
    catch (const std::exception &e)
    {
        // Preserve the exception detail; main prints the common load-failure summary.
        std::fprintf(stderr, "note: loading '%s' threw an exception: %s\n", path.c_str(), e.what());
        mesh.clear();
        return false;
    }
}
