#include "src/render/load_mesh.h"
#include "src/render/mesh.h"
#include "src/render/mesh_prep.h"
#include "src/render/mesh_bake.h"
#include "src/import/context.h"
#include "src/import/import.h"
#include "src/import/registry.h"
#include "src/math/linalg.h"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

bool load_render_mesh(const std::string &path, const MeshLoadOptions &options, Mesh &mesh)
{
    mesh.clear();

    // Every loader picks its format by extension, so a path without a dot cannot load.
    if (path.find_last_of('.') == std::string::npos)
    {
        return false;
    }

    // Convert allocation, thread and post-processing exceptions into a clean load failure.
    try
    {
        if (importer::find_handler(importer::builtin_handlers(), path) != nullptr)
        {
            importer::ImportResult imported = importer::import_scene(path, importer::ImportOptions{ options.threads });
            importer::print_diagnostics(imported.diagnostics, stderr);
            if (!imported.ok)
            {
                std::fprintf(stderr, "note: '%s': %s\n", path.c_str(), imported.error.c_str());
                mesh.clear();
                return false;
            }
            std::vector<vec3> authored_tangents;
            if (!bake_legacy_mesh(imported.scene, BakeOptions{ options.crease_angle_deg }, mesh, authored_tangents))
            {
                std::fprintf(stderr, "note: '%s' has no triangles to draw\n", path.c_str());
                mesh.clear();
                return false;
            }
            imported.scene = scene::Scene{}; // free the scene before the preparation passes
            if (!prepare_mesh(mesh, options.ao, options.threads, &authored_tangents))
            {
                mesh.clear();
                return false;
            }
            return true;
        }

        if (!mesh.load_assimp(path, options.threads, options.crease_angle_deg))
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
