#include "src/import/formats/assimp_x3d_scan.h"

#include "src/import/formats/assimp_scan.h"
#include "src/platform/path.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iosfwd>
#include <iterator>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pugixml.hpp"

namespace importer::assimp
{
    namespace
    {
        // X3D's geometry nodes as Assimp's importer reads them: whether it builds a mesh only when
        // the node has a Coordinate child, whether the type has a solid field, and that field's
        // default. Lines, points and the 2D nodes drawn as curves have no solid field; a scene
        // material still needs a sidedness for them.
        struct X3dGeometry
        {
            std::string_view name;
            bool coordinate_child;
            bool solid_field;
            bool solid;
        };

        constexpr std::array<X3dGeometry, 24> kX3dGeometries = { {
            { "Arc2D", false, false, false },
            { "ArcClose2D", false, true, false },
            { "Box", false, true, true },
            { "Circle2D", false, false, false },
            { "Cone", false, true, true },
            { "Cylinder", false, true, true },
            { "Disk2D", false, true, false },
            { "ElevationGrid", false, true, true },
            { "Extrusion", false, true, true },
            { "IndexedFaceSet", true, true, true },
            { "IndexedLineSet", true, false, true },
            { "IndexedTriangleFanSet", true, true, true },
            { "IndexedTriangleSet", true, true, true },
            { "IndexedTriangleStripSet", true, true, true },
            { "LineSet", true, false, true },
            { "PointSet", true, false, true },
            { "Polyline2D", false, false, false },
            { "Polypoint2D", false, false, false },
            { "Rectangle2D", false, true, false },
            { "Sphere", false, true, true },
            { "TriangleFanSet", true, true, true },
            { "TriangleSet", true, true, true },
            { "TriangleSet2D", false, true, false },
            { "TriangleStripSet", true, true, true },
        } };

        const X3dGeometry *x3d_geometry(std::string_view name)
        {
            // An index, since std::array's iterator is a pointer only in some standard libraries.
            const auto index = static_cast<size_t>(std::distance(
                kX3dGeometries.begin(), std::find_if(
                                            kX3dGeometries.begin(), kX3dGeometries.end(),
                                            [name](const X3dGeometry &type) { return type.name == name; }
                                        )
            ));
            return index < kX3dGeometries.size() ? &kX3dGeometries.at(index) : nullptr;
        }

        // An SFBool attribute. The XML encoding writes "true" or "false"; this reads the first
        // character as pugixml's as_bool does, so "TRUE" and "1" pass too.
        bool x3d_bool(std::string_view value)
        {
            if (value.empty())
            {
                return false;
            }
            const char first = value.front();
            return first == '1' || first == 't' || first == 'T' || first == 'y' || first == 'Y';
        }
    } // namespace

    X3dLights x3d_light_fields(const std::string &path)
    {
        X3dLights out;
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        if (!in)
        {
            return out;
        }
        std::string tag;
        while (next_xml_tag(in, tag) == 1)
        {
            if (!opens_element(tag, "PointLight") && !opens_element(tag, "SpotLight") &&
                !opens_element(tag, "DirectionalLight"))
            {
                continue;
            }
            // The start tag parses on its own once closed; pugixml resolves its entities.
            if (tag[tag.size() - 2] != '/')
            {
                tag.insert(tag.size() - 1, "/");
            }
            pugi::xml_document document;
            if (!document.load_buffer(tag.data(), tag.size()))
            {
                continue;
            }
            const pugi::xml_node light = document.first_child();
            // A USE instance repeats the DEF'd light, fields and all.
            if (light.attribute("USE"))
            {
                continue;
            }
            X3dLightFields fields;
            if (const pugi::xml_attribute radius = light.attribute("radius"))
            {
                fields.radius = radius.as_string();
            }
            if (const pugi::xml_attribute shadows = light.attribute("shadows"))
            {
                fields.shadows = std::string_view(shadows.as_string()) == "true";
            }
            const std::string def = light.attribute("DEF").as_string();
            if (def.empty())
            {
                out.unnamed_authored = out.unnamed_authored || fields.radius || fields.shadows;
                continue;
            }
            out.named.emplace(def, fields);
        }
        return out;
    }

    std::optional<std::vector<std::array<double, 2>>> x3d_texture_centers(const std::string &path)
    {
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        if (!in)
        {
            return std::nullopt;
        }
        std::vector<std::array<double, 2>> centers;
        std::string tag;
        int result = 0;
        while ((result = next_xml_tag(in, tag)) == 1)
        {
            if (!opens_element(tag, "TextureTransform"))
            {
                continue;
            }
            if (tag[tag.size() - 2] != '/')
            {
                tag.insert(tag.size() - 1, "/");
            }
            pugi::xml_document document;
            if (!document.load_buffer(tag.data(), tag.size()))
            {
                return std::nullopt;
            }
            const pugi::xml_node transform = document.first_child();
            if (transform.attribute("USE"))
            {
                continue;
            }
            std::array<double, 2> center = { 0.0, 0.0 };
            if (const pugi::xml_attribute field = transform.attribute("center"))
            {
                // Assimp splits the field at spaces and fails the file unless it finds two.
                std::istringstream text(field.as_string());
                std::string component;
                size_t count = 0;
                while (text >> component)
                {
                    const std::optional<double> value = xml_number(component);
                    if (!value || count == 2)
                    {
                        return std::nullopt;
                    }
                    center.at(count++) = *value;
                }
                if (count != 2)
                {
                    return std::nullopt;
                }
            }
            if (centers.empty() || centers.front() != center)
            {
                centers.push_back(center);
            }
            if (centers.size() == 2)
            {
                return centers;
            }
        }
        if (result < 0)
        {
            return std::nullopt;
        }
        return centers;
    }

    X3dGeometries x3d_geometries(const std::string &path)
    {
        X3dGeometries out;
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        if (!in)
        {
            return out;
        }
        // USE repeats the node a DEF names, solid field included.
        std::map<std::string, std::optional<X3dMesh>> geometry_defs;
        std::map<std::string, std::optional<X3dMesh>> shape_defs;
        std::vector<std::string> open;
        bool complete = true;

        bool shape_open = false;
        size_t shape_depth = 0;
        std::string shape_def;
        std::optional<X3dMesh> shape_mesh;
        size_t shape_mesh_index = 0;
        bool shape_appearance = false;

        bool geometry_open = false;
        size_t geometry_depth = 0;
        const X3dGeometry *geometry = nullptr;
        std::string geometry_name;
        std::string geometry_def;
        X3dMesh geometry_mesh;
        bool geometry_coordinate = false;

        const auto add_mesh = [&](const X3dMesh &mesh)
        {
            out.meshes.push_back(mesh);
            if (shape_open)
            {
                shape_mesh = mesh;
                shape_mesh_index = out.meshes.size() - 1;
            }
        };
        const auto finish_geometry = [&]
        {
            std::optional<X3dMesh> mesh;
            if (!geometry->coordinate_child || geometry_coordinate)
            {
                mesh = geometry_mesh;
                add_mesh(*mesh);
            }
            if (!geometry_def.empty())
            {
                geometry_defs[geometry_def] = mesh;
            }
            geometry_open = false;
        };

        int result = 0;
        std::string tag;
        while ((result = next_xml_tag(in, tag)) == 1)
        {
            out.scanned = true;
            std::string_view name;
            bool closing = false;
            bool empty = false;
            if (!xml_tag(tag, name, closing, empty))
            {
                complete = false;
                break;
            }
            if (closing)
            {
                if (open.empty() || std::string_view(open.back()) != name)
                {
                    complete = false;
                    if (!open.empty())
                    {
                        open.pop_back();
                    }
                    continue;
                }
                if (geometry_open && name == geometry_name && open.size() == geometry_depth)
                {
                    finish_geometry();
                }
                else if (shape_open && name == "Shape" && open.size() == shape_depth)
                {
                    shape_open = false;
                    if (shape_mesh)
                    {
                        shape_mesh->appearance = shape_appearance;
                        out.meshes[shape_mesh_index].appearance = shape_appearance;
                    }
                    if (!shape_def.empty())
                    {
                        shape_defs[shape_def] = shape_mesh;
                    }
                }
                open.pop_back();
                continue;
            }

            const std::optional<std::string> use = xml_attribute(tag, "USE");
            const std::optional<std::string> def = xml_attribute(tag, "DEF");
            // Assimp rebuilds the shapes of a USE'd grouping node, and skips or reorders the
            // children of the others, none of which this document-order scan can follow.
            static constexpr std::array<std::string_view, 3> kFollowed = { "Group", "StaticGroup", "Transform" };
            static constexpr std::array<std::string_view, 22> kUnfollowed = {
                "Anchor",        "Billboard",      "CADAssembly", "CADFace",     "CADLayer",     "CADPart",
                "Collision",     "EspduTransform", "GeoLOD",      "GeoLocation", "GeoTransform", "HAnimHumanoid",
                "HAnimJoint",    "HAnimSegment",   "HAnimSite",   "Inline",      "LOD",          "LayoutGroup",
                "PickableGroup", "ScreenGroup",    "Switch",      "Viewport",
            };
            if ((use && std::find(kFollowed.begin(), kFollowed.end(), name) != kFollowed.end()) ||
                std::find(kUnfollowed.begin(), kUnfollowed.end(), name) != kUnfollowed.end())
            {
                complete = false;
            }
            if (name == "Shape")
            {
                // Assimp rejects a DEF beside a USE, and children of a USE node.
                if (shape_open)
                {
                    complete = false;
                }
                else if (use)
                {
                    const auto found = shape_defs.find(*use);
                    if (found == shape_defs.end())
                    {
                        complete = false;
                    }
                    else if (found->second)
                    {
                        out.meshes.push_back(*found->second);
                    }
                }
                else if (!empty)
                {
                    shape_open = true;
                    shape_depth = open.size() + 1;
                    shape_def = def.value_or(std::string());
                    shape_mesh.reset();
                    shape_appearance = false;
                }
                else if (def)
                {
                    // A Shape with no geometry builds no mesh, and a USE of it none either.
                    shape_defs[*def] = std::nullopt;
                }
            }
            else if (const X3dGeometry *const type = x3d_geometry(name))
            {
                X3dMesh read{ type->solid, std::string(type->name) };
                if (type->solid_field)
                {
                    if (const std::optional<std::string> value = xml_attribute(tag, "solid"))
                    {
                        read.solid = x3d_bool(*value);
                    }
                }
                if (name == "Cone")
                {
                    read.top_cap = false;
                }
                else if (const std::optional<std::string> top = xml_attribute(tag, "top"); top && name == "Cylinder")
                {
                    read.top_cap = x3d_bool(*top);
                }
                out.non_solid_authored = out.non_solid_authored || (type->solid_field && !read.solid);
                // Assimp reads geometry only as a direct child of a Shape. A node it repeats
                // through a grouping node is not in the mesh order this scan builds.
                if (!shape_open || geometry_open || open.size() != shape_depth)
                {
                    complete = false;
                }
                else if (use)
                {
                    const auto found = geometry_defs.find(*use);
                    if (found == geometry_defs.end())
                    {
                        complete = false;
                    }
                    else if (found->second)
                    {
                        add_mesh(*found->second);
                    }
                }
                else if (empty)
                {
                    // Without a Coordinate child a composed geometry node builds no mesh.
                    std::optional<X3dMesh> mesh;
                    if (!type->coordinate_child)
                    {
                        mesh = read;
                        add_mesh(*mesh);
                    }
                    if (def)
                    {
                        geometry_defs[*def] = mesh;
                    }
                }
                else
                {
                    geometry_open = true;
                    geometry_depth = open.size() + 1;
                    geometry = type;
                    geometry_name = std::string(name);
                    geometry_def = def.value_or(std::string());
                    geometry_mesh = read;
                    geometry_coordinate = false;
                }
            }
            else if (shape_open && name == "Appearance" && open.size() == shape_depth)
            {
                shape_appearance = true;
            }
            else if (geometry_open && name == "Coordinate" && open.size() == geometry_depth)
            {
                geometry_coordinate = true;
            }
            if (!empty)
            {
                open.emplace_back(name);
            }
        }
        if (result < 0 || !open.empty() || shape_open || geometry_open)
        {
            complete = false;
        }
        if (!complete)
        {
            out.meshes.clear();
        }
        return out;
    }
} // namespace importer::assimp
