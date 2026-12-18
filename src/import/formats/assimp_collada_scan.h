#pragma once

#include <array>
#include <map>
#include <optional>
#include <set>
#include <string>

namespace importer::assimp
{
    // What a Collada file declares in its <asset> block: the unit in meters (0 when the file
    // states none) and the up axis 'x', 'y' or 'z' (Collada defaults to Y up). `read` is false
    // when the block could not be found in the file's first megabyte as UTF-8 text (UTF-16
    // files, archives); the importer then leaves Assimp's own unit and axis conversion on.
    struct ColladaAsset
    {
        bool read = false;
        double meters_per_unit = 0.0;
        char up = 'y';
    };

    [[nodiscard]] ColladaAsset collada_declared_asset(const std::string &path);

    // A Collada camera's optics, from <optics><technique_common>. Angles are in degrees, as
    // Collada states them, and xmag and ymag are the half extents it calls magnifications. An
    // entry is empty when the element is absent or does not hold a single number.
    struct ColladaCamera
    {
        bool orthographic = false;
        std::optional<double> xfov;
        std::optional<double> yfov;
        std::optional<double> xmag;
        std::optional<double> ymag;
        std::optional<double> aspect_ratio;
        std::optional<double> znear;
        std::optional<double> zfar;
    };

    // What a Collada file's nodes instance that Assimp drops, keyed by the name Assimp gives
    // the instancing node: its id, else its sid (Assimp ignores the node `name`). Nodes with
    // neither are left out, and so is a name that instances several values or that two nodes
    // give different values. Empty when the file cannot be read.
    struct ColladaNodes
    {
        std::map<std::string, ColladaCamera> cameras; // the optics of the camera it instances
        // Nodes whose spot lights state no outer cone, with their falloff_exponent. Collada ends
        // the light at falloff_angle, where Assimp adds a cone it guesses from the exponent.
        std::map<std::string, double> hard_spots;
        // The node its <instance_controller> elements name as <skeleton>, by its id, which
        // Assimp gives the node as its name. nullopt when an instance names none or the roots
        // its instances name differ, which the scene's one root per skin cannot hold.
        std::map<std::string, std::optional<std::string>> skeletons;
    };

    [[nodiscard]] ColladaNodes collada_nodes(const std::string &path);

    // What a Collada material's effect states in its profile_COMMON.
    struct ColladaEffect
    {
        // The shading fields it states, as element names ("ambient", "shininess"): a color,
        // texture or float. Assimp fills a field the effect leaves out with its own default
        // (ambient 0.1, specular 0.4, shininess 10), which a file can also state.
        std::set<std::string> fields;
        // <transparent> and <transparency> of the shading element. The color is Assimp's
        // (0, 0, 0, 1) when absent; nullopt when the value is not a number. A texture in
        // <transparent> gives its color per texel and leaves the color unused.
        std::string opaque = "A_ONE";
        std::optional<std::array<double, 4>> transparent = std::array<double, 4>{ 0.0, 0.0, 0.0, 1.0 };
        bool transparent_texture = false;
        std::optional<double> transparency = 1.0;
    };

    // A Collada file's materials, keyed by the name Assimp gives each: its name, else its id. A
    // name two materials share is left out, and so is a material whose effect is not found.
    struct ColladaMaterials
    {
        std::map<std::string, ColladaEffect> materials;
        // More effects state a <transparency> below 0.01 than above 0.99 (an RGB_ZERO effect
        // counting as above): the file writes opacity where Collada means transparency, as
        // older exporters do. OpenSceneGraph decides the same way.
        bool inverted_transparency = false;
        // A color or float in an effect writes a decimal comma ("0,5"), as exporters running in
        // some locales do. The values read it as a decimal point.
        bool decimal_comma = false;
    };

    // Empty when the file cannot be read.
    [[nodiscard]] ColladaMaterials collada_materials(const std::string &path);
} // namespace importer::assimp
