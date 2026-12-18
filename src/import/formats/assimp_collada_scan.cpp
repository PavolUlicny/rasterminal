#include "src/import/formats/assimp_collada_scan.h"

#include "src/import/formats/assimp_scan.h"
#include "src/platform/path.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <ios>
#include <iosfwd>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pugixml.hpp"

namespace importer::assimp
{
    ColladaAsset collada_declared_asset(const std::string &path)
    {
        ColladaAsset out;
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        if (!in)
        {
            return out;
        }
        // <asset> is the first child of <COLLADA>, so it lies near the start of the file.
        std::string head(size_t{ 1 } << 20U, '\0');
        in.read(head.data(), static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<size_t>(in.gcount()));

        // Assimp reads the <asset> children of the document element, which must be <COLLADA>.
        std::istringstream markup(head);
        std::string tag;
        if (next_xml_tag(markup, tag) != 1 || !opens_element(tag, "COLLADA") || tag[tag.size() - 2] == '/')
        {
            return out;
        }
        size_t depth = 1;
        size_t open = std::string::npos;
        size_t close = std::string::npos;
        while (close == std::string::npos)
        {
            if (next_xml_tag(markup, tag) != 1)
            {
                return out;
            }
            const auto end = static_cast<size_t>(markup.tellg());
            if (tag[1] == '/')
            {
                if (--depth == 0)
                {
                    return out;
                }
                if (depth == 1 && open != std::string::npos)
                {
                    close = end;
                }
                continue;
            }
            const bool empty = tag[tag.size() - 2] == '/';
            if (depth == 1 && opens_element(tag, "asset"))
            {
                open = end - tag.size();
                if (empty)
                {
                    close = end;
                }
            }
            if (!empty)
            {
                depth++;
            }
        }

        // The element parses on its own; pugixml resolves entities, CDATA and comments in it.
        pugi::xml_document document;
        const std::string_view element(head.data() + open, close - open);
        if (!document.load_buffer(element.data(), element.size()))
        {
            return out;
        }
        const pugi::xml_node asset = document.child("asset");
        if (!asset)
        {
            return out;
        }
        out.read = true;
        const pugi::xml_attribute meter = asset.child("unit").attribute("meter");
        if (meter)
        {
            const std::string text = meter.as_string();
            char *end = nullptr;
            errno = 0;
            const double value = std::strtod(text.c_str(), &end);
            if (errno == 0 && end != text.c_str() && *end == '\0' && std::isfinite(value) && value > 0.0)
            {
                out.meters_per_unit = value;
            }
        }
        std::string up = asset.child("up_axis").text().as_string();
        up.erase(0, up.find_first_not_of(" \t\r\n"));
        up.erase(up.find_last_not_of(" \t\r\n") + 1);
        // Assimp reads any other value as Y up, and so does the scene.
        if (up == "X_UP")
        {
            out.up = 'x';
        }
        else if (up == "Z_UP")
        {
            out.up = 'z';
        }
        return out;
    }

    namespace
    {
        // A camera library, node subtree, effect or material is small; a larger element is
        // skipped and what it holds keeps Assimp's reading.
        constexpr size_t kColladaElementLimit = size_t{ 1 } << 20U;

        // The optics of one <camera>, or nothing when technique_common states neither
        // projection. A value the element does not hold, such as a <param> reference, stays
        // empty.
        std::optional<ColladaCamera> read_collada_optics(const pugi::xml_node &camera)
        {
            const pugi::xml_node common = camera.child("optics").child("technique_common");
            for (const pugi::xml_node &projection : common.children())
            {
                const std::string_view name = projection.name();
                if (name != "perspective" && name != "orthographic")
                {
                    continue;
                }
                ColladaCamera out;
                out.orthographic = name == "orthographic";
                const auto field = [&projection](const char *element)
                {
                    const pugi::xml_node value = projection.child(element);
                    return value ? xml_number(value.text().as_string()) : std::nullopt;
                };
                out.xfov = field("xfov");
                out.yfov = field("yfov");
                out.xmag = field("xmag");
                out.ymag = field("ymag");
                out.aspect_ratio = field("aspect_ratio");
                out.znear = field("znear");
                out.zfar = field("zfar");
                return out;
            }
            return std::nullopt;
        }

        // Records under `name` the one value a node gives, or nullopt when the node gives several
        // or another node of that name gives a different one.
        void record_collada_node_value(
            std::map<std::string, std::optional<std::string>> &values,
            const std::string &name,
            const std::optional<std::string> &value,
            bool distinct
        )
        {
            if (name.empty() || !value)
            {
                return;
            }
            const auto found = values.find(name);
            if (found == values.end())
            {
                values.emplace(name, distinct ? std::optional<std::string>{} : value);
            }
            else if (distinct || !found->second || *found->second != *value)
            {
                found->second = std::nullopt;
            }
        }

        // The id a local URL ("#id") names, without the fragment mark and any sub-address.
        std::optional<std::string> collada_local_id(std::string url)
        {
            if (url.empty() || url.front() != '#')
            {
                return std::nullopt;
            }
            url.erase(0, 1);
            if (const size_t cut = url.find_first_of("/?"); cut != std::string::npos)
            {
                url.erase(cut);
            }
            return url;
        }

        // Records the camera and the light each node in the subtree instances and the skeleton
        // root its controllers name, by the name Assimp gives the node. A node that names
        // different ones makes its name ambiguous (nullopt), and so does a controller instance
        // that names no root.
        void collect_collada_nodes(
            const pugi::xml_node &root,
            std::map<std::string, std::optional<std::string>> &instanced_cameras,
            std::map<std::string, std::optional<std::string>> &instanced_lights,
            std::map<std::string, std::optional<std::string>> &skeletons
        )
        {
            std::vector<pugi::xml_node> pending{ root };
            while (!pending.empty())
            {
                const pugi::xml_node element = pending.back();
                pending.pop_back();
                if (std::string_view(element.name()) == "node")
                {
                    std::string name = element.attribute("id").as_string();
                    if (name.empty())
                    {
                        name = element.attribute("sid").as_string();
                    }
                    // The node's one value among `urls`, and whether it gives several.
                    const auto single = [](const std::vector<std::string> &urls)
                    {
                        std::optional<std::string> value;
                        bool distinct = false;
                        for (const std::string &url : urls)
                        {
                            const std::optional<std::string> id = collada_local_id(url);
                            distinct = distinct || (id && value && *value != *id);
                            value = id ? id : value;
                        }
                        return std::make_pair(value, distinct);
                    };
                    const auto urls = [&element](const char *instance_name)
                    {
                        std::vector<std::string> values;
                        std::ranges::transform(
                            element.children(instance_name), std::back_inserter(values),
                            [](const pugi::xml_node &instance)
                            { return std::string(instance.attribute("url").as_string()); }
                        );
                        return values;
                    };
                    std::vector<std::string> roots;
                    bool controller = false;
                    bool unstated = false;
                    for (const pugi::xml_node &instance : element.children("instance_controller"))
                    {
                        controller = true;
                        unstated = unstated || !instance.child("skeleton");
                        for (const pugi::xml_node &skeleton : instance.children("skeleton"))
                        {
                            std::string url = skeleton.text().as_string();
                            url.erase(0, url.find_first_not_of(" \t\r\n"));
                            url.erase(url.find_last_not_of(" \t\r\n") + 1);
                            unstated = unstated || !collada_local_id(url);
                            roots.push_back(std::move(url));
                        }
                    }
                    const auto [camera, distinct_cameras] = single(urls("instance_camera"));
                    record_collada_node_value(instanced_cameras, name, camera, distinct_cameras);
                    const auto [light, distinct_lights] = single(urls("instance_light"));
                    record_collada_node_value(instanced_lights, name, light, distinct_lights);
                    if (controller && !name.empty())
                    {
                        const auto [skeleton, distinct_roots] = single(roots);
                        const std::optional<std::string> stated_root =
                            unstated || distinct_roots ? std::nullopt : skeleton;
                        const auto [found, added] = skeletons.emplace(name, stated_root);
                        if (!added && found->second != stated_root)
                        {
                            found->second = std::nullopt;
                        }
                    }
                }
                const auto children = element.children();
                std::ranges::copy(children, std::back_inserter(pending));
            }
        }

        // The falloff_exponent of a spot light that states none of the FCOLLADA and OpenCOLLADA
        // outer angles, which Assimp reads anywhere in the light; 0 when it states none, as
        // Collada defaults. Empty for other lights and an exponent that is not a number.
        std::optional<double> hard_spot_exponent(const pugi::xml_node &light)
        {
            static constexpr std::array<std::string_view, 4> kOuterAngles = {
                "outer_cone",
                "penumbra_angle",
                "falloff",
                "decay_falloff",
            };
            bool spot = false;
            std::optional<double> exponent = 0.0;
            std::vector<pugi::xml_node> pending{ light };
            while (!pending.empty())
            {
                const pugi::xml_node element = pending.back();
                pending.pop_back();
                const std::string_view name = element.name();
                if (std::ranges::find(kOuterAngles, name) != kOuterAngles.end())
                {
                    return std::nullopt;
                }
                spot = spot || name == "spot";
                if (name == "falloff_exponent")
                {
                    exponent = xml_number(element.text().as_string());
                }
                std::ranges::copy(element.children(), std::back_inserter(pending));
            }
            return spot ? exponent : std::nullopt;
        }
    } // namespace

    ColladaNodes collada_nodes(const std::string &path)
    {
        ColladaNodes out;
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        if (!in)
        {
            return out;
        }

        std::map<std::string, ColladaCamera> library;                // camera id to optics
        std::map<std::string, double> hard_spots;                    // light id to falloff_exponent
        std::map<std::string, std::optional<std::string>> nodes;     // node name to camera id
        std::map<std::string, std::optional<std::string>> lights;    // node name to light id
        std::map<std::string, std::optional<std::string>> skeletons; // node name to skeleton root
        // Assimp reads nodes from <library_visual_scenes> and <library_nodes> only. Both are
        // captured wherever they appear, since a camera library may come after the nodes.
        std::vector<size_t> node_libraries; // open depth of each library being walked
        size_t depth = 0;
        std::string tag;
        while (next_xml_tag(in, tag) == 1)
        {
            if (tag[1] == '/')
            {
                depth = depth > 0 ? depth - 1 : 0;
                while (!node_libraries.empty() && node_libraries.back() > depth)
                {
                    node_libraries.pop_back();
                }
                continue;
            }
            const bool empty = tag[tag.size() - 2] == '/';
            const bool camera_library = opens_element(tag, "library_cameras");
            const bool light_library = opens_element(tag, "library_lights");
            const bool node = !node_libraries.empty() && opens_element(tag, "node");
            if (camera_library || light_library || node)
            {
                // The element parses on its own; a node brings its nested nodes with it.
                std::string element;
                pugi::xml_document document;
                if (capture_element(in, tag, kColladaElementLimit, element) &&
                    document.load_buffer(element.data(), element.size()))
                {
                    if (camera_library)
                    {
                        for (const pugi::xml_node &camera : document.first_child().children("camera"))
                        {
                            const std::string id = camera.attribute("id").as_string();
                            const std::optional<ColladaCamera> optics = read_collada_optics(camera);
                            if (!id.empty() && optics)
                            {
                                library[id] = *optics;
                            }
                        }
                    }
                    else if (light_library)
                    {
                        for (const pugi::xml_node &light : document.first_child().children("light"))
                        {
                            const std::string id = light.attribute("id").as_string();
                            const std::optional<double> exponent = hard_spot_exponent(light);
                            if (!id.empty() && exponent)
                            {
                                hard_spots[id] = *exponent;
                            }
                        }
                    }
                    else
                    {
                        collect_collada_nodes(document.first_child(), nodes, lights, skeletons);
                    }
                }
                continue;
            }
            if (!empty)
            {
                if (opens_element(tag, "library_visual_scenes") || opens_element(tag, "library_nodes"))
                {
                    node_libraries.push_back(depth + 1);
                }
                depth++;
            }
        }

        for (const auto &[name, camera_id] : nodes)
        {
            if (!camera_id)
            {
                continue;
            }
            const auto found = library.find(*camera_id);
            if (found != library.end())
            {
                out.cameras.emplace(name, found->second);
            }
        }
        for (const auto &[name, light_id] : lights)
        {
            const auto found = light_id ? hard_spots.find(*light_id) : hard_spots.end();
            if (found != hard_spots.end())
            {
                out.hard_spots.emplace(name, found->second);
            }
        }
        out.skeletons = std::move(skeletons);
        return out;
    }

    namespace
    {
        // The fields an effect states, walked in the pre-order Assimp reads profile_COMMON in.
        // The numbers of a Collada color or float, reading a decimal comma as a point. A
        // comma decides only where the text holds no point, so "0,5" is 0.5.
        std::vector<std::optional<double>> collada_numbers(std::string text, bool &decimal_comma)
        {
            if (text.find(',') != std::string::npos && text.find('.') == std::string::npos)
            {
                std::ranges::replace(text, ',', '.');
                decimal_comma = true;
            }
            std::vector<std::optional<double>> values;
            std::istringstream words(text);
            std::string word;
            while (words >> word)
            {
                values.push_back(xml_number(word));
            }
            return values;
        }

        ColladaEffect read_collada_effect(const pugi::xml_node &effect, bool &decimal_comma)
        {
            static constexpr std::array<std::string_view, 10> kFields = {
                "emission",    "ambient",   "diffuse",      "specular",     "reflective",
                "transparent", "shininess", "reflectivity", "transparency", "index_of_refraction",
            };
            ColladaEffect out;
            std::vector<pugi::xml_node> pending{ effect.child("profile_COMMON") };
            while (!pending.empty())
            {
                const pugi::xml_node element = pending.back();
                pending.pop_back();
                const std::string_view name = element.name();
                if (std::ranges::find(kFields, name) != kFields.end() &&
                    (element.child("color") || element.child("texture") || element.child("float")))
                {
                    out.fields.emplace(name);
                }
                const auto children = element.children();
                std::ranges::copy(children, std::back_inserter(pending));
            }

            pugi::xml_node shading;
            for (const pugi::xml_node &child : effect.child("profile_COMMON").child("technique").children())
            {
                const std::string_view name = child.name();
                if (name == "constant" || name == "lambert" || name == "phong" || name == "blinn")
                {
                    shading = child;
                }
            }
            if (const pugi::xml_node transparent = shading.child("transparent"))
            {
                if (const pugi::xml_attribute opaque = transparent.attribute("opaque"))
                {
                    out.opaque = opaque.as_string();
                }
                if (transparent.child("texture"))
                {
                    out.transparent_texture = true;
                }
                else if (const pugi::xml_node color = transparent.child("color"))
                {
                    const std::vector<std::optional<double>> values =
                        collada_numbers(color.text().as_string(), decimal_comma);
                    std::array<double, 4> rgba = { 0.0, 0.0, 0.0, 1.0 };
                    bool numbers = values.size() == 3 || values.size() == 4;
                    for (size_t i = 0; numbers && i < values.size(); i++)
                    {
                        numbers = values[i].has_value();
                        rgba.at(i) = values[i].value_or(0.0);
                    }
                    out.transparent = numbers ? std::optional(rgba) : std::nullopt;
                }
            }
            if (const pugi::xml_node value = shading.child("transparency").child("float"))
            {
                const std::vector<std::optional<double>> values =
                    collada_numbers(value.text().as_string(), decimal_comma);
                out.transparency = values.size() == 1 ? values[0] : std::nullopt;
            }
            return out;
        }
    } // namespace

    ColladaMaterials collada_materials(const std::string &path)
    {
        ColladaMaterials out;
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        if (!in)
        {
            return out;
        }
        size_t stated_transparent = 0;                                // effects whose <transparency> is below 0.01
        size_t stated_opaque = 0;                                     // above 0.99, or RGB_ZERO
        std::map<std::string, ColladaEffect> effects;                 // effect id to its fields
        std::map<std::string, std::optional<std::string>> instancing; // material name to effect id
        std::string tag;
        while (next_xml_tag(in, tag) == 1)
        {
            const bool effect = opens_element(tag, "effect");
            if (!effect && !opens_element(tag, "material"))
            {
                continue;
            }
            std::string element;
            pugi::xml_document document;
            if (!capture_element(in, tag, kColladaElementLimit, element) ||
                !document.load_buffer(element.data(), element.size()))
            {
                continue;
            }
            const pugi::xml_node node = document.first_child();
            if (effect)
            {
                ColladaEffect read = read_collada_effect(node, out.decimal_comma);
                if (read.opaque == "RGB_ZERO")
                {
                    stated_opaque++;
                }
                else if (read.fields.contains("transparency") && read.transparency)
                {
                    stated_transparent += *read.transparency < 0.01 ? 1U : 0U;
                    stated_opaque += *read.transparency > 0.99 ? 1U : 0U;
                }
                effects[node.attribute("id").as_string()] = std::move(read);
                continue;
            }
            std::string name = node.attribute("name").as_string();
            if (name.empty())
            {
                name = node.attribute("id").as_string();
            }
            std::string url = node.child("instance_effect").attribute("url").as_string();
            if (!url.empty() && url.front() == '#')
            {
                url.erase(0, 1);
            }
            // A second material of the same name makes the name ambiguous.
            const auto [found, inserted] = instancing.emplace(name, url);
            if (!inserted)
            {
                found->second = std::nullopt;
            }
        }
        for (const auto &[name, effect] : instancing)
        {
            if (!effect)
            {
                continue;
            }
            const auto found = effects.find(*effect);
            if (found != effects.end())
            {
                out.materials.emplace(name, found->second);
            }
        }
        out.inverted_transparency = stated_transparent > stated_opaque;
        return out;
    }
} // namespace importer::assimp
