#include "src/import/formats/assimp_3mf_scan.h"

#include "src/import/formats/assimp_hierarchy.h"
#include "src/import/formats/assimp_scan.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <iosfwd>
#include <istream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include "pugixml.hpp"

namespace importer::assimp
{
    ThreeMfModel three_mf_model(const std::string &path)
    {
        ThreeMfModel out;
        const auto read_entry = [&path](const std::string &name) { return zip_entry(path, name); };

        // The root model, as Assimp finds it: the package relationship of the 3D model type.
        const std::string relationships = read_entry("_rels/.rels");
        pugi::xml_document document;
        if (!document.load_buffer(relationships.data(), relationships.size()))
        {
            return out;
        }
        const auto relationships_list = document.child("Relationships").children("Relationship");
        const auto found = std::ranges::find_if(
            relationships_list,
            [](const pugi::xml_node &relationship)
            {
                return std::string_view(relationship.attribute("Type").as_string()) ==
                       "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel";
            }
        );
        std::string root = found != relationships_list.end() ? found->attribute("Target").as_string() : "";
        root.erase(0, std::min(root.find_first_not_of('/'), size_t{ 2 }));
        const auto read_part = [&read_entry](const std::string &name)
        {
            std::string part = read_entry(name);
            make_utf8(part);
            return part;
        };
        const std::string model = read_part(root);
        out.hierarchy =
            three_mf_hierarchy(root, [&](const std::string &name) { return name == root ? model : read_part(name); });
        std::istringstream markup(model);
        if (pugi::xml_document element; read_document_element(markup, "model", element))
        {
            if (const pugi::xml_attribute unit = element.first_child().attribute("unit"))
            {
                out.unit = unit.as_string();
            }
        }

        // Assimp parses the displaycolor of a base material and the color of an m:color as
        // seven or nine characters starting with '#'. It reads the element under its usual
        // prefix only.
        bool rgb = false;
        bool zero_alpha = false;
        markup.clear();
        markup.seekg(0);
        std::string tag;
        while (next_xml_tag(markup, tag) == 1)
        {
            std::optional<std::string> color;
            if (opens_element(tag, "base"))
            {
                color = xml_attribute(tag, "displaycolor");
            }
            else if (opens_element(tag, "m:color"))
            {
                color = xml_attribute(tag, "color");
            }
            if (color)
            {
                if (color->size() == 7 && color->front() == '#')
                {
                    rgb = true;
                }
                else if (color->size() == 9 && color->front() == '#' && color->compare(7, 2, "00") == 0)
                {
                    zero_alpha = true;
                }
                continue;
            }
            if (!opens_element(tag, "m:texture2d"))
            {
                continue;
            }
            if (tag[tag.size() - 2] != '/')
            {
                tag.insert(tag.size() - 1, "/");
            }
            pugi::xml_document texture;
            if (!texture.load_buffer(tag.data(), tag.size()))
            {
                continue;
            }
            const pugi::xml_node element = texture.first_child();
            ThreeMfTexture sampling;
            const auto read = [&element](const char *name, std::string &field)
            {
                if (const pugi::xml_attribute attribute = element.attribute(name))
                {
                    field = attribute.as_string();
                }
            };
            read("tilestyleu", sampling.tile_u);
            read("tilestylev", sampling.tile_v);
            read("filter", sampling.filter);
            // Assimp reads the id with atoi and names the texture's material after the number,
            // so "004" is material "4".
            const pugi::xml_attribute id = element.attribute("id");
            if (!id)
            {
                continue;
            }
            errno = 0;
            const long number = std::strtol(id.as_string(), nullptr, 10);
            if (errno != 0 || number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max())
            {
                continue;
            }
            out.textures[std::to_string(number)] = sampling;
        }
        if (zero_alpha)
        {
            out.zero_alpha = rgb ? ThreeMfZeroAlpha::Ambiguous : ThreeMfZeroAlpha::Transparent;
        }
        return out;
    }
} // namespace importer::assimp
