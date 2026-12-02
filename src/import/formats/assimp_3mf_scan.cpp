#include "src/import/formats/assimp_3mf_scan.h"

#include "src/import/formats/assimp_scan.h"

#include <algorithm>
#include <cstddef>
#include <iosfwd>
#include <istream>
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
        const auto found = std::find_if(
            relationships_list.begin(), relationships_list.end(),
            [](const pugi::xml_node &relationship)
            {
                return std::string_view(relationship.attribute("Type").as_string()) ==
                       "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel";
            }
        );
        std::string root = found != relationships_list.end() ? found->attribute("Target").as_string() : "";
        root.erase(0, std::min(root.find_first_not_of('/'), size_t{ 2 }));
        const std::string model = read_entry(root);
        std::istringstream markup(model);
        if (pugi::xml_document element; read_document_element(markup, "model", element))
        {
            if (const pugi::xml_attribute unit = element.first_child().attribute("unit"))
            {
                out.unit = unit.as_string();
            }
        }

        // Assimp parses a "color" or "displaycolor" attribute of seven or nine characters
        // starting with '#'.
        bool rgb = false;
        bool zero_alpha = false;
        for (size_t at = model.find("color"); at != std::string::npos; at = model.find("color", at))
        {
            size_t pos = model.find_first_not_of(" \t\r\n", at + 5);
            at += 5;
            if (pos == std::string::npos || model[pos] != '=')
            {
                continue;
            }
            pos = model.find_first_not_of(" \t\r\n", pos + 1);
            if (pos == std::string::npos || (model[pos] != '"' && model[pos] != '\''))
            {
                continue;
            }
            const size_t end = model.find(model[pos], pos + 1);
            if (end == std::string::npos)
            {
                break;
            }
            const std::string_view value = std::string_view(model).substr(pos + 1, end - pos - 1);
            if (value.size() == 7 && value[0] == '#')
            {
                rgb = true;
            }
            else if (value.size() == 9 && value[0] == '#' && value.substr(7) == "00")
            {
                zero_alpha = true;
            }
        }
        if (zero_alpha)
        {
            out.zero_alpha = rgb ? ThreeMfZeroAlpha::Ambiguous : ThreeMfZeroAlpha::Transparent;
        }

        // Assimp reads the element under its usual prefix only.
        markup.clear();
        markup.seekg(0);
        std::string tag;
        while (next_xml_tag(markup, tag) == 1)
        {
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
            out.textures[element.attribute("id").as_string()] = sampling;
        }
        return out;
    }
} // namespace importer::assimp
