#include "src/import/formats/assimp_amf_scan.h"

#include "src/import/formats/assimp_scan.h"
#include "src/platform/path.h"

#include <filesystem>
#include <fstream>
#include <ios>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>

#include "pugixml.hpp"

namespace importer::assimp
{
    std::optional<std::string> amf_declared_unit(const std::string &path)
    {
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        pugi::xml_document element;
        if (!in || !read_document_element(in, "amf", element))
        {
            return std::nullopt;
        }
        const pugi::xml_attribute unit = element.first_child().attribute("unit");
        return unit ? std::optional<std::string>(unit.as_string()) : std::nullopt;
    }
} // namespace importer::assimp
