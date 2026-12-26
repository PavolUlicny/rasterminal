#include "src/import/formats/assimp_amf_scan.h"

#include "src/import/formats/assimp_scan.h"

#include <optional>
#include <string>
#include <string_view>

#include "pugixml.hpp"

namespace importer::assimp
{
    std::string unzipped_amf(const std::string &path)
    {
        return zip_entry_where(
            path, [](std::string_view name) { return lower_extension(std::string(name)) == ".amf"; }
        );
    }

    std::optional<std::string> amf_declared_unit(Document &document)
    {
        pugi::xml_document element;
        if (!read_document_element(document.text(), "amf", element))
        {
            return std::nullopt;
        }
        const pugi::xml_attribute unit = element.first_child().attribute("unit");
        return unit ? std::optional<std::string>(unit.as_string()) : std::nullopt;
    }
} // namespace importer::assimp
