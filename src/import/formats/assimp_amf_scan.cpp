#include "src/import/formats/assimp_amf_scan.h"

#include "src/import/formats/assimp_scan.h"
#include "src/platform/path.h"

#include <fstream>
#include <ios>
#include <istream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "pugixml.hpp"

namespace importer::assimp
{
    std::string unzipped_amf(const std::string &path)
    {
        return zip_entry_where(
            path, [](std::string_view name) { return lower_extension(std::string(name)) == ".amf"; }
        );
    }

    std::unique_ptr<std::istream> open_amf(const std::string &path)
    {
        std::string text = unzipped_amf(path);
        if (!text.empty())
        {
            return std::make_unique<std::istringstream>(std::move(text));
        }
        return std::make_unique<std::ifstream>(platform::utf8_path(path), std::ios::binary);
    }

    std::optional<std::string> amf_declared_unit(const std::string &path)
    {
        const std::unique_ptr<std::istream> in = open_amf(path);
        pugi::xml_document element;
        if (!*in || !read_document_element(*in, "amf", element))
        {
            return std::nullopt;
        }
        const pugi::xml_attribute unit = element.first_child().attribute("unit");
        return unit ? std::optional<std::string>(unit.as_string()) : std::nullopt;
    }
} // namespace importer::assimp
