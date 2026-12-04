#include "src/import/formats/assimp_ac3d_scan.h"

#include "src/import/numbers.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iosfwd>
#include <istream>
#include <sstream>
#include <string>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        // One line ended by CR, LF or CR LF, which Assimp's AC3D reader all accept. False at
        // the end of the stream.
        bool next_line(std::istream &in, std::string &line)
        {
            line.clear();
            int c = in.get();
            if (c == std::char_traits<char>::eof())
            {
                return false;
            }
            for (; c != std::char_traits<char>::eof() && c != '\n' && c != '\r'; c = in.get())
            {
                line.push_back(static_cast<char>(c));
            }
            if (c == '\r' && in.peek() == '\n')
            {
                in.get();
            }
            return true;
        }
    } // namespace

    std::vector<Ac3dObject> ac3d_objects(const std::string &path)
    {
        std::vector<Ac3dObject> objects;
        std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
        std::string line;
        while (next_line(in, line))
        {
            std::istringstream words(line);
            std::string keyword;
            words >> keyword;
            if (keyword == "OBJECT")
            {
                // Assimp compares the first five characters of the type, ignoring case.
                std::string type;
                words >> type;
                std::transform(
                    type.begin(), type.end(), type.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); }
                );
                objects.emplace_back().group = type.rfind("group", 0) == 0;
                continue;
            }
            if (objects.empty())
            {
                continue;
            }
            Ac3dObject &object = objects.back();
            if (keyword == "refs")
            {
                unsigned long count = 0;
                words >> count;
                object.references = object.references || count > 0;
            }
            else if (keyword == "loc")
            {
                for (double &value : object.loc)
                {
                    std::string text;
                    words >> text;
                    if (importer::parse_double(text, value) != importer::Parsed::Number)
                    {
                        value = 0.0;
                    }
                }
            }
        }
        return objects;
    }
} // namespace importer::assimp
