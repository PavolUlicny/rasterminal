#include "src/import/formats/fbx_props.h"

#include "src/scene/types.h"

#include <cstdio>
#include <string>
#include <vector>

#include "ufbx.h"

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) ufbx public structs store fields in anonymous unions

namespace importer::fbx
{
    namespace
    {
        void append_numbers(std::string &out, const ufbx_real *values, size_t count)
        {
            for (size_t i = 0; i < count; i++)
            {
                if (i > 0)
                {
                    out += ' ';
                }
                out += number_text(values[i]);
            }
        }

        bool skipped_type(const ufbx_prop &prop) noexcept
        {
            switch (prop.type)
            {
            case UFBX_PROP_COMPOUND:
            case UFBX_PROP_BLOB:
            case UFBX_PROP_REFERENCE:
                return true;
            case UFBX_PROP_UNKNOWN:
                return prop.value_str.length == 0;
            default:
                return false;
            }
        }

        std::string value_text(const ufbx_prop &prop)
        {
            switch (prop.type)
            {
            case UFBX_PROP_BOOLEAN:
                return prop.value_int != 0 ? "true" : "false";
            case UFBX_PROP_INTEGER:
                return std::to_string(prop.value_int);
            case UFBX_PROP_NUMBER:
            case UFBX_PROP_DISTANCE:
                return number_text(prop.value_real);
            case UFBX_PROP_VECTOR:
            case UFBX_PROP_COLOR:
            case UFBX_PROP_TRANSLATION:
            case UFBX_PROP_ROTATION:
            case UFBX_PROP_SCALING:
            {
                std::string out;
                append_numbers(out, prop.value_real_arr, 3);
                return out;
            }
            case UFBX_PROP_COLOR_WITH_ALPHA:
            {
                std::string out;
                append_numbers(out, prop.value_real_arr, 4);
                return out;
            }
            default:
                return text(prop.value_str);
            }
        }
    } // namespace

    std::string number_text(double value)
    {
        char buffer[64];
        // The program never calls setlocale, so %g writes '.' decimals on every host.
        std::snprintf(buffer, sizeof buffer, "%.17g", value);
        return buffer;
    }

    std::string text(ufbx_string value)
    {
        if (value.data == nullptr || value.length == 0)
        {
            return {};
        }
        return { value.data, value.length };
    }

    std::vector<scene::Property> properties(const ufbx_props &props, bool user_only)
    {
        std::vector<scene::Property> result;
        result.reserve(props.props.count);
        for (size_t i = 0; i < props.props.count; i++)
        {
            const ufbx_prop &prop = props.props.data[i];
            if (user_only && (prop.flags & UFBX_PROP_FLAG_USER_DEFINED) == 0)
            {
                continue;
            }
            if (skipped_type(prop))
            {
                continue;
            }
            result.push_back(scene::Property{ text(prop.name), value_text(prop) });
        }
        return result;
    }
} // namespace importer::fbx

// NOLINTEND(cppcoreguidelines-pro-type-union-access)
