#include "src/import/environment.h"

#include "src/import/decode/image_decode.h"
#include "src/scene/image.h"

#include <iterator>
#include <new>
#include <stdexcept>
#include <string>

// Generated in the build tree by rasterminal_embed (src/CMakeLists.txt).
#include <rasterminal_import_assets.h>

namespace importer
{
    scene::Image default_environment()
    {
        scene::Image image;
        image.name = "studio_kontrast_04_1k.hdr";
        std::string error;
        if (!decode_image(assets::default_environment_hdr, std::size(assets::default_environment_hdr), image, error))
        {
            // The bytes are fixed at build time: anything but running out of memory is a build
            // defect.
            if (error == "out of memory")
            {
                throw std::bad_alloc();
            }
            throw std::logic_error("the embedded environment did not decode: " + error);
        }
        return image;
    }
} // namespace importer
