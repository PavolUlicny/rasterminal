// The Metal layer of builds without Metal, which lists no device.

#include "src/render/gpu/metal/create.h"

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/selection.h"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace render::gpu::metal
{
    platform::Expected<std::vector<Candidate>, std::string> list_metal_candidates()
    {
        return std::vector<Candidate>{};
    }

    platform::Expected<std::unique_ptr<Device>, DeviceError>
    create_metal_device(size_t /*index*/, const Candidate & /*listed*/, const DeviceRequest & /*request*/)
    {
        throw std::logic_error("no Metal device was listed, so none can be created");
    }
} // namespace render::gpu::metal
