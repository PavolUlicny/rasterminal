#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

struct cgltf_animation_channel;
struct cgltf_attribute;
struct cgltf_data;
struct cgltf_extras;
struct cgltf_extension;
struct cgltf_material;
struct cgltf_node;
struct cgltf_primitive;
struct cgltf_scene;
struct cgltf_texture;

namespace importer::gltf
{
    // False with ctx.fail when extensionsRequired names an extension this loader does not
    // support. Runs before the rest of the import.
    [[nodiscard]] bool check_required_extensions(const cgltf_data &data, ImportContext &ctx);

    // One note for every KHR_materials_* extension that some material has and the import does not
    // read. cgltf parses those it reads and lists the others.
    void note_unread_material_extensions(const cgltf_data &data, ImportContext &ctx);

    [[nodiscard]] bool extension_used(const cgltf_data &data, std::string_view name);
    [[nodiscard]] bool extension_required(const cgltf_data &data, std::string_view name);

    // For a use of `extension` the import cannot carry: true with `message` as a note, or
    // false with ctx.fail(message) when the file requires the extension.
    [[nodiscard]] bool
    may_degrade(const cgltf_data &data, std::string_view extension, const std::string &message, ImportContext &ctx);

    // KHR_gaussian_splatting on a primitive. `present` and an empty `reason` mean a valid splat
    // primitive; otherwise the primitive keeps the extension's plain point cloud fallback.
    // Every pointer and the full `sh` list are set only when `reason` is empty.
    struct GaussianSplat
    {
        bool present = false;
        std::string reason;
        const cgltf_attribute *scale = nullptr;
        const cgltf_attribute *rotation = nullptr;
        const cgltf_attribute *opacity = nullptr;
        const cgltf_attribute *base_color = nullptr;
        std::vector<const cgltf_attribute *> sh; // degree 1 to 3, each coefficient in order
        scene::ColorSpace color_space = scene::ColorSpace::SRGB;
    };

    // Reads and validates the extension body and the required attributes against the spec's
    // types. Never fails the import: an invalid primitive gets `present` and a `reason`.
    [[nodiscard]] GaussianSplat read_gaussian_splat(const cgltf_primitive &primitive);

    // Copies `extras` as raw JSON text and every extension whose name is not in `mapped`, in
    // file order, into `out`.
    void read_passthrough(
        const cgltf_data &data,
        const cgltf_extras &extras,
        const cgltf_extension *extensions,
        size_t count,
        scene::Extras &out,
        std::initializer_list<std::string_view> mapped = {}
    );

    // data.extras, data.data_extensions and the asset's extras and extensions into the scene. EXT_lights_image_based
    // is left for read_image_based_lights.
    void read_document_extensions(const cgltf_data &data, scene::Scene &out);

    // EXT_lights_image_based from the document's extensions: one scene::ImageBasedLight per
    // entry of its `lights` array, at its index. Malformed lights keep their slot, without
    // specular images, and a note, or fail the import when the file requires the extension.
    [[nodiscard]] bool read_image_based_lights(const cgltf_data &data, scene::Scene &out, ImportContext &ctx);

    // EXT_lights_image_based on a scene: its `light` index becomes SceneRoot::image_based_light.
    // A malformed or out-of-range index, or one naming a light that was skipped, gives a note
    // and NONE, or fails the import when the file requires the extension.
    [[nodiscard]] bool read_scene_image_based_light(
        const cgltf_data &data,
        size_t index,
        const std::vector<scene::ImageBasedLight> &lights,
        scene::SceneRoot &out,
        ImportContext &ctx
    );

    // KHR_node_visibility and MSFT_lod (with its MSFT_screencoverage extras), then the
    // passthrough. False with ctx.fail on a malformed value.
    [[nodiscard]] bool read_node_extensions(
        const cgltf_data &data, size_t index, const cgltf_node &source, scene::Node &out, ImportContext &ctx
    );

    // The passthrough. False with ctx.fail when the file requires MSFT_lod and the material has it.
    [[nodiscard]] bool read_material_extensions(
        const cgltf_data &data, size_t index, const cgltf_material &source, scene::Material &out, ImportContext &ctx
    );

    // MSFT_texture_dds, then the passthrough. False with ctx.fail on a malformed value.
    [[nodiscard]] bool read_texture_extensions(
        const cgltf_data &data, size_t index, const cgltf_texture &source, scene::Texture &out, ImportContext &ctx
    );

    // KHR_animation_pointer on a channel target. False when the channel has no such extension,
    // and with `error` set when one is present but its pointer is missing, not a string or
    // empty.
    [[nodiscard]] bool
    read_animation_pointer(const cgltf_animation_channel &channel, std::string &pointer, std::string &error);
} // namespace importer::gltf
