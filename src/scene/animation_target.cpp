#include "src/scene/animation_target.h"

#include "src/math/linalg.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace scene
{
    namespace
    {
        using Kind = AnimationTarget::Kind;

        // The places a row can name, for a const Material and one to write. `at` gives null when the
        // material lacks the extension block or the texture that the place belongs to.
        template <auto Member> struct Own
        {
            template <typename M> static auto *at(M &m) { return &(m.*Member); }
        };

        template <auto Block, auto Member> struct In
        {
            template <typename M> static auto at(M &m) -> decltype(&((*(m.*Block)).*Member))
            {
                // cppcheck-suppress constVariableReference -- M has the const.
                auto &block = m.*Block;
                return block ? &((*block).*Member) : nullptr;
            }
        };

        template <typename Texture> struct ScaleOf
        {
            template <typename M> static auto at(M &m) -> decltype(&Texture::at(m)->scale)
            {
                auto *ref = Texture::at(m);
                return ref != nullptr && ref->valid() ? &ref->scale : nullptr;
            }
        };

        // The first float of a factor.
        template <typename Place, typename M> auto first_float(M &m)
        {
            auto *value = Place::at(m);
            if constexpr (requires { value->x; })
            {
                return value != nullptr ? &value->x : nullptr;
            }
            else
            {
                return value;
            }
        }

        struct Factor
        {
            MaterialField field;
            const float *(*read)(const Material &);
            float *(*write)(Material &);
        };

        template <typename Place> constexpr Factor factor(const MaterialField &field)
        {
            return { field, [](const Material &m) -> const float * { return first_float<Place>(m); },
                     [](Material &m) -> float * { return first_float<Place>(m); } };
        }

        constexpr auto LARGEST = WidestEnd::Largest;

        // One row per factor of the glTF object model, and those of KHR_materials_diffuse_transmission,
        // which it forgot. A new material extension adds its factors here and its textures below.
        constexpr std::array FACTORS = {
            factor<Own<&Material::base_color>>({ "pbrMetallicRoughness/baseColorFactor", 4 }),
            factor<Own<&Material::metallic>>({ "pbrMetallicRoughness/metallicFactor" }),
            factor<Own<&Material::roughness>>({ "pbrMetallicRoughness/roughnessFactor", 1, LARGEST }),
            factor<Own<&Material::emissive>>({ "emissiveFactor", 3 }),
            factor<Own<&Material::alpha_cutoff>>({ "alphaCutoff" }),
            factor<ScaleOf<Own<&Material::normal_texture>>>({ "normalTexture/scale" }),
            factor<ScaleOf<Own<&Material::occlusion_texture>>>({ "occlusionTexture/strength" }),
            factor<Own<&Material::emissive_strength>>({ "extensions/KHR_materials_emissive_strength/emissiveStrength" }
            ),
            factor<Own<&Material::ior>>({ "extensions/KHR_materials_ior/ior", 1, LARGEST }),
            factor<Own<&Material::dispersion>>({ "extensions/KHR_materials_dispersion/dispersion", 1, LARGEST }),
            factor<In<&Material::clearcoat, &Clearcoat::factor>>({ "extensions/KHR_materials_clearcoat/clearcoatFactor",
                                                                   1, LARGEST }),
            factor<In<&Material::clearcoat, &Clearcoat::roughness>>(
                { "extensions/KHR_materials_clearcoat/clearcoatRoughnessFactor" }
            ),
            factor<ScaleOf<In<&Material::clearcoat, &Clearcoat::normal_texture>>>(
                { "extensions/KHR_materials_clearcoat/clearcoatNormalTexture/scale" }
            ),
            factor<In<&Material::sheen, &Sheen::color>>({ "extensions/KHR_materials_sheen/sheenColorFactor", 3,
                                                          LARGEST }),
            factor<In<&Material::sheen, &Sheen::roughness>>({ "extensions/KHR_materials_sheen/sheenRoughnessFactor" }),
            factor<In<&Material::transmission, &Transmission::factor>>(
                { "extensions/KHR_materials_transmission/transmissionFactor", 1, LARGEST }
            ),
            factor<In<&Material::volume, &Volume::thickness>>({ "extensions/KHR_materials_volume/thicknessFactor", 1,
                                                                LARGEST }),
            factor<In<&Material::volume, &Volume::attenuation_distance>>(
                { "extensions/KHR_materials_volume/attenuationDistance" }
            ),
            factor<In<&Material::volume, &Volume::attenuation_color>>(
                { "extensions/KHR_materials_volume/attenuationColor", 3 }
            ),
            // The specular layer is absent at 1.
            factor<In<&Material::specular, &Specular::factor>>({ "extensions/KHR_materials_specular/specularFactor", 1,
                                                                 WidestEnd::Smallest }),
            factor<In<&Material::specular, &Specular::color>>({ "extensions/KHR_materials_specular/specularColorFactor",
                                                                3, WidestEnd::FurthestFromOne }),
            factor<In<&Material::iridescence, &Iridescence::factor>>(
                { "extensions/KHR_materials_iridescence/iridescenceFactor", 1, LARGEST }
            ),
            factor<In<&Material::iridescence, &Iridescence::ior>>(
                { "extensions/KHR_materials_iridescence/iridescenceIor" }
            ),
            factor<In<&Material::iridescence, &Iridescence::thickness_min>>(
                { "extensions/KHR_materials_iridescence/iridescenceThicknessMinimum", 1, LARGEST }
            ),
            factor<In<&Material::iridescence, &Iridescence::thickness_max>>(
                { "extensions/KHR_materials_iridescence/iridescenceThicknessMaximum", 1, LARGEST }
            ),
            factor<In<&Material::anisotropy, &Anisotropy::strength>>(
                { "extensions/KHR_materials_anisotropy/anisotropyStrength", 1, LARGEST }
            ),
            factor<In<&Material::anisotropy, &Anisotropy::rotation>>(
                { "extensions/KHR_materials_anisotropy/anisotropyRotation" }
            ),
            factor<In<&Material::diffuse_transmission, &DiffuseTransmission::factor>>(
                { "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionFactor", 1, LARGEST }
            ),
            factor<In<&Material::diffuse_transmission, &DiffuseTransmission::color>>(
                { "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionColorFactor", 3 }
            ),
        };

        // A texture slot, whose transform a pointer can move.
        struct Slot
        {
            std::string_view path;
            const TextureRef *(*read)(const Material &);
            TextureRef *(*write)(Material &);
        };

        template <typename Place> constexpr Slot slot(std::string_view path)
        {
            return { path, [](const Material &m) -> const TextureRef * { return Place::at(m); },
                     [](Material &m) -> TextureRef * { return Place::at(m); } };
        }

        constexpr std::array SLOTS = {
            slot<Own<&Material::base_color_texture>>("pbrMetallicRoughness/baseColorTexture"),
            slot<Own<&Material::metallic_roughness_texture>>("pbrMetallicRoughness/metallicRoughnessTexture"),
            slot<Own<&Material::normal_texture>>("normalTexture"),
            slot<Own<&Material::occlusion_texture>>("occlusionTexture"),
            slot<Own<&Material::emissive_texture>>("emissiveTexture"),
            slot<In<&Material::clearcoat, &Clearcoat::texture>>("extensions/KHR_materials_clearcoat/clearcoatTexture"),
            slot<In<&Material::clearcoat, &Clearcoat::roughness_texture>>(
                "extensions/KHR_materials_clearcoat/clearcoatRoughnessTexture"
            ),
            slot<In<&Material::clearcoat, &Clearcoat::normal_texture>>(
                "extensions/KHR_materials_clearcoat/clearcoatNormalTexture"
            ),
            slot<In<&Material::sheen, &Sheen::color_texture>>("extensions/KHR_materials_sheen/sheenColorTexture"),
            slot<In<&Material::sheen, &Sheen::roughness_texture>>("extensions/KHR_materials_sheen/sheenRoughnessTexture"
            ),
            slot<In<&Material::transmission, &Transmission::texture>>(
                "extensions/KHR_materials_transmission/transmissionTexture"
            ),
            slot<In<&Material::volume, &Volume::thickness_texture>>("extensions/KHR_materials_volume/thicknessTexture"),
            slot<In<&Material::specular, &Specular::texture>>("extensions/KHR_materials_specular/specularTexture"),
            slot<In<&Material::specular, &Specular::color_texture>>(
                "extensions/KHR_materials_specular/specularColorTexture"
            ),
            slot<In<&Material::iridescence, &Iridescence::texture>>(
                "extensions/KHR_materials_iridescence/iridescenceTexture"
            ),
            slot<In<&Material::iridescence, &Iridescence::thickness_texture>>(
                "extensions/KHR_materials_iridescence/iridescenceThicknessTexture"
            ),
            slot<In<&Material::anisotropy, &Anisotropy::texture>>(
                "extensions/KHR_materials_anisotropy/anisotropyTexture"
            ),
            slot<In<&Material::diffuse_transmission, &DiffuseTransmission::texture>>(
                "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionTexture"
            ),
            slot<In<&Material::diffuse_transmission, &DiffuseTransmission::color_texture>>(
                "extensions/KHR_materials_diffuse_transmission/diffuseTransmissionColorTexture"
            ),
        };

        // Material fields: the factors, then three parts per slot.
        constexpr uint32_t FACTOR_COUNT = FACTORS.size();
        enum class Part : uint8_t
        {
            Offset,
            Rotation,
            Scale,
        };
        constexpr std::array<std::string_view, 3> PARTS = { "offset", "rotation", "scale" };

        struct SlotPart
        {
            const Slot *slot;
            Part part;
        };

        SlotPart slot_part(uint32_t field)
        {
            const uint32_t i = field - FACTOR_COUNT;
            return { &SLOTS.at(i / PARTS.size()), static_cast<Part>(i % PARTS.size()) };
        }

        enum class LightField : uint8_t
        {
            Color,
            Intensity,
            Range,
            InnerCone,
            OuterCone,
        };
        constexpr std::array<std::string_view, 5> LIGHT_PATHS = {
            "color", "intensity", "range", "spot/innerConeAngle", "spot/outerConeAngle",
        };

        enum class CameraField : uint8_t
        {
            Yfov,
            AspectRatio,
            Xmag,
            Ymag,
            Znear,
            Zfar,
        };
        struct CameraPath
        {
            std::string_view path;
            Projection projection;
            CameraField field;
        };
        constexpr std::array CAMERA_PATHS = {
            CameraPath{ "perspective/yfov", Projection::Perspective, CameraField::Yfov },
            CameraPath{ "perspective/aspectRatio", Projection::Perspective, CameraField::AspectRatio },
            CameraPath{ "perspective/znear", Projection::Perspective, CameraField::Znear },
            CameraPath{ "perspective/zfar", Projection::Perspective, CameraField::Zfar },
            CameraPath{ "orthographic/xmag", Projection::Orthographic, CameraField::Xmag },
            CameraPath{ "orthographic/ymag", Projection::Orthographic, CameraField::Ymag },
            CameraPath{ "orthographic/znear", Projection::Orthographic, CameraField::Znear },
            CameraPath{ "orthographic/zfar", Projection::Orthographic, CameraField::Zfar },
        };

        // The row whose path, given by `path_of`, is `path`, or the number of rows.
        template <size_t Rows, typename Row, typename PathOf = std::identity>
        uint32_t row_of(const std::array<Row, Rows> &rows, std::string_view path, PathOf path_of = {})
        {
            return static_cast<uint32_t>(std::ranges::find(rows, path, path_of) - rows.begin());
        }

        // Takes `prefix` off the front of `text`.
        bool take(std::string_view &text, std::string_view prefix)
        {
            if (!text.starts_with(prefix))
            {
                return false;
            }
            text.remove_prefix(prefix.size());
            return true;
        }

        // Takes an array index off the front of `text`, as JSON pointers write one: decimal, without
        // leading zeros. An index past uint32_t gives NONE.
        bool take_index(std::string_view &text, uint32_t &index)
        {
            const std::string_view digits = text.substr(0, text.find_first_not_of("0123456789"));
            if (digits.empty() || (digits.size() > 1 && digits[0] == '0'))
            {
                return false;
            }
            index = NONE;
            std::from_chars(digits.data(), digits.data() + digits.size(), index);
            text.remove_prefix(digits.size());
            return true;
        }

        TargetLookup refused(std::string problem)
        {
            return { std::nullopt, std::move(problem) };
        }

        TargetLookup node_target(const Scene &scene, uint32_t node, std::string_view path)
        {
            if (node >= scene.nodes.size())
            {
                return refused("a node that does not exist");
            }
            // The other two would need the matrix's parts, which it may not have.
            const bool matrix = scene.nodes[node].local.matrix.has_value();
            if (path == "translation")
            {
                return { AnimationTarget{ Kind::Translation, node }, {} };
            }
            if (path == "rotation" || path == "scale")
            {
                return matrix ? refused("the " + std::string(path) + " of a node with a matrix")
                              : TargetLookup{ AnimationTarget{ path == "scale" ? Kind::Scale : Kind::Rotation, node },
                                              {} };
            }
            if (path == "extensions/KHR_node_visibility/visible")
            {
                return { AnimationTarget{ Kind::Visible, node }, {} };
            }
            if (path == "weights")
            {
                return { AnimationTarget{ Kind::Weights, node }, {} };
            }
            uint32_t weight = 0;
            if (take(path, "weights/") && take_index(path, weight) && path.empty())
            {
                return { AnimationTarget{ Kind::Weight, node, weight }, {} };
            }
            return refused("a property that cannot be animated");
        }

        TargetLookup material_target(const Scene &scene, uint32_t index, std::string_view path)
        {
            if (index >= scene.materials.size())
            {
                return refused("a material that does not exist");
            }
            const Material &material = scene.materials[index];
            const uint32_t factor = row_of(FACTORS, path, [](const Factor &f) { return f.field.path; });
            if (factor < FACTORS.size())
            {
                if (FACTORS.at(factor).read(material) == nullptr)
                {
                    return refused("a property the material does not have");
                }
                return { AnimationTarget{ Kind::Material, index, factor }, {} };
            }
            for (uint32_t s = 0; s < SLOTS.size(); ++s)
            {
                std::string_view rest = path;
                if (!take(rest, SLOTS.at(s).path) || !take(rest, "/extensions/KHR_texture_transform/"))
                {
                    continue;
                }
                const uint32_t part = row_of(PARTS, rest);
                if (part == PARTS.size())
                {
                    break;
                }
                const TextureRef *ref = SLOTS.at(s).read(material);
                if (ref == nullptr || !ref->valid())
                {
                    return refused("a texture the material does not have");
                }
                return { AnimationTarget{ Kind::Material, index,
                                          FACTOR_COUNT + (s * static_cast<uint32_t>(PARTS.size())) + part },
                         {} };
            }
            return refused("a property that cannot be animated");
        }

        TargetLookup light_target(const Scene &scene, uint32_t index, std::string_view path)
        {
            if (index >= scene.lights.size())
            {
                return refused("a light that does not exist");
            }
            const uint32_t field = row_of(LIGHT_PATHS, path);
            if (field == LIGHT_PATHS.size())
            {
                return refused("a property that cannot be animated");
            }
            if (path.starts_with("spot/") && scene.lights[index].type != LightType::Spot)
            {
                return refused("a cone angle of a light that is not a spot");
            }
            return { AnimationTarget{ Kind::Light, index, field }, {} };
        }

        TargetLookup camera_target(const Scene &scene, uint32_t index, std::string_view path)
        {
            if (index >= scene.cameras.size())
            {
                return refused("a camera that does not exist");
            }
            const uint32_t row = row_of(CAMERA_PATHS, path, &CameraPath::path);
            if (row == CAMERA_PATHS.size())
            {
                return refused("a property that cannot be animated");
            }
            if (CAMERA_PATHS.at(row).projection != scene.cameras[index].projection)
            {
                return refused("a property of the projection the camera does not have");
            }
            return { AnimationTarget{ Kind::Camera, index, static_cast<uint32_t>(CAMERA_PATHS.at(row).field) }, {} };
        }

        TargetLookup pointer_target(const Scene &scene, std::string_view text)
        {
            uint32_t index = 0;
            std::string_view rest = text;
            if (take(rest, "/nodes/") && take_index(rest, index) && take(rest, "/"))
            {
                return node_target(scene, index, rest);
            }
            rest = text;
            if (take(rest, "/materials/") && take_index(rest, index) && take(rest, "/"))
            {
                return material_target(scene, index, rest);
            }
            rest = text;
            if (take(rest, "/extensions/KHR_lights_punctual/lights/") && take_index(rest, index) && take(rest, "/"))
            {
                return light_target(scene, index, rest);
            }
            rest = text;
            if (take(rest, "/cameras/") && take_index(rest, index) && take(rest, "/"))
            {
                return camera_target(scene, index, rest);
            }
            return refused("a property that cannot be animated");
        }

        float narrow(double value)
        {
            // Past float's range a cast is undefined.
            constexpr auto max = static_cast<double>(std::numeric_limits<float>::max());
            return static_cast<float>(std::clamp(value, -max, max));
        }
    } // namespace

    TargetLookup animation_target(const Scene &scene, const AnimationChannel &channel)
    {
        std::string_view path;
        switch (channel.path)
        {
        case AnimationPath::Pointer:
            return pointer_target(scene, channel.pointer);
        case AnimationPath::Translation:
            path = "translation";
            break;
        case AnimationPath::Rotation:
            path = "rotation";
            break;
        case AnimationPath::Scale:
            path = "scale";
            break;
        case AnimationPath::Weights:
            path = "weights";
            break;
        }
        // glTF allows the pointer alone to move the translation of a matrix.
        if (channel.path == AnimationPath::Translation && channel.node < scene.nodes.size() &&
            scene.nodes[channel.node].local.matrix)
        {
            return refused("the translation of a node with a matrix");
        }
        return node_target(scene, channel.node, path);
    }

    uint32_t morph_target_count(const Scene &scene, uint32_t node) noexcept
    {
        if (node >= scene.nodes.size() || scene.nodes[node].mesh >= scene.meshes.size() ||
            scene.meshes[scene.nodes[node].mesh].primitives.empty())
        {
            return 0;
        }
        return static_cast<uint32_t>(scene.meshes[scene.nodes[node].mesh].primitives[0].targets.size());
    }

    uint32_t target_components(const AnimationTarget &target) noexcept
    {
        switch (target.kind)
        {
        case Kind::Translation:
        case Kind::Scale:
            return 3;
        case Kind::Rotation:
            return 4;
        case Kind::Weights:
            return 0;
        case Kind::Material:
            return material_field(target.field).components;
        case Kind::Light:
            return target.field == static_cast<uint32_t>(LightField::Color) ? 3 : 1;
        case Kind::Weight:
        case Kind::Visible:
        case Kind::Camera:
            break;
        }
        return 1;
    }

    // cppcheck-suppress unusedFunction -- tests walk the fields.
    uint32_t material_field_count() noexcept
    {
        return FACTOR_COUNT + static_cast<uint32_t>(SLOTS.size() * PARTS.size());
    }

    MaterialField material_field(uint32_t field)
    {
        if (field < FACTOR_COUNT)
        {
            return FACTORS.at(field).field;
        }
        return { .components = slot_part(field).part == Part::Rotation ? 1U : 2U };
    }

    std::array<double, 4> animated_value(const Material &material, uint32_t field)
    {
        if (field < FACTOR_COUNT)
        {
            std::array<double, 4> out{};
            const Factor &row = FACTORS.at(field);
            std::copy_n(row.read(material), row.field.components, out.begin());
            return out;
        }
        const auto [row, part] = slot_part(field);
        const UvTransform t = row->read(material)->transform.value_or(UvTransform{});
        switch (part)
        {
        case Part::Offset:
            return { static_cast<double>(t.offset.x), static_cast<double>(t.offset.y) };
        case Part::Rotation:
            return { static_cast<double>(t.rotation) };
        case Part::Scale:
            break;
        }
        return { static_cast<double>(t.scale.x), static_cast<double>(t.scale.y) };
    }

    void set_animated_value(Material &material, uint32_t field, std::span<const double> value)
    {
        if (field < FACTOR_COUNT)
        {
            const Factor &row = FACTORS.at(field);
            float *at = row.write(material);
            if (at == &material.ior)
            {
                material.ior = material.ior == 0.0f ? 0.0f : std::max(narrow(value[0]), 1.0f);
                return;
            }
            std::ranges::transform(value.first(row.field.components), at, narrow);
            return;
        }
        const auto [row, part] = slot_part(field);
        std::optional<UvTransform> &transform = row->write(material)->transform;
        if (!transform)
        {
            transform.emplace();
        }
        switch (part)
        {
        case Part::Offset:
            transform->offset = { narrow(value[0]), narrow(value[1]) };
            break;
        case Part::Rotation:
            transform->rotation = narrow(value[0]);
            break;
        case Part::Scale:
            transform->scale = { narrow(value[0]), narrow(value[1]) };
            break;
        }
    }

    void copy_animated_value(Material &to, const Material &from, uint32_t field)
    {
        if (field < FACTOR_COUNT)
        {
            const Factor &row = FACTORS.at(field);
            std::copy_n(row.read(from), row.field.components, row.write(to));
            return;
        }
        const Slot &row = *slot_part(field).slot;
        row.write(to)->transform = row.read(from)->transform;
    }

    void set_animated_value(Light &light, uint32_t field, std::span<const double> value)
    {
        switch (static_cast<LightField>(field))
        {
        case LightField::Color:
            light.color = { narrow(value[0]), narrow(value[1]), narrow(value[2]) };
            break;
        case LightField::Intensity:
            light.intensity = narrow(value[0]);
            break;
        case LightField::Range:
            light.range = value[0] > 0.0 ? narrow(value[0]) : std::numeric_limits<float>::infinity();
            break;
        case LightField::InnerCone:
            light.inner_cone = narrow(value[0]);
            break;
        case LightField::OuterCone:
            light.outer_cone = narrow(value[0]);
            break;
        }
    }

    void set_animated_value(Camera &camera, uint32_t field, std::span<const double> value)
    {
        constexpr double SMALLEST_ANGLE = 1e-6;
        const double v = value[0];
        switch (static_cast<CameraField>(field))
        {
        case CameraField::Yfov:
            camera.yfov = std::clamp(v, SMALLEST_ANGLE, std::numbers::pi - SMALLEST_ANGLE);
            break;
        case CameraField::AspectRatio:
            camera.aspect_ratio = std::abs(v);
            break;
        // A mirrored view shows the same amount. No size at all shows nothing, so the last one stays.
        case CameraField::Xmag:
            camera.xmag = v != 0.0 ? std::abs(v) : camera.xmag;
            break;
        case CameraField::Ymag:
            camera.ymag = v != 0.0 ? std::abs(v) : camera.ymag;
            break;
        case CameraField::Znear:
            camera.znear = v;
            break;
        case CameraField::Zfar:
            camera.zfar = v;
            break;
        }
    }
} // namespace scene
