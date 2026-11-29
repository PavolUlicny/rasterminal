#include "src/import/formats/assimp_animation.h"

#include "src/import/context.h"
#include "src/import/formats/assimp_objects.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/anim.h>
#include <assimp/scene.h>
#include <assimp/types.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        // Assimp's documented convention for files that state no playback rate.
        constexpr double kDefaultTicksPerSecond = 25.0;

        // Notes the reason and returns false when the times are not strictly increasing or any
        // time or value is not finite.
        bool keys_well_formed(
            const std::string &animation,
            const std::string &node,
            const char *path,
            const std::vector<float> &times,
            const std::vector<float> &values,
            ImportContext &ctx
        )
        {
            std::string reason;
            if (std::any_of(times.begin(), times.end(), [](float time) { return !std::isfinite(time); }) ||
                std::any_of(values.begin(), values.end(), [](float value) { return !std::isfinite(value); }))
            {
                reason = "not finite";
            }
            else
            {
                for (size_t i = 1; i < times.size(); ++i)
                {
                    if (!(times[i] > times[i - 1]))
                    {
                        reason = "not strictly increasing";
                        break;
                    }
                }
            }
            if (!reason.empty())
            {
                ctx.diagnostics.note(
                    "animation '" + animation + "': node '" + node + "' " + path + " keys are " + reason + ", dropped"
                );
                return false;
            }
            return true;
        }

        scene::Interpolation interpolation(const aiAnimInterpolation &first_key)
        {
            // Assimp keys carry no spline tangents, so anything but a step key stays linear.
            return first_key == aiAnimInterpolation_Step ? scene::Interpolation::Step : scene::Interpolation::Linear;
        }

        void
        push_channel(scene::AnimationSampler &&sampler, uint32_t node, scene::AnimationPath path, scene::Animation &out)
        {
            scene::AnimationChannel channel;
            channel.sampler = static_cast<uint32_t>(out.samplers.size());
            channel.node = node;
            channel.path = path;
            out.samplers.push_back(std::move(sampler));
            out.channels.push_back(channel);
        }

        void read_vector_path(
            const aiVectorKey *keys,
            unsigned int count,
            double tps,
            scene::AnimationPath path,
            const char *path_name,
            const std::string &animation,
            const std::string &node_name,
            uint32_t node,
            scene::Animation &out,
            ImportContext &ctx
        )
        {
            if (keys == nullptr || count == 0)
            {
                return;
            }
            scene::AnimationSampler sampler;
            sampler.components = 3;
            sampler.interpolation = interpolation(keys[0].mInterpolation);
            sampler.times.reserve(count);
            sampler.values.reserve(static_cast<size_t>(count) * 3);
            for (unsigned int k = 0; k < count; ++k)
            {
                sampler.times.push_back(static_cast<float>(keys[k].mTime / tps));
                sampler.values.push_back(keys[k].mValue.x);
                sampler.values.push_back(keys[k].mValue.y);
                sampler.values.push_back(keys[k].mValue.z);
            }
            if (!keys_well_formed(animation, node_name, path_name, sampler.times, sampler.values, ctx))
            {
                return;
            }
            push_channel(std::move(sampler), node, path, out);
        }

        void read_rotation_path(
            const aiQuatKey *keys,
            unsigned int count,
            double tps,
            const std::string &animation,
            const std::string &node_name,
            uint32_t node,
            scene::Animation &out,
            ImportContext &ctx
        )
        {
            if (keys == nullptr || count == 0)
            {
                return;
            }
            scene::AnimationSampler sampler;
            sampler.components = 4;
            sampler.interpolation = interpolation(keys[0].mInterpolation);
            sampler.times.reserve(count);
            sampler.values.reserve(static_cast<size_t>(count) * 4);
            for (unsigned int k = 0; k < count; ++k)
            {
                sampler.times.push_back(static_cast<float>(keys[k].mTime / tps));
                sampler.values.push_back(keys[k].mValue.x);
                sampler.values.push_back(keys[k].mValue.y);
                sampler.values.push_back(keys[k].mValue.z);
                sampler.values.push_back(keys[k].mValue.w);
            }
            if (!keys_well_formed(animation, node_name, "rotation", sampler.times, sampler.values, ctx))
            {
                return;
            }
            push_channel(std::move(sampler), node, scene::AnimationPath::Rotation, out);
        }

        void read_weights_path(
            const aiMeshMorphAnim &source,
            size_t target_count,
            double tps,
            const std::string &animation,
            const std::string &node_name,
            uint32_t node,
            scene::Animation &out,
            ImportContext &ctx
        )
        {
            if (source.mKeys == nullptr || source.mNumKeys == 0)
            {
                return;
            }
            scene::AnimationSampler sampler;
            sampler.components = static_cast<uint32_t>(target_count);
            sampler.interpolation = scene::Interpolation::Linear;
            sampler.times.reserve(source.mNumKeys);
            sampler.values.reserve(static_cast<size_t>(source.mNumKeys) * target_count);
            for (unsigned int k = 0; k < source.mNumKeys; ++k)
            {
                const aiMeshMorphKey &key = source.mKeys[k];
                sampler.times.push_back(static_cast<float>(key.mTime / tps));
                const size_t base = sampler.values.size();
                sampler.values.resize(base + target_count, 0.0f);
                for (unsigned int i = 0; i < key.mNumValuesAndWeights; ++i)
                {
                    const unsigned int target = key.mValues[i];
                    if (target >= target_count)
                    {
                        std::string message = "animation '" + animation;
                        message += "': node '" + node_name + "' weights target " + std::to_string(target) +
                                   " is out of range, channel dropped";
                        ctx.diagnostics.note(std::move(message));
                        return;
                    }
                    sampler.values[base + target] = static_cast<float>(key.mWeights[i]);
                }
            }
            if (!keys_well_formed(animation, node_name, "weights", sampler.times, sampler.values, ctx))
            {
                return;
            }
            push_channel(std::move(sampler), node, scene::AnimationPath::Weights, out);
        }

        void read_animation(
            const aiAnimation &source,
            const NodeLookup &nodes,
            ImportContext &ctx,
            scene::Scene &scene,
            scene::Animation &out
        )
        {
            out.name = source.mName.C_Str();
            const std::string &animation = out.name;
            const double tps = source.mTicksPerSecond > 0.0 ? source.mTicksPerSecond : kDefaultTicksPerSecond;
            if (source.mDuration > 0.0 && std::isfinite(source.mDuration))
            {
                out.start = 0.0;
                out.end = source.mDuration / tps;
            }

            if (source.mNumMeshChannels > 0)
            {
                // Whole-mesh replacement per key; the scene animates morph weights instead.
                ctx.diagnostics.note("animation '" + animation + "': vertex animation is not supported, dropped");
            }

            for (unsigned int c = 0; c < source.mNumChannels; ++c)
            {
                const aiNodeAnim &channel = *source.mChannels[c];
                const std::string node_name = channel.mNodeName.C_Str();
                const auto found = nodes.find(node_name);
                if (found == nodes.end())
                {
                    ctx.diagnostics.note("node '" + node_name + "': no node of that name, skipped");
                    continue;
                }
                if (scene.nodes[found->second].local.matrix.has_value())
                {
                    std::string message = "animation '" + animation;
                    message += "': node '" + node_name + "' has no TRS transform, channel skipped";
                    ctx.diagnostics.note(std::move(message));
                    continue;
                }
                read_vector_path(
                    channel.mPositionKeys, channel.mNumPositionKeys, tps, scene::AnimationPath::Translation,
                    "translation", animation, node_name, found->second, out, ctx
                );
                read_rotation_path(
                    channel.mRotationKeys, channel.mNumRotationKeys, tps, animation, node_name, found->second, out, ctx
                );
                read_vector_path(
                    channel.mScalingKeys, channel.mNumScalingKeys, tps, scene::AnimationPath::Scale, "scale", animation,
                    node_name, found->second, out, ctx
                );
            }

            for (unsigned int c = 0; c < source.mNumMorphMeshChannels; ++c)
            {
                const aiMeshMorphAnim &channel = *source.mMorphMeshChannels[c];
                const std::string node_name = channel.mName.C_Str();
                const auto found = nodes.find(node_name);
                if (found == nodes.end())
                {
                    ctx.diagnostics.note("node '" + node_name + "': no node of that name, skipped");
                    continue;
                }
                const scene::Node &node = scene.nodes[found->second];
                size_t target_count = 0;
                if (node.mesh != scene::NONE && !scene.meshes[node.mesh].primitives.empty())
                {
                    target_count = scene.meshes[node.mesh].primitives.front().targets.size();
                }
                if (target_count == 0)
                {
                    std::string message = "animation '" + animation;
                    message += "': node '" + node_name + "' weights have no morph targets, channel dropped";
                    ctx.diagnostics.note(std::move(message));
                    continue;
                }
                read_weights_path(channel, target_count, tps, animation, node_name, found->second, out, ctx);
            }
        }
    } // namespace

    void read_animations(const aiScene &source, const NodeLookup &nodes, ImportContext &ctx, scene::Scene &out)
    {
        out.animations.resize(source.mNumAnimations);
        for (unsigned int i = 0; i < source.mNumAnimations; ++i)
        {
            read_animation(*source.mAnimations[i], nodes, ctx, out, out.animations[i]);
        }
    }
} // namespace importer::assimp
