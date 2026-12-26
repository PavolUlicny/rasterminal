#include "src/prep/textures.h"

#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace prep
{
    namespace
    {
        // Rec. 709 weights on the stored channel values, for a derived source that reads luminance.
        constexpr std::array<float, 3> LUMINANCE = { 0.2126f, 0.7152f, 0.0722f };

        // Everything a prepared image's texels depend on. Scene sources key on the image and on
        // whether color slots read it where preparation treats those apart, so sRGB and linear uses
        // of an RGBA8 image share one image while a 16-bit or float image read both ways becomes two, and on
        // TextureUse::blended.
        using ImageKey =
            std::tuple<TextureUse::Source, uint32_t, Channel, float, float, scene::Wrap, scene::Wrap, bool, bool>;

        struct ImageJob
        {
            TextureUse::Source source = TextureUse::Source::Scene;
            uint32_t image = 0;
            Channel channel = Channel::R;
            float bump_scale = 1.0f;
            float shininess = 0.0f;
            scene::Wrap wrap_u = scene::Wrap::Repeat;
            scene::Wrap wrap_v = scene::Wrap::Repeat;
            bool srgb = false;
            bool linear = false;
            std::vector<float> cutoffs; // sorted and unique once every use is added
        };

        Wrap prepared_wrap(scene::Wrap wrap)
        {
            switch (wrap)
            {
            case scene::Wrap::Repeat:
                return Wrap::Repeat;
            case scene::Wrap::ClampToEdge:
                return Wrap::ClampToEdge;
            case scene::Wrap::MirroredRepeat:
                return Wrap::MirroredRepeat;
            }
            return Wrap::Repeat;
        }

        Filter prepared_filter(scene::Filter filter)
        {
            return filter == scene::Filter::Nearest ? Filter::Nearest : Filter::Linear;
        }

        // MipFilter::None asks for level 0 only, which Sampler cannot state; every prepared image
        // has a full chain, and sampling it linearly avoids the aliasing of a minified level 0.
        Filter prepared_mip_filter(scene::MipFilter filter)
        {
            return filter == scene::MipFilter::Nearest ? Filter::Nearest : Filter::Linear;
        }

        Sampler prepared_sampler(const scene::Sampler &sampler, uint32_t max_anisotropy)
        {
            Sampler out;
            out.mag = prepared_filter(sampler.mag);
            out.min = prepared_filter(sampler.min);
            out.mip = prepared_mip_filter(sampler.mip);
            out.wrap_u = prepared_wrap(sampler.wrap_s);
            out.wrap_v = prepared_wrap(sampler.wrap_t);
            const bool nearest = out.mag == Filter::Nearest || out.min == Filter::Nearest || out.mip == Filter::Nearest;
            out.anisotropy = nearest ? 1.0f : static_cast<float>(std::min(max_anisotropy, 8u));
            return out;
        }

        size_t source_texel_size(scene::PixelFormat format)
        {
            switch (format)
            {
            case scene::PixelFormat::RGBA8:
                return 4;
            case scene::PixelFormat::RGBA16:
                return 8;
            case scene::PixelFormat::RGBA32F:
                return 16;
            }
            return 4;
        }

        float component(const uint8_t *texel, size_t index, scene::PixelFormat format)
        {
            switch (format)
            {
            case scene::PixelFormat::RGBA8:
                return static_cast<float>(texel[index]) / 255.0f;
            case scene::PixelFormat::RGBA16:
            {
                uint16_t value = 0;
                std::memcpy(&value, texel + (index * sizeof(value)), sizeof(value));
                return static_cast<float>(value) / 65535.0f;
            }
            case scene::PixelFormat::RGBA32F:
            {
                float value = 0.0f;
                std::memcpy(&value, texel + (index * sizeof(value)), sizeof(value));
                return value;
            }
            }
            return 0.0f;
        }

        // Derived sources read the stored values, as a linear slot does.
        float channel_value(const uint8_t *texel, Channel channel, scene::PixelFormat format)
        {
            if (channel == Channel::Luminance)
            {
                return (LUMINANCE[0] * component(texel, 0, format)) + (LUMINANCE[1] * component(texel, 1, format)) +
                       (LUMINANCE[2] * component(texel, 2, format));
            }
            return component(texel, static_cast<size_t>(channel), format);
        }

        // The scene image's levels form the full chain to 1 by 1.
        bool complete_chain(const scene::Image &image)
        {
            uint32_t width = image.levels.front().width;
            uint32_t height = image.levels.front().height;
            for (size_t i = 0; i < image.levels.size(); ++i)
            {
                if (image.levels[i].width != width || image.levels[i].height != height)
                {
                    return false;
                }
                if (width == 1 && height == 1)
                {
                    return i + 1 == image.levels.size();
                }
                width = std::max(1u, width / 2);
                height = std::max(1u, height / 2);
            }
            return false;
        }

        // Keeps float texels in the range the material formulas hold for: [0, 1], or for the red,
        // green and blue of `color` slots, which may be brighter than white, up to the half range.
        // NaN becomes 0.
        void clamp_floats(uint8_t *texels, const MipLevel &level, bool color, platform::ThreadPool *pool)
        {
            const size_t row_components = size_t{ level.width } * 4;
            for_rows(
                pool, level.height, level.width,
                [&](size_t first, size_t end)
                {
                    for (size_t i = first * row_components; i < end * row_components; ++i)
                    {
                        float value = 0.0f;
                        std::memcpy(&value, texels + (i * sizeof(value)), sizeof(value));
                        value = value > 0.0f ? std::min(value, color && i % 4 != 3 ? HALF_MAX : 1.0f) : 0.0f;
                        std::memcpy(texels + (i * sizeof(value)), &value, sizeof(value));
                    }
                }
            );
        }

        // Copies a scene level into `to`. Only RGBA16 read as sRGB changes on the way: it becomes
        // RGBA16F with R, G and B decoded, alpha as stored.
        void
        copy_level(const scene::ImageLevel &from, PreparedImage &image, const MipLevel &to, platform::ThreadPool *pool)
        {
            if (image.format != TexelFormat::RGBA16F)
            {
                std::memcpy(image.texels.data() + to.offset, from.pixels.data(), from.pixels.size());
                return;
            }
            const size_t row_components = size_t{ to.width } * 4;
            for_rows(
                pool, to.height, to.width,
                [&](size_t first, size_t end)
                {
                    for (size_t i = first * row_components; i < end * row_components; ++i)
                    {
                        uint16_t stored = 0;
                        std::memcpy(&stored, from.pixels.data() + (i * 2), sizeof(stored));
                        const float value = static_cast<float>(stored) / 65535.0f;
                        const uint16_t half = float_to_half(i % 4 == 3 ? value : srgb_to_linear(value));
                        std::memcpy(image.texels.data() + to.offset + (i * 2), &half, sizeof(half));
                    }
                }
            );
        }

        // One image keeps one coverage target. When masked materials with different cutoffs share
        // it, the mean of their cutoffs lies between them, so neither drifts far; usually there is
        // one cutoff.
        float coverage_cutoff(const std::vector<float> &cutoffs)
        {
            if (cutoffs.empty())
            {
                return 0.0f;
            }
            return std::accumulate(cutoffs.begin(), cutoffs.end(), 0.0f) / static_cast<float>(cutoffs.size());
        }

        // `last_reader`: no other job reads `source`, so level 0's bytes may move into the result.
        PreparedImage
        scene_image(scene::Image &source, const ImageJob &job, bool last_reader, platform::ThreadPool *pool)
        {
            PreparedImage out;
            out.linear = true;
            switch (source.format)
            {
            case scene::PixelFormat::RGBA8:
                out.format = TexelFormat::RGBA8;
                out.srgb = job.srgb;
                out.linear = job.linear;
                break;
            case scene::PixelFormat::RGBA16:
                // 16-bit formats have no sRGB view, so sRGB use decodes them here.
                out.format = job.srgb ? TexelFormat::RGBA16F : TexelFormat::RGBA16;
                break;
            case scene::PixelFormat::RGBA32F:
                // Float texels are linear in every slot (scene/image.h).
                out.format = TexelFormat::RGBA32F;
                break;
            }
            scene::ImageLevel &top = source.levels.front();
            const float cutoff = coverage_cutoff(job.cutoffs);
            if (cutoff <= 0.0f && complete_chain(source))
            {
                lay_out_levels(out, top.width, top.height);
                for (size_t i = 0; i < source.levels.size(); ++i)
                {
                    copy_level(source.levels[i], out, out.levels[i], pool);
                    if (out.format == TexelFormat::RGBA32F)
                    {
                        clamp_floats(out.texels.data() + out.levels[i].offset, out.levels[i], job.srgb, pool);
                    }
                }
                return out;
            }
            if (last_reader && out.format != TexelFormat::RGBA16F)
            {
                lay_out_levels(out, top.width, top.height, std::move(top.pixels));
            }
            else
            {
                lay_out_levels(out, top.width, top.height);
                copy_level(top, out, out.levels.front(), pool);
            }
            if (out.format == TexelFormat::RGBA32F)
            {
                clamp_floats(out.texels.data(), out.levels.front(), job.srgb, pool);
            }
            generate_mips(out, MipOptions{ .srgb = out.srgb, .coverage_cutoff = cutoff }, pool);
            return out;
        }

        // The values of one channel of level 0, row-major.
        std::vector<float> channel_plane(const scene::Image &source, Channel channel, platform::ThreadPool *pool)
        {
            const scene::ImageLevel &top = source.levels.front();
            const size_t stride = source_texel_size(source.format);
            std::vector<float> plane(size_t{ top.width } * top.height);
            for_rows(
                pool, top.height, top.width,
                [&](size_t first, size_t end)
                {
                    for (size_t i = first * top.width; i < end * top.width; ++i)
                    {
                        plane[i] = channel_value(top.pixels.data() + (i * stride), channel, source.format);
                    }
                }
            );
            return plane;
        }

        uint32_t wrapped(int64_t index, uint32_t size, scene::Wrap wrap)
        {
            const auto n = static_cast<int64_t>(size);
            switch (wrap)
            {
            case scene::Wrap::Repeat:
                return static_cast<uint32_t>(((index % n) + n) % n);
            case scene::Wrap::ClampToEdge:
                return static_cast<uint32_t>(std::clamp<int64_t>(index, 0, n - 1));
            case scene::Wrap::MirroredRepeat:
            {
                const int64_t period = 2 * n;
                const int64_t m = ((index % period) + period) % period;
                return static_cast<uint32_t>(m < n ? m : period - 1 - m);
            }
            }
            return 0;
        }

        // The neighbors before and after each index along one axis, wrapped as the sampler wraps.
        std::pair<std::vector<uint32_t>, std::vector<uint32_t>> neighbors(uint32_t size, scene::Wrap wrap)
        {
            std::vector<uint32_t> before(size);
            std::vector<uint32_t> after(size);
            for (uint32_t i = 0; i < size; ++i)
            {
                before[i] = wrapped(int64_t{ i } - 1, size, wrap);
                after[i] = wrapped(int64_t{ i } + 1, size, wrap);
            }
            return { std::move(before), std::move(after) };
        }

        // A tangent-space normal map in glTF's convention from the heights in the job's channel:
        // +X along increasing u, +Y along increasing v, encoded n * 0.5 + 0.5.
        PreparedImage normal_map(const scene::Image &source, const ImageJob &job, platform::ThreadPool *pool)
        {
            PreparedImage out;
            out.format = TexelFormat::RGBA8;
            out.linear = true;
            const scene::ImageLevel &top = source.levels.front();
            lay_out_levels(out, top.width, top.height);
            const std::vector<float> height = channel_plane(source, job.channel, pool);
            const auto [left, right] = neighbors(top.width, job.wrap_u);
            const auto [up, down] = neighbors(top.height, job.wrap_v);
            const size_t width = top.width;
            for_rows(
                pool, top.height, top.width,
                [&](size_t first, size_t end)
                {
                    for (size_t y = first; y < end; ++y)
                    {
                        const float *above = height.data() + (up[y] * width);
                        const float *row = height.data() + (y * width);
                        const float *below = height.data() + (down[y] * width);
                        uint8_t *texel = out.texels.data() + (y * width * 4);
                        for (size_t x = 0; x < width; ++x, texel += 4)
                        {
                            const uint32_t l = left[x];
                            const uint32_t r = right[x];
                            // Sobel, divided by 8 so a ramp rising g per texel gives g.
                            const float along_x =
                                ((above[r] + (2.0f * row[r]) + below[r]) - (above[l] + (2.0f * row[l]) + below[l])) /
                                8.0f;
                            const float along_rows = ((below[l] + (2.0f * below[x]) + below[r]) -
                                                      (above[l] + (2.0f * above[x]) + above[r])) /
                                                     8.0f;
                            // Row 0 is the top (v = 1), so the height rises along v by -along_rows.
                            std::array<float, 3> n = { -job.bump_scale * along_x, job.bump_scale * along_rows, 1.0f };
                            const float squared = (n[0] * n[0]) + (n[1] * n[1]) + 1.0f;
                            if (std::isfinite(squared))
                            {
                                const float inverse_length = 1.0f / std::sqrt(squared);
                                std::ranges::transform(
                                    n, n.begin(), [inverse_length](float c) { return c * inverse_length; }
                                );
                            }
                            else
                            {
                                n = { 0.0f, 0.0f, 1.0f };
                            }
                            for (size_t c = 0; c < 3; ++c)
                            {
                                texel[c] = unorm8((n[c] * 0.5f) + 0.5f);
                            }
                            texel[3] = UINT8_MAX;
                        }
                    }
                }
            );
            generate_mips(out, MipOptions{ .normal = true }, pool);
            return out;
        }

        // Roughness in R from the Phong exponent `shininess` times the job's channel, through the
        // mapping materials use for a constant exponent; the roughness slot reads R.
        PreparedImage roughness_map(const scene::Image &source, const ImageJob &job, platform::ThreadPool *pool)
        {
            PreparedImage out;
            out.format = TexelFormat::RGBA8;
            out.linear = true;
            const scene::ImageLevel &top = source.levels.front();
            lay_out_levels(out, top.width, top.height);
            const size_t stride = source_texel_size(source.format);
            for_rows(
                pool, top.height, top.width,
                [&](size_t first, size_t end)
                {
                    for (size_t i = first * top.width; i < end * top.width; ++i)
                    {
                        float exponent =
                            job.shininess * channel_value(top.pixels.data() + (i * stride), job.channel, source.format);
                        exponent = std::isfinite(exponent) ? std::max(exponent, 0.0f) : 0.0f;
                        uint8_t *texel = out.texels.data() + (i * 4);
                        texel[0] = unorm8(phong_roughness(exponent));
                        texel[1] = 0;
                        texel[2] = 0;
                        texel[3] = UINT8_MAX;
                    }
                }
            );
            generate_mips(out, MipOptions{}, pool);
            return out;
        }

        PreparedImage
        prepare_image(scene::Scene &scene, const ImageJob &job, bool last_reader, platform::ThreadPool *pool)
        {
            scene::Image &source = scene.images[job.image];
            switch (job.source)
            {
            case TextureUse::Source::Scene:
                break;
            case TextureUse::Source::BumpToNormal:
                return normal_map(source, job, pool);
            case TextureUse::Source::ShininessToRoughness:
                return roughness_map(source, job, pool);
            }
            return scene_image(source, job, last_reader, pool);
        }

        std::string describe(const scene::Image &image, uint32_t index)
        {
            if (!image.uri.empty())
            {
                return "image '" + image.uri + "'";
            }
            if (!image.name.empty())
            {
                return "image '" + image.name + "'";
            }
            return "image #" + std::to_string(index);
        }

        std::string number(float value)
        {
            std::array<char, 32> text = {};
            std::snprintf(text.data(), text.size(), "%g", static_cast<double>(value));
            return text.data();
        }

        std::string shared_cutoff_note(const scene::Scene &scene, const ImageJob &job)
        {
            std::string line = describe(scene.images[job.image], job.image) + ": alpha cutoffs ";
            for (size_t i = 0; i < job.cutoffs.size(); ++i)
            {
                line += (i == 0 ? "" : ", ") + number(job.cutoffs[i]);
            }
            return line + " share it, mips keep coverage for their mean " + number(coverage_cutoff(job.cutoffs));
        }
    } // namespace

    TextureResult prepare_textures(
        scene::Scene &scene,
        const MaterialResult &materials,
        uint32_t max_anisotropy,
        platform::ThreadPool *pool,
        platform::Progress *progress
    )
    {
        const auto stopped = [progress] { return progress != nullptr && progress->cancelled(); };
        if (stopped())
        {
            return {};
        }
        TextureResult out;
        std::vector<ImageJob> jobs;
        std::map<ImageKey, uint32_t> job_index;
        std::map<std::tuple<Filter, Filter, Filter, Wrap, Wrap, float>, uint32_t> sampler_index;
        out.textures.reserve(materials.textures.size());
        for (const TextureUse &use : materials.textures)
        {
            const scene::Sampler sampler =
                use.sampler < scene.samplers.size() ? scene.samplers[use.sampler] : scene::Sampler{};
            const bool color = use.srgb && scene.images[use.image].format != scene::PixelFormat::RGBA8;
            ImageKey key{ use.source,          use.image,           Channel::R, 0.0f,       0.0f,
                          scene::Wrap::Repeat, scene::Wrap::Repeat, color,      use.blended };
            switch (use.source)
            {
            case TextureUse::Source::Scene:
                break;
            case TextureUse::Source::BumpToNormal:
                // The Sobel filter reads across the edges as the sampler wraps.
                key = { use.source,     use.image,      use.channel, use.bump_scale, 0.0f,
                        sampler.wrap_s, sampler.wrap_t, false,       false };
                break;
            case TextureUse::Source::ShininessToRoughness:
                key = { use.source,          use.image,           use.channel, 0.0f, use.shininess,
                        scene::Wrap::Repeat, scene::Wrap::Repeat, false,       false };
                break;
            }
            const auto [found, inserted] = job_index.try_emplace(key, static_cast<uint32_t>(jobs.size()));
            if (inserted)
            {
                ImageJob job;
                std::tie(
                    job.source, job.image, job.channel, job.bump_scale, job.shininess, job.wrap_u, job.wrap_v,
                    std::ignore, std::ignore
                ) = key;
                jobs.push_back(std::move(job));
            }
            if (use.source == TextureUse::Source::Scene)
            {
                ImageJob &job = jobs[found->second];
                job.srgb = job.srgb || use.srgb;
                job.linear = job.linear || use.linear;
                job.cutoffs.insert(job.cutoffs.end(), use.coverage_cutoffs.begin(), use.coverage_cutoffs.end());
            }

            const Sampler prepared = prepared_sampler(sampler, max_anisotropy);
            const auto sampler_key = std::make_tuple(
                prepared.mag, prepared.min, prepared.mip, prepared.wrap_u, prepared.wrap_v, prepared.anisotropy
            );
            const auto [slot, added] =
                sampler_index.try_emplace(sampler_key, static_cast<uint32_t>(out.samplers.size()));
            if (added)
            {
                out.samplers.push_back(prepared);
            }
            out.textures.push_back(Texture{ found->second, slot->second });
        }
        for (ImageJob &job : jobs)
        {
            std::ranges::sort(job.cutoffs);
            const auto [first, last] = std::ranges::unique(job.cutoffs);
            job.cutoffs.erase(first, last);
            if (job.cutoffs.size() > 1)
            {
                out.notes.push_back(shared_cutoff_note(scene, job));
            }
        }

        // Jobs left to read each scene image; an image-based light's faces never reach zero.
        std::vector<std::atomic<uint32_t>> readers(scene.images.size());
        for (const ImageJob &job : jobs)
        {
            readers[job.image].fetch_add(1, std::memory_order_relaxed);
        }
        for (const scene::ImageBasedLight &light : scene.image_based_lights)
        {
            for (const std::array<uint32_t, 6> &faces : light.specular_images)
            {
                for (const uint32_t face : faces)
                {
                    if (face < readers.size())
                    {
                        readers[face].fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }

        out.images.resize(jobs.size());
        if (progress != nullptr && !jobs.empty())
        {
            progress->begin("textures", jobs.size());
        }
        const auto run = [&](size_t i)
        {
            if (stopped())
            {
                return;
            }
            // Jobs release an image only after reading it, so at 1 no other job reads it.
            const bool last_reader = readers[jobs[i].image].load(std::memory_order_acquire) == 1;
            out.images[i] = prepare_image(scene, jobs[i], last_reader, pool);
            // acq_rel: the last reader frees the levels only after every other job finished
            // reading them.
            if (readers[jobs[i].image].fetch_sub(1, std::memory_order_acq_rel) == 1)
            {
                scene.images[jobs[i].image].levels = {};
            }
            if (progress != nullptr)
            {
                progress->advance();
            }
        };
        // A job holds its prepared chain and float planes until it ends, so jobs run in batches,
        // largest first, whose source images add up to an eighth of all of them, or one job.
        // Against every job at once this took FlightHelmet's peak from 720 to 360 MB and
        // JungleRuins' from 13.0 to 9.4 GB, for 45 ms more startup on Sponza. A quarter left
        // FlightHelmet at 404 MB; a sixteenth slowed Sponza and JungleRuins further.
        std::vector<size_t> cost(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i)
        {
            cost[i] = scene.images[jobs[i].image].levels.front().pixels.size();
        }
        const size_t budget = std::accumulate(cost.begin(), cost.end(), size_t{ 0 }) / 8;
        std::vector<size_t> order(jobs.size());
        std::iota(order.begin(), order.end(), size_t{ 0 });
        std::ranges::stable_sort(order, std::ranges::greater{}, [&](size_t i) { return cost[i]; });
        for (size_t first = 0; first < order.size();)
        {
            size_t last = first + 1;
            size_t bytes = cost[order[first]];
            while (last < order.size() && bytes + cost[order[last]] <= budget)
            {
                bytes += cost[order[last]];
                ++last;
            }
            const auto batch = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t k = begin; k < end; ++k)
                {
                    run(order[first + k]);
                }
            };
            if (pool == nullptr)
            {
                batch(0, last - first, 0);
            }
            else
            {
                pool->parallel_for(last - first, 1, batch);
            }
            first = last;
        }
        if (stopped())
        {
            return {};
        }
        return out;
    }
} // namespace prep
