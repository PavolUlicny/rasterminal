// The SIMD operations of one CPU level for test_simd.cpp, compiled once per level like
// src/render/cpu/kernels_isa.cpp.

#include "tests/render/cpu/simd_checks.h"

#include "src/render/cpu/kernels.h"
#include "src/math/dlinalg.h"

#include <array>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "tests/render/cpu/simd_checks_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/simd/simd.h"
#include "src/render/cpu/simd/texel.h"

#include "src/render/cpu/math/shared_math.h"

    namespace
    {
        using checks::SimdOp;
        using simd::f32v;
        using simd::i32v;
        using simd::m32v;
        using simd::u32v;

        static_assert(alignof(std::array<f32v, 3>) == alignof(f32v));
        // Theirs hold bare vectors, whose own alignment Microsoft's std::array would lose.
        static_assert(alignof(std::array<simd::LinearSum, 2>) == alignof(f32v));
        static_assert(alignof(std::array<simd::SrgbSum, 2>) == alignof(f32v));

        f32v lf(const uint32_t *p) noexcept
        {
            return simd::as_f32(simd::loadu(p));
        }
        i32v li(const uint32_t *p) noexcept
        {
            return simd::as_i32(simd::loadu(p));
        }
        u32v lu(const uint32_t *p) noexcept
        {
            return simd::loadu(p);
        }
        m32v lm(const uint32_t *p) noexcept
        {
            return li(p) < 0;
        }
        u32v from_mask(const m32v &m) noexcept
        {
            return simd::select(m, u32v(~0u), u32v(0u));
        }

        // One group of eight lanes.
        u32v apply8(SimdOp op, const uint32_t *m, const uint32_t *a, const uint32_t *b, int shift) noexcept
        {
            using simd::as_u32;
            switch (op)
            {
            case SimdOp::AddF:
                return as_u32(lf(a) + lf(b));
            case SimdOp::SubF:
                return as_u32(lf(a) - lf(b));
            case SimdOp::MulF:
                return as_u32(lf(a) * lf(b));
            case SimdOp::DivF:
                return as_u32(lf(a) / lf(b));
            case SimdOp::MinF:
                return as_u32(simd::min(lf(a), lf(b)));
            case SimdOp::MaxF:
                return as_u32(simd::max(lf(a), lf(b)));
            case SimdOp::NegF:
                return as_u32(-lf(a));
            case SimdOp::AbsF:
                return as_u32(simd::abs(lf(a)));
            case SimdOp::FloorF:
                return as_u32(simd::floor(lf(a)));
            case SimdOp::SqrtF:
                return as_u32(simd::sqrt(lf(a)));
            case SimdOp::BroadcastF:
            case SimdOp::BroadcastI:
            case SimdOp::BroadcastU:
                break;
            case SimdOp::EqF:
                return from_mask(lf(a) == lf(b));
            case SimdOp::NeF:
                return from_mask(lf(a) != lf(b));
            case SimdOp::LtF:
                return from_mask(lf(a) < lf(b));
            case SimdOp::LeF:
                return from_mask(lf(a) <= lf(b));
            case SimdOp::GtF:
                return from_mask(lf(a) > lf(b));
            case SimdOp::GeF:
                return from_mask(lf(a) >= lf(b));
            case SimdOp::TruncF:
                return as_u32(simd::trunc_to_i32(lf(a)));
            case SimdOp::RoundF:
                return as_u32(simd::round_to_i32(lf(a)));
            case SimdOp::AsI32F:
                return as_u32(simd::as_i32(lf(a)));
            case SimdOp::AsU32F:
                return as_u32(lf(a));
            case SimdOp::ToF32I:
                return as_u32(simd::to_f32(li(a)));
            case SimdOp::AsF32I:
                return as_u32(simd::as_f32(li(a)));
            case SimdOp::AsF32U:
                return as_u32(simd::as_f32(lu(a)));
            case SimdOp::AddI:
                return as_u32(li(a) + li(b));
            case SimdOp::SubI:
                return as_u32(li(a) - li(b));
            case SimdOp::MulI:
                return as_u32(li(a) * li(b));
            case SimdOp::AndI:
                return as_u32(li(a) & li(b));
            case SimdOp::OrI:
                return as_u32(li(a) | li(b));
            case SimdOp::XorI:
                return as_u32(li(a) ^ li(b));
            case SimdOp::MinI:
                return as_u32(simd::min(li(a), li(b)));
            case SimdOp::MaxI:
                return as_u32(simd::max(li(a), li(b)));
            case SimdOp::NegI:
                return as_u32(-li(a));
            case SimdOp::NotI:
                return as_u32(~li(a));
            case SimdOp::AbsI:
                return as_u32(simd::abs(li(a)));
            case SimdOp::ShlI:
                return as_u32(li(a) << shift);
            case SimdOp::SraI:
                return as_u32(li(a) >> shift);
            case SimdOp::AsU32I:
                return as_u32(li(a));
            case SimdOp::AsI32U:
                return as_u32(simd::as_i32(lu(a)));
            case SimdOp::EqI:
                return from_mask(li(a) == li(b));
            case SimdOp::NeI:
                return from_mask(li(a) != li(b));
            case SimdOp::LtI:
                return from_mask(li(a) < li(b));
            case SimdOp::LeI:
                return from_mask(li(a) <= li(b));
            case SimdOp::GtI:
                return from_mask(li(a) > li(b));
            case SimdOp::GeI:
                return from_mask(li(a) >= li(b));
            case SimdOp::AddU:
                return lu(a) + lu(b);
            case SimdOp::SubU:
                return lu(a) - lu(b);
            case SimdOp::MulU:
                return lu(a) * lu(b);
            case SimdOp::AndU:
                return lu(a) & lu(b);
            case SimdOp::OrU:
                return lu(a) | lu(b);
            case SimdOp::XorU:
                return lu(a) ^ lu(b);
            case SimdOp::MinU:
                return simd::min(lu(a), lu(b));
            case SimdOp::MaxU:
                return simd::max(lu(a), lu(b));
            case SimdOp::NotU:
                return ~lu(a);
            case SimdOp::ShlU:
                return lu(a) << shift;
            case SimdOp::ShrU:
                return lu(a) >> shift;
            case SimdOp::EqU:
                return from_mask(lu(a) == lu(b));
            case SimdOp::NeU:
                return from_mask(lu(a) != lu(b));
            case SimdOp::LtU:
                return from_mask(lu(a) < lu(b));
            case SimdOp::LeU:
                return from_mask(lu(a) <= lu(b));
            case SimdOp::GtU:
                return from_mask(lu(a) > lu(b));
            case SimdOp::GeU:
                return from_mask(lu(a) >= lu(b));
            case SimdOp::SelectF:
                return as_u32(simd::select(lm(m), lf(a), lf(b)));
            case SimdOp::SelectI:
                return as_u32(simd::select(lm(m), li(a), li(b)));
            case SimdOp::SelectU:
                return simd::select(lm(m), lu(a), lu(b));
            case SimdOp::AndM:
                return from_mask(lm(a) & lm(b));
            case SimdOp::OrM:
                return from_mask(lm(a) | lm(b));
            case SimdOp::XorM:
                return from_mask(lm(a) ^ lm(b));
            case SimdOp::NotM:
                return from_mask(~lm(a));
            case SimdOp::BitmaskM:
                return { simd::bitmask(lm(a)) };
            case SimdOp::AnyM:
                return { simd::any(lm(a)) ? 1u : 0u };
            case SimdOp::AllM:
                return { simd::all(lm(a)) ? 1u : 0u };
            case SimdOp::LoadStoreF:
            case SimdOp::LoadStoreI:
            case SimdOp::LoadStoreU:
                break;
            }
            return { 0u };
        }

        // Through aligned arrays of the operand type.
        template <class T> void load_store(const uint32_t *a, uint32_t *out) noexcept
        {
            alignas(32) T in[8]{};
            alignas(32) T stored[8]{};
            std::memcpy(in, a, sizeof in);
            simd::store(stored, simd::load(in));
            std::memcpy(out, stored, sizeof stored);
        }

        void apply(
            SimdOp op, const uint32_t *m, const uint32_t *a, const uint32_t *b, uint32_t *out, size_t count, int shift
        ) noexcept
        {
            for (size_t i = 0; i < count; i += 8)
            {
                switch (op)
                {
                case SimdOp::BroadcastF:
                    simd::storeu(out + i, simd::as_u32(f32v(std::bit_cast<float>(a[i]))));
                    break;
                case SimdOp::BroadcastI:
                    simd::storeu(out + i, simd::as_u32(i32v(std::bit_cast<int32_t>(a[i]))));
                    break;
                case SimdOp::BroadcastU:
                    simd::storeu(out + i, u32v(a[i]));
                    break;
                case SimdOp::LoadStoreF:
                    load_store<float>(a + i, out + i);
                    break;
                case SimdOp::LoadStoreI:
                    load_store<int32_t>(a + i, out + i);
                    break;
                case SimdOp::LoadStoreU:
                    load_store<uint32_t>(a + i, out + i);
                    break;
                default:
                    simd::storeu(out + i, apply8(op, m + i, a + i, b + i, shift));
                    break;
                }
            }
        }

        void gather_f32(const float *base, const int32_t *index, float *out) noexcept
        {
            simd::storeu(out, simd::gather(base, simd::loadu(index)));
        }
        void gather_i32(const int32_t *base, const int32_t *index, int32_t *out) noexcept
        {
            simd::storeu(out, simd::gather(base, simd::loadu(index)));
        }
        void gather_pair_f32(const float *base, const int32_t *index, float *out) noexcept
        {
            const simd::Pair<simd::f32v> pair = simd::gather_pair(base, simd::loadu(index));
            simd::storeu(out, pair.first);
            simd::storeu(out + 8, pair.second);
        }
        void gather_pair_i32(const int32_t *base, const int32_t *index, int32_t *out) noexcept
        {
            const simd::Pair<simd::i32v> pair = simd::gather_pair(base, simd::loadu(index));
            simd::storeu(out, pair.first);
            simd::storeu(out + 8, pair.second);
        }
        void store_masked_f32(float *dst, const int32_t *mask, const float *src) noexcept
        {
            simd::store_masked(dst, simd::loadu(mask) < 0, simd::loadu(src));
        }
        void store_masked_i32(int32_t *dst, const int32_t *mask, const int32_t *src) noexcept
        {
            simd::store_masked(dst, simd::loadu(mask) < 0, simd::loadu(src));
        }

        void load_deinterleaved3(const float *p, float *out) noexcept
        {
            const simd::Triple<simd::f32v> t = simd::load_deinterleaved3(p);
            simd::storeu(out, t.first);
            simd::storeu(out + 8, t.second);
            simd::storeu(out + 16, t.third);
        }

        void load_rows3(const float *const *rows, float *out) noexcept
        {
            f32v columns[3];
            simd::load_rows3([rows](int l) SIMD_LAMBDA { return rows[l]; }, columns);
            for (size_t c = 0; c < 3; ++c)
            {
                simd::storeu(out + (8 * c), columns[c]);
            }
        }
        void load_rows4(const float *const *rows, float *out) noexcept
        {
            f32v columns[4];
            simd::load_rows4([rows](int l) SIMD_LAMBDA { return rows[l]; }, columns);
            for (size_t c = 0; c < 4; ++c)
            {
                simd::storeu(out + (8 * c), columns[c]);
            }
        }
        void
        sum_triples(const float *const *rows, const float *left, const float *right, int count, float *out) noexcept
        {
            simd::TripleWeights weights[4];
            for (size_t n = 0; n < static_cast<size_t>(count); ++n)
            {
                simd::store(weights[n].left, simd::loadu(left + (size_t{ 8 } * n)));
                simd::store(weights[n].right, simd::loadu(right + (size_t{ 8 } * n)));
            }
            f32v sums[3];
            simd::sum_triples([rows](int n, int l) SIMD_LAMBDA { return rows[(n * 8) + l]; }, weights, count, sums);
            for (size_t c = 0; c < 3; ++c)
            {
                simd::storeu(out + (c * 8), sums[c]);
            }
        }
        void load_pairs(const int32_t *const *rows, int32_t *out) noexcept
        {
            const simd::Pair<i32v> pair = simd::load_pairs([rows](int l) SIMD_LAMBDA { return rows[l]; });
            simd::storeu(out, pair.first);
            simd::storeu(out + 8, pair.second);
        }
        void load_pairs_f32(const float *const *rows, float *out) noexcept
        {
            const simd::Pair<f32v> pair = simd::load_pairs([rows](int l) SIMD_LAMBDA { return rows[l]; });
            simd::storeu(out, pair.first);
            simd::storeu(out + 8, pair.second);
        }
        void store_rows8(uint32_t *const *rows, const uint32_t *columns) noexcept
        {
            u32v column[8];
            for (size_t c = 0; c < 8; ++c)
            {
                column[c] = simd::loadu(columns + (8 * c));
            }
            simd::store_rows8([rows](int l) SIMD_LAMBDA -> void * { return rows[l]; }, column);
        }
        void load_interleaved2_f32(const float *p, float *out) noexcept
        {
            const simd::Pair<f32v> pair = simd::load_interleaved2(p);
            simd::storeu(out, pair.first);
            simd::storeu(out + 8, pair.second);
        }
        void load_interleaved2_i32(const int32_t *p, int32_t *out) noexcept
        {
            const simd::Pair<i32v> pair = simd::load_interleaved2(p);
            simd::storeu(out, pair.first);
            simd::storeu(out + 8, pair.second);
        }
        void store_interleaved2(int32_t *out, const int32_t *a, const int32_t *b) noexcept
        {
            simd::store_interleaved2(out, simd::loadu(a), simd::loadu(b));
        }
        void store_compressed(uint32_t *out, const int32_t *mask, const uint32_t *a) noexcept
        {
            simd::store_compressed(out, simd::loadu(a), simd::loadu(mask) < 0);
        }
        void store_compressed_f32(float *out, uint32_t bits, const float *a) noexcept
        {
            simd::store_compressed(out, simd::loadu(a), simd::lanes_of(bits));
        }
        void load_expanded(const float *p, uint32_t bits, float *out) noexcept
        {
            simd::storeu(out, simd::load_expanded(p, simd::lanes_of(bits)));
        }
        void pack16(const int32_t *a, const int32_t *b, int32_t *out) noexcept
        {
            simd::storeu(out, simd::pack16(simd::loadu(a), simd::loadu(b)));
        }
        void unpack16(const int32_t *pairs, int32_t *out) noexcept
        {
            const simd::Pair<i32v> values = simd::unpack16(simd::loadu(pairs));
            simd::storeu(out, values.first);
            simd::storeu(out + 8, values.second);
        }
        void dot16(const int32_t *a, const int32_t *b, int32_t *out) noexcept
        {
            simd::storeu(out, simd::dot16(simd::loadu(a), simd::loadu(b)));
        }
        void texel_sums(const checks::TexelQuads &quads, checks::TexelSums &out) noexcept
        {
            const auto words = [&quads](int /*lane*/) { return quads.words; };
            simd::LinearSum linear;
            simd::SrgbSum srgb;
            linear.clear();
            srgb.clear();
            simd::ChannelSum channel[4] = { simd::ChannelSum(0), simd::ChannelSum(1), simd::ChannelSum(2),
                                            simd::ChannelSum(3) };
            for (size_t k = 0; k < quads.count; ++k)
            {
                simd::TexelQuad quad;
                quad.top = simd::loadu(quads.left[k][0].data());
                quad.bottom = simd::loadu(quads.left[k][1].data());
                const i32v top_right = simd::loadu(quads.right[k][0].data());
                const i32v bottom_right = simd::loadu(quads.right[k][1].data());
                quad.split = (top_right != quad.top + 1) | (bottom_right != quad.bottom + 1);
                quad.any_split = simd::any(quad.split);
                if (quad.any_split)
                {
                    quad.top_right = top_right;
                    quad.bottom_right = bottom_right;
                }
                quad.across = simd::loadu(quads.across[k].data());
                quad.high = simd::loadu(quads.weight[k][0].data());
                quad.low = simd::loadu(quads.weight[k][1].data());
                linear.add(words, quad, simd::LinearSum::Weights(quad));
                srgb.add(words, quad, simd::SrgbSum::Weights(quad));
                for (simd::ChannelSum &sum : channel)
                {
                    sum.add(words, quad);
                }
            }
            f32v of_linear[4];
            f32v of_srgb[4];
            linear.result(of_linear);
            srgb.result(of_srgb);
            for (size_t c = 0; c < 4; ++c)
            {
                simd::storeu(out.linear[c].data(), of_linear[c]);
                simd::storeu(out.srgb[c].data(), of_srgb[c]);
                simd::storeu(out.channel[c].data(), channel[c].result());
            }
        }
        void doubles(const int32_t *a, const float *b, checks::F64Results &out) noexcept
        {
            using simd::f64v;
            const f64v x(simd::loadu(a));
            const f64v y(simd::loadu(b));
            simd::storeu(out.converted_a, simd::to_f32(x));
            simd::storeu(out.sum, simd::to_f32((x + y) - x));
            simd::storeu(out.product, simd::to_f32(x * y));
            simd::storeu(out.quotient, simd::to_f32(x / y));
            simd::storeu(out.larger, simd::to_f32(simd::max(x, y)));
            simd::storeu(out.larger_swapped, simd::to_f32(simd::max(y, x)));
            simd::storeu(out.magnitude, simd::to_f32(simd::abs(y)));
            simd::storeu(out.less, simd::as_i32(from_mask(x < y)));
            simd::storeu(out.equal, simd::as_i32(from_mask(x == y)));
        }

        void lengths(double *global, float *shared_scalar, float *shared_wide) noexcept
        {
            *global = ::length(dvec3{ 3.0, 4.0, 12.0 });
            *shared_scalar = scalar::length(scalar::real3(3.0f, 4.0f, 12.0f));
            alignas(32) float lanes[8]{};
            simd::store(lanes, wide::length(wide::real3(3.0f, 4.0f, 12.0f)));
            *shared_wide = lanes[0];
        }

#ifdef __GNUC__
        // Probes for tools/check_simd_codegen.py, which reads one level of each from the object of an
        // x86-64 or arm64 build. They apply the vectors' operations alone and in the mask shapes of
        // the kernels. Nothing calls them; `used` keeps them in the object.
        namespace codegen
        {
            [[gnu::used, gnu::noinline]] void compares_f32(const uint32_t *a, const uint32_t *b, uint32_t *out) noexcept
            {
                simd::storeu(out, from_mask(lf(a) == lf(b)));
                simd::storeu(out + 8, from_mask(lf(a) != lf(b)));
                simd::storeu(out + 16, from_mask(lf(a) < lf(b)));
                simd::storeu(out + 24, from_mask(lf(a) <= lf(b)));
                simd::storeu(out + 32, from_mask(lf(a) > lf(b)));
                simd::storeu(out + 40, from_mask(lf(a) >= lf(b)));
            }

            [[gnu::used, gnu::noinline]] void compares_i32(const uint32_t *a, const uint32_t *b, uint32_t *out) noexcept
            {
                simd::storeu(out, from_mask(li(a) == li(b)));
                simd::storeu(out + 8, from_mask(li(a) != li(b)));
                simd::storeu(out + 16, from_mask(li(a) < li(b)));
                simd::storeu(out + 24, from_mask(li(a) <= li(b)));
                simd::storeu(out + 32, from_mask(li(a) > li(b)));
                simd::storeu(out + 40, from_mask(li(a) >= li(b)));
            }

            [[gnu::used, gnu::noinline]] void compares_u32(const uint32_t *a, const uint32_t *b, uint32_t *out) noexcept
            {
                simd::storeu(out, from_mask(lu(a) == lu(b)));
                simd::storeu(out + 8, from_mask(lu(a) != lu(b)));
                simd::storeu(out + 16, from_mask(lu(a) < lu(b)));
                simd::storeu(out + 24, from_mask(lu(a) <= lu(b)));
                simd::storeu(out + 32, from_mask(lu(a) > lu(b)));
                simd::storeu(out + 40, from_mask(lu(a) >= lu(b)));
            }

            [[gnu::used, gnu::noinline]] void arithmetic(const uint32_t *a, const uint32_t *b, uint32_t *out) noexcept
            {
                using simd::as_u32;
                simd::storeu(out, as_u32(simd::min(lf(a), lf(b))));
                simd::storeu(out + 8, as_u32(simd::max(lf(a), lf(b))));
                simd::storeu(out + 16, as_u32(simd::floor(lf(a))));
                simd::storeu(out + 24, as_u32(simd::sqrt(lf(a)) + simd::abs(lf(b))));
                simd::storeu(out + 32, as_u32(simd::trunc_to_i32(lf(a)) + simd::round_to_i32(lf(b))));
                simd::storeu(out + 40, as_u32(simd::to_f32(li(a)) / lf(b)));
                simd::storeu(out + 48, as_u32(simd::min(li(a), li(b)) * simd::max(li(a), li(b))));
                simd::storeu(out + 56, as_u32(simd::abs(li(a)) + (li(b) >> 7) + (li(a) << 3)));
                simd::storeu(out + 64, simd::min(lu(a), lu(b)) * simd::max(lu(a), lu(b)));
                simd::storeu(out + 72, (lu(a) >> 16) ^ (lu(b) << 5));
            }

            // Compares combined and selected on, as the raster's coverage test and the shading's
            // material merge do.
            [[gnu::used, gnu::noinline]] void masks(const uint32_t *a, const uint32_t *b, uint32_t *out) noexcept
            {
                const m32v covered = ((li(a) | li(b)) >= 0) & (li(b) <= 7);
                const m32v pass = covered & (lf(b) > lf(a));
                simd::storeu(out, simd::as_u32(simd::select(pass, lf(b), lf(a))));
                simd::storeu(out + 8, simd::select(pass, u32v(5u), lu(b)));
                const m32v chosen = ((lf(a) < 0.5f) ^ (lu(b) != u32v(9u))) | ~(li(a) == li(b));
                simd::storeu(out + 16, simd::as_u32(simd::select(chosen, lf(a) * 2.0f, lf(b))));
            }

            [[gnu::used, gnu::noinline]] void reductions(const uint32_t *a, const uint32_t *b, uint32_t *out) noexcept
            {
                out[0] = simd::bitmask(lm(a) & (lf(b) < 1.0f));
                out[1] = simd::any(lm(a)) ? 1u : 0u;
                out[2] = simd::all(lm(b)) ? 1u : 0u;
            }
        } // namespace codegen
#endif
    } // namespace

    // HWY_EXPORT needs a name visible outside this namespace, and not noexcept.
    // NOLINTNEXTLINE(misc-use-internal-linkage)
    const checks::SimdOps *simd_ops()
    {
        static constexpr checks::SimdOps ops{
            .apply = &apply,
            .gather_f32 = &gather_f32,
            .gather_i32 = &gather_i32,
            .gather_pair_f32 = &gather_pair_f32,
            .gather_pair_i32 = &gather_pair_i32,
            .store_masked_f32 = &store_masked_f32,
            .store_masked_i32 = &store_masked_i32,
            .load_deinterleaved3 = &load_deinterleaved3,
            .load_rows3 = &load_rows3,
            .load_rows4 = &load_rows4,
            .sum_triples = &sum_triples,
            .load_pairs = &load_pairs,
            .load_pairs_f32 = &load_pairs_f32,
            .store_rows8 = &store_rows8,
            .load_interleaved2_f32 = &load_interleaved2_f32,
            .load_interleaved2_i32 = &load_interleaved2_i32,
            .store_interleaved2 = &store_interleaved2,
            .store_compressed = &store_compressed,
            .store_compressed_f32 = &store_compressed_f32,
            .load_expanded = &load_expanded,
            .pack16 = &pack16,
            .unpack16 = &unpack16,
            .dot16 = &dot16,
            .texel_sums = &texel_sums,
            .doubles = &doubles,
            .lengths = &lengths,
        };
        return &ops;
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"

#if HWY_ONCE
namespace render::cpu
{
    HWY_EXPORT(simd_ops);

    const checks::SimdOps &checks::simd_ops_at(const Kernels &kernels)
    {
        hwy::SetSupportedTargetsForTest(kernels.target);
        const SimdOps *ops = HWY_DYNAMIC_DISPATCH(simd_ops)();
        hwy::SetSupportedTargetsForTest(0);
        return *ops;
    }
} // namespace render::cpu
#endif
