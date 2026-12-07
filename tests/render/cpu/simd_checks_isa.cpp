// The SIMD operations of one CPU level for test_simd.cpp, compiled once per level like
// src/render/cpu/kernels_isa.cpp.

#include "tests/render/cpu/simd_checks.h"

#include "src/math/dlinalg.h"

#include "src/render/cpu/isa_begin.h"

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/shared_math.h"

    namespace
    {
        using checks::SimdOp;
        using simd::f32x8;
        using simd::i32x8;
        using simd::m32x8;
        using simd::u32x8;

        f32x8 lf(const uint32_t *p) noexcept
        {
            return simd::as_f32(simd::loadu(p));
        }
        i32x8 li(const uint32_t *p) noexcept
        {
            return simd::as_i32(simd::loadu(p));
        }
        u32x8 lu(const uint32_t *p) noexcept
        {
            return simd::loadu(p);
        }
        m32x8 lm(const uint32_t *p) noexcept
        {
            return li(p) < 0;
        }
        u32x8 from_mask(const m32x8 &m) noexcept
        {
            return simd::select(m, u32x8(~0u), u32x8(0u));
        }

        // One group of eight lanes.
        u32x8 apply8(SimdOp op, const uint32_t *m, const uint32_t *a, const uint32_t *b, int shift) noexcept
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

        void RASTERMINAL_KERNEL_CALL apply(
            SimdOp op, const uint32_t *m, const uint32_t *a, const uint32_t *b, uint32_t *out, size_t count, int shift
        ) noexcept
        {
            for (size_t i = 0; i < count; i += 8)
            {
                switch (op)
                {
                case SimdOp::BroadcastF:
                    simd::storeu(out + i, simd::as_u32(f32x8(std::bit_cast<float>(a[i]))));
                    break;
                case SimdOp::BroadcastI:
                    simd::storeu(out + i, simd::as_u32(i32x8(std::bit_cast<int32_t>(a[i]))));
                    break;
                case SimdOp::BroadcastU:
                    simd::storeu(out + i, u32x8(a[i]));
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

        void RASTERMINAL_KERNEL_CALL gather_f32(const float *base, const int32_t *index, float *out) noexcept
        {
            simd::storeu(out, simd::gather(base, simd::loadu(index)));
        }
        void RASTERMINAL_KERNEL_CALL gather_i32(const int32_t *base, const int32_t *index, int32_t *out) noexcept
        {
            simd::storeu(out, simd::gather(base, simd::loadu(index)));
        }
        void RASTERMINAL_KERNEL_CALL store_masked_f32(float *dst, const int32_t *mask, const float *src) noexcept
        {
            simd::store_masked(dst, simd::loadu(mask) < 0, simd::loadu(src));
        }
        void RASTERMINAL_KERNEL_CALL store_masked_i32(int32_t *dst, const int32_t *mask, const int32_t *src) noexcept
        {
            simd::store_masked(dst, simd::loadu(mask) < 0, simd::loadu(src));
        }

        void RASTERMINAL_KERNEL_CALL lengths(double *global, float *shared_scalar, float *shared_wide) noexcept
        {
            *global = ::length(dvec3{ 3.0, 4.0, 12.0 });
            *shared_scalar = scalar::length(scalar::real3(3.0f, 4.0f, 12.0f));
            alignas(32) float lanes[8]{};
            simd::store(lanes, wide::length(wide::real3(3.0f, 4.0f, 12.0f)));
            *shared_wide = lanes[0];
        }
    } // namespace

    constinit const checks::SimdOps simd_ops{
        &apply, &gather_f32, &gather_i32, &store_masked_f32, &store_masked_i32, &lengths,
    };
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"
