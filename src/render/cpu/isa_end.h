// Closes the per-ISA region isa_begin.h opened. No include guard: a per-ISA source includes it
// once, after closing its level namespace.

#ifdef RASTERMINAL_ISA_AVX2
#ifdef __clang__
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
