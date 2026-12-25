#pragma once

// Keeps a function out of line: a rarely taken path out of a hot caller, or a kernel that
// tools/check_vectorized.py finds by its symbol.
#define RASTERMINAL_NOINLINE __attribute__((noinline))

// Compiles a function once for all callers, for code that must round the same way wherever it is
// called from: under fast math each inlined copy can sum in an order of its own. GCC also clones
// noinline functions for constant arguments, which noipa stops.
#if __has_attribute(noipa)
#define RASTERMINAL_ONE_COPY __attribute__((noipa))
#else
#define RASTERMINAL_ONE_COPY __attribute__((noinline))
#endif

// Inlines a function the compiler would leave out of line. Each use says why the call costs.
#define RASTERMINAL_ALWAYS_INLINE inline __attribute__((always_inline))
