#pragma once

// Keeps a function out of line: a rarely taken path out of a hot caller, or a kernel that
// tools/check_vectorized.py finds by its symbol.
#define RASTERMINAL_NOINLINE __attribute__((noinline))

// Inlines a function the compiler would leave out of line. Each use says why the call costs.
#define RASTERMINAL_ALWAYS_INLINE inline __attribute__((always_inline))
