#pragma once

// Keeps a function out of line: a rarely taken path out of a hot caller, or a kernel that
// tools/check_vectorized.py finds by its symbol.
#if defined(_MSC_VER) && !defined(__clang__)
#define RASTERMINAL_NOINLINE __declspec(noinline)
#else
#define RASTERMINAL_NOINLINE __attribute__((noinline))
#endif
