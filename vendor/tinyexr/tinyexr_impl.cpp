// Compiles the tinyexr implementation (decode only, through src/import/decode/exr.cpp). Like
// basisu_impl.cpp, the TU is built with blanket warning suppression (-w / /w) from
// CMakeLists.txt: MSVC reports unreachable code in it at link-time code generation, where a
// pragma around the include does not reach.
//
// ZIP-compressed images inflate through the vendored miniz; tinyexr's own threads and OpenMP
// stay off, since the importer already decodes images in parallel.

#define TINYEXR_USE_MINIZ 1
#define TINYEXR_USE_THREAD 0
#define TINYEXR_USE_OPENMP 0
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"
