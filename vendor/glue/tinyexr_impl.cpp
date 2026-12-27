// Compiles the tinyexr implementation (decode only, through src/import/decode/exr.cpp). Like
// basisu_impl.cpp, the TU is built with blanket warning suppression (-w / /w) from
// src/CMakeLists.txt.
//
// ZIP-compressed images inflate through the vendored miniz; tinyexr's own threads and OpenMP
// stay off, since the importer already decodes images in parallel.

#define TINYEXR_USE_MINIZ 1
#define TINYEXR_USE_THREAD 0
#define TINYEXR_USE_OPENMP 0
#define TINYEXR_IMPLEMENTATION
#include "../tinyexr/tinyexr.h"
