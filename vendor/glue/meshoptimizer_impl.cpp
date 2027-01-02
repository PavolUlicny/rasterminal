// Suppress warnings from vendored code on GCC/Clang.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wfloat-conversion"
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#pragma GCC diagnostic ignored "-Wold-style-cast"
#pragma GCC diagnostic ignored "-Wcast-align"
// GCC's optimizer reports a false null-dereference in simplifier.cpp's hash probe at ILP32 -O3.
#pragma GCC diagnostic ignored "-Wnull-dereference"
#if !defined(__clang__)
#pragma GCC diagnostic ignored "-Wuseless-cast"
#endif
#endif

#include "../meshoptimizer/src/allocator.cpp"
#include "../meshoptimizer/src/clusterizer.cpp"
#include "../meshoptimizer/src/indexanalyzer.cpp"
#include "../meshoptimizer/src/indexcodec.cpp"
#include "../meshoptimizer/src/indexgenerator.cpp"
#include "../meshoptimizer/src/meshletcodec.cpp"
#include "../meshoptimizer/src/meshletutils.cpp"
#include "../meshoptimizer/src/opacitymap.cpp"
#include "../meshoptimizer/src/overdrawoptimizer.cpp"
#include "../meshoptimizer/src/partition.cpp"
#include "../meshoptimizer/src/quantization.cpp"
#include "../meshoptimizer/src/rasterizer.cpp"
#include "../meshoptimizer/src/remesher.cpp"
#include "../meshoptimizer/src/simplifier.cpp"
#include "../meshoptimizer/src/spatialorder.cpp"
#include "../meshoptimizer/src/stripifier.cpp"
#include "../meshoptimizer/src/tangentspace.cpp"
#include "../meshoptimizer/src/vcacheoptimizer.cpp"
#include "../meshoptimizer/src/vertexcodec.cpp"
#include "../meshoptimizer/src/vertexfilter.cpp"
#include "../meshoptimizer/src/vfetchoptimizer.cpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
