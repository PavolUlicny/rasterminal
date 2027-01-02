// Unity shim that compiles the basis_universal transcoder (decode-only).
//
// Like meshoptimizer_impl.cpp and draco_impl.cpp,
// the transcoder .cpp is compiled directly rather than reached through -isystem.
// This TU is large and trips a long, compiler-specific set of
// warnings that would change on every upstream bump, so instead of a pragma list it is
// built with blanket warning suppression (-w / /w) applied per-TU in the build files
// (src/CMakeLists.txt), the same treatment the vendored zstd C TU gets. We do
// not audit vendored code; refresh from upstream instead (see vendor/README.md).
//
// Configuration: rasterminal only transcodes to cTFRGBA32, which both backends sample, so the
// writers of GPU block formats and their lookup tables are left out. Every source format stays.

#define BASISD_SUPPORT_KTX2 1
#define BASISD_SUPPORT_KTX2_ZSTD 1

#define BASISD_SUPPORT_ASTC 0
#define BASISD_SUPPORT_ATC 0
#define BASISD_SUPPORT_BC7 0
#define BASISD_SUPPORT_DXT1 0
#define BASISD_SUPPORT_DXT5A 0
#define BASISD_SUPPORT_ETC2_EAC_A8 0
#define BASISD_SUPPORT_ETC2_EAC_RG11 0
#define BASISD_SUPPORT_FULL_ETC2_ENCODER 0
#define BASISD_SUPPORT_FXT1 0
#define BASISD_SUPPORT_PVRTC1 0
#define BASISD_SUPPORT_PVRTC2 0

#include "../basisu/transcoder/basisu_transcoder.cpp"
