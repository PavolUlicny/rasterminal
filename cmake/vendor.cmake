# The vendored libraries, and the definitions the project's code shares with them. Upstream files
# are never edited; ours are in vendor/glue/.

# Use one off_t ABI across every translation unit. This also permits files of 2 GB or more on
# 32-bit glibc. The define is inert where off_t is already 64-bit and on Windows.
add_compile_definitions(_FILE_OFFSET_BITS=64)

# Assimp is static and import-only. Native formats remain exclusive to their loaders.
# Function scope contains Assimp's variables and must precede the global miniz definitions.
function(rasterminal_add_assimp)
  set(BUILD_SHARED_LIBS OFF)
  set(ASSIMP_HUNTER_ENABLED OFF)
  set(ASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT ON)
  set(ASSIMP_BUILD_ALL_EXPORTERS_BY_DEFAULT OFF)
  set(ASSIMP_DOUBLE_PRECISION OFF)
  set(ASSIMP_NO_EXPORT ON)
  set(ASSIMP_BUILD_ASSIMP_TOOLS OFF)
  set(ASSIMP_BUILD_SAMPLES OFF)
  set(ASSIMP_BUILD_TESTS OFF)
  set(ASSIMP_BUILD_DOCS OFF)
  set(ASSIMP_INSTALL OFF)
  set(ASSIMP_WARNINGS_AS_ERRORS OFF)
  set(ASSIMP_BUILD_USE_CCACHE OFF)
  set(ASSIMP_INJECT_DEBUG_POSTFIX OFF)
  set(ASSIMP_IGNORE_GIT_HASH ON)
  set(ASSIMP_BUILD_ZLIB ON)
  set(ZLIB_FOUND FALSE)
  set(ASSIMP_BUILD_DRACO OFF)
  foreach(format IN ITEMS NONFREE_C4D M3D USD VRML OBJ PLY STL GLTF FBX OFF)
    set(ASSIMP_BUILD_${format}_IMPORTER OFF)
  endforeach()
  add_subdirectory(vendor/assimp EXCLUDE_FROM_ALL)
  # Assimp asks for this Clang warning by the C++ compiler alone, and zlib may build with a C
  # compiler that rejects it.
  foreach(target IN ITEMS assimp zlibstatic)
    get_target_property(options ${target} COMPILE_OPTIONS)
    if(options)
      list(REMOVE_ITEM options -Wunsafe-buffer-usage)
      set_target_properties(${target} PROPERTIES COMPILE_OPTIONS "${options}")
    endif()
  endforeach()
  rasterminal_disable_ipo(assimp)
  rasterminal_disable_ipo(zlibstatic)
  target_compile_options(zlibstatic PRIVATE -w)
  # zlib undefines _FILE_OFFSET_BITS, and glibc rejects the _TIME_BITS=64 that Ubuntu's 32-bit
  # Arm compiler defines by default without it. No time_t crosses into zlib.
  if(NOT RASTERMINAL_MSVC_STYLE)
    target_compile_options(zlibstatic PRIVATE -U_TIME_BITS)
  endif()
  # zlib 1.2.13 mistakes Clang's TARGET_OS_MAC builtin for legacy Mac OS and breaks fdopen.
  if(APPLE AND CMAKE_C_COMPILER_ID MATCHES "Clang")
    include(CheckCCompilerFlag)
    check_c_compiler_flag(-fno-define-target-os-macros RASTERMINAL_HAS_NO_TARGET_OS_MACROS)
    if(RASTERMINAL_HAS_NO_TARGET_OS_MACROS)
      target_compile_options(zlibstatic PRIVATE -fno-define-target-os-macros)
    endif()
  endif()
endfunction()
rasterminal_add_assimp()
# A 64-bit time_t on 32-bit glibc 2.34 and later, for dates after January 2038; inert elsewhere.
# glibc accepts it only with _FILE_OFFSET_BITS=64, which Assimp's zlib undefines, so it starts
# after Assimp. No time_t crosses into Assimp.
add_compile_definitions(_TIME_BITS=64)
# Every miniz consumer must see the same API configuration. The project uses only direct
# deflate and inflate, including mz_uncompress in tests.
add_compile_definitions(MINIZ_NO_ZLIB_COMPATIBLE_NAMES MINIZ_NO_STDIO MINIZ_NO_ARCHIVE_APIS)
# The precise BC4 and BC5 decoders add the signed-format argument to their declarations, so
# bcdec's implementation and every caller must agree on this define.
add_compile_definitions(BCDEC_BC4BC5_PRECISE)

add_library(rasterminal_vendor INTERFACE)
# pugixml is compiled into Assimp; the AMF, 3MF, Collada and X3D scans read XML with it.
foreach(lib cgltf stb meshoptimizer/src draco/src
            basisu/transcoder basisu/zstd libwebp miniz ufbx jsmn bcdec assimp/contrib/pugixml/src
            tinyexr/include glue)
  target_include_directories(rasterminal_vendor SYSTEM INTERFACE
    ${PROJECT_SOURCE_DIR}/vendor/${lib})
endforeach()

# List libwebp sources separately because a unity include collides on file-local symbols.
# SIMD implementations self-gate on architecture macros. Portable builds keep the SSE2
# baseline and omit per-file SSE4.1 or AVX2 flags to preserve CPU-independent code generation.
set(WEBP_DEC_SRCS
  vendor/libwebp/src/dec/alpha_dec.c
  vendor/libwebp/src/dec/buffer_dec.c
  vendor/libwebp/src/dec/frame_dec.c
  vendor/libwebp/src/dec/idec_dec.c
  vendor/libwebp/src/dec/io_dec.c
  vendor/libwebp/src/dec/quant_dec.c
  vendor/libwebp/src/dec/tree_dec.c
  vendor/libwebp/src/dec/vp8_dec.c
  vendor/libwebp/src/dec/vp8l_dec.c
  vendor/libwebp/src/dec/webp_dec.c
  vendor/libwebp/src/dsp/alpha_processing.c
  vendor/libwebp/src/dsp/cpu.c
  vendor/libwebp/src/dsp/dec.c
  vendor/libwebp/src/dsp/dec_clip_tables.c
  vendor/libwebp/src/dsp/filters.c
  vendor/libwebp/src/dsp/lossless.c
  vendor/libwebp/src/dsp/rescaler.c
  vendor/libwebp/src/dsp/upsampling.c
  vendor/libwebp/src/dsp/yuv.c
  vendor/libwebp/src/dsp/alpha_processing_sse2.c
  vendor/libwebp/src/dsp/dec_sse2.c
  vendor/libwebp/src/dsp/filters_sse2.c
  vendor/libwebp/src/dsp/lossless_sse2.c
  vendor/libwebp/src/dsp/rescaler_sse2.c
  vendor/libwebp/src/dsp/upsampling_sse2.c
  vendor/libwebp/src/dsp/yuv_sse2.c
  vendor/libwebp/src/dsp/alpha_processing_sse41.c
  vendor/libwebp/src/dsp/dec_sse41.c
  vendor/libwebp/src/dsp/lossless_sse41.c
  vendor/libwebp/src/dsp/upsampling_sse41.c
  vendor/libwebp/src/dsp/yuv_sse41.c
  vendor/libwebp/src/dsp/lossless_avx2.c
  vendor/libwebp/src/dsp/alpha_processing_neon.c
  vendor/libwebp/src/dsp/dec_neon.c
  vendor/libwebp/src/dsp/filters_neon.c
  vendor/libwebp/src/dsp/lossless_neon.c
  vendor/libwebp/src/dsp/rescaler_neon.c
  vendor/libwebp/src/dsp/upsampling_neon.c
  vendor/libwebp/src/dsp/yuv_neon.c
  vendor/libwebp/src/utils/bit_reader_utils.c
  vendor/libwebp/src/utils/color_cache_utils.c
  vendor/libwebp/src/utils/filters_utils.c
  vendor/libwebp/src/utils/huffman_utils.c
  vendor/libwebp/src/utils/palette.c
  vendor/libwebp/src/utils/quant_levels_dec_utils.c
  vendor/libwebp/src/utils/rescaler_utils.c
  vendor/libwebp/src/utils/random_utils.c
  vendor/libwebp/src/utils/thread_utils.c
  vendor/libwebp/src/utils/utils.c)

# What reading needs. The SIMD files compile to nothing for other processors, and tinyexr picks the
# code for the processor when it runs.
set(TINYEXR_SRCS
  vendor/tinyexr/src/exr_attr.c
  vendor/tinyexr/src/exr_b44.c
  vendor/tinyexr/src/exr_codec.c
  vendor/tinyexr/src/exr_color.c
  vendor/tinyexr/src/exr_context.c
  vendor/tinyexr/src/exr_convert.c
  vendor/tinyexr/src/exr_core.c
  vendor/tinyexr/src/exr_cpu.c
  vendor/tinyexr/src/exr_deep.c
  vendor/tinyexr/src/exr_deflate.c
  vendor/tinyexr/src/exr_fpnge.c
  vendor/tinyexr/src/exr_half.c
  vendor/tinyexr/src/exr_math.c
  vendor/tinyexr/src/exr_piz.c
  vendor/tinyexr/src/exr_pxr24.c
  vendor/tinyexr/src/exr_reader.c
  vendor/tinyexr/src/exr_reader_api.c
  vendor/tinyexr/src/exr_resize.c
  vendor/tinyexr/src/exr_rle.c
  vendor/tinyexr/src/exr_simd_neon.c
  vendor/tinyexr/src/exr_simd_table.c
  vendor/tinyexr/src/exr_simd_x86.c
  vendor/tinyexr/src/exr_source.c
  vendor/tinyexr/src/exr_source_part.c
  vendor/tinyexr/src/exr_thread.c
  vendor/tinyexr/src/exr_util_simd_neon.c
  vendor/tinyexr/src/exr_util_simd_x86.c
  vendor/tinyexr/src/exr_zip.c)

# Build these once with C-only flags and no LTO. Mixed GCC C and Clang C++ builds cannot link
# GCC LTO objects.
add_library(rasterminal_c STATIC
  vendor/basisu/zstd/zstddeclib.c
  vendor/miniz/miniz.c
  vendor/ufbx/ufbx.c
  vendor/glue/bcdec_impl.c
  ${TINYEXR_SRCS}
  ${WEBP_DEC_SRCS})
rasterminal_disable_ipo(rasterminal_c)
set_target_properties(rasterminal_c PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
# libwebp resolves internal includes from its own root.
target_include_directories(rasterminal_c SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/vendor/libwebp)
# WEBP_USE_THREAD guards libwebp's lazy DSP initialization on POSIX. cpu.h excludes Windows,
# where src/import/decode/webp.cpp serializes decoding instead.
target_compile_definitions(rasterminal_c PRIVATE WEBP_USE_THREAD)
# clang-cl defines _MSC_VER, for which libwebp always compiles its SSE4.1 and AVX2 code, but Clang
# emits an intrinsic only where the target allows it. libwebp runs that code after a CPUID check.
if(RASTERMINAL_MSVC_STYLE AND CMAKE_C_COMPILER_ARCHITECTURE_ID MATCHES "^(x64|X86)$")
  set_source_files_properties(
    vendor/libwebp/src/dsp/alpha_processing_sse41.c vendor/libwebp/src/dsp/dec_sse41.c
    vendor/libwebp/src/dsp/lossless_sse41.c vendor/libwebp/src/dsp/upsampling_sse41.c
    vendor/libwebp/src/dsp/yuv_sse41.c
    PROPERTIES COMPILE_OPTIONS /clang:-msse4.1)
  set_source_files_properties(vendor/libwebp/src/dsp/lossless_avx2.c PROPERTIES COMPILE_OPTIONS /clang:-mavx2)
endif()
# ufbx reads its configuration only in ufbx.c, so these do not have to reach ufbx.h users.
# UFBX_UBSAN selects masked shifts and byte-wise loads instead of the x86-64 shift wrap the
# default relies on, which is undefined in C. The cost was within measurement noise. OBJ
# has its own reader, and subdivision and scene and skinning evaluation are renderer work
# with no caller here.
set_property(SOURCE vendor/ufbx/ufbx.c APPEND PROPERTY COMPILE_DEFINITIONS
  UFBX_UBSAN UFBX_NO_FORMAT_OBJ UFBX_NO_SUBDIVISION UFBX_NO_SCENE_EVALUATION
  UFBX_NO_SKINNING_EVALUATION)
# HTJ2K stays out because upstream does not list the license of the OpenJPH code it came from, and
# Zstandard because it would bring a second copy of zstd.
set_property(SOURCE ${TINYEXR_SRCS} APPEND PROPERTY COMPILE_DEFINITIONS EXR_NO_JPH EXR_NO_ZSTD)
set_property(SOURCE ${TINYEXR_SRCS} APPEND PROPERTY INCLUDE_DIRECTORIES
  ${PROJECT_SOURCE_DIR}/vendor/tinyexr/include ${PROJECT_SOURCE_DIR}/vendor/tinyexr/deps/math)
# Signed BC4 and BC5 sign-extend through plain char, which is unsigned on ARM, PowerPC and
# s390x Linux. On Windows it is signed.
set_property(SOURCE vendor/glue/bcdec_impl.c APPEND PROPERTY COMPILE_OPTIONS
  $<$<BOOL:${RASTERMINAL_GNU_STYLE}>:-fsigned-char>)
# Vendored C code gets the common speed flags but none of the aggressive C++ flags. ufbx needs
# exact IEEE arithmetic for animation key times, so fast math is left out. The integer codecs
# compile to identical code either way.
if(RASTERMINAL_GNU_STYLE)
  target_compile_options(rasterminal_c PRIVATE
    -w -pipe
    "$<${RASTERMINAL_OPTIMIZED}:-O3;-funroll-loops;-ffunction-sections;-fdata-sections;${RASTERMINAL_NATIVE_OPT}>"
    $<$<CONFIG:Debug>:-O0>)
else()
  target_compile_options(rasterminal_c PRIVATE /w "$<${RASTERMINAL_OPTIMIZED}:/O2;/Gy;${RASTERMINAL_NATIVE_OPT}>")
endif()

# The GPU backend reaches Vulkan through volk, which opens the loader at run time, so a machine
# without Vulkan still runs the CPU backend. Only src/render/gpu/vulkan/ includes these headers
# (tools/check_layers.py).
if(RASTERMINAL_GPU)
  add_library(rasterminal_vulkan INTERFACE)
  target_include_directories(rasterminal_vulkan SYSTEM INTERFACE
    ${PROJECT_SOURCE_DIR}/vendor/vulkan-headers/include
    ${PROJECT_SOURCE_DIR}/vendor/volk
    ${PROJECT_SOURCE_DIR}/vendor/vma)
  target_compile_definitions(rasterminal_vulkan INTERFACE VK_NO_PROTOTYPES)
  target_link_libraries(rasterminal_vulkan INTERFACE ${CMAKE_DL_LIBS})
  target_sources(rasterminal_c PRIVATE vendor/volk/volk.c)
  set_property(SOURCE vendor/volk/volk.c APPEND PROPERTY INCLUDE_DIRECTORIES
    ${PROJECT_SOURCE_DIR}/vendor/vulkan-headers/include)
  set_property(SOURCE vendor/volk/volk.c APPEND PROPERTY COMPILE_DEFINITIONS VK_NO_PROTOTYPES)
endif()

# meshoptimizer serves import (glTF meshopt decoding) and prep (vertex cache order), so it is one
# library both link rather than a source of either module.
add_library(rasterminal_meshoptimizer STATIC vendor/glue/meshoptimizer_impl.cpp)
target_include_directories(rasterminal_meshoptimizer SYSTEM PUBLIC
  ${PROJECT_SOURCE_DIR}/vendor/meshoptimizer/src)
if(RASTERMINAL_MSVC_STYLE AND RASTERMINAL_TARGET_ARM64)
  target_include_directories(rasterminal_meshoptimizer SYSTEM BEFORE PRIVATE
    ${PROJECT_SOURCE_DIR}/vendor/glue/clang_cl_arm64)
endif()
target_link_libraries(rasterminal_meshoptimizer PRIVATE rasterminal_warnings rasterminal_release_opts)
rasterminal_enable_ipo(rasterminal_meshoptimizer)
