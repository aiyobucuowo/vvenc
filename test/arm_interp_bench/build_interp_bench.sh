#!/bin/bash
# Builds interpfilter_bench from the library sources, natively on an AArch64 machine.
#   build_interp_bench.sh <vvenc checkout> <cmake build dir (has vvenc/vvenc.h)> <output binary> [CXX] [CXXFLAGS]
# Use the same compiler and optimisation flags as the library build. The SVE kernels are enabled when the compiler
# has <arm_neon_sve_bridge.h> (GCC 14+ or clang with SVE).
set -e
SRC=$1; BLD=$2; OUT=$3; CXX=${4:-c++}; FLAGS=${5:--O3 -mcpu=native}
DEFS="-DNDEBUG -DTARGET_SIMD_ARM=1 -DUSE_NEON -DVVENC_SOURCE"
if echo '#include <arm_neon_sve_bridge.h>' | $CXX $FLAGS -x c++ -fsyntax-only - >/dev/null 2>&1; then
  DEFS="$DEFS -DTARGET_SIMD_ARM_I8MM=1 -DTARGET_SIMD_ARM_SVE=1 -DTARGET_SIMD_ARM_SVE2=1"; echo "SVE enabled"
else
  echo "SVE disabled (no <arm_neon_sve_bridge.h>)"
fi
INC="-I $SRC/include -I $BLD -I $SRC/source/Lib -I $SRC/source/Lib/DecoderLib -I $SRC/source/Lib/EncoderLib -I $SRC/source/Lib/CommonLib -I $SRC/source/Lib/CommonLib/x86 -I $SRC/source/Lib/CommonLib/arm -I $SRC/source/Lib/apputils"
$CXX $FLAGS $DEFS $INC -std=gnu++14 -w -o $OUT \
  $SRC/source/Lib/CommonLib/InterpolationFilter.cpp \
  $SRC/source/Lib/CommonLib/arm/neon/InterpolationFilter_neon.cpp \
  $SRC/source/Lib/CommonLib/arm/sve/InterpolationFilter_sve.cpp \
  $SRC/source/Lib/CommonLib/Rom.cpp \
  "$(dirname "$0")/interpfilter_bench.cpp"
