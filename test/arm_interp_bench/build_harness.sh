#!/bin/bash
# usage: build_harness.sh <output> [extra clang flags]
set -e
cd ${VVENC:-/home/niech/repo/vvenc}
OUT=$1; shift
INC="-I include -I ${BLD:-/home/niech/repo/vvenc/build/debug-aarch64} -I source/Lib/vvenc -I source/Lib -I source/Lib/DecoderLib -I source/Lib/EncoderLib -I source/Lib/CommonLib -I source/Lib/CommonLib/x86 -I source/Lib/CommonLib/arm -I source/Lib/apputils"
DEFS="-DTARGET_SIMD_ARM=1 -DTARGET_SIMD_ARM_I8MM=1 -DTARGET_SIMD_ARM_SVE=1 -DTARGET_SIMD_ARM_SVE2=1 -DUSE_NEON -DVVENC_SOURCE"
SRCS="source/Lib/CommonLib/InterpolationFilter.cpp source/Lib/CommonLib/arm/neon/InterpolationFilter_neon.cpp source/Lib/CommonLib/arm/sve/InterpolationFilter_sve.cpp source/Lib/CommonLib/Rom.cpp $(dirname "$0")/interp_harness.cpp"
clang++ --target=aarch64-linux-gnu --sysroot=/ -isystem /usr/aarch64-linux-gnu/include --gcc-install-dir=/usr/lib/gcc-cross/aarch64-linux-gnu/13 \
  -DNDEBUG $DEFS $INC -O2 -mcpu=neoverse-n2 -std=gnu++14 -w "$@" -static-libstdc++ -static-libgcc -o $OUT $SRCS
