# Arm interpolation filter micro-benchmark and check

Standalone tools for the Arm InterpolationFilter kernels; not built by CMake.

- `interpfilter_bench.cpp`: per-call timing through the public entry points the encoder uses
  (`filterHor`, `filterVer`, `filter4x4`, `filter8xH`, `filter16xH`), with an output checksum per case.
  `build_interp_bench.sh <checkout> <cmake build dir> <binary> [CXX] [CXXFLAGS]` compiles it against the
  sources of that checkout (the cmake build dir supplies the generated `vvenc/vvenc.h`). Build one binary
  from master and one from the branch, run them alternately (`--sve=1`, default, initialises the SVE kernels
  on top of the NEON ones; `--sve=0` runs the NEON kernels only) and compare the ns/call; the checksums
  must be equal.
- `interp_harness.cpp`: compares the NEON + SVE kernels with the scalar ones over every filter, phase,
  width, height, pass and bit depth; `build_harness.sh <binary>` cross-compiles it (clang, see the script).
  The unit test (`vvenc_unit_test --SIMD=SVE -t InterPred`) covers the same on the target machine.
