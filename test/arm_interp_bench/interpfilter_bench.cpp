// Per-call benchmark of the Arm InterpolationFilter kernels through the public entry points, as the encoder calls them.
// Not part of the tree: build with build_interp_bench.sh against the library sources (master or patched), run both
// binaries alternately (A B B A) and compare the ns/call and the checksums (which must be equal).
//
//   interpfilter_bench [--sve=0|1] [--rounds=5] [--ms=100] [--filter=substr]
//
// --sve=1 initialises the SVE kernels on top of the NEON ones, as the library does on an SVE machine (default 1).
#include "CommonLib/InterpolationFilter.h"
#include "CommonDefARM.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vvenc;

namespace vvenc
{
PelBufferOps g_pelBufOP;
PelBufferOps::PelBufferOps() {}
bool g_benchSve = true;
void InterpolationFilter::initInterpolationFilterARM()
{
  _initInterpolationFilterARM<NEON>();
#if TARGET_SIMD_ARM_SVE
  if( g_benchSve )
    _initInterpolationFilterARM<SVE>();
#endif
}
} // namespace vvenc

struct Case
{
  const char* name;
  int kind;        // 0: filterHor, 1: filterVer, 2: filter4x4, 3: filter8xH, 4: filter16xH
  int w, h;        // block size (for filterVer: width x height of the output)
  int fracX, fracY;
  bool isLast;
  bool luma;
};

static const Case g_cases[] = {
  // the motion search's first pass: whole block plus margin, horizontal, no clip
  { "Hor8 first 16x16 p1",  0, 16, 16, 1, 0, false, true }, { "Hor8 first 32x32 p1",  0, 32, 32, 1, 0, false, true },
  { "Hor8 first 64x64 p1",  0, 64, 64, 1, 0, false, true }, { "Hor8 first 8x8 p1",    0, 8,  8,  1, 0, false, true },
  { "Hor8 first 16x16 p4",  0, 16, 16, 4, 0, false, true }, { "Hor8 first 32x32 p4",  0, 32, 32, 4, 0, false, true },
  { "Hor8 first 64x64 p4",  0, 64, 64, 4, 0, false, true }, { "Hor8 first 16x16 p8",  0, 16, 16, 8, 0, false, true },
  { "Hor8 first 32x32 p8",  0, 32, 32, 8, 0, false, true }, { "Hor8 first 64x64 p8",  0, 64, 64, 8, 0, false, true },
  { "Hor8 first 16x16 p12", 0, 16, 16, 12, 0, false, true }, { "Hor8 first 32x32 p12", 0, 32, 32, 12, 0, false, true },
  // the search's last pass: vertical with clip, on first-pass outputs
  { "Ver8 last 16x16 p4",   1, 16, 16, 4, 0, true, true },  { "Ver8 last 32x32 p4",   1, 32, 32, 4, 0, true, true },
  { "Ver8 last 64x64 p4",   1, 64, 64, 4, 0, true, true },  { "Ver8 last 16x16 p8",   1, 16, 16, 8, 0, true, true },
  { "Ver8 last 32x32 p8",   1, 32, 32, 8, 0, true, true },  { "Ver8 last 64x64 p8",   1, 64, 64, 8, 0, true, true },
  { "Ver8 last 16x16 p1",   1, 16, 16, 1, 0, true, true },  { "Ver8 last 32x32 p1",   1, 32, 32, 1, 0, true, true },
  { "Ver8 last 8x8 p4",     1, 8,  8,  4, 0, true, true },  { "Ver8 last 8x16 p4",    1, 8,  16, 4, 0, true, true },
  { "Ver8 last 12x12 p4",   1, 12, 12, 4, 0, true, true },
  // the fused 2-D kernels of the final MC
  { "2D luma 4x4 p4",       2, 4,  4,  4, 4, true, true },  { "2D luma 4x4 p8",       2, 4,  4,  8, 8, true, true },
  { "2D luma 8x8 p4",       3, 8,  8,  4, 4, true, true },  { "2D luma 8x16 p8",      3, 8,  16, 8, 8, true, true },
  { "2D luma 8x32 p4",      3, 8,  32, 4, 4, true, true }, { "2D luma 16x16 p4",     4, 16, 16, 4, 4, true, true },
  { "2D luma 16x16 p8",     4, 16, 16, 8, 8, true, true }, { "2D luma 16x32 p4",     4, 16, 32, 4, 4, true, true },
  { "2D luma 16x64 p12",    4, 16, 64, 12, 12, true, true }, { "2D luma 16x16 p1 first", 4, 16, 16, 1, 1, false, true },
  { "2D chroma 4x4 p4",     2, 4,  4,  4, 4, true, false }, { "2D chroma 8x8 p4",     3, 8,  8,  4, 4, true, false },
  { "2D chroma 8x16 p8",    3, 8,  16, 8, 8, true, false }, { "2D chroma 16x16 p4",   4, 16, 16, 4, 4, true, false },
  { "2D chroma 16x32 p8",   4, 16, 32, 8, 8, true, false },
};

int main( int argc, char** argv )
{
  int rounds = 5, ms = 100;
  std::string filter;
  for( int i = 1; i < argc; i++ )
  {
    if( !strncmp( argv[i], "--sve=", 6 ) )   g_benchSve = atoi( argv[i] + 6 ) != 0;
    else if( !strncmp( argv[i], "--rounds=", 9 ) ) rounds = atoi( argv[i] + 9 );
    else if( !strncmp( argv[i], "--ms=", 5 ) )     ms = atoi( argv[i] + 5 );
    else if( !strncmp( argv[i], "--filter=", 9 ) ) filter = argv[i] + 9;
  }

  InterpolationFilter ifr;
  ifr.initInterpolationFilter( true );

  srand( 7 );
  const int MAXBUF = ( MAX_CU_SIZE + 16 ) * ( MAX_CU_SIZE + 16 );
  std::vector<Pel> src( MAXBUF ), dst( MAXBUF );
  for( int i = 0; i < MAXBUF; i++ ) src[i] = rand() % 1024;   // 10-bit samples; the second passes see the same values

  printf( "SVE=%d  %s\n", g_benchSve ? 1 : 0, "ns/call, best of rounds; checksum" );
  for( const Case& c : g_cases )
  {
    if( !filter.empty() && !strstr( c.name, filter.c_str() ) ) continue;
    ClpRng clpRng; clpRng.bd = 10;
    const ChromaFormat fmt = c.luma ? CHROMA_420 : CHROMA_444;
    const ComponentID comp = c.luma ? COMP_Y : COMP_Cb;
    const int srcStride = MAX_CU_SIZE + 16;
    const Pel* s = src.data() + 8 * srcStride + 8;
    Pel* d = dst.data() + 8 * srcStride + 8;
    auto call = [&]() {
      switch( c.kind )
      {
      case 0: ifr.filterHor( comp, s, srcStride, d, srcStride, c.w, c.h, c.fracX, c.isLast, fmt, clpRng ); break;
      case 1: ifr.filterVer( comp, s, srcStride, d, srcStride, c.w, c.h, c.fracX, !c.isLast, c.isLast, fmt, clpRng ); break;
      case 2: ifr.filter4x4( comp, s, srcStride, d, srcStride, 4, 4, c.fracX, c.fracY, c.isLast, fmt, clpRng ); break;
      case 3: ifr.filter8xH( comp, s, srcStride, d, srcStride, 8, c.h, c.fracX, c.fracY, c.isLast, fmt, clpRng ); break;
      default: ifr.filter16xH( comp, s, srcStride, d, srcStride, 16, c.h, c.fracX, c.fracY, c.isLast, fmt, clpRng ); break;
      }
    };
    // calibrate the iteration count, then time
    call();
    uint32_t checksum = 0;
    for( int y = 0; y < c.h; y++ ) for( int x = 0; x < c.w; x++ ) checksum += (uint32_t)( d[y * srcStride + x] + 32768 ) * ( x + y + 1 );
    int iters = 1;
    for( ;; )
    {
      auto t0 = std::chrono::steady_clock::now();
      for( int i = 0; i < iters; i++ ) call();
      auto t1 = std::chrono::steady_clock::now();
      double us = std::chrono::duration<double, std::micro>( t1 - t0 ).count();
      if( us >= ms * 100.0 || iters >= ( 1 << 24 ) ) { break; }
      iters = us < 1.0 ? iters * 10 : ( int )( iters * ms * 1000.0 / us ) + 1;
    }
    double best = 1e30;
    for( int r = 0; r < rounds; r++ )
    {
      auto t0 = std::chrono::steady_clock::now();
      for( int i = 0; i < iters; i++ ) call();
      auto t1 = std::chrono::steady_clock::now();
      double ns = std::chrono::duration<double, std::nano>( t1 - t0 ).count() / iters;
      if( ns < best ) best = ns;
    }
    printf( "%-24s %8.2f  %08x\n", c.name, best, checksum );
  }
  return 0;
}
