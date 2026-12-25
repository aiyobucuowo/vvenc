// Correctness harness for the Arm InterpolationFilter kernels: scalar reference against NEON + SVE, under qemu or natively.
// Build: see build_harness.sh. Not part of the unit test; the real check is vvenc_unit_test on the target machine.
#include "CommonLib/InterpolationFilter.h"
#include "CommonDefARM.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace vvenc;

namespace vvenc
{
// The library's copyBuffer is never called here (frac 0 is not tested); the object and its constructor exist for the link.
PelBufferOps g_pelBufOP;
PelBufferOps::PelBufferOps() {}
// As InitARM.cpp does for an SVE machine: NEON first, then SVE on top.
void InterpolationFilter::initInterpolationFilterARM()
{
  _initInterpolationFilterARM<NEON>();
#if TARGET_SIMD_ARM_SVE
  _initInterpolationFilterARM<SVE>();
#endif
}
} // namespace vvenc

static int g_fail = 0, g_cases = 0;

static void fill( std::vector<Pel>& buf, int bd, int mode )
{
  const int maxv = ( 1 << bd ) - 1;
  for( size_t i = 0; i < buf.size(); i++ )
  {
    switch( mode )
    {
    case 0: buf[i] = rand() % ( maxv + 1 ); break;                       // random samples
    case 1: buf[i] = ( rand() % 4 ) ? maxv : 0; break;                   // extremes
    default: buf[i] = ( rand() % ( 2 * 14330 + 1 ) ) - 14330; break;     // first-pass outputs (second pass input)
    }
  }
}

template<int N, bool isVertical>
static void check_1d( InterpolationFilter& ref, InterpolationFilter& opt, int width, int height, int bd,
                      const TFilterCoeff* c, bool isFirst, bool isLast, int mode )
{
  const int srcStride = width + 16;
  std::vector<Pel> src( srcStride * ( height + 16 ) ), dref( srcStride * ( height + 16 ) ), dopt( srcStride * ( height + 16 ) );
  fill( src, bd, mode );
  const Pel* s = src.data() + 8 * srcStride + 8;
  ClpRng clpRng; clpRng.bd = bd;
  const int idx = N == 8 ? 0 : ( N == 4 ? 1 : 3 );   // table index of the tap count, as in filterHor<N> / filterVer<N>
  Pel* r = dref.data() + 8 * srcStride + 8;
  Pel* o = dopt.data() + 8 * srcStride + 8;
  if( isVertical )
  {
    ref.m_filterVer[idx][isFirst][isLast]( clpRng, s, srcStride, r, srcStride, width, height, c );
    opt.m_filterVer[idx][isFirst][isLast]( clpRng, s, srcStride, o, srcStride, width, height, c );
  }
  else
  {
    ref.m_filterHor[idx][1][isLast]( clpRng, s, srcStride, r, srcStride, width, height, c );
    opt.m_filterHor[idx][1][isLast]( clpRng, s, srcStride, o, srcStride, width, height, c );
  }
  g_cases++;
  for( int y = 0; y < height; y++ )
    for( int x = 0; x < width; x++ )
    {
      const Pel a = dref[( 8 + y ) * srcStride + 8 + x], b = dopt[( 8 + y ) * srcStride + 8 + x];
      if( a != b )
      {
        if( g_fail < 10 ) printf( "FAIL %s N%d w=%d h=%d bd=%d isFirst=%d isLast=%d mode=%d coeff0..2=%d,%d,%d at (%d,%d): ref %d opt %d\n",
                                  isVertical ? "Ver" : "Hor", N, width, height, bd, isFirst, isLast, mode, c[0], c[1], c[2], x, y, a, b );
        g_fail++;
        return;
      }
    }
}

static void check_2d( InterpolationFilter& ref, InterpolationFilter& opt, int width, int height, int bd,
                      int fracX, int fracY, bool isLast, int mode, bool luma )
{
  const int srcStride = width + 16;
  std::vector<Pel> src( srcStride * ( height + 16 ) ), dref( srcStride * ( height + 16 ) ), dopt( srcStride * ( height + 16 ) );
  fill( src, bd, mode );
  const Pel* s = src.data() + 8 * srcStride + 8;
  const ChromaFormat fmt = luma ? CHROMA_420 : CHROMA_444;
  const ComponentID comp = luma ? COMP_Y : COMP_Cb;
  ClpRng clpRng; clpRng.bd = bd;
  if( width == 4 )
  {
    ref.filter4x4( comp, s, srcStride, dref.data() + 8 * srcStride + 8, srcStride, 4, 4, fracX, fracY, isLast, fmt, clpRng );
    opt.filter4x4( comp, s, srcStride, dopt.data() + 8 * srcStride + 8, srcStride, 4, 4, fracX, fracY, isLast, fmt, clpRng );
  }
  else if( width == 8 )
  {
    ref.filter8xH( comp, s, srcStride, dref.data() + 8 * srcStride + 8, srcStride, 8, height, fracX, fracY, isLast, fmt, clpRng );
    opt.filter8xH( comp, s, srcStride, dopt.data() + 8 * srcStride + 8, srcStride, 8, height, fracX, fracY, isLast, fmt, clpRng );
  }
  else
  {
    ref.filter16xH( comp, s, srcStride, dref.data() + 8 * srcStride + 8, srcStride, 16, height, fracX, fracY, isLast, fmt, clpRng );
    opt.filter16xH( comp, s, srcStride, dopt.data() + 8 * srcStride + 8, srcStride, 16, height, fracX, fracY, isLast, fmt, clpRng );
  }
  g_cases++;
  for( int y = 0; y < height; y++ )
    for( int x = 0; x < width; x++ )
    {
      const Pel a = dref[( 8 + y ) * srcStride + 8 + x], b = dopt[( 8 + y ) * srcStride + 8 + x];
      if( a != b )
      {
        if( g_fail < 10 ) printf( "FAIL 2D %s w=%d h=%d bd=%d frac=%d,%d isLast=%d mode=%d at (%d,%d): ref %d opt %d\n",
                                  luma ? "luma" : "chroma", width, height, bd, fracX, fracY, isLast, mode, x, y, a, b );
        g_fail++;
        return;
      }
    }
}

int main( int argc, char** argv )
{
  const int rounds = argc > 1 ? atoi( argv[1] ) : 3;
  InterpolationFilter ref, opt;
  ref.initInterpolationFilter( false );   // scalar
  opt.initInterpolationFilter( true );    // NEON + SVE through initInterpolationFilterARM (above)

  const int widths[] = { 4, 8, 12, 16, 20, 32, 64 };
  const int heights[] = { 1, 2, 3, 4, 7, 8, 16, 33 };

  for( int r = 0; r < rounds; r++ )
    for( int bd = 8; bd <= 10; bd += 2 )
    {
      // 8-tap luma, every phase; first pass (mode 0/1 samples), second pass (mode 2 first-pass outputs)
      for( int frac = 1; frac < 16; frac++ )
      {
        const TFilterCoeff* c = InterpolationFilter::m_lumaFilter[frac];
        for( int w : widths ) for( int h : heights )
        {
          check_1d<8, false>( ref, opt, w, h, bd, c, true, false, r % 3 == 2 ? 1 : 0 );
          check_1d<8, true >( ref, opt, w, h, bd, c, false, true, r % 2 ? 2 : ( r % 3 ) );
          if( r == 0 ) { check_1d<8, false>( ref, opt, w, h, bd, c, true, true, 0 ); check_1d<8, true>( ref, opt, w, h, bd, c, true, false, 1 ); }
        }
      }
      // 6-tap luma 4x4 table and the alternative half-sample filter
      for( int frac = 1; frac < 16; frac++ )
      {
        const TFilterCoeff* c = InterpolationFilter::m_lumaFilter4x4[frac];
        for( int w : widths ) for( int h : heights )
        {
          check_1d<6, false>( ref, opt, w, h, bd, c, true, false, r % 3 == 2 ? 1 : 0 );
          check_1d<6, true >( ref, opt, w, h, bd, c, false, true, r % 2 ? 2 : 0 );
        }
      }
      for( int w : widths ) for( int h : heights )
      {
        check_1d<6, false>( ref, opt, w, h, bd, InterpolationFilter::m_lumaAltHpelIFilter, true, false, r % 2 );
        check_1d<6, true >( ref, opt, w, h, bd, InterpolationFilter::m_lumaAltHpelIFilter, false, true, 2 );
      }
      // 4-tap chroma, every eighth-phase entry and the symmetric one (16)
      const int cfracs[] = { 1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 31 };
      for( int cf : cfracs )
      {
        const TFilterCoeff* c = InterpolationFilter::m_chromaFilter[cf];
        for( int w : widths ) for( int h : heights )
        {
          check_1d<4, false>( ref, opt, w, h, bd, c, true, false, r % 3 == 2 ? 1 : 0 );
          check_1d<4, true >( ref, opt, w, h, bd, c, false, true, r % 2 ? 2 : 0 );
        }
        for( int h : heights )
        {
          check_1d<4, false>( ref, opt, 2, h, bd, c, true, false, r % 2 );
          check_1d<4, true >( ref, opt, 2, h, bd, c, false, true, 2 );
        }
      }
      // 2-D fused kernels
      const int heights2d[] = { 4, 8, 12, 16, 64 };
      for( int round = 0; round < 2; round++ )
        for( int fx = 1; fx < 16; fx++ ) for( int fy = 1; fy < 16; fy++ )
        {
          if( round == 1 && ( fx % 5 ) != ( fy % 5 ) ) continue;   // a sparse second round
          for( int h : heights2d )
          {
            check_2d( ref, opt, 4, 4, bd, fx, fy, round == 0, round, true );
            check_2d( ref, opt, 8, h, bd, fx, fy, round == 0, round, true );
            check_2d( ref, opt, 16, h, bd, fx, fy, round == 0, round, true );
          }
        }
      // The chroma wrappers take the fraction in luma units (0..15) and index the table themselves.
      for( int round = 0; round < 2; round++ )
        for( int fx = 1; fx < 16; fx++ ) for( int fy = 1; fy < 16; fy++ )
        {
          if( round == 1 && ( fx % 3 ) ) continue;
          if( round == 1 && ( fy % 4 ) ) continue;
          for( int h : heights2d )
          {
            check_2d( ref, opt, 4, 4, bd, fx, fy, round == 0, round, false );
            check_2d( ref, opt, 8, h, bd, fx, fy, round == 0, round, false );
            check_2d( ref, opt, 16, h, bd, fx, fy, round == 0, round, false );
          }
        }
    }
  printf( "%s: %d cases, %d mismatches\n", g_fail ? "FAILED" : "PASSED", g_cases, g_fail );
  return g_fail != 0;
}
