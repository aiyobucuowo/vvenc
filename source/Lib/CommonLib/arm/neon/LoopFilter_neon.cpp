/* -----------------------------------------------------------------------------
The copyright in this software is being made available under the Clear BSD
License, included below. No patent rights, trademark rights and/or
other Intellectual Property Rights other than the copyrights concerning
the Software are granted under this license.

The Clear BSD License

Copyright (c) 2019-2026, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The VVenC Authors.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted (subject to the limitations in the disclaimer below) provided that
the following conditions are met:

     * Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.

     * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

     * Neither the name of the copyright holder nor the names of its
     contributors may be used to endorse or promote products derived from this
     software without specific prior written permission.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.


------------------------------------------------------------------------------------------- */

/**
 * \file     LoopFilter_neon.cpp
 * \brief    deblocking filter NEON implementation for AArch64
 */

#include "CommonDefARM.h"
#include "CommonLib/LoopFilter.h"
#include "CommonLib/CommonDef.h"

#if defined( TARGET_SIMD_ARM ) && ENABLE_SIMD_DBLF

#include <arm_neon.h>

namespace vvenc {

// Filter coefficients for long filter
static const int dbCoeffs7[7] = { 59, 50, 41, 32, 23, 14,  5 };
static const int dbCoeffs5[5] = { 58, 45, 32, 19,  6 };
static const int dbCoeffs3[3] = { 53, 32, 11 };
static const int tc7[7]       = { 6, 5, 4, 3, 2, 1, 1 };
static const int tc3[3]       = { 6, 4, 2 };

// Strong filter core - processes 4 pixels across 4 rows simultaneously
// Each int64_t contains 4 packed int16_t values (one per row)
static inline void xPelLumaCore_neon( int64_t m0, int64_t& m1, int64_t& m2, int64_t& m3,
                                       int64_t& m4, int64_t& m5, int64_t& m6, int64_t m7, const int tc )
{
  static constexpr int64_t val4 = 4ll | ( 4ll << 32ll ) | ( ( 4ll | ( 4ll << 32ll ) ) << 16ll );
  static constexpr int64_t val2 = 2ll | ( 2ll << 32ll ) | ( ( 2ll | ( 2ll << 32ll ) ) << 16ll );

  const int64_t m1234 = m1 + m2 + m3 + m4;
  const int64_t m3456 = m3 + m4 + m5 + m6;

  const int64_t r1 = m1234 + val4 + ( ( m0 + m1 ) << 1 );
  const int64_t r2 = m1234 + val2;
  const int64_t r3 = ( m1234 << 1 ) + m5 + val4 - m1;
  const int64_t r4 = ( m3456 << 1 ) + m2 + val4 - m6;
  const int64_t r5 = m3456 + val2;
  const int64_t r6 = m3456 + val4 + ( ( m6 + m7 ) << 1 );

  const char tc3[3] = { 3, 2, 1 };

  // Process m2 and m5 (tc*2 clip)
  {
    int16x4_t vtc1  = vdup_n_s16( tc3[1] * tc );
    int16x4_t vmin  = vneg_s16( vtc1 );

    int16x4_t org = vreinterpret_s16_s64( vcreate_s64( (uint64_t)m2 | ((uint64_t)m5 << 32) ) );
    int16x4_t vec = vreinterpret_s16_s64( vcreate_s64( (uint64_t)r2 | ((uint64_t)r5 << 32) ) );
    vec = vshr_n_s16( vec, 2 );
    vec = vsub_s16( vec, org );
    vec = vmax_s16( vmin, vmin_s16( vtc1, vec ) );
    vec = vadd_s16( vec, org );

    m2 = vget_lane_s64( vreinterpret_s64_s16( vec ), 0 );
    m5 = vget_lane_s64( vreinterpret_s64_s16( vec ), 1 );
  }

  // Process m1 and m3 (tc*3 and tc*1 clip)
  {
    int16x4_t vmax_m1 = vdup_n_s16( tc3[0] * tc );  // tc*3 for m1
    int16x4_t vmax_m3 = vdup_n_s16( tc3[2] * tc );  // tc*1 for m3
    int16x4_t vmin_m1 = vneg_s16( vmax_m1 );
    int16x4_t vmin_m3 = vneg_s16( vmax_m3 );

    int16x4_t org = vreinterpret_s16_s64( vcreate_s64( (uint64_t)m1 | ((uint64_t)m3 << 32) ) );
    int16x4_t vec = vreinterpret_s16_s64( vcreate_s64( (uint64_t)r1 | ((uint64_t)r3 << 32) ) );
    vec = vshr_n_s16( vec, 3 );
    vec = vsub_s16( vec, org );
    
    // Clip: first 2 elements (m1) with tc*3, last 2 elements (m3) with tc*1
    int16x4_t vclipped;
    vclipped = vset_lane_s16( Clip3( vget_lane_s16(vmin_m1, 0), vget_lane_s16(vmax_m1, 0), vget_lane_s16(vec, 0) ), vclipped, 0 );
    vclipped = vset_lane_s16( Clip3( vget_lane_s16(vmin_m1, 1), vget_lane_s16(vmax_m1, 1), vget_lane_s16(vec, 1) ), vclipped, 1 );
    vclipped = vset_lane_s16( Clip3( vget_lane_s16(vmin_m3, 0), vget_lane_s16(vmax_m3, 0), vget_lane_s16(vec, 2) ), vclipped, 2 );
    vclipped = vset_lane_s16( Clip3( vget_lane_s16(vmin_m3, 1), vget_lane_s16(vmax_m3, 1), vget_lane_s16(vec, 3) ), vclipped, 3 );
    
    vec = vadd_s16( vclipped, org );

    m1 = vget_lane_s64( vreinterpret_s64_s16( vec ), 0 );
    m3 = vget_lane_s64( vreinterpret_s64_s16( vec ), 1 );
  }

  // Process m4 and m6 (tc*1 and tc*3 clip)
  {
    int16x4_t vmax_m4 = vdup_n_s16( tc3[2] * tc );  // tc*1 for m4
    int16x4_t vmax_m6 = vdup_n_s16( tc3[0] * tc );  // tc*3 for m6
    int16x4_t vmin_m4 = vneg_s16( vmax_m4 );
    int16x4_t vmin_m6 = vneg_s16( vmax_m6 );

    int16x4_t org = vreinterpret_s16_s64( vcreate_s64( (uint64_t)m4 | ((uint64_t)m6 << 32) ) );
    int16x4_t vec = vreinterpret_s16_s64( vcreate_s64( (uint64_t)r4 | ((uint64_t)r6 << 32) ) );
    vec = vshr_n_s16( vec, 3 );
    vec = vsub_s16( vec, org );
    
    // Clip: first 2 elements (m4) with tc*1, last 2 elements (m6) with tc*3
    int16x4_t vclipped;
    vclipped = vset_lane_s16( Clip3( vget_lane_s16(vmin_m4, 0), vget_lane_s16(vmax_m4, 0), vget_lane_s16(vec, 0) ), vclipped, 0 );
    vclipped = vset_lane_s16( Clip3( vget_lane_s16(vmin_m4, 1), vget_lane_s16(vmax_m4, 1), vget_lane_s16(vec, 1) ), vclipped, 1 );
    vclipped = vset_lane_s16( Clip3( vget_lane_s16(vmin_m6, 0), vget_lane_s16(vmax_m6, 0), vget_lane_s16(vec, 2) ), vclipped, 2 );
    vclipped = vset_lane_s16( Clip3( vget_lane_s16(vmin_m6, 1), vget_lane_s16(vmax_m6, 1), vget_lane_s16(vec, 3) ), vclipped, 3 );
    
    vec = vadd_s16( vclipped, org );

    m4 = vget_lane_s64( vreinterpret_s64_s16( vec ), 0 );
    m6 = vget_lane_s64( vreinterpret_s64_s16( vec ), 1 );
  }
}

// Horizontal strong filter
static inline void xPelFilterLumaLoopHor_neon( Pel* piSrc, const ptrdiff_t offset, const int tc )
{
  int64_t  m0 = *( ( int64_t* ) &piSrc[-4 * offset] );
  int64_t &m1 = *( ( int64_t* ) &piSrc[-3 * offset] );
  int64_t &m2 = *( ( int64_t* ) &piSrc[-2 * offset] );
  int64_t &m3 = *( ( int64_t* ) &piSrc[-1 * offset] );
  int64_t &m4 = *( ( int64_t* ) &piSrc[ 0         ] );
  int64_t &m5 = *( ( int64_t* ) &piSrc[ 1 * offset] );
  int64_t &m6 = *( ( int64_t* ) &piSrc[ 2 * offset] );
  int64_t  m7 = *( ( int64_t* ) &piSrc[ 3 * offset] );

  xPelLumaCore_neon( m0, m1, m2, m3, m4, m5, m6, m7, tc );
}

// Transpose 4x8 int16 matrix to 8x4
static inline void transpose_4x8_to_8x4_s16( int16x8_t& a0, int16x8_t& a1, int16x8_t& a2, int16x8_t& a3 )
{
  int16x8x2_t t01 = vzipq_s16( a0, a2 );
  int16x8x2_t t23 = vzipq_s16( a1, a3 );
  
  int32x4x2_t r0 = vzipq_s32( vreinterpretq_s32_s16( t01.val[0] ), vreinterpretq_s32_s16( t23.val[0] ) );
  int32x4x2_t r1 = vzipq_s32( vreinterpretq_s32_s16( t01.val[1] ), vreinterpretq_s32_s16( t23.val[1] ) );
  
  a0 = vreinterpretq_s16_s32( r0.val[0] );
  a1 = vreinterpretq_s16_s32( r0.val[1] );
  a2 = vreinterpretq_s16_s32( r1.val[0] );
  a3 = vreinterpretq_s16_s32( r1.val[1] );
}

// Vertical strong filter with transpose
static inline void xPelFilterLumaLoopVer_neon( Pel* piSrc, const ptrdiff_t step, const int tc )
{
  // Load 4 rows of 8 pixels each
  int16x8_t va0 = vld1q_s16( &piSrc[-4 + 0 * step] );
  int16x8_t va1 = vld1q_s16( &piSrc[-4 + 1 * step] );
  int16x8_t va2 = vld1q_s16( &piSrc[-4 + 2 * step] );
  int16x8_t va3 = vld1q_s16( &piSrc[-4 + 3 * step] );

  // Transpose 4x8 to 8x4
  transpose_4x8_to_8x4_s16( va0, va1, va2, va3 );

  // Extract 8 int64_t values (each containing 4 packed int16_t)
  int64_t m0 = vgetq_lane_s64( vreinterpretq_s64_s16( va0 ), 0 );
  int64_t m1 = vgetq_lane_s64( vreinterpretq_s64_s16( va0 ), 1 );
  int64_t m2 = vgetq_lane_s64( vreinterpretq_s64_s16( va1 ), 0 );
  int64_t m3 = vgetq_lane_s64( vreinterpretq_s64_s16( va1 ), 1 );
  int64_t m4 = vgetq_lane_s64( vreinterpretq_s64_s16( va2 ), 0 );
  int64_t m5 = vgetq_lane_s64( vreinterpretq_s64_s16( va2 ), 1 );
  int64_t m6 = vgetq_lane_s64( vreinterpretq_s64_s16( va3 ), 0 );
  int64_t m7 = vgetq_lane_s64( vreinterpretq_s64_s16( va3 ), 1 );

  // Apply strong filter
  xPelLumaCore_neon( m0, m1, m2, m3, m4, m5, m6, m7, tc );

  // Pack back to vectors
  va0 = vreinterpretq_s16_s64( vcombine_s64( vcreate_s64( m0 ), vcreate_s64( m4 ) ) );
  va1 = vreinterpretq_s16_s64( vcombine_s64( vcreate_s64( m1 ), vcreate_s64( m5 ) ) );
  va2 = vreinterpretq_s16_s64( vcombine_s64( vcreate_s64( m2 ), vcreate_s64( m6 ) ) );
  va3 = vreinterpretq_s16_s64( vcombine_s64( vcreate_s64( m3 ), vcreate_s64( m7 ) ) );

  // Transpose back 8x4 to 4x8
  transpose_4x8_to_8x4_s16( va0, va1, va2, va3 );

  // Store results
  vst1q_s16( &piSrc[-4 + 0 * step], va0 );
  vst1q_s16( &piSrc[-4 + 1 * step], va1 );
  vst1q_s16( &piSrc[-4 + 2 * step], va2 );
  vst1q_s16( &piSrc[-4 + 3 * step], va3 );
}

// Weak filter core - processes 4 pixels at a time
static inline void xPelFilterLumaWeakCore_neon( int16x4_t &vm1, int16x4_t &vm2, int16x4_t &vm3, int16x4_t &vm4,
                                                  int16x4_t &vm5, int16x4_t &vm6, const int tc, const int iThrCut,
                                                  const bool bFilterSecondP, const bool bFilterSecondQ, const ClpRng& clpRng )
{
  int16x4_t vmin = vdup_n_s16( clpRng.min() );
  int16x4_t vmax = vdup_n_s16( clpRng.max() );

  int16x4_t vtmp0 = vsub_s16( vm4, vm3 );  // m4 - m3
  int16x4_t vtmp1 = vsub_s16( vm5, vm2 );  // m5 - m2
  int16x4_t vm3s  = vm3;
  int16x4_t vm4s  = vm4;

  // delta = (9*(m4-m3) - 3*(m5-m2) + 8) >> 4
  int32x4_t vdelta = vmulq_n_s32( vmovl_s16( vtmp0 ), 9 );
  vdelta = vmlsq_n_s32( vdelta, vmovl_s16( vtmp1 ), 3 );
  vdelta = vaddq_s32( vdelta, vdupq_n_s32( 8 ) );
  int16x4_t vdlt = vmovn_s32( vshrq_n_s32( vdelta, 4 ) );

  // Create mask: abs(delta) < iThrCut
  int16x4_t vabs_dlt = vabs_s16( vdlt );
  uint16x4_t vmsk = vclt_s16( vabs_dlt, vdup_n_s16( iThrCut ) );

  // Clip delta to [-tc, tc]
  vdlt = vmax_s16( vdlt, vdup_n_s16( -tc ) );
  vdlt = vmin_s16( vdlt, vdup_n_s16( tc ) );
  
  int16x4_t vtcn = vdup_n_s16( -( tc >> 1 ) );
  int16x4_t vtc_half = vdup_n_s16( tc >> 1 );

  // m3 = clip(m3 + delta)
  vtmp0 = vadd_s16( vm3, vdlt );
  vtmp1 = vmin_s16( vmax_s16( vmin, vtmp0 ), vmax );
  vm3 = vbsl_s16( vmsk, vtmp1, vm3 );

  // Optional: filter m2
  if( bFilterSecondP )
  {
    vtmp0 = vshr_n_s16( vadd_s16( vadd_s16( vm1, vm3s ), vdup_n_s16( 1 ) ), 1 );
    vtmp1 = vshr_n_s16( vadd_s16( vsub_s16( vtmp0, vm2 ), vdlt ), 1 );
    vtmp0 = vmin_s16( vmax_s16( vtmp1, vtcn ), vtc_half );

    vtmp1 = vadd_s16( vm2, vtmp0 );
    vtmp0 = vmin_s16( vmax_s16( vmin, vtmp1 ), vmax );
    vm2 = vbsl_s16( vmsk, vtmp0, vm2 );
  }

  // m4 = clip(m4 - delta)
  vtmp0 = vsub_s16( vm4, vdlt );
  vtmp1 = vmin_s16( vmax_s16( vmin, vtmp0 ), vmax );
  vm4 = vbsl_s16( vmsk, vtmp1, vm4 );

  // Optional: filter m5
  if( bFilterSecondQ )
  {
    vtmp0 = vshr_n_s16( vadd_s16( vadd_s16( vm6, vm4s ), vdup_n_s16( 1 ) ), 1 );
    vtmp1 = vshr_n_s16( vsub_s16( vsub_s16( vtmp0, vm5 ), vdlt ), 1 );
    vtmp0 = vmin_s16( vmax_s16( vtmp1, vtcn ), vtc_half );

    vtmp1 = vadd_s16( vm5, vtmp0 );
    vtmp0 = vmin_s16( vmax_s16( vmin, vtmp1 ), vmax );
    vm5 = vbsl_s16( vmsk, vtmp0, vm5 );
  }
}

// Main luma filter dispatch
static void xPelFilterLuma_neon( Pel* piSrc, const ptrdiff_t step, const ptrdiff_t offset, const int tc, const bool sw,
                                  const int iThrCut, const bool bFilterSecondP, const bool bFilterSecondQ, const ClpRng& clpRng )
{
  if( sw )
  {
    if( offset == 1 )
    {
      xPelFilterLumaLoopVer_neon( piSrc, step, tc );
    }
    else
    {
      xPelFilterLumaLoopHor_neon( piSrc, offset, tc );
    }
  }
  else
  {
    if( offset == 1 )
    {
      // Vertical weak filter - transpose, filter, transpose back
      int16x8_t va0 = vld1q_s16( &piSrc[-4 + 0 * step] );
      int16x8_t va1 = vld1q_s16( &piSrc[-4 + 1 * step] );
      int16x8_t va2 = vld1q_s16( &piSrc[-4 + 2 * step] );
      int16x8_t va3 = vld1q_s16( &piSrc[-4 + 3 * step] );

      // Transpose
      transpose_4x8_to_8x4_s16( va0, va1, va2, va3 );

      // Extract m1-m6 (we need m1 through m6 for weak filter)
      int16x4_t vm1 = vget_high_s16( va0 );
      int16x4_t vm2 = vget_low_s16( va1 );
      int16x4_t vm3 = vget_high_s16( va1 );
      int16x4_t vm4 = vget_low_s16( va2 );
      int16x4_t vm5 = vget_high_s16( va2 );
      int16x4_t vm6 = vget_low_s16( va3 );

      // Apply weak filter
      xPelFilterLumaWeakCore_neon( vm1, vm2, vm3, vm4, vm5, vm6, tc, iThrCut, bFilterSecondP, bFilterSecondQ, clpRng );

      // Pack back (only m2-m5 changed)
      va1 = vcombine_s16( vm2, vm3 );
      va2 = vcombine_s16( vm4, vm5 );

      // Transpose back
      transpose_4x8_to_8x4_s16( va0, va1, va2, va3 );

      // Store all 4 rows
      vst1q_s16( &piSrc[-4 + 0 * step], va0 );
      vst1q_s16( &piSrc[-4 + 1 * step], va1 );
      vst1q_s16( &piSrc[-4 + 2 * step], va2 );
      vst1q_s16( &piSrc[-4 + 3 * step], va3 );
    }
    else
    {
      // Horizontal weak filter
      int16x4_t vm1 = vld1_s16( &piSrc[-3 * offset] );
      int16x4_t vm2 = vld1_s16( &piSrc[-2 * offset] );
      int16x4_t vm3 = vld1_s16( &piSrc[-1 * offset] );
      int16x4_t vm4 = vld1_s16( &piSrc[ 0 * offset] );
      int16x4_t vm5 = vld1_s16( &piSrc[ 1 * offset] );
      int16x4_t vm6 = vld1_s16( &piSrc[ 2 * offset] );

      xPelFilterLumaWeakCore_neon( vm1, vm2, vm3, vm4, vm5, vm6, tc, iThrCut, bFilterSecondP, bFilterSecondQ, clpRng );

      vst1_s16( &piSrc[-2 * offset], vm2 );
      vst1_s16( &piSrc[-1 * offset], vm3 );
      vst1_s16( &piSrc[ 0 * offset], vm4 );
      vst1_s16( &piSrc[ 1 * offset], vm5 );
    }
  }
}

// P/Q side filtering - scalar implementation (complex logic, less performance critical)
static void xFilteringPandQ_neon( Pel* src, ptrdiff_t step, const ptrdiff_t offset, int numberPSide, int numberQSide, int tc )
{
  CHECKD( numberPSide <= 3 && numberQSide <= 3, "Short filtering in long filtering function" );

  const int* dbCoeffsP = numberPSide == 7 ? dbCoeffs7 : ( numberPSide == 5 ) ? dbCoeffs5 : dbCoeffs3;
  const int* dbCoeffsQ = numberQSide == 7 ? dbCoeffs7 : ( numberQSide == 5 ) ? dbCoeffs5 : dbCoeffs3;
  const int* tcP       = numberPSide == 3 ? tc3 : tc7;
  const int* tcQ       = numberQSide == 3 ? tc3 : tc7;

  for( int i = 0; i < DEBLOCK_SMALLEST_BLOCK / 2; i++ )
  {
    Pel* srcP = src + step * i - offset;
    Pel* srcQ = src + step * i;

    Pel refMiddle = 0;
    const Pel refP = ( srcP[-numberPSide * offset] + srcP[-( numberPSide - 1 ) * offset] + 1 ) >> 1;
    const Pel refQ = ( srcQ[ numberQSide * offset] + srcQ[ ( numberQSide - 1 ) * offset] + 1 ) >> 1;

    if( numberPSide == numberQSide )
    {
      if( numberPSide == 5 )
      {
        refMiddle = ( 2 * ( srcP[0] + srcQ[0] + srcP[-offset] + srcQ[offset] + srcP[-2 * offset] + srcQ[2 * offset] ) + srcP[-3 * offset] + srcQ[3 * offset] + srcP[-4 * offset] + srcQ[4 * offset] + 8 ) >> 4;
      }
      else
      {
        refMiddle = ( 2 * ( srcP[0] + srcQ[0] ) + srcP[-offset] + srcQ[offset] + srcP[-2 * offset] + srcQ[2 * offset] + srcP[-3 * offset] + srcQ[3 * offset] + srcP[-4 * offset] + srcQ[4 * offset] + srcP[-5 * offset] + srcQ[5 * offset] + srcP[-6 * offset] + srcQ[6 * offset] + 8 ) >> 4;
      }
    }
    else
    {
      Pel* srcPt = srcP;
      Pel* srcQt = srcQ;
      ptrdiff_t offsetP = -offset;
      ptrdiff_t offsetQ = offset;

      int newNumberQSide = numberQSide;
      int newNumberPSide = numberPSide;

      if( numberQSide > numberPSide )
      {
        std::swap( srcPt, srcQt );
        std::swap( offsetP, offsetQ );
        newNumberQSide = numberPSide;
        newNumberPSide = numberQSide;
      }

      if( newNumberPSide == 7 && newNumberQSide == 5 )
      {
        refMiddle = ( 2 * ( srcP[0] + srcQ[0] + srcP[-offset] + srcQ[offset] ) + srcP[-2 * offset] + srcQ[2 * offset] + srcP[-3 * offset] + srcQ[3 * offset] + srcP[-4 * offset] + srcQ[4 * offset] + srcP[-5 * offset] + srcQ[5 * offset] + 8 ) >> 4;
      }
      else if( newNumberPSide == 7 && newNumberQSide == 3 )
      {
        refMiddle = ( 2 * ( srcPt[0] + srcQt[0] ) + srcQt[0] + 2 * ( srcQt[offsetQ] + srcQt[2 * offsetQ] ) + srcPt[offsetP] + srcQt[offsetQ] + srcPt[2 * offsetP] + srcPt[3 * offsetP] + srcPt[4 * offsetP] + srcPt[5 * offsetP] + srcPt[6 * offsetP] + 8 ) >> 4;
      }
      else
      {
        refMiddle = ( srcP[0] + srcQ[0] + srcP[-offset] + srcQ[offset] + srcP[-2 * offset] + srcQ[2 * offset] + srcP[-3 * offset] + srcQ[3 * offset] + 4 ) >> 3;
      }
    }

    // P-side filtering
    for( int pos = 0; pos < numberPSide; pos++ )
    {
      int srcval = srcP[-offset * pos];
      int cvalue = ( tc * tcP[pos] ) >> 1;
      srcP[-offset * pos] = Clip3( srcval - cvalue, srcval + cvalue, ( ( refMiddle * dbCoeffsP[pos] + refP * ( 64 - dbCoeffsP[pos] ) + 32 ) >> 6 ) );
    }

    // Q-side filtering
    for( int pos = 0; pos < numberQSide; pos++ )
    {
      int srcval = srcQ[offset * pos];
      int cvalue = ( tc * tcQ[pos] ) >> 1;
      srcQ[offset * pos] = Clip3( srcval - cvalue, srcval + cvalue, ( ( refMiddle * dbCoeffsQ[pos] + refQ * ( 64 - dbCoeffsQ[pos] ) + 32 ) >> 6 ) );
    }
  }
}

template<>
void LoopFilter::_initLoopFilterARM<NEON>()
{
  xPelFilterLuma  = xPelFilterLuma_neon;
  xFilteringPandQ = xFilteringPandQ_neon;
}

} // namespace vvenc

#endif // TARGET_SIMD_ARM && ENABLE_SIMD_DBLF
