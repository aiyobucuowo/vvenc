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
 * \file AdaptiveLoopFilter_sve.cpp
 * \brief SVE implementation of ALF for AArch64.
 */

#include "CommonDefARM.h"
#include "CommonLib/CommonDef.h"
#include "CommonLib/AdaptiveLoopFilter.h"

//! \ingroup CommonLib
//! \{

#if defined( TARGET_SIMD_ARM ) && ENABLE_SIMD_OPT_ALF

#include <arm_neon.h>
#include <arm_sve.h>
#include <arm_neon_sve_bridge.h>

namespace vvenc
{

constexpr int ALF_7x7_VB_FOLD_MIN_DIST = -2;
constexpr int ALF_7x7_VB_FOLD_MAX_DIST = 3;

// Lookup table for ALF coefficient shuffling.
static const uint8_t g_alf_shuffle_table[4][32] = {
    // transposeIdx = 0
    {  0,  1,  2,  3,  4,  5,  6,  7,   8,   9,  10,  11,  12,  13,  14,  15,
      16, 17, 18, 19, 20, 21, 22, 23, 255, 255, 255, 255, 255, 255, 255, 255 },
    // transposeIdx = 1
    { 18, 19, 8, 9, 20, 21, 16, 17,   2,   3,  10,  11,  22,  23,  14,  15,
       6,  7, 0, 1,  4,  5, 12, 13, 255, 255, 255, 255, 255, 255, 255, 255 },
    // transposeIdx = 2
    { 0, 1,  6,  7,  4,  5,  2,  3,  16,  17,  14,  15,  12,  13,  10,  11,
      8, 9, 18, 19, 20, 21, 22, 23, 255, 255, 255, 255, 255, 255, 255, 255 },
    // transposeIdx = 3
    { 18, 19, 16, 17, 20, 21,  8,  9,  6,    7,  14,  15,  22,  23,  10,  11,
       2,  3,  0,  1,  4,  5, 12, 13, 255, 255, 255, 255, 255, 255, 255, 255 } };

// Process ALF 7x7 filter row using SVE dot product
// This processes 8 pixels at a time using svdot_s64 for efficient multiply-accumulate
template<bool isFoldingRequired>
static inline int16x8_t processALF7x7Row_sve( const Pel* pImg0, const int distance, const ptrdiff_t srcStride,
                                               const int16x4_t coeff[6], const int clpRngMax )
{
  constexpr int SHIFT = AdaptiveLoopFilter::m_NUM_BITS - 1;

  const Pel* pImg1 = pImg0 + srcStride;
  const Pel* pImg2 = pImg0 - srcStride;
  const Pel* pImg3 = pImg1 + srcStride;
  const Pel* pImg4 = pImg2 - srcStride;
  const Pel* pImg5 = pImg3 + srcStride;
  const Pel* pImg6 = pImg4 - srcStride;

  if( isFoldingRequired )
  {
    if( distance > 0 && distance <= ALF_7x7_VB_FOLD_MAX_DIST )
    {
      pImg1 = distance == 1 ? pImg0 : pImg1;
      pImg3 = distance <= 2 ? pImg1 : pImg3;
      pImg5 = distance <= 3 ? pImg3 : pImg5;

      pImg2 = distance == 1 ? pImg0 : pImg2;
      pImg4 = distance <= 2 ? pImg2 : pImg4;
      pImg6 = distance <= 3 ? pImg4 : pImg6;
    }
    else if( distance <= 0 && distance >= ALF_7x7_VB_FOLD_MIN_DIST )
    {
      pImg1 = distance == 0 ? pImg0 : pImg1;
      pImg3 = distance >= -1 ? pImg1 : pImg3;
      pImg5 = distance >= -2 ? pImg3 : pImg5;

      pImg2 = distance == 0 ? pImg0 : pImg2;
      pImg4 = distance >= -1 ? pImg2 : pImg4;
      pImg6 = distance >= -2 ? pImg4 : pImg6;
    }
  }

  // Load current pixel row
  int16x8_t curr = vld1q_s16( pImg0 );

  // Load neighbor pixels and compute differences
  int16x8_t v0 = vld1q_s16( pImg5 + 0 );
  int16x8_t v1 = vld1q_s16( pImg6 + 0 );
  int16x8_t v2 = vld1q_s16( pImg3 + 1 );
  int16x8_t v3 = vld1q_s16( pImg4 - 1 );
  int16x8_t v4 = vld1q_s16( pImg3 + 0 );
  int16x8_t v5 = vld1q_s16( pImg4 + 0 );
  int16x8_t v6 = vld1q_s16( pImg3 - 1 );
  int16x8_t v7 = vld1q_s16( pImg4 + 1 );
  int16x8_t v8 = vld1q_s16( pImg1 + 2 );
  int16x8_t v9 = vld1q_s16( pImg2 - 2 );
  int16x8_t v10 = vld1q_s16( pImg1 + 1 );
  int16x8_t v11 = vld1q_s16( pImg2 - 1 );
  int16x8_t v12 = vld1q_s16( pImg1 + 0 );
  int16x8_t v13 = vld1q_s16( pImg2 + 0 );
  int16x8_t v14 = vld1q_s16( pImg1 - 1 );
  int16x8_t v15 = vld1q_s16( pImg2 + 1 );
  int16x8_t v16 = vld1q_s16( pImg1 - 2 );
  int16x8_t v17 = vld1q_s16( pImg2 + 2 );
  int16x8_t v18 = vld1q_s16( pImg0 + 3 );
  int16x8_t v19 = vld1q_s16( pImg0 - 3 );
  int16x8_t v20 = vld1q_s16( pImg0 + 2 );
  int16x8_t v21 = vld1q_s16( pImg0 - 2 );
  int16x8_t v22 = vld1q_s16( pImg0 + 1 );
  int16x8_t v23 = vld1q_s16( pImg0 - 1 );

  // Compute differences and sum pairs
  int16x8_t a0 = vaddq_s16( vsubq_s16( v0, curr ), vsubq_s16( v1, curr ) );
  int16x8_t b0 = vaddq_s16( vsubq_s16( v2, curr ), vsubq_s16( v3, curr ) );
  int16x8_t a1 = vaddq_s16( vsubq_s16( v4, curr ), vsubq_s16( v5, curr ) );
  int16x8_t b1 = vaddq_s16( vsubq_s16( v6, curr ), vsubq_s16( v7, curr ) );
  int16x8_t a2 = vaddq_s16( vsubq_s16( v8, curr ), vsubq_s16( v9, curr ) );
  int16x8_t b2 = vaddq_s16( vsubq_s16( v10, curr ), vsubq_s16( v11, curr ) );
  int16x8_t a3 = vaddq_s16( vsubq_s16( v12, curr ), vsubq_s16( v13, curr ) );
  int16x8_t b3 = vaddq_s16( vsubq_s16( v14, curr ), vsubq_s16( v15, curr ) );
  int16x8_t a4 = vaddq_s16( vsubq_s16( v16, curr ), vsubq_s16( v17, curr ) );
  int16x8_t b4 = vaddq_s16( vsubq_s16( v18, curr ), vsubq_s16( v19, curr ) );
  int16x8_t a5 = vaddq_s16( vsubq_s16( v20, curr ), vsubq_s16( v21, curr ) );
  int16x8_t b5 = vaddq_s16( vsubq_s16( v22, curr ), vsubq_s16( v23, curr ) );

  // Use SVE dot product for efficient multiply-accumulate
  // Convert NEON vectors to SVE, perform dot product, convert back
  svint64_t acc = svdup_n_s64( 0 );
  svint16_t sv_a0 = svset_neonq_s16( svundef_s16(), a0 );
  svint16_t sv_b0 = svset_neonq_s16( svundef_s16(), b0 );
  svint16_t sv_a1 = svset_neonq_s16( svundef_s16(), a1 );
  svint16_t sv_b1 = svset_neonq_s16( svundef_s16(), b1 );
  svint16_t sv_a2 = svset_neonq_s16( svundef_s16(), a2 );
  svint16_t sv_b2 = svset_neonq_s16( svundef_s16(), b2 );
  svint16_t sv_a3 = svset_neonq_s16( svundef_s16(), a3 );
  svint16_t sv_b3 = svset_neonq_s16( svundef_s16(), b3 );
  svint16_t sv_a4 = svset_neonq_s16( svundef_s16(), a4 );
  svint16_t sv_b4 = svset_neonq_s16( svundef_s16(), b4 );
  svint16_t sv_a5 = svset_neonq_s16( svundef_s16(), a5 );
  svint16_t sv_b5 = svset_neonq_s16( svundef_s16(), b5 );

  // Create coefficient vectors for dot product
  // Pack coefficients: [c0_lo, c0_hi, c1_lo, c1_hi, c2_lo, c2_hi, ...]
  int16x8_t coeff_vec0 = vcombine_s16( coeff[0], coeff[1] );
  int16x8_t coeff_vec1 = vcombine_s16( coeff[2], coeff[3] );
  int16x8_t coeff_vec2 = vcombine_s16( coeff[4], coeff[5] );

  svint16_t sv_coeff0 = svset_neonq_s16( svundef_s16(), coeff_vec0 );
  svint16_t sv_coeff1 = svset_neonq_s16( svundef_s16(), coeff_vec1 );
  svint16_t sv_coeff2 = svset_neonq_s16( svundef_s16(), coeff_vec2 );

  // Perform dot products - each svdot_s64 processes 4 int16_t elements
  acc = svdot_s64( acc, sv_a0, sv_coeff0 );
  acc = svdot_s64( acc, sv_b0, sv_coeff0 );
  acc = svdot_s64( acc, sv_a1, sv_coeff1 );
  acc = svdot_s64( acc, sv_b1, sv_coeff1 );
  acc = svdot_s64( acc, sv_a2, sv_coeff2 );
  acc = svdot_s64( acc, sv_b2, sv_coeff2 );
  acc = svdot_s64( acc, sv_a3, sv_coeff0 );
  acc = svdot_s64( acc, sv_b3, sv_coeff0 );
  acc = svdot_s64( acc, sv_a4, sv_coeff1 );
  acc = svdot_s64( acc, sv_b4, sv_coeff1 );
  acc = svdot_s64( acc, sv_a5, sv_coeff2 );
  acc = svdot_s64( acc, sv_b5, sv_coeff2 );

  // Convert back to NEON and narrow to int16
  int64x2_t acc_neon = svget_neonq_s64( acc );
  int32x4_t acc_s32 = vreinterpretq_s32_s64( acc_neon );

  int16x8_t acc16;
  if( isFoldingRequired && distance >= 0 && distance <= 1 )
  {
    acc16 = vcombine_s16( vrshrn_n_s32( acc_s32, SHIFT + 3 ), vrshrn_n_s32( acc_s32, SHIFT + 3 ) );
  }
  else
  {
    acc16 = vcombine_s16( vrshrn_n_s32( acc_s32, SHIFT ), vrshrn_n_s32( acc_s32, SHIFT ) );
  }

  // Add current pixel and clip
  acc16 = vqaddq_s16( acc16, curr );
  return vmaxq_s16( vminq_s16( acc16, vdupq_n_s16( clpRngMax ) ), vdupq_n_s16( 0 ) );
}

// Main SVE filter function
void Filter7x7Blk_sve( const AlfClassifier* classifier, const PelUnitBuf& recDst, const CPelUnitBuf& recSrc,
                        const Area& blkDst, const Area& blk, const ComponentID compId, const short* filterSet,
                        const short* fClipSet, const ClpRng& clpRng, const CodingStructure& cs, const int vbCTUHeight,
                        int vbPos )
{
  const CPelBuf srcLuma = recSrc.get( compId );
  PelBuf dstLuma = recDst.get( compId );

  const ptrdiff_t srcStride = srcLuma.stride;
  const ptrdiff_t dstStride = dstLuma.stride;

  const int width = blk.width;
  const int height = blk.height;

  const Pel* src = srcLuma.buf + blk.y * srcStride + blk.x;
  Pel* dst = dstLuma.buf + blkDst.y * dstStride + blkDst.x;

  constexpr size_t STEP_X = 8;
  constexpr size_t STEP_Y = 4;

  CHECKD( width % STEP_X, "Width must be multiple of 8!" );
  CHECKD( height % STEP_Y, "Height must be multiple of 4!" );
  CHECKD( width <= 0, "Width must be greater than 0!" );
  CHECKD( height <= 0, "Height must be greater than 0!" );

  const int clpRngMax = clpRng.max();

  int i = 0;
  do
  {
    int yVbPos = ( blkDst.y + i ) & ( vbCTUHeight - 1 );

    auto calculateNextVbPosDist = [&yVbPos, vbPos, vbCTUHeight]() -> int
    {
      int distance = vbPos - yVbPos;
      if( ++yVbPos == vbCTUHeight )
      {
        yVbPos = 0;
      }
      return distance;
    };

    int VbDistance[STEP_Y];
    VbDistance[0] = calculateNextVbPosDist();
    VbDistance[1] = calculateNextVbPosDist();
    VbDistance[2] = calculateNextVbPosDist();
    VbDistance[3] = calculateNextVbPosDist();
    const bool foldingRequired =
        ( VbDistance[0] >= ALF_7x7_VB_FOLD_MIN_DIST && VbDistance[0] <= ALF_7x7_VB_FOLD_MAX_DIST ) ||
        ( VbDistance[1] >= ALF_7x7_VB_FOLD_MIN_DIST && VbDistance[1] <= ALF_7x7_VB_FOLD_MAX_DIST ) ||
        ( VbDistance[2] >= ALF_7x7_VB_FOLD_MIN_DIST && VbDistance[2] <= ALF_7x7_VB_FOLD_MAX_DIST ) ||
        ( VbDistance[3] >= ALF_7x7_VB_FOLD_MIN_DIST && VbDistance[3] <= ALF_7x7_VB_FOLD_MAX_DIST );

    int cl_index = ( i / 4 ) * ( MAX_CU_SIZE / 4 );
    const Pel* pImg0 = src;
    Pel* pDst = dst;

    int j = width;
    do
    {
      const AlfClassifier& cl0 = classifier[cl_index + 0];
      const AlfClassifier& cl1 = classifier[cl_index + 1];

      const int index0 = cl0.classIdx * MAX_NUM_ALF_LUMA_COEFF;
      const int index1 = cl1.classIdx * MAX_NUM_ALF_LUMA_COEFF;

      // Load and shuffle coefficients
      const uint8x16_t c0_04 = vreinterpretq_u8_s16( vld1q_s16( filterSet + index0 ) );
      const uint8x16_t c1_04 = vreinterpretq_u8_s16( vld1q_s16( filterSet + index1 ) );
      const uint8x16_t c0_8 = vreinterpretq_u8_s16( vcombine_s16( vld1_s16( filterSet + index0 + 8 ), vdup_n_s16( 0 ) ) );
      const uint8x16_t c1_8 = vreinterpretq_u8_s16( vcombine_s16( vld1_s16( filterSet + index1 + 8 ), vdup_n_s16( 0 ) ) );

      const uint8x16_t shuffleIndices0_04 = vld1q_u8( g_alf_shuffle_table[cl0.transposeIdx] + 0 );
      const uint8x16_t shuffleIndices1_04 = vld1q_u8( g_alf_shuffle_table[cl1.transposeIdx] + 0 );
      const uint8x16_t shuffleIndices0_8 = vld1q_u8( g_alf_shuffle_table[cl0.transposeIdx] + 16 );
      const uint8x16_t shuffleIndices1_8 = vld1q_u8( g_alf_shuffle_table[cl1.transposeIdx] + 16 );

      const uint8x16x2_t raw_coeff0 = { c0_04, c0_8 };
      const uint8x16x2_t raw_coeff1 = { c1_04, c1_8 };

      int16x8_t coeff02 = vreinterpretq_s16_u8( vqtbl2q_u8( raw_coeff0, shuffleIndices0_04 ) );
      int16x8_t coeff13 = vreinterpretq_s16_u8( vqtbl2q_u8( raw_coeff1, shuffleIndices1_04 ) );
      int16x8_t coeff4 = vreinterpretq_s16_u8( vqtbl2q_u8( raw_coeff0, shuffleIndices0_8 ) );
      int16x8_t coeff5 = vreinterpretq_s16_u8( vqtbl2q_u8( raw_coeff1, shuffleIndices1_8 ) );

      int16x4_t coeff[6];
      coeff[0] = vget_low_s16( coeff02 );
      coeff[2] = vget_high_s16( coeff02 );
      coeff[1] = vget_low_s16( coeff13 );
      coeff[3] = vget_high_s16( coeff13 );
      coeff[4] = vget_low_s16( coeff4 );
      coeff[5] = vget_low_s16( coeff5 );

      int16x8_t dst0, dst1, dst2, dst3;
      if( foldingRequired )
      {
        dst0 = processALF7x7Row_sve<true>( pImg0 + 0 * srcStride, VbDistance[0], srcStride, coeff, clpRngMax );
        dst1 = processALF7x7Row_sve<true>( pImg0 + 1 * srcStride, VbDistance[1], srcStride, coeff, clpRngMax );
        dst2 = processALF7x7Row_sve<true>( pImg0 + 2 * srcStride, VbDistance[2], srcStride, coeff, clpRngMax );
        dst3 = processALF7x7Row_sve<true>( pImg0 + 3 * srcStride, VbDistance[3], srcStride, coeff, clpRngMax );
      }
      else
      {
        dst0 = processALF7x7Row_sve<false>( pImg0 + 0 * srcStride, 0, srcStride, coeff, clpRngMax );
        dst1 = processALF7x7Row_sve<false>( pImg0 + 1 * srcStride, 0, srcStride, coeff, clpRngMax );
        dst2 = processALF7x7Row_sve<false>( pImg0 + 2 * srcStride, 0, srcStride, coeff, clpRngMax );
        dst3 = processALF7x7Row_sve<false>( pImg0 + 3 * srcStride, 0, srcStride, coeff, clpRngMax );
      }

      vst1q_s16( pDst + 0 * dstStride, dst0 );
      vst1q_s16( pDst + 1 * dstStride, dst1 );
      vst1q_s16( pDst + 2 * dstStride, dst2 );
      vst1q_s16( pDst + 3 * dstStride, dst3 );

      cl_index += 2;
      pImg0 += STEP_X;
      pDst += STEP_X;
      j -= STEP_X;
    } while( j != 0 );

    src += srcStride * STEP_Y;
    dst += dstStride * STEP_Y;
    i += STEP_Y;
  } while( i < height );
}

template<>
void AdaptiveLoopFilter::_initAdaptiveLoopFilterARM<SVE>()
{
  m_filter7x7Blk[0] = Filter7x7Blk_sve;
}

} // namespace vvenc

#endif // TARGET_SIMD_ARM && ENABLE_SIMD_OPT_ALF

//! \}
