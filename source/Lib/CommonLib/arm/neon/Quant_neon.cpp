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
 * \file     Quant_neon.cpp
 * \brief    Quantization NEON implementation for AArch64
 */

#include "CommonDefARM.h"
#include "CommonLib/Quant.h"
#include "CommonLib/CommonDef.h"
#include "CommonLib/TrQuant.h"

#if defined( TARGET_SIMD_ARM ) && ENABLE_SIMD_OPT_QUANT

#include <arm_neon.h>

namespace vvenc {

// DeQuantization core - NEON implementation
template<ARM_VEXT vext>
static void DeQuantCoreSIMD( const int maxX, const int maxY, const int scale, const TCoeffSig* const piQCoef,
                              const size_t piQCfStride, TCoeff* const piCoef, const int rightShift,
                              const int inputMaximum, const TCoeff transformMaximum )
{
  const int inputMinimum = -( inputMaximum + 1 );
  const TCoeff transformMinimum = -( transformMaximum + 1 );
  const int width = maxX + 1;

  if( rightShift > 0 )
  {
    const Intermediate_Int iAdd = ( Intermediate_Int )1 << ( rightShift - 1 );

    int16x8_t v_max = vdupq_n_s16( ( short )inputMaximum );
    int16x8_t v_min = vdupq_n_s16( ( short )inputMinimum );
    int32x4_t v_Tmax = vdupq_n_s32( ( int )transformMaximum );
    int32x4_t v_Tmin = vdupq_n_s32( ( int )transformMinimum );
    int16x8_t v_scale = vdupq_n_s16( ( short )scale );
    int32x4_t v_add = vdupq_n_s32( ( int )iAdd );
    int32x4_t v_rshift = vdupq_n_s32( -rightShift );

    if( maxX < 4 )
    {
      for( int y = 0; y <= maxY; y++ )
      {
        int16x4_t v_level_4 = vld1_s16( &piQCoef[y * piQCfStride] );
        int16x8_t v_level = vcombine_s16( v_level_4, vdup_n_s16( 0 ) );

        v_level = vmaxq_s16( v_level, v_min );
        v_level = vminq_s16( v_level, v_max );

        int32x4_t v_level_32 = vmovl_s16( vget_low_s16( v_level ) );
        int32x4_t v_mul = vmulq_s32( v_level_32, vmovl_s16( vget_low_s16( v_scale ) ) );
        v_mul = vaddq_s32( v_mul, v_add );
        v_mul = vshlq_s32( v_mul, v_rshift );
        v_mul = vmaxq_s32( v_mul, v_Tmin );
        v_mul = vminq_s32( v_mul, v_Tmax );

        if( maxX == 1 )
        {
          vst1_lane_s32( ( int32_t* )( piCoef + y * width ), vget_low_s32( v_mul ), 0 );
        }
        else
        {
          vst1q_s32( ( int32_t* )( piCoef + y * width ), v_mul );
        }
      }
    }
    else
    {
      for( int y = 0; y <= maxY; y++ )
      {
        for( int x = 0; x <= maxX; x += 8 )
        {
          int16x8_t v_level = vld1q_s16( &piQCoef[x + y * piQCfStride] );

          v_level = vmaxq_s16( v_level, v_min );
          v_level = vminq_s16( v_level, v_max );

          int32x4_t v_level_lo = vmovl_s16( vget_low_s16( v_level ) );
          int32x4_t v_level_hi = vmovl_s16( vget_high_s16( v_level ) );

          int32x4_t v_mul_lo = vmulq_s32( v_level_lo, vmovl_s16( vget_low_s16( v_scale ) ) );
          int32x4_t v_mul_hi = vmulq_s32( v_level_hi, vmovl_s16( vget_high_s16( v_scale ) ) );

          v_mul_lo = vaddq_s32( v_mul_lo, v_add );
          v_mul_hi = vaddq_s32( v_mul_hi, v_add );

          v_mul_lo = vshlq_s32( v_mul_lo, v_rshift );
          v_mul_hi = vshlq_s32( v_mul_hi, v_rshift );

          v_mul_lo = vmaxq_s32( v_mul_lo, v_Tmin );
          v_mul_lo = vminq_s32( v_mul_lo, v_Tmax );
          v_mul_hi = vmaxq_s32( v_mul_hi, v_Tmin );
          v_mul_hi = vminq_s32( v_mul_hi, v_Tmax );

          vst1q_s32( ( int32_t* )( piCoef + x + y * width ), v_mul_lo );
          vst1q_s32( ( int32_t* )( piCoef + x + 4 + y * width ), v_mul_hi );
        }
      }
    }
  }
  else // rightShift < 0
  {
    int16x8_t v_max = vdupq_n_s16( ( short )inputMaximum );
    int16x8_t v_min = vdupq_n_s16( ( short )inputMinimum );
    int32x4_t v_Tmax = vdupq_n_s32( ( int )transformMaximum );
    int32x4_t v_Tmin = vdupq_n_s32( ( int )transformMinimum );
    int16x8_t v_scale = vdupq_n_s16( ( short )scale );
    int32x4_t v_lshift = vdupq_n_s32( -rightShift );

    if( maxX < 4 )
    {
      for( int y = 0; y <= maxY; y++ )
      {
        int16x4_t v_level_4 = vld1_s16( &piQCoef[y * piQCfStride] );
        int16x8_t v_level = vcombine_s16( v_level_4, vdup_n_s16( 0 ) );

        v_level = vmaxq_s16( v_level, v_min );
        v_level = vminq_s16( v_level, v_max );

        int32x4_t v_level_32 = vmovl_s16( vget_low_s16( v_level ) );
        int32x4_t v_mul = vmulq_s32( v_level_32, vmovl_s16( vget_low_s16( v_scale ) ) );
        v_mul = vshlq_s32( v_mul, v_lshift );
        v_mul = vmaxq_s32( v_mul, v_Tmin );
        v_mul = vminq_s32( v_mul, v_Tmax );

        if( maxX == 1 )
        {
          vst1_lane_s32( ( int32_t* )( piCoef + y * width ), vget_low_s32( v_mul ), 0 );
        }
        else
        {
          vst1q_s32( ( int32_t* )( piCoef + y * width ), v_mul );
        }
      }
    }
    else
    {
      for( int y = 0; y <= maxY; y++ )
      {
        for( int x = 0; x <= maxX; x += 8 )
        {
          int16x8_t v_level = vld1q_s16( &piQCoef[x + y * piQCfStride] );

          v_level = vmaxq_s16( v_level, v_min );
          v_level = vminq_s16( v_level, v_max );

          int32x4_t v_level_lo = vmovl_s16( vget_low_s16( v_level ) );
          int32x4_t v_level_hi = vmovl_s16( vget_high_s16( v_level ) );

          int32x4_t v_mul_lo = vmulq_s32( v_level_lo, vmovl_s16( vget_low_s16( v_scale ) ) );
          int32x4_t v_mul_hi = vmulq_s32( v_level_hi, vmovl_s16( vget_high_s16( v_scale ) ) );

          v_mul_lo = vshlq_s32( v_mul_lo, v_lshift );
          v_mul_hi = vshlq_s32( v_mul_hi, v_lshift );

          v_mul_lo = vmaxq_s32( v_mul_lo, v_Tmin );
          v_mul_lo = vminq_s32( v_mul_lo, v_Tmax );
          v_mul_hi = vmaxq_s32( v_mul_hi, v_Tmin );
          v_mul_hi = vminq_s32( v_mul_hi, v_Tmax );

          vst1q_s32( ( int32_t* )( piCoef + x + y * width ), v_mul_lo );
          vst1q_s32( ( int32_t* )( piCoef + x + 4 + y * width ), v_mul_hi );
        }
      }
    }
  }
}

// Quantization core - NEON implementation
template<ARM_VEXT vext>
static void QuantCoreSIMD( const TransformUnit tu, const ComponentID compID, const CCoeffBuf& piCoef,
                            CoeffSigBuf piQCoef, TCoeff& uiAbsSum, int& lastScanPos, TCoeff* deltaU,
                            const int defaultQuantisationCoefficient, const int iQBits, const int64_t iAdd,
                            const TCoeff entropyCodingMinimum, const TCoeff entropyCodingMaximum,
                            const bool signHiding, const TCoeff m_thrVal )
{
  CoeffCodingContext cctx( tu, compID, signHiding );

  const CompArea& rect = tu.blocks[compID];
  const uint32_t uiWidth = rect.width;
  const uint32_t uiHeight = rect.height;
  const uint32_t log2CGSize = cctx.log2CGSize();

  uiAbsSum = 0;

  const int iCGSize = 1 << log2CGSize;

  const uint32_t lfnstIdx = tu.cu->lfnstIdx;
  const int iCGNum = lfnstIdx > 0 ? 1 : std::min<int>( JVET_C0024_ZERO_OUT_TH, uiWidth ) *
                                                std::min<int>( JVET_C0024_ZERO_OUT_TH, uiHeight ) >> log2CGSize;
  int iScanPos = ( iCGNum << log2CGSize ) - 1;

  if( lfnstIdx > 0 && ( ( uiWidth == 4 && uiHeight == 4 ) || ( uiWidth == 8 && uiHeight == 8 ) ) )
  {
    iScanPos = 7;
  }

  // Find first non-zero coeff
  for( ; iScanPos > 0; iScanPos-- )
  {
    uint32_t uiBlkPos = cctx.blockPos( iScanPos );
    if( piCoef.buf[uiBlkPos] )
      break;
  }

  TCoeff thres = 0, useThres = 0;

  if( iQBits )
    thres = TCoeff( ( int64_t( m_thrVal ) << ( iQBits - 1 ) ) );
  else
    thres = TCoeff( ( int64_t( m_thrVal >> 1 ) << iQBits ) );

  useThres = thres / ( defaultQuantisationCoefficient << 2 );

  const bool is4x4sbb = log2CGSize == 4 && cctx.log2CGWidth() == 2;

  int subSetId = iScanPos >> log2CGSize;

  // SIMD optimization for finding first subblock with coefficient larger than threshold
  if( is4x4sbb && iScanPos >= 16 )
  {
    for( ; subSetId >= 1; subSetId-- )
    {
      const int iScanPosinCG = iScanPos & ( iCGSize - 1 );
      const int firstTestPos = iScanPos - iScanPosinCG;
      uint32_t uiBlkPos = cctx.blockPos( firstTestPos );

      int32x4_t xdfTh = vdupq_n_s32( useThres );

      // Check 4 lines of the subblock
      int32x4_t xl0 = vabsq_s32( vld1q_s32( &piCoef.buf[uiBlkPos] ) );
      uint32x4_t xdf = vcgtq_s32( xl0, xdfTh );

      uiBlkPos += uiWidth;
      xl0 = vabsq_s32( vld1q_s32( &piCoef.buf[uiBlkPos] ) );
      xdf = vorrq_u32( xdf, vcgtq_s32( xl0, xdfTh ) );

      uiBlkPos += uiWidth;
      xl0 = vabsq_s32( vld1q_s32( &piCoef.buf[uiBlkPos] ) );
      xdf = vorrq_u32( xdf, vcgtq_s32( xl0, xdfTh ) );

      uiBlkPos += uiWidth;
      xl0 = vabsq_s32( vld1q_s32( &piCoef.buf[uiBlkPos] ) );
      xdf = vorrq_u32( xdf, vcgtq_s32( xl0, xdfTh ) );

      // Check if all are zero
      uint32x2_t xdf_reduced = vorr_u32( vget_low_u32( xdf ), vget_high_u32( xdf ) );
      if( vget_lane_u32( xdf_reduced, 0 ) == 0 && vget_lane_u32( xdf_reduced, 1 ) == 0 )
      {
        iScanPos -= iScanPosinCG + 1;
        continue;
      }
      else
      {
        break;
      }
    }
  }

  const int qBits8 = iQBits - 8;
  piQCoef.memset( 0 );

  lastScanPos = iScanPos;

  if( is4x4sbb && ( iScanPos & 15 ) == 15 )
  {
    int32x4_t vNull = vdupq_n_s32( 0 );
    int32x4_t vQuantCoeff = vdupq_n_s32( defaultQuantisationCoefficient );
    int64x2_t vAdd = vdupq_n_s64( iAdd );
    int32x4_t vMin = vdupq_n_s32( entropyCodingMinimum );
    int32x4_t vMax = vdupq_n_s32( entropyCodingMaximum );
    int32x4_t vAbsSum = vNull;

    for( subSetId = iScanPos >> log2CGSize; subSetId >= 0; subSetId-- )
    {
      int uiBlockPos = cctx.blockPos( subSetId << log2CGSize );

      for( int line = 0; line < 4; line++, uiBlockPos += uiWidth )
      {
        int32x4_t vLevel = vld1q_s32( &piCoef.buf[uiBlockPos] );
        uint32x4_t vSign = vcgtq_s32( vNull, vLevel );
        vLevel = vabsq_s32( vLevel );

        // Multiply and add
        int64x2_t vdeltaU0 = vmull_s32( vget_low_s32( vLevel ), vget_low_s32( vQuantCoeff ) );
        int64x2_t vdeltaU1 = vmull_s32( vget_high_s32( vLevel ), vget_high_s32( vQuantCoeff ) );

        int64x2_t vTmpLevel_0 = vaddq_s64( vdeltaU0, vAdd );
        int64x2_t vTmpLevel_1 = vaddq_s64( vdeltaU1, vAdd );

        // Shift right
        vTmpLevel_0 = vshlq_s64( vTmpLevel_0, vdupq_n_s64( -iQBits ) );
        vTmpLevel_1 = vshlq_s64( vTmpLevel_1, vdupq_n_s64( -iQBits ) );

        if( signHiding )
        {
          int64x2_t vBS0 = vshlq_s64( vTmpLevel_0, vdupq_n_s64( iQBits ) );
          int64x2_t vBS1 = vshlq_s64( vTmpLevel_1, vdupq_n_s64( iQBits ) );

          vdeltaU0 = vsubq_s64( vdeltaU0, vBS0 );
          vdeltaU1 = vsubq_s64( vdeltaU1, vBS1 );

          vdeltaU0 = vshlq_s64( vdeltaU0, vdupq_n_s64( -qBits8 ) );
          vdeltaU1 = vshlq_s64( vdeltaU1, vdupq_n_s64( -qBits8 ) );

          // Store deltaU
          int32x2_t vdeltaU_lo = vmovn_s64( vdeltaU0 );
          int32x2_t vdeltaU_hi = vmovn_s64( vdeltaU1 );
          int32x4_t vdeltaU_combined = vcombine_s32( vdeltaU_lo, vdeltaU_hi );
          vst1q_s32( &deltaU[uiBlockPos], vdeltaU_combined );
        }

        // Extract magnitudes
        int32x2_t vquantMag0 = vmovn_s64( vTmpLevel_0 );
        int32x2_t vquantMag1 = vmovn_s64( vTmpLevel_1 );
        int32x4_t vTmpLevel_combined = vcombine_s32( vquantMag0, vquantMag1 );

        vAbsSum = vaddq_s32( vAbsSum, vTmpLevel_combined );

        // Apply sign
        int32x4_t vTmpLevel_1_signed = vandq_s32( vTmpLevel_combined, vreinterpretq_s32_u32( vSign ) );
        int32x4_t vTmpLevel_0_unsigned = vbicq_s32( vTmpLevel_combined, vreinterpretq_s32_u32( vSign ) );
        vTmpLevel_combined = vsubq_s32( vTmpLevel_0_unsigned, vTmpLevel_1_signed );

        // Clip
        vTmpLevel_combined = vminq_s32( vMax, vmaxq_s32( vMin, vTmpLevel_combined ) );

        // Pack to int16
        int16x4_t vTmpLevel_16 = vmovn_s32( vTmpLevel_combined );
        vst1_s16( &piQCoef.buf[uiBlockPos], vTmpLevel_16 );
      }
    }

    // Horizontal add for absSum
    int32x2_t vAbsSum_reduced = vadd_s32( vget_low_s32( vAbsSum ), vget_high_s32( vAbsSum ) );
    vAbsSum_reduced = vpadd_s32( vAbsSum_reduced, vAbsSum_reduced );
    uiAbsSum += vget_lane_s32( vAbsSum_reduced, 0 );
  }
  else
  {
    for( int currPos = 0; currPos <= iScanPos; currPos++ )
    {
      const int uiBlockPos = cctx.blockPos( currPos );
      const TCoeff iLevel = piCoef.buf[uiBlockPos];
      const TCoeff iSign = ( iLevel < 0 ? -1 : 1 );
      const int64_t tmpLevel = ( int64_t )std::abs( iLevel ) * defaultQuantisationCoefficient;
      const TCoeff quantisedMagnitude = TCoeff( ( tmpLevel + iAdd ) >> iQBits );

      if( signHiding )
      {
        deltaU[uiBlockPos] = ( TCoeff )( ( tmpLevel - ( ( int64_t )quantisedMagnitude << iQBits ) ) >> qBits8 );
      }

      uiAbsSum += quantisedMagnitude;
      const TCoeff quantisedCoefficient = quantisedMagnitude * iSign;
      piQCoef.buf[uiBlockPos] = Clip3<TCoeff>( entropyCodingMinimum, entropyCodingMaximum, quantisedCoefficient );
    }
  }
}

// NeedRdoq - NEON implementation
template<ARM_VEXT vext>
static bool NeedRdoqSIMD( const TCoeff* pCoeff, size_t numCoeff, int quantCoeff, int64_t offset, int shift )
{
  if( ( numCoeff & 3 ) == 0 )
  {
    int32x4_t xqnt = vdupq_n_s32( quantCoeff );
    int64x2_t xoff = vdupq_n_s64( offset );

    for( int uiBlockPos = 0; uiBlockPos < numCoeff; uiBlockPos += 4 )
    {
      int32x4_t xcff = vld1q_s32( &pCoeff[uiBlockPos] );
      xcff = vabsq_s32( xcff );

      int64x2_t xlvl1 = vmull_s32( vget_low_s32( xcff ), vget_low_s32( xqnt ) );
      int64x2_t xlvl2 = vmull_s32( vget_high_s32( xcff ), vget_high_s32( xqnt ) );

      xlvl1 = vaddq_s64( xlvl1, xoff );
      xlvl2 = vaddq_s64( xlvl2, xoff );

      xlvl1 = vshlq_s64( xlvl1, vdupq_n_s64( -shift ) );
      xlvl2 = vshlq_s64( xlvl2, vdupq_n_s64( -shift ) );

      int64x2_t xany = vorrq_s64( xlvl1, xlvl2 );

      // Check if any is non-zero
      int64x2_t xany_reduced = vpaddq_s64( xany, xany );
      if( vgetq_lane_s64( xany_reduced, 0 ) != 0 )
      {
        return true;
      }
    }
    return false;
  }
  else
  {
    for( int uiBlockPos = 0; uiBlockPos < numCoeff; uiBlockPos++ )
    {
      const TCoeff iLevel = pCoeff[uiBlockPos];
      const int64_t tmpLevel = ( int64_t )std::abs( iLevel ) * quantCoeff;
      const TCoeff quantisedMagnitude = TCoeff( ( tmpLevel + offset ) >> shift );

      if( quantisedMagnitude != 0 )
      {
        return true;
      }
    }
    return false;
  }
}

template<ARM_VEXT vext>
void Quant::_initQuantARM()
{
  xDeQuant = DeQuantCoreSIMD<vext>;
  xQuant = QuantCoreSIMD<vext>;
  xNeedRdoq = NeedRdoqSIMD<vext>;
}

template void Quant::_initQuantARM<NEON>();

} // namespace vvenc

#endif // TARGET_SIMD_ARM && ENABLE_SIMD_OPT_QUANT
