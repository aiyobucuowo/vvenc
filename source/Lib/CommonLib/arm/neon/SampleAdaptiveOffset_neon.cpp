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
 * \file     SampleAdaptiveOffset_neon.cpp
 * \brief    sample adaptive offset NEON implementation for AArch64
 */

#include "CommonDefARM.h"
#include "CommonLib/SampleAdaptiveOffset.h"
#include "CommonLib/CommonDef.h"

#if defined( TARGET_SIMD_ARM ) && ENABLE_SIMD_OPT_SAO

#include <arm_neon.h>

namespace vvenc {

#define SAO_NUM_OFFSETS                     4
#define SAO_EO_NUM_CATEGORIES               (SAO_NUM_OFFSETS + 1)

// Helper: compute sign of int16x8_t values (-1, 0, or 1)
static inline int16x8_t sign_s16x8( int16x8_t val )
{
  int16x8_t zero = vdupq_n_s16( 0 );
  int16x8_t one = vdupq_n_s16( 1 );
  int16x8_t minus_one = vdupq_n_s16( -1 );
  
  uint16x8_t gt = vcgtq_s16( val, zero );
  uint16x8_t lt = vcltq_s16( val, zero );
  
  int16x8_t result = vbslq_s16( gt, one, zero );
  result = vbslq_s16( lt, minus_one, result );
  
  return result;
}

// Helper: table lookup for 8-bit indices into 16-bit offset table
// Input: indices in range [0, 15], output: corresponding int16_t values
static inline int16x8_t table_lookup_s16x8( int16x8_t indices, const int8_t* table )
{
  // Convert int16 indices to int8 for table lookup
  int8x8_t idx_lo = vmovn_s16( indices );
  
  // Load table (16 bytes = 8 int16_t values)
  int8x8x2_t tbl;
  tbl.val[0] = vld1_s8( table );
  tbl.val[1] = vld1_s8( table + 8 );
  
  // Table lookup
  int8x8_t result = vtbl2_s8( tbl, idx_lo );
  
  // Sign extend to int16
  return vmovl_s8( result );
}

// SAO_TYPE_EO_0: Horizontal edge offset
static void offsetBlock_EO_0_neon( const int channelBitDepth, const ClpRng& clpRng, int* offset,
                                    const Pel* srcBlk, Pel* resBlk, ptrdiff_t srcStride, ptrdiff_t resStride,
                                    int width, int height, uint8_t availMask )
{
  if( !( availMask & LeftAvail ) || !( availMask & RightAvail ) )
  {
    // Fall back to scalar for boundary cases
    offset += 2;
    int startX = availMask & LeftAvail ? 0 : 1;
    int endX = availMask & RightAvail ? width : ( width - 1 );
    
    for( int y = 0; y < height; y++ )
    {
      int8_t signLeft = (int8_t)sgn( srcBlk[startX] - srcBlk[startX - 1] );
      for( int x = startX; x < endX; x++ )
      {
        int8_t signRight = (int8_t)sgn( srcBlk[x] - srcBlk[x + 1] );
        int edgeType = signRight + signLeft;
        signLeft = -signRight;
        resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
      }
      srcBlk += srcStride;
      resBlk += resStride;
    }
    return;
  }
  
  // NEON optimized path
  int8_t p_eo_offsets[16] = { 0 };
  for( int i = 0; i < SAO_EO_NUM_CATEGORIES; i++ )
  {
    p_eo_offsets[i] = offset[i];
  }
  
  int16x8_t vbaseoffset = vdupq_n_s16( 2 );
  int16x8_t vibdimax = vdupq_n_s16( ( 1 << channelBitDepth ) - 1 );
  int16x8_t vzero = vdupq_n_s16( 0 );
  
  for( int y = 0; y < height; y++ )
  {
    int x = 0;
    for( ; x + 8 <= width; x += 8 )
    {
      int16x8_t vsrca = vld1q_s16( &srcBlk[x] );
      int16x8_t vsrcal = vld1q_s16( &srcBlk[x - 1] );
      int16x8_t vsrcar = vld1q_s16( &srcBlk[x + 1] );
      
      int16x8_t vdiff_l = vsubq_s16( vsrca, vsrcal );
      int16x8_t vdiff_r = vsubq_s16( vsrca, vsrcar );
      
      int16x8_t vsignl = sign_s16x8( vdiff_l );
      int16x8_t vsignr = sign_s16x8( vdiff_r );
      
      int16x8_t vsign = vaddq_s16( vaddq_s16( vsignl, vsignr ), vbaseoffset );
      
      int16x8_t veoffsets = table_lookup_s16x8( vsign, p_eo_offsets );
      
      int16x8_t vresult = vaddq_s16( vsrca, veoffsets );
      vresult = vminq_s16( vmaxq_s16( vresult, vzero ), vibdimax );
      
      vst1q_s16( &resBlk[x], vresult );
    }
    
    // Handle remaining pixels
    for( ; x < width; x++ )
    {
      int8_t signLeft = (int8_t)sgn( srcBlk[x] - srcBlk[x - 1] );
      int8_t signRight = (int8_t)sgn( srcBlk[x] - srcBlk[x + 1] );
      int edgeType = signRight + signLeft + 2;
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
    }
    
    srcBlk += srcStride;
    resBlk += resStride;
  }
}

// SAO_TYPE_EO_90: Vertical edge offset
static void offsetBlock_EO_90_neon( const int channelBitDepth, const ClpRng& clpRng, int* offset,
                                     const Pel* srcBlk, Pel* resBlk, ptrdiff_t srcStride, ptrdiff_t resStride,
                                     int width, int height, uint8_t availMask )
{
  int8_t p_eo_offsets[16] = { 0 };
  for( int i = 0; i < SAO_EO_NUM_CATEGORIES; i++ )
  {
    p_eo_offsets[i] = offset[i];
  }
  
  const Pel* srcLineAbove = srcBlk - srcStride;
  const Pel* srcLineBelow = srcBlk + srcStride;
  
  int startY = 0;
  if( !( availMask & AboveAvail ) )
  {
    startY = 1;
    srcLineAbove = srcBlk;
    srcBlk += srcStride;
    resBlk += resStride;
    srcLineBelow = srcBlk + srcStride;
  }
  
  int endY = height;
  if( !( availMask & BelowAvail ) )
  {
    endY = height - 1;
  }
  
  int16x8_t vbaseoffset = vdupq_n_s16( 2 );
  int16x8_t vibdimax = vdupq_n_s16( ( 1 << channelBitDepth ) - 1 );
  int16x8_t vzero = vdupq_n_s16( 0 );
  
  for( int y = startY; y < endY; y++ )
  {
    int x = 0;
    for( ; x + 8 <= width; x += 8 )
    {
      int16x8_t vsrca = vld1q_s16( &srcBlk[x] );
      int16x8_t vsrcat = vld1q_s16( &srcLineAbove[x] );
      int16x8_t vsrcab = vld1q_s16( &srcLineBelow[x] );
      
      int16x8_t vdiff_t = vsubq_s16( vsrca, vsrcat );
      int16x8_t vdiff_b = vsubq_s16( vsrca, vsrcab );
      
      int16x8_t vsignt = sign_s16x8( vdiff_t );
      int16x8_t vsignb = sign_s16x8( vdiff_b );
      
      int16x8_t vsign = vaddq_s16( vaddq_s16( vsignt, vsignb ), vbaseoffset );
      
      int16x8_t veoffsets = table_lookup_s16x8( vsign, p_eo_offsets );
      
      int16x8_t vresult = vaddq_s16( vsrca, veoffsets );
      vresult = vminq_s16( vmaxq_s16( vresult, vzero ), vibdimax );
      
      vst1q_s16( &resBlk[x], vresult );
    }
    
    // Handle remaining pixels
    for( ; x < width; x++ )
    {
      int8_t signTop = (int8_t)sgn( srcBlk[x] - srcLineAbove[x] );
      int8_t signBottom = (int8_t)sgn( srcBlk[x] - srcLineBelow[x] );
      int edgeType = signTop + signBottom + 2;
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
    }
    
    srcBlk += srcStride;
    srcLineBelow += srcStride;
    srcLineAbove += srcStride;
    resBlk += resStride;
  }
}

// SAO_TYPE_EO_135: Diagonal 135° edge offset
static void offsetBlock_EO_135_neon( const int channelBitDepth, const ClpRng& clpRng, int* offset,
                                      const Pel* srcBlk, Pel* resBlk, ptrdiff_t srcStride, ptrdiff_t resStride,
                                      int width, int height, uint8_t availMask,
                                      std::vector<int8_t>& signLineBuf1, std::vector<int8_t>& signLineBuf2 )
{
  if( ( LeftAvail | RightAvail | AboveLeftAvail | BelowRightAvail ) != 
      (int)( availMask & ( LeftAvail | RightAvail | AboveLeftAvail | BelowRightAvail ) ) )
  {
    // Fall back to scalar for boundary cases
    offset += 2;
    int8_t *signUpLine, *signDownLine, *signTmpLine;
    
    signUpLine = &signLineBuf1[0];
    signDownLine = &signLineBuf2[0];
    
    int startX = availMask & LeftAvail ? 0 : 1;
    int endX = availMask & RightAvail ? width : ( width - 1 );
    
    const Pel* srcLineBelow = srcBlk + srcStride;
    for( int x = startX; x < endX + 1; x++ )
    {
      signUpLine[x] = (int8_t)sgn( srcLineBelow[x] - srcBlk[x - 1] );
    }
    
    const Pel* srcLineAbove = srcBlk - srcStride;
    int firstLineStartX = availMask & AboveLeftAvail ? 0 : 1;
    int firstLineEndX = availMask & AboveAvail ? endX : 1;
    for( int x = firstLineStartX; x < firstLineEndX; x++ )
    {
      int edgeType = sgn( srcBlk[x] - srcLineAbove[x - 1] ) - signUpLine[x + 1];
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
    }
    srcBlk += srcStride;
    resBlk += resStride;
    
    for( int y = 1; y < height - 1; y++ )
    {
      srcLineBelow = srcBlk + srcStride;
      
      for( int x = startX; x < endX; x++ )
      {
        int8_t signDown = (int8_t)sgn( srcBlk[x] - srcLineBelow[x + 1] );
        int edgeType = signDown + signUpLine[x];
        resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
        signDownLine[x + 1] = -signDown;
      }
      signDownLine[startX] = (int8_t)sgn( srcLineBelow[startX] - srcBlk[startX - 1] );
      
      signTmpLine = signUpLine;
      signUpLine = signDownLine;
      signDownLine = signTmpLine;
      
      srcBlk += srcStride;
      resBlk += resStride;
    }
    
    srcLineBelow = srcBlk + srcStride;
    int lastLineStartX = availMask & BelowAvail ? startX : ( width - 1 );
    int lastLineEndX = availMask & BelowRightAvail ? width : ( width - 1 );
    for( int x = lastLineStartX; x < lastLineEndX; x++ )
    {
      int edgeType = sgn( srcBlk[x] - srcLineBelow[x + 1] ) + signUpLine[x];
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
    }
    return;
  }
  
  // NEON optimized path
  int8_t p_eo_offsets[16] = { 0 };
  for( int i = 0; i < SAO_EO_NUM_CATEGORIES; i++ )
  {
    p_eo_offsets[i] = offset[i];
  }
  
  const Pel* srcLineAbove = srcBlk - srcStride;
  const Pel* srcLineBelow = srcBlk + srcStride;
  
  int startY = 0;
  if( !( availMask & AboveAvail ) )
  {
    startY = 1;
    srcLineAbove = srcBlk;
    srcBlk += srcStride;
    resBlk += resStride;
    srcLineBelow = srcBlk + srcStride;
  }
  
  int endY = height;
  if( !( availMask & BelowAvail ) )
  {
    endY = height - 1;
  }
  
  int16x8_t vbaseoffset = vdupq_n_s16( 2 );
  int16x8_t vibdimax = vdupq_n_s16( ( 1 << channelBitDepth ) - 1 );
  int16x8_t vzero = vdupq_n_s16( 0 );
  
  for( int y = startY; y < endY; y++ )
  {
    int x = 0;
    for( ; x + 8 <= width; x += 8 )
    {
      int16x8_t vsrca = vld1q_s16( &srcBlk[x] );
      int16x8_t vsrcat = vld1q_s16( &srcLineAbove[x - 1] );
      int16x8_t vsrcab = vld1q_s16( &srcLineBelow[x + 1] );
      
      int16x8_t vdiff_t = vsubq_s16( vsrca, vsrcat );
      int16x8_t vdiff_b = vsubq_s16( vsrca, vsrcab );
      
      int16x8_t vsignt = sign_s16x8( vdiff_t );
      int16x8_t vsignb = sign_s16x8( vdiff_b );
      
      int16x8_t vsign = vaddq_s16( vaddq_s16( vsignt, vsignb ), vbaseoffset );
      
      int16x8_t veoffsets = table_lookup_s16x8( vsign, p_eo_offsets );
      
      int16x8_t vresult = vaddq_s16( vsrca, veoffsets );
      vresult = vminq_s16( vmaxq_s16( vresult, vzero ), vibdimax );
      
      vst1q_s16( &resBlk[x], vresult );
    }
    
    // Handle remaining pixels
    for( ; x < width; x++ )
    {
      int8_t signTop = (int8_t)sgn( srcBlk[x] - srcLineAbove[x - 1] );
      int8_t signBottom = (int8_t)sgn( srcBlk[x] - srcLineBelow[x + 1] );
      int edgeType = signTop + signBottom + 2;
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
    }
    
    srcBlk += srcStride;
    srcLineBelow += srcStride;
    srcLineAbove += srcStride;
    resBlk += resStride;
  }
}

// SAO_TYPE_EO_45: Diagonal 45° edge offset
static void offsetBlock_EO_45_neon( const int channelBitDepth, const ClpRng& clpRng, int* offset,
                                     const Pel* srcBlk, Pel* resBlk, ptrdiff_t srcStride, ptrdiff_t resStride,
                                     int width, int height, uint8_t availMask,
                                     std::vector<int8_t>& signLineBuf1 )
{
  if( ( LeftAvail | RightAvail | AboveRightAvail | BelowLeftAvail ) != 
      (int)( availMask & ( LeftAvail | RightAvail | AboveRightAvail | BelowLeftAvail ) ) )
  {
    // Fall back to scalar for boundary cases
    offset += 2;
    int8_t* signUpLine = &signLineBuf1[1];
    
    int startX = availMask & LeftAvail ? 0 : 1;
    int endX = availMask & RightAvail ? width : ( width - 1 );
    
    const Pel* srcLineBelow = srcBlk + srcStride;
    for( int x = startX - 1; x < endX; x++ )
    {
      signUpLine[x] = (int8_t)sgn( srcLineBelow[x] - srcBlk[x + 1] );
    }
    
    const Pel* srcLineAbove = srcBlk - srcStride;
    int firstLineStartX = availMask & AboveAvail ? startX : ( width - 1 );
    int firstLineEndX = availMask & AboveRightAvail ? width : ( width - 1 );
    for( int x = firstLineStartX; x < firstLineEndX; x++ )
    {
      int edgeType = sgn( srcBlk[x] - srcLineAbove[x + 1] ) - signUpLine[x - 1];
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
    }
    srcBlk += srcStride;
    resBlk += resStride;
    
    for( int y = 1; y < height - 1; y++ )
    {
      srcLineBelow = srcBlk + srcStride;
      
      for( int x = startX; x < endX; x++ )
      {
        int8_t signDown = (int8_t)sgn( srcBlk[x] - srcLineBelow[x - 1] );
        int edgeType = signDown + signUpLine[x];
        resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
        signUpLine[x - 1] = -signDown;
      }
      signUpLine[endX - 1] = (int8_t)sgn( srcLineBelow[endX - 1] - srcBlk[endX] );
      srcBlk += srcStride;
      resBlk += resStride;
    }
    
    srcLineBelow = srcBlk + srcStride;
    int lastLineStartX = availMask & BelowLeftAvail ? 0 : 1;
    int lastLineEndX = availMask & BelowAvail ? endX : 1;
    for( int x = lastLineStartX; x < lastLineEndX; x++ )
    {
      int edgeType = sgn( srcBlk[x] - srcLineBelow[x - 1] ) + signUpLine[x];
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
    }
    return;
  }
  
  // NEON optimized path
  int8_t p_eo_offsets[16] = { 0 };
  for( int i = 0; i < SAO_EO_NUM_CATEGORIES; i++ )
  {
    p_eo_offsets[i] = offset[i];
  }
  
  const Pel* srcLineAbove = srcBlk - srcStride;
  const Pel* srcLineBelow = srcBlk + srcStride;
  
  int startY = 0;
  if( !( availMask & AboveAvail ) )
  {
    startY = 1;
    srcLineAbove = srcBlk;
    srcBlk += srcStride;
    resBlk += resStride;
    srcLineBelow = srcBlk + srcStride;
  }
  
  int endY = height;
  if( !( availMask & BelowAvail ) )
  {
    endY = height - 1;
  }
  
  int16x8_t vbaseoffset = vdupq_n_s16( 2 );
  int16x8_t vibdimax = vdupq_n_s16( ( 1 << channelBitDepth ) - 1 );
  int16x8_t vzero = vdupq_n_s16( 0 );
  
  for( int y = startY; y < endY; y++ )
  {
    int x = 0;
    for( ; x + 8 <= width; x += 8 )
    {
      int16x8_t vsrca = vld1q_s16( &srcBlk[x] );
      int16x8_t vsrcat = vld1q_s16( &srcLineAbove[x + 1] );
      int16x8_t vsrcab = vld1q_s16( &srcLineBelow[x - 1] );
      
      int16x8_t vdiff_t = vsubq_s16( vsrca, vsrcat );
      int16x8_t vdiff_b = vsubq_s16( vsrca, vsrcab );
      
      int16x8_t vsignt = sign_s16x8( vdiff_t );
      int16x8_t vsignb = sign_s16x8( vdiff_b );
      
      int16x8_t vsign = vaddq_s16( vaddq_s16( vsignt, vsignb ), vbaseoffset );
      
      int16x8_t veoffsets = table_lookup_s16x8( vsign, p_eo_offsets );
      
      int16x8_t vresult = vaddq_s16( vsrca, veoffsets );
      vresult = vminq_s16( vmaxq_s16( vresult, vzero ), vibdimax );
      
      vst1q_s16( &resBlk[x], vresult );
    }
    
    // Handle remaining pixels
    for( ; x < width; x++ )
    {
      int8_t signTop = (int8_t)sgn( srcBlk[x] - srcLineAbove[x + 1] );
      int8_t signBottom = (int8_t)sgn( srcBlk[x] - srcLineBelow[x - 1] );
      int edgeType = signTop + signBottom + 2;
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[edgeType], clpRng );
    }
    
    srcBlk += srcStride;
    srcLineBelow += srcStride;
    srcLineAbove += srcStride;
    resBlk += resStride;
  }
}

// SAO_TYPE_BO: Band offset
static void offsetBlock_BO_neon( const int channelBitDepth, const ClpRng& clpRng, int* offset, int startIdx,
                                  const Pel* srcBlk, Pel* resBlk, ptrdiff_t srcStride, ptrdiff_t resStride,
                                  int width, int height )
{
  const int shiftBits = channelBitDepth - NUM_SAO_BO_CLASSES_LOG2;
  
  int8_t p_eo_offsets[16] = { 0 };
  for( int i = 0; i < 4; i++ )
  {
    p_eo_offsets[i] = offset[( startIdx + i ) % MAX_NUM_SAO_CLASSES];
  }
  
  int16x8_t vbaseoffset = vdupq_n_s16( startIdx - MAX_NUM_SAO_CLASSES );
  int16x8_t vibdimax = vdupq_n_s16( ( 1 << channelBitDepth ) - 1 );
  int16x8_t vzero = vdupq_n_s16( 0 );
  int16x8_t vfour = vdupq_n_s16( 4 );
  
  for( int y = 0; y < height; y++ )
  {
    int x = 0;
    for( ; x + 8 <= width; x += 8 )
    {
      int16x8_t vsrc = vld1q_s16( &srcBlk[x] );
      
      // Compute band index
      int16x8_t bands = vshrq_n_s16( vsrc, shiftBits );
      bands = vsubq_s16( bands, vbaseoffset );
      bands = vandq_s16( bands, vdupq_n_s16( MAX_NUM_SAO_CLASSES - 1 ) );
      
      // Create masks for valid bands [0, 4)
      uint16x8_t mask1 = vcgtq_s16( bands, vdupq_n_s16( -1 ) );
      uint16x8_t mask2 = vcltq_s16( bands, vfour );
      
      // Table lookup
      int16x8_t veoffsets = table_lookup_s16x8( bands, p_eo_offsets );
      
      // Apply masks
      veoffsets = vandq_s16( veoffsets, vreinterpretq_s16_u16( mask1 ) );
      veoffsets = vandq_s16( veoffsets, vreinterpretq_s16_u16( mask2 ) );
      
      int16x8_t vresult = vaddq_s16( vsrc, veoffsets );
      vresult = vminq_s16( vmaxq_s16( vresult, vzero ), vibdimax );
      
      vst1q_s16( &resBlk[x], vresult );
    }
    
    // Handle remaining pixels
    for( ; x < width; x++ )
    {
      resBlk[x] = ClipPel<int>( srcBlk[x] + offset[srcBlk[x] >> shiftBits], clpRng );
    }
    
    srcBlk += srcStride;
    resBlk += resStride;
  }
}

// Main dispatch function
static void offsetBlock_neon( const int channelBitDepth, const ClpRng& clpRng, int typeIdx, int* offset,
                               int startIdx, const Pel* srcBlk, Pel* resBlk, ptrdiff_t srcStride, ptrdiff_t resStride,
                               int width, int height, uint8_t availMask,
                               std::vector<int8_t>& signLineBuf1, std::vector<int8_t>& signLineBuf2 )
{
  switch( typeIdx )
  {
  case SAO_TYPE_EO_0:
    offsetBlock_EO_0_neon( channelBitDepth, clpRng, offset, srcBlk, resBlk, srcStride, resStride, width, height, availMask );
    break;
  case SAO_TYPE_EO_90:
    offsetBlock_EO_90_neon( channelBitDepth, clpRng, offset, srcBlk, resBlk, srcStride, resStride, width, height, availMask );
    break;
  case SAO_TYPE_EO_135:
    offsetBlock_EO_135_neon( channelBitDepth, clpRng, offset, srcBlk, resBlk, srcStride, resStride, width, height, availMask, signLineBuf1, signLineBuf2 );
    break;
  case SAO_TYPE_EO_45:
    offsetBlock_EO_45_neon( channelBitDepth, clpRng, offset, srcBlk, resBlk, srcStride, resStride, width, height, availMask, signLineBuf1 );
    break;
  case SAO_TYPE_BO:
    offsetBlock_BO_neon( channelBitDepth, clpRng, offset, startIdx, srcBlk, resBlk, srcStride, resStride, width, height );
    break;
  default:
    THROW( "Not a supported SAO types\n" );
  }
}

template<>
void SampleAdaptiveOffset::_initSampleAdaptiveOffsetARM<NEON>()
{
  offsetBlock = offsetBlock_neon;
}

} // namespace vvenc

#endif // TARGET_SIMD_ARM && ENABLE_SIMD_OPT_SAO
