// SIMD decoding of nibble groups into codec rows (AVX2, NEON): 32 documents advance through the ranks together, one byte lane each.
// Rows are identical to read_lookup_codes; only contiguous programs (codes filling the row in rank order) qualify.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TQ_FAST_ROWS_X86 1
#define TQ_FAST_ROWS_TARGET __attribute__((target("avx2")))
#elif defined(__aarch64__)
#include <arm_neon.h>
#define TQ_FAST_ROWS_NEON 1
#define TQ_FAST_ROWS_TARGET
#endif

namespace tq::tieredq_detail::fast_rows {
constexpr size_t decode_lanes=32;

#ifdef TQ_FAST_ROWS_X86
inline bool lane_decoding_supported() {
  static const bool supported=__builtin_cpu_supports("avx2");
  return supported;
}

using Bytes16=__m128i;
TQ_FAST_ROWS_TARGET inline Bytes16 load_bytes(const uint8_t* from) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(from)); }
TQ_FAST_ROWS_TARGET inline void store_bytes(uint8_t* to,Bytes16 v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(to),v); }
TQ_FAST_ROWS_TARGET inline Bytes16 zip_low(Bytes16 a,Bytes16 b) { return _mm_unpacklo_epi8(a,b); }
TQ_FAST_ROWS_TARGET inline Bytes16 zip_high(Bytes16 a,Bytes16 b) { return _mm_unpackhi_epi8(a,b); }
#elif defined(TQ_FAST_ROWS_NEON)
inline bool lane_decoding_supported() { return true; }
using Bytes16=uint8x16_t;
inline Bytes16 load_bytes(const uint8_t* from) { return vld1q_u8(from); }
inline void store_bytes(uint8_t* to,Bytes16 v) { vst1q_u8(to,v); }
inline Bytes16 zip_low(Bytes16 a,Bytes16 b) { return vzip1q_u8(a,b); }
inline Bytes16 zip_high(Bytes16 a,Bytes16 b) { return vzip2q_u8(a,b); }
#endif

#ifdef TQ_FAST_ROWS_TARGET
// Sixteen columns of sixteen documents -> sixteen rows of sixteen bytes.
TQ_FAST_ROWS_TARGET inline void transpose_bytes_16(const uint8_t* columns,size_t column_stride,Bytes16* rows) {
  constexpr size_t n=16;
  Bytes16 from[n],to[n];
  for (size_t i=0;i<n;++i) from[i]=load_bytes(columns+i*column_stride);
  // Each round interleaves column i with column i + 8; four rounds bring one document's sixteen bytes together.
  for (int round=0;round<4;++round) {
    for (size_t i=0;i<n/2;++i) {
      to[2*i]=zip_low(from[i],from[i+n/2]);
      to[2*i+1]=zip_high(from[i],from[i+n/2]);
    }
    std::copy_n(to,n,from);
  }
  std::copy_n(from,n,rows);
}

// Column-major bytes (columns x decode_lanes) -> `count` rows of `width` bytes; never writes past a row's width.
TQ_FAST_ROWS_TARGET inline void store_rows(const uint8_t* columns,size_t width,size_t count,uint8_t* rows,size_t stride) {
  constexpr size_t n=16;
  for (size_t column=0;column<width;column+=n) {
    const size_t bytes=std::min(n,width-column);
    for (size_t half=0;half<count;half+=n) {
      Bytes16 block[n];
      transpose_bytes_16(columns+column*decode_lanes+half,decode_lanes,block);
      for (size_t i=0;i<std::min(n,count-half);++i) {
        uint8_t* out=rows+(half+i)*stride+column;
        if (bytes==n) store_bytes(out,block[i]);
        else std::memcpy(out,&block[i],bytes);
      }
    }
  }
}

// Column-major scratch for one block of a program's rows; returns the bytes its codes fill.
template<class Program>
inline size_t prepare_columns(const Program& program,std::vector<uint8_t>& columns) {
  constexpr size_t byte_bits=8,transpose_width=16;
  size_t bits=0;
  for (const uint32_t width:program.width) bits+=width;
  const size_t width=(bits+byte_bits-1)/byte_bits;
  columns.resize((width+transpose_width-1)/transpose_width*transpose_width*decode_lanes);
  return width;
}
#endif

#ifdef TQ_FAST_ROWS_X86
// Byte lanes shift through 16-bit shifts whose bits from the neighbouring byte are masked away.
__attribute__((target("avx2"),always_inline)) inline __m256i shift_bytes_left(__m256i v,uint32_t by) {
  return _mm256_and_si256(_mm256_sll_epi16(v,_mm_cvtsi32_si128(int(by))),_mm256_set1_epi8(char(0xff<<by)));
}
__attribute__((target("avx2"),always_inline)) inline __m256i shift_bytes_right(__m256i v,uint32_t by) {
  return _mm256_and_si256(_mm256_srl_epi16(v,_mm_cvtsi32_si128(int(by))),_mm256_set1_epi8(char(0xff>>by)));
}

// gathered holds pair p of document i at [p * pair_stride + i], with decode_lanes readable documents.
// Program is LookupProgram; every table behind code_of has 16 readable entries.
template<class Program>
__attribute__((target("avx2"))) inline void read_lookup_code_lanes(const Program& program,const uint8_t* gathered,
    size_t pair_stride,size_t count,std::vector<uint8_t>& columns,uint8_t* rows,size_t stride) {
  constexpr uint32_t byte_bits=8;
  const size_t ranks=program.rank_end.size(),width=prepare_columns(program,columns);
  uint8_t* column=columns.data();
  __m256i pending=_mm256_setzero_si256(); uint32_t filled=0;
  for (size_t rank=0,source=0;rank<ranks;++rank) {
    __m256i part=_mm256_setzero_si256();
    for (const size_t end=program.rank_end[rank];source<end;++source) {
      const auto& s=program.sources[source];
      const auto pair=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gathered+s.pair*pair_stride));
      const auto field=_mm256_and_si256(_mm256_srl_epi16(pair,_mm_cvtsi32_si128(int(s.shift))),_mm256_set1_epi8(char(s.mask)));
      part=_mm256_or_si256(part,_mm256_sll_epi16(field,_mm_cvtsi32_si128(int(s.part_shift))));
    }
    const auto table=_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(program.code_of[rank])));
    const auto code=_mm256_shuffle_epi8(table,part);
    pending=_mm256_or_si256(pending,shift_bytes_left(code,filled));
    filled+=program.width[rank];
    if (filled<byte_bits) continue;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(column),pending);
    column+=decode_lanes; filled-=byte_bits;
    pending=filled ? shift_bytes_right(code,program.width[rank]-filled) : _mm256_setzero_si256();
  }
  if (filled) _mm256_storeu_si256(reinterpret_cast<__m256i*>(column),pending);
  store_rows(columns.data(),width,count,rows,stride);
}
#elif defined(TQ_FAST_ROWS_NEON)
template<class Program>
inline void read_lookup_code_lanes(const Program& program,const uint8_t* gathered,size_t pair_stride,size_t count,
                                   std::vector<uint8_t>& columns,uint8_t* rows,size_t stride) {
  constexpr uint32_t byte_bits=8;
  constexpr size_t lanes=16,halves=decode_lanes/lanes;
  const size_t ranks=program.rank_end.size(),width=prepare_columns(program,columns);
  uint8_t* column=columns.data();
  const auto shift=[](int by) { return vdupq_n_s8(int8_t(by)); };  // vshlq shifts right by negative counts
  uint8x16_t pending[halves]={vdupq_n_u8(0),vdupq_n_u8(0)}; uint32_t filled=0;
  for (size_t rank=0,source=0;rank<ranks;++rank) {
    uint8x16_t part[halves]={vdupq_n_u8(0),vdupq_n_u8(0)};
    for (const size_t end=program.rank_end[rank];source<end;++source) {
      const auto& s=program.sources[source];
      const auto field_shift=shift(-int(s.shift)),part_shift=shift(int(s.part_shift)); const auto mask=vdupq_n_u8(uint8_t(s.mask));
      for (size_t half=0;half<halves;++half) {
        const auto pair=vld1q_u8(gathered+s.pair*pair_stride+half*lanes);
        part[half]=vorrq_u8(part[half],vshlq_u8(vandq_u8(vshlq_u8(pair,field_shift),mask),part_shift));
      }
    }
    const auto table=vld1q_u8(program.code_of[rank]);
    const uint32_t before=filled;
    filled+=program.width[rank];
    const bool full=filled>=byte_bits;
    if (full) filled-=byte_bits;
    for (size_t half=0;half<halves;++half) {
      const auto code=vqtbl1q_u8(table,part[half]);
      pending[half]=vorrq_u8(pending[half],vshlq_u8(code,shift(int(before))));
      if (!full) continue;
      vst1q_u8(column+half*lanes,pending[half]);
      pending[half]=filled ? vshlq_u8(code,shift(int(filled)-int(program.width[rank]))) : vdupq_n_u8(0);
    }
    if (full) column+=decode_lanes;
  }
  if (filled) for (size_t half=0;half<halves;++half) vst1q_u8(column+half*lanes,pending[half]);
  store_rows(columns.data(),width,count,rows,stride);
}
#else
inline bool lane_decoding_supported() { return false; }
template<class Program>
inline void read_lookup_code_lanes(const Program&,const uint8_t*,size_t,size_t,std::vector<uint8_t>&,uint8_t*,size_t) {}
#endif
} // namespace tq::tieredq_detail::fast_rows
