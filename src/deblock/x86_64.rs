//! H.264 §8.7.2.3. Two groups of eight lines, each covering two bS values.

use super::{Sample, tc0_from};
use core::arch::x86_64::*;

#[inline]
fn load<S: Sample>(row: &[S]) -> __m128i {
    let row = &row[..8];
    let words: [u16; 8] = std::array::from_fn(|i| row[i].get() as u16);
    // SAFETY: both types are 128 bits with no invalid bit patterns.
    unsafe { core::mem::transmute(words) }
}

#[inline]
fn store<S: Sample>(row: &mut [S], lanes: __m128i) {
    // SAFETY: the inverse of load; no reference cast or alignment constraint.
    let words: [u16; 8] = unsafe { core::mem::transmute(lanes) };
    for (s, v) in row[..8].iter_mut().zip(words) {
        *s = S::put(i32::from(v));
    }
}

#[inline]
#[target_feature(enable = "sse2")]
fn transpose([a, b, c, d, e, f, g, h]: [__m128i; 8]) -> [__m128i; 8] {
    let quad = |x, y| [_mm_unpacklo_epi32(x, y), _mm_unpackhi_epi32(x, y)];
    let [ab0, ab1] = quad(_mm_unpacklo_epi16(a, b), _mm_unpacklo_epi16(c, d));
    let [ab2, ab3] = quad(_mm_unpackhi_epi16(a, b), _mm_unpackhi_epi16(c, d));
    let [ef0, ef1] = quad(_mm_unpacklo_epi16(e, f), _mm_unpacklo_epi16(g, h));
    let [ef2, ef3] = quad(_mm_unpackhi_epi16(e, f), _mm_unpackhi_epi16(g, h));
    [
        _mm_unpacklo_epi64(ab0, ef0),
        _mm_unpackhi_epi64(ab0, ef0),
        _mm_unpacklo_epi64(ab1, ef1),
        _mm_unpackhi_epi64(ab1, ef1),
        _mm_unpacklo_epi64(ab2, ef2),
        _mm_unpackhi_epi64(ab2, ef2),
        _mm_unpacklo_epi64(ab3, ef3),
        _mm_unpackhi_epi64(ab3, ef3),
    ]
}

/// `false` leaves the entire edge untouched for the general filter.
#[inline]
pub(crate) fn normal<S: Sample>(
    samples: &mut [S],
    q0: usize,
    stride: usize,
    horizontal: bool,
    bs: [i32; 4],
    thresholds: (i32, i32, i32),
    depth: u32,
) -> bool {
    if depth > 12 || bs.iter().any(|&b| b >= 4) {
        return false;
    }
    // SAFETY: this module is compiled only with SSE2 enabled.
    unsafe { filter(samples, q0, stride, horizontal, bs, thresholds, depth) }
}

#[inline]
#[target_feature(enable = "sse2")]
fn filter<S: Sample>(
    samples: &mut [S],
    q0: usize,
    stride: usize,
    horizontal: bool,
    bs: [i32; 4],
    (alpha, beta, index): (i32, i32, i32),
    depth: u32,
) -> bool {
    let zero = _mm_setzero_si128();
    let top = _mm_set1_epi16((1 << depth) - 1);
    let row = |half, i| {
        if horizontal {
            q0 + half * 8 + i * stride - 4 * stride
        } else {
            q0 + (half * 8 + i) * stride - 4
        }
    };
    // Read both halves before writing either: if a malformed sample
    // exceeds its coded depth the scalar path still needs the original.
    let input: [[__m128i; 8]; 2] = std::array::from_fn(|half| {
        std::array::from_fn(|i| {
            if horizontal && (i == 0 || i == 7) {
                zero
            } else {
                load(&samples[row(half, i)..])
            }
        })
    });
    if core::mem::size_of::<S>() > 1 {
        let mut bits = zero;
        for &v in input.iter().flatten() {
            bits = _mm_or_si128(bits, v);
        }
        if _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_andnot_si128(top, bits), zero)) != 0xffff {
            return false;
        }
    }
    let alpha = _mm_set1_epi16(alpha as i16);
    let beta = _mm_set1_epi16(beta as i16);
    let close = |a, b, limit| {
        _mm_cmpgt_epi16(
            limit,
            _mm_max_epi16(_mm_sub_epi16(a, b), _mm_sub_epi16(b, a)),
        )
    };
    let clip = |v, t| _mm_min_epi16(t, _mm_max_epi16(_mm_sub_epi16(zero, t), v));
    let pixel = |v| _mm_min_epi16(top, _mm_max_epi16(zero, v));
    let pair =
        |a: i32, b: i32| _mm_unpacklo_epi64(_mm_set1_epi16(a as i16), _mm_set1_epi16(b as i16));
    for (half, group) in input.into_iter().enumerate() {
        let (a, b) = (bs[half * 2], bs[half * 2 + 1]);
        if a | b == 0 {
            continue;
        }
        let [p3, p2, p1, p, q, q1, q2, q3] = if horizontal { group } else { transpose(group) };
        let on = _mm_and_si128(
            _mm_and_si128(_mm_cmpgt_epi16(pair(a, b), zero), close(p, q, alpha)),
            _mm_and_si128(close(p1, p, beta), close(q1, q, beta)),
        );
        if _mm_movemask_epi8(on) == 0 {
            continue;
        }
        let tc0 = pair(
            tc0_from(a as u8, index, depth),
            tc0_from(b as u8, index, depth),
        );
        let ap = close(p2, p, beta);
        let aq = close(q2, q, beta);
        // True comparisons are -1. A disabled line gets zero clipping
        // range on both updates. 5 * 4095 + 4 fits a signed word.
        let tc = _mm_and_si128(on, _mm_sub_epi16(_mm_sub_epi16(tc0, ap), aq));
        let delta = _mm_add_epi16(
            _mm_slli_epi16::<2>(_mm_sub_epi16(q, p)),
            _mm_sub_epi16(p1, q1),
        );
        let delta = clip(
            _mm_srai_epi16::<3>(_mm_add_epi16(delta, _mm_set1_epi16(4))),
            tc,
        );
        let avg = _mm_avg_epu16(p, q);
        let outer = |x1, x2, near| {
            let d = _mm_sub_epi16(_mm_srli_epi16::<1>(_mm_add_epi16(x2, avg)), x1);
            _mm_add_epi16(x1, clip(d, _mm_and_si128(_mm_and_si128(on, near), tc0)))
        };
        let out = [
            p3,
            p2,
            outer(p1, p2, ap),
            pixel(_mm_add_epi16(p, delta)),
            pixel(_mm_sub_epi16(q, delta)),
            outer(q1, q2, aq),
            q2,
            q3,
        ];
        if horizontal {
            for i in 2..6 {
                store(&mut samples[row(half, i)..], out[i]);
            }
        } else {
            for (i, v) in transpose(out).into_iter().enumerate() {
                store(&mut samples[row(half, i)..], v);
            }
        }
    }
    true
}
