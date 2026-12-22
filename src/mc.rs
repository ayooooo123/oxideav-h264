//! §8.4.2.2 — fractional-sample interpolation on a clipped sample
//! window.
//!
//! The motion-compensation kernels used by the reconstruction path.
//! Each kernel first gathers the integer samples a block can touch —
//! for luma, the block plus 2 samples before and 3 after on each
//! fractional axis (eqs. 8-239 / 8-240, Table 8-11), for chroma
//! up to two rows at a time from the `(w + 1)`x`(h + 1)` neighbourhood of
//! eqs. 8-262..8-269 — with the spec's `Clip3` coordinate clamping
//! applied while gathering. The filters (eqs. 8-241..8-261 and 8-270)
//! then run on the window without any further bounds handling, so the
//! result equals the per-sample clamped derivation for every block
//! position, including blocks reaching outside the picture.
//!
//! The source plane is read through [`PlaneSrc`], either one flat
//! row-major plane or a plane published as per-macroblock-row bands by
//! a picture still being decoded on another thread (frame threading);
//! both give the same samples.
//!
//! Clean-room: derived only from ITU-T Rec. H.264 (08/2024) §8.4.2.2.

use std::sync::OnceLock;

use crate::sample_plane::{Sample, Samples, SamplesRef};

/// Largest window a kernel gathers: a 16x16 luma block plus the
/// 6-tap filter margins (2 before, 3 after) in each direction.
const WIN: usize = 21;

/// A reference sample plane, addressed by row.
#[derive(Clone, Copy)]
pub(crate) enum PlaneSrc<'a> {
    /// A flat row-major plane: row `y` starts at `data[y * stride]`.
    /// A field of a frame is a flat plane with a doubled stride.
    Flat {
        data: SamplesRef<'a>,
        stride: usize,
        width: usize,
        height: usize,
    },
    /// A plane published in bands of `band_rows` rows (each band a
    /// tightly packed `band_rows * width` buffer). Every band a block
    /// reads must already be published.
    #[cfg_attr(not(test), allow(dead_code))]
    Banded {
        bands: &'a [OnceLock<Samples>],
        band_rows: usize,
        width: usize,
        height: usize,
    },
}

impl<'a> PlaneSrc<'a> {
    #[inline]
    pub(crate) fn width(&self) -> usize {
        match *self {
            PlaneSrc::Flat { width, .. } | PlaneSrc::Banded { width, .. } => width,
        }
    }

    #[inline]
    pub(crate) fn height(&self) -> usize {
        match *self {
            PlaneSrc::Flat { height, .. } | PlaneSrc::Banded { height, .. } => height,
        }
    }

    /// Called only after checking the complete interpolation footprint.
    #[inline(always)]
    fn row_at(self, x: usize, y: usize) -> SamplesRef<'a> {
        match self {
            PlaneSrc::Flat { data, stride, .. } => data.slice_from(y * stride + x),
            PlaneSrc::Banded { bands, band_rows, width, .. } => {
                let band = bands[y / band_rows].get().expect("unpublished reference band");
                band.as_ref().slice_from((y % band_rows) * width + x)
            }
        }
    }
}

/// Gather the `ww`x`wh` window whose top-left integer sample is
/// `(x0, y0)` into `out` (row stride `ostride`), clamping every
/// coordinate into the plane (eqs. 8-239 / 8-240, 8-262..8-269).
#[inline]
#[allow(clippy::too_many_arguments)]
fn gather(
    src: &PlaneSrc<'_>,
    x0: i32,
    y0: i32,
    ww: usize,
    wh: usize,
    out: &mut [i32],
    ostride: usize,
) {
    let width = src.width() as i32;
    let ymax = src.height() as i32 - 1;
    let inside_x = x0 >= 0 && x0 + ww as i32 <= width;
    match *src {
        PlaneSrc::Flat {
            data: SamplesRef::U8(d),
            stride,
            ..
        } => gather_flat(
            d, stride, x0, y0, ww, wh, width, ymax, inside_x, out, ostride,
        ),
        PlaneSrc::Flat {
            data: SamplesRef::U16(d),
            stride,
            ..
        } => gather_flat(
            d, stride, x0, y0, ww, wh, width, ymax, inside_x, out, ostride,
        ),
        PlaneSrc::Banded { bands, band_rows, .. } => {
            // Acquire once per contiguous band. The first and last bands
            // also supply the clamped rows outside the picture.
            let mut r = 0;
            while r < wh {
                let y = y0 + r as i32;
                let b = y.clamp(0, ymax) as usize / band_rows;
                let top = (b * band_rows) as i32;
                let last = (ymax - top).min(band_rows as i32 - 1);
                let local_y = y - top;
                let rows = if top + last == ymax {
                    wh - r
                } else {
                    (wh - r).min((last + 1 - local_y) as usize)
                };
                let data = bands[b].get().expect("reference band read before it was published");
                let dst = &mut out[r * ostride..];
                match data.as_ref() {
                    SamplesRef::U8(d) => gather_flat(
                        d, width as usize, x0, local_y, ww, rows, width, last, inside_x, dst, ostride,
                    ),
                    SamplesRef::U16(d) => gather_flat(
                        d, width as usize, x0, local_y, ww, rows, width, last, inside_x, dst, ostride,
                    ),
                }
                r += rows;
            }
        }
    }
}

/// [`gather`] from a flat plane (`d`, rows `stride` apart).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gather_flat<S: Sample>(
    d: &[S],
    stride: usize,
    x0: i32,
    y0: i32,
    ww: usize,
    wh: usize,
    width: i32,
    ymax: i32,
    inside_x: bool,
    out: &mut [i32],
    ostride: usize,
) {
    if inside_x && y0 >= 0 && y0 + wh as i32 - 1 <= ymax {
        let base = y0 as usize * stride + x0 as usize;
        // Rows of the block lengths the kernels use as fixed-size
        // widening copies (the row length dispatched once).
        #[inline(always)]
        fn rows<const N: usize, S: Sample>(
            d: &[S],
            base: usize,
            stride: usize,
            wh: usize,
            out: &mut [i32],
            ostride: usize,
        ) {
            for r in 0..wh {
                let src: &[S; N] = d[base + r * stride..][..N].try_into().expect("row");
                let dst: &mut [i32; N] = (&mut out[r * ostride..][..N]).try_into().expect("row");
                for (o, v) in dst.iter_mut().zip(src) {
                    *o = v.get();
                }
            }
        }
        match ww {
            2 => rows::<2, S>(d, base, stride, wh, out, ostride),
            4 => rows::<4, S>(d, base, stride, wh, out, ostride),
            8 => rows::<8, S>(d, base, stride, wh, out, ostride),
            9 => rows::<9, S>(d, base, stride, wh, out, ostride),
            13 => rows::<13, S>(d, base, stride, wh, out, ostride),
            16 => rows::<16, S>(d, base, stride, wh, out, ostride),
            17 => rows::<17, S>(d, base, stride, wh, out, ostride),
            21 => rows::<21, S>(d, base, stride, wh, out, ostride),
            _ => {
                for r in 0..wh {
                    copy_short(
                        &mut out[r * ostride..r * ostride + ww],
                        &d[base + r * stride..],
                    );
                }
            }
        }
        return;
    }
    for r in 0..wh {
        let y = (y0 + r as i32).clamp(0, ymax) as usize;
        let row = &d[y * stride..y * stride + width as usize];
        gather_row(
            row,
            x0,
            width,
            inside_x,
            &mut out[r * ostride..r * ostride + ww],
        );
    }
}

/// One row of [`gather`]: samples `x0..x0 + o.len()` of `row`, each
/// coordinate clamped into `0..width` when the run leaves the row.
#[inline(always)]
fn gather_row<S: Sample>(row: &[S], x0: i32, width: i32, inside_x: bool, o: &mut [i32]) {
    if inside_x {
        copy_short(o, &row[x0 as usize..x0 as usize + o.len()]);
    } else {
        for (c, slot) in o.iter_mut().enumerate() {
            *slot = row[(x0 + c as i32).clamp(0, width - 1) as usize].get();
        }
    }
}

/// Widen `src` into `dst` for the short rows of a block window.
/// The row lengths a kernel uses are dispatched to fixed-size copies,
/// which compile to a few loads and stores (a library `memcpy` call per
/// row costs more than the copy itself at these lengths).
#[inline(always)]
fn copy_short<S: Sample>(dst: &mut [i32], src: &[S]) {
    #[inline(always)]
    fn fixed<const N: usize, S: Sample>(dst: &mut [i32], src: &[S]) {
        let d: &mut [i32; N] = (&mut dst[..N]).try_into().expect("row length");
        let s: &[S; N] = (&src[..N]).try_into().expect("row length");
        for (d, s) in d.iter_mut().zip(s) {
            *d = s.get();
        }
    }
    match dst.len() {
        2 => fixed::<2, S>(dst, src),
        3 => fixed::<3, S>(dst, src),
        4 => fixed::<4, S>(dst, src),
        5 => fixed::<5, S>(dst, src),
        8 => fixed::<8, S>(dst, src),
        9 => fixed::<9, S>(dst, src),
        13 => fixed::<13, S>(dst, src),
        16 => fixed::<16, S>(dst, src),
        17 => fixed::<17, S>(dst, src),
        21 => fixed::<21, S>(dst, src),
        n => {
            for (d, s) in dst.iter_mut().zip(&src[..n]) {
                *d = s.get();
            }
        }
    }
}

#[inline(always)]
fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

#[inline(always)]
fn clip1(v: i32, max_v: i32) -> i32 {
    // (min / max rather than `clamp`: no bound-order check, so the
    // kernels vectorise.)
    v.max(0).min(max_v)
}

/// Filter an interior, single-axis partition directly from reference
/// storage. Only vertical filtering needs to retain rows between outputs.
fn luma_axis<const W: usize>(
    src: PlaneSrc<'_>,
    (x, y): (usize, usize),
    (xf, yf): (u8, u8),
    h: usize,
    max_v: i32,
    dst: &mut [i32],
    pitch: usize,
) {
    #[inline(always)]
    fn combine(sum: i32, g: i32, next: i32, phase: u8, max_v: i32) -> i32 {
        let half = clip1((sum + 16) >> 5, max_v);
        match phase {
            1 => (half + g + 1) >> 1,
            2 => half,
            _ => (half + next + 1) >> 1,
        }
    }
    #[inline(always)]
    fn horizontal<S: Sample, const W: usize>(r: &[S], d: &mut [i32], phase: u8, max_v: i32) {
        let r = &r[..W + 5];
        for i in 0..W {
            let g = r[i + 2].get();
            let next = r[i + 3].get();
            let sum = tap6(r[i].get(), r[i + 1].get(), g, next, r[i + 4].get(), r[i + 5].get());
            d[i] = combine(sum, g, next, phase, max_v);
        }
    }
    if yf == 0 {
        for j in 0..h {
            let d = &mut dst[j * pitch..j * pitch + W];
            match src.row_at(x, y + j) {
                SamplesRef::U8(r) => horizontal::<_, W>(r, d, xf, max_v),
                SamplesRef::U16(r) => horizontal::<_, W>(r, d, xf, max_v),
            }
        }
    } else {
        let load = |offset| -> [i32; W] {
            match src.row_at(x, y + offset) {
                SamplesRef::U8(r) => core::array::from_fn(|i| i32::from(r[i])),
                SamplesRef::U16(r) => core::array::from_fn(|i| i32::from(r[i])),
            }
        };
        let [mut a, mut b, mut c, mut d, mut e] = core::array::from_fn(load);
        for j in 0..h {
            let f = load(j + 5);
            let out = &mut dst[j * pitch..j * pitch + W];
            for i in 0..W {
                out[i] = combine(tap6(a[i], b[i], c[i], d[i], e[i], f[i]), c[i], d[i], yf, max_v);
            }
            (a, b, c, d, e) = (b, c, d, e, f);
        }
    }
}

/// Two fractional axes, with all six taps inside the picture. Keep five
/// source rows for the next line instead of expanding the full window and
/// building separate horizontal and vertical strips. R = W + 5.
fn luma_diagonal<const W: usize, const R: usize>(
    src: PlaneSrc<'_>,
    (x, y): (usize, usize),
    (xf, yf): (u8, u8),
    h: usize,
    max_v: i32,
    dst: &mut [i32],
    pitch: usize,
) {
    #[inline(always)]
    fn across(r: &[i32], i: usize) -> i32 {
        tap6(r[i], r[i + 1], r[i + 2], r[i + 3], r[i + 4], r[i + 5])
    }
    let load = |offset| -> [i32; R] {
        match src.row_at(x, y + offset) {
            SamplesRef::U8(r) => core::array::from_fn(|i| i32::from(r[i])),
            SamplesRef::U16(r) => core::array::from_fn(|i| i32::from(r[i])),
        }
    };
    let half = |sum| clip1((sum + 16) >> 5, max_v);
    let side = if xf == 1 { 2 } else { 3 };
    let [mut a, mut b, mut c, mut d, mut e] = core::array::from_fn(load);
    for j in 0..h {
        let f = load(j + 5);
        let out = &mut dst[j * pitch..j * pitch + W];
        let row = if yf == 1 { &c } else { &d };
        let vertical = |i: usize| tap6(a[i], b[i], c[i], d[i], e[i], f[i]);
        if xf == 2 || yf == 2 {
            // j uses the unrounded first pass. Only its quarter-pel
            // neighbours use an additional rounded half sample.
            let mid: [i32; R] = core::array::from_fn(vertical);
            for (i, pixel) in out.iter_mut().enumerate() {
                let centre = clip1((across(&mid, i) + 512) >> 10, max_v);
                *pixel = match (xf, yf) {
                    (2, 2) => centre,
                    (2, _) => (centre + half(across(row, i)) + 1) >> 1,
                    _ => (centre + half(mid[i + side]) + 1) >> 1,
                };
            }
        } else {
            for (i, pixel) in out.iter_mut().enumerate() {
                *pixel = (half(across(row, i)) + half(vertical(i + side)) + 1) >> 1;
            }
        }
        (a, b, c, d, e) = (b, c, d, e, f);
    }
}

/// §8.4.2.2.1 — predict a `w`x`h` luma block (`w`, `h` ≤ 16) at the
/// integer position `(int_x, int_y)` with quarter-sample offset
/// `(x_frac, y_frac)` (each 0..=3), writing `dst[y * dst_stride + x]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn luma(
    src: &PlaneSrc<'_>,
    int_x: i32,
    int_y: i32,
    x_frac: u8,
    y_frac: u8,
    w: usize,
    h: usize,
    max_v: i32,
    dst: &mut [i32],
    dst_stride: usize,
) {
    debug_assert!(w <= 16 && h <= 16 && x_frac < 4 && y_frac < 4);
    if x_frac == 0 && y_frac == 0 {
        // Table 8-12 — G: the integer samples themselves.
        gather(src, int_x, int_y, w, h, dst, dst_stride);
        return;
    }
    let (ox, ws) = if x_frac == 0 { (0, w) } else { (2, w + 5) };
    let (oy, wh) = if y_frac == 0 { (0, h) } else { (2, h + 5) };
    if int_x >= ox && int_y >= oy {
        let (x, y) = ((int_x - ox) as usize, (int_y - oy) as usize);
        if x + ws <= src.width() && y + wh <= src.height() {
            let phase = (x_frac, y_frac);
            match (w, x_frac != 0 && y_frac != 0) {
                (8, false) => return luma_axis::<8>(*src, (x, y), phase, h, max_v, dst, dst_stride),
                (16, false) => return luma_axis::<16>(*src, (x, y), phase, h, max_v, dst, dst_stride),
                (8, true) => return luma_diagonal::<8, 13>(*src, (x, y), phase, h, max_v, dst, dst_stride),
                (16, true) => return luma_diagonal::<16, 21>(*src, (x, y), phase, h, max_v, dst, dst_stride),
                _ => {}
            }
        }
    }
    // Size the clear for 4x4, 8x8, one-axis 16x16 or the full two-axis window.
    let (mut small, mut medium, mut large, mut full);
    let win: &mut [i32] = match ws * wh {
        ..=81 => {
            small = [0; 9 * 9];
            &mut small
        }
        82..=169 => {
            medium = [0; 13 * 13];
            &mut medium
        }
        170..=336 => {
            large = [0; 16 * WIN];
            &mut large
        }
        _ => {
            full = [0; WIN * WIN];
            &mut full
        }
    };
    gather(src, int_x - ox, int_y - oy, ws, wh, win, ws);
    // Keep the entire six-tap footprint inside for chunked's direct loads.
    if w.is_multiple_of(4) && h.is_multiple_of(4) {
        let bit_depth = (max_v as u32 + 1).trailing_zeros();
        if matches!(bit_depth, 8..=14)
            && crate::simd::chunked::interpolate_luma(
                win,
                ws,
                ws,
                wh,
                ox,
                oy,
                x_frac,
                y_frac,
                w as u32,
                h as u32,
                bit_depth,
                dst,
                dst_stride,
            )
            .is_ok()
        {
            return;
        }
    }
    let g = |x: usize, y: usize| win[(y + oy as usize) * ws + x + ox as usize];
    // eq. 8-241 — b1 at (x, y + dy) (dy = 0: b, dy = 1: s).
    let b1 = |x: usize, yy: usize| {
        let r = &win[yy * ws + x..yy * ws + x + 6];
        tap6(r[0], r[1], r[2], r[3], r[4], r[5])
    };
    // eq. 8-242 — h1 at (x + dx, y) (dx = 0: h, dx = 1: m), `xx` the
    // window column of the sample.
    let h1 = |xx: usize, y: usize| {
        let c = y * ws + xx;
        tap6(
            win[c],
            win[c + ws],
            win[c + 2 * ws],
            win[c + 3 * ws],
            win[c + 4 * ws],
            win[c + 5 * ws],
        )
    };
    let half = |v1: i32| clip1((v1 + 16) >> 5, max_v);
    match (x_frac, y_frac) {
        // a / b / c — horizontal half sample, averaged with G or H.
        (_, 0) => {
            for y in 0..h {
                let drow = &mut dst[y * dst_stride..y * dst_stride + w];
                for (x, d) in drow.iter_mut().enumerate() {
                    let b = half(b1(x, y));
                    *d = match x_frac {
                        1 => (g(x, y) + b + 1) >> 1,
                        2 => b,
                        _ => (g(x + 1, y) + b + 1) >> 1,
                    };
                }
            }
        }
        // d / h / n — vertical half sample, averaged with G or M.
        (0, _) => {
            for y in 0..h {
                let drow = &mut dst[y * dst_stride..y * dst_stride + w];
                for (x, d) in drow.iter_mut().enumerate() {
                    let hh = half(h1(x, y));
                    *d = match y_frac {
                        1 => (g(x, y) + hh + 1) >> 1,
                        2 => hh,
                        _ => (g(x, y + 1) + hh + 1) >> 1,
                    };
                }
            }
        }
        // f / j / q — j from the b1 intermediates (eq. 8-246),
        // averaged with b or s.
        (2, _) => {
            let mut mid = [0i32; WIN * 16];
            for yy in 0..h + 5 {
                for x in 0..w {
                    mid[yy * w + x] = b1(x, yy);
                }
            }
            for y in 0..h {
                let drow = &mut dst[y * dst_stride..y * dst_stride + w];
                for (x, d) in drow.iter_mut().enumerate() {
                    let c = y * w + x;
                    let j1 = tap6(
                        mid[c],
                        mid[c + w],
                        mid[c + 2 * w],
                        mid[c + 3 * w],
                        mid[c + 4 * w],
                        mid[c + 5 * w],
                    );
                    let j = clip1((j1 + 512) >> 10, max_v);
                    *d = match y_frac {
                        1 => (half(mid[c + 2 * w]) + j + 1) >> 1,
                        2 => j,
                        _ => (half(mid[c + 3 * w]) + j + 1) >> 1,
                    };
                }
            }
        }
        // i / k — j from the h1 intermediates (eq. 8-245), averaged
        // with h or m.
        (_, 2) => {
            let mut mid = [0i32; 16 * WIN];
            for y in 0..h {
                for xx in 0..ws {
                    mid[y * ws + xx] = h1(xx, y);
                }
            }
            let side = if x_frac == 1 { 2 } else { 3 };
            for y in 0..h {
                let drow = &mut dst[y * dst_stride..y * dst_stride + w];
                let r = &mid[y * ws..y * ws + ws];
                for (x, d) in drow.iter_mut().enumerate() {
                    let j1 = tap6(r[x], r[x + 1], r[x + 2], r[x + 3], r[x + 4], r[x + 5]);
                    let j = clip1((j1 + 512) >> 10, max_v);
                    *d = (half(r[x + side]) + j + 1) >> 1;
                }
            }
        }
        // e / g / p / r — diagonal averages of b or s with h or m.
        _ => {
            let by = if y_frac == 1 { 2 } else { 3 };
            let hx = if x_frac == 1 { 2 } else { 3 };
            for y in 0..h {
                let drow = &mut dst[y * dst_stride..y * dst_stride + w];
                for (x, d) in drow.iter_mut().enumerate() {
                    let b = half(b1(x, y + by));
                    let hh = half(h1(x + hx, y));
                    *d = (b + hh + 1) >> 1;
                }
            }
        }
    }
}

/// Fold the two horizontal weights into one row of eighths. The
/// adjacent outputs share it, with a single rounding after both axes.
#[inline]
fn chroma_row<const W: usize>(src: PlaneSrc<'_>, x: usize, y: usize, fx: i32) -> [i32; W] {
    #[inline(always)]
    fn row<S: Sample, const W: usize>(input: &[S], fx: i32) -> [i32; W] {
        let r = &input[..W + 1];
        core::array::from_fn(|i| (8 - fx) * r[i].get() + fx * r[i + 1].get())
    }
    match src.row_at(x, y) {
        SamplesRef::U8(s) => row(s, fx),
        SamplesRef::U16(s) => row(s, fx),
    }
}

#[inline]
fn chroma_inside<const W: usize>(
    src: PlaneSrc<'_>,
    (x, y): (usize, usize),
    (fx, fy): (i32, i32),
    h: usize,
    dst: &mut [i32],
    pitch: usize,
) {
    let mut prev = chroma_row::<W>(src, x, y, fx);
    for j in 0..h {
        let next = chroma_row::<W>(src, x, y + j + 1, fx);
        let out = &mut dst[j * pitch..j * pitch + W];
        for (i, d) in out.iter_mut().enumerate() {
            *d = ((8 - fy) * prev[i] + fy * next[i] + 32) >> 6;
        }
        prev = next;
    }
}

/// §8.4.2.2.2 — predict a `w`x`h` chroma block (`w`, `h` ≤ 16) at the
/// integer position `(int_x, int_y)` with eighth-sample offset
/// `(x_frac, y_frac)` (each 0..=7), eq. 8-270.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chroma(
    src: &PlaneSrc<'_>,
    int_x: i32,
    int_y: i32,
    x_frac: u8,
    y_frac: u8,
    w: usize,
    h: usize,
    dst: &mut [i32],
    dst_stride: usize,
) {
    debug_assert!(w <= 16 && h <= 16 && x_frac < 8 && y_frac < 8);
    if x_frac == 0 && y_frac == 0 {
        gather(src, int_x, int_y, w, h, dst, dst_stride);
        return;
    }
    if int_x >= 0 && int_y >= 0
        && int_x as usize + w < src.width() && int_y as usize + h < src.height()
    {
        let pos = (int_x as usize, int_y as usize);
        let frac = (i32::from(x_frac), i32::from(y_frac));
        match w {
            4 => return chroma_inside::<4>(*src, pos, frac, h, dst, dst_stride),
            8 => return chroma_inside::<8>(*src, pos, frac, h, dst, dst_stride),
            _ => {}
        }
    }
    let ws = w + 1;
    let mut win = [0i32; 17 * 17];
    gather(src, int_x, int_y, ws, h + 1, &mut win, ws);
    // The NEON / WASM SIMD kernel on the gathered window (the block at
    // its origin, the right and bottom neighbours inside).
    if crate::simd::chunked::interpolate_chroma(
        &win,
        ws,
        ws,
        h + 1,
        0,
        0,
        x_frac,
        y_frac,
        w as u32,
        h as u32,
        8,
        dst,
        dst_stride,
    )
    .is_ok()
    {
        return;
    }
    let xf = x_frac as i32;
    let yf = y_frac as i32;
    let c00 = (8 - xf) * (8 - yf);
    let c10 = xf * (8 - yf);
    let c01 = (8 - xf) * yf;
    let c11 = xf * yf;
    for y in 0..h {
        let ra = &win[y * ws..y * ws + ws];
        let rc = &win[(y + 1) * ws..(y + 1) * ws + ws];
        let drow = &mut dst[y * dst_stride..y * dst_stride + w];
        for (x, d) in drow.iter_mut().enumerate() {
            *d = (c00 * ra[x] + c10 * ra[x + 1] + c01 * rc[x] + c11 * rc[x + 1] + 32) >> 6;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(w: usize, h: usize, seed: u32) -> Vec<i32> {
        let mut s = seed;
        (0..w * h)
            .map(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                ((s >> 16) & 0xFF) as i32
            })
            .collect()
    }

    #[test]
    fn luma_matches_scalar_on_fields_and_bands() {
        let (pw, ph) = (23, 21);
        let stride = 2 * pw;
        let samples = plane(stride, ph, 31);
        for depth in [8, 10, 12, 14] {
            let max_v = (1 << depth) - 1;
            let data: Vec<_> = samples.iter().map(|v| v * max_v / 255).collect();
            let stored = Samples::from_i32(&data, depth);
            let packed: Vec<_> = data
                .chunks_exact(stride)
                .flat_map(|r| &r[..pw])
                .copied()
                .collect();
            let bands: Vec<_> = packed
                .chunks(4 * pw)
                .map(|b| OnceLock::from(Samples::from_i32(b, depth)))
                .collect();
            let sources = [
                PlaneSrc::Flat {
                    data: stored.as_ref(),
                    stride,
                    width: pw,
                    height: ph,
                },
                PlaneSrc::Banded {
                    bands: &bands,
                    band_rows: 4,
                    width: pw,
                    height: ph,
                },
            ];
            for (ix, iy) in [(-3, -1), (3, 2), (20, 19)] {
                for xf in 0..4 {
                    for yf in 0..4 {
                        // The scalar API requires multiples of four. Crop its prediction
                        // to also exercise mc::luma's non-chunked fallback.
                        let mut scalar = [0; 16 * 16];
                        crate::inter_pred::interpolate_luma(
                            &data, stride, pw, ph, ix, iy, xf, yf, 16, 16, depth, &mut scalar, 16,
                        )
                        .unwrap();
                        for (w, h) in [(3, 5), (4, 4), (8, 8), (16, 8), (16, 16)] {
                            let mut expected = [-1; 19 * 16];
                            for y in 0..h {
                                expected[y * 19..y * 19 + w]
                                    .copy_from_slice(&scalar[y * 16..y * 16 + w]);
                            }
                            for src in &sources {
                                let mut actual = [-1; 19 * 16];
                                luma(src, ix, iy, xf, yf, w, h, max_v, &mut actual, 19);
                                assert_eq!(
                                    actual, expected,
                                    "{depth}-bit {w}x{h} at ({ix},{iy}) frac ({xf},{yf})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The window kernels equal the reference per-sample clamped
    /// interpolators for every fractional position, block size and a
    /// sweep of positions straddling every picture edge — through both
    /// the flat and the banded plane views.
    #[test]
    fn chroma_matches_scalar_across_field_and_band_rows() {
        let (pw, ph, stride) = (13, 12, 26);
        let mut data = plane(stride, ph, 234);
        for (i, s) in data.iter_mut().enumerate() {
            *s = (*s << 6) | ((i * 17) & 63) as i32;
        }
        let field = Samples::from_i32(&data, 14);
        let packed: Vec<_> = data.chunks_exact(stride).flat_map(|r| r[..pw].iter().copied()).collect();
        let bands: Vec<_> = packed.chunks(4 * pw)
            .map(|b| OnceLock::from(Samples::from_i32(b, 14))).collect();
        let sources = [
            PlaneSrc::Flat { data: field.as_ref(), stride, width: pw, height: ph },
            PlaneSrc::Banded { bands: &bands, band_rows: 4, width: pw, height: ph },
        ];
        for w in [4, 8] {
            for xf in 0..8 {
                for yf in 0..8 {
                    let mut expected = [-1; 11 * 8];
                    crate::simd::scalar::interpolate_chroma(
                        &data, stride, pw, ph, 4, 3, xf, yf, w as u32, 8, 14, &mut expected, 11,
                    ).unwrap();
                    for src in &sources {
                        let mut got = [-1; 11 * 8];
                        chroma(src, 4, 3, xf, yf, w, 8, &mut got, 11);
                        assert_eq!(got, expected, "{w}x8 chroma phase {xf},{yf}");
                    }
                }
            }
        }
    }

    #[test]
    fn luma_and_chroma_match_reference_interpolators() {
        let (pw, ph) = (40usize, 36usize);
        let data = plane(pw, ph, 7);
        let stored = Samples::from_i32(&data, 8);
        let bands: Vec<OnceLock<Samples>> = data
            .chunks(pw * 4)
            .map(|c| {
                let l = OnceLock::new();
                let _ = l.set(Samples::from_i32(c, 8));
                l
            })
            .collect();
        let srcs = [
            PlaneSrc::Flat {
                data: stored.as_ref(),
                stride: pw,
                width: pw,
                height: ph,
            },
            PlaneSrc::Banded {
                bands: &bands,
                band_rows: 4,
                width: pw,
                height: ph,
            },
        ];
        let sizes = [
            (4usize, 4usize),
            (8, 4),
            (4, 8),
            (8, 8),
            (16, 8),
            (8, 16),
            (16, 16),
        ];
        for src in &srcs {
            for &(w, h) in &sizes {
                for int_y in [-25i32, -3, 0, 5, 20, 33, 50] {
                    for int_x in [-30i32, -2, 0, 7, 24, 37, 60] {
                        for xf in 0..4u8 {
                            for yf in 0..4u8 {
                                let mut a = vec![0i32; w * h];
                                let mut b = vec![0i32; w * h];
                                luma(src, int_x, int_y, xf, yf, w, h, 255, &mut a, w);
                                crate::simd::scalar::interpolate_luma(
                                    &data, pw, pw, ph, int_x, int_y, xf, yf, w as u32, h as u32, 8,
                                    &mut b, w,
                                )
                                .unwrap();
                                assert_eq!(
                                    a, b,
                                    "luma {w}x{h} at ({int_x},{int_y}) frac ({xf},{yf})"
                                );
                            }
                        }
                        for xf in 0..8u8 {
                            for yf in 0..8u8 {
                                let (cw, chh) = (w / 2, h / 2);
                                let mut a = vec![0i32; cw * chh];
                                let mut b = vec![0i32; cw * chh];
                                chroma(src, int_x, int_y, xf, yf, cw, chh, &mut a, cw);
                                crate::simd::scalar::interpolate_chroma(
                                    &data, pw, pw, ph, int_x, int_y, xf, yf, cw as u32, chh as u32,
                                    8, &mut b, cw,
                                )
                                .unwrap();
                                assert_eq!(
                                    a, b,
                                    "chroma {cw}x{chh} at ({int_x},{int_y}) frac ({xf},{yf})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
