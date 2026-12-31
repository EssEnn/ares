//! The products of NVFP4 matrices on the FP4 instruction of class 12.0 (`kernels/fp4.cuh`), for the
//! many rows of a prompt: the rows are rounded to FP4 as well, in two terms. Ported from Basalt, which
//! has the structure from Infernix; the kernels' file says from where and what is changed.

use std::ffi::c_void;

use ares_core::GgmlType;

use super::Kernels;
use crate::device::Device;
use crate::error::{Error, Result, check_align};
use crate::memory::{DevicePtr, WeightPtr};
use crate::module::{Args, Function, Image, Module, image};
use crate::stream::Stream;
use crate::sys::{CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_NONE, CUtensorMap};

/// Built for sm_120a alone, empty in a build without class 12.0 (`build.rs`).
static IMAGE: Image = image!("fp4");

/// The prototype for class 8.9 (`kernels/fp8.cu`, #444): the same calls with other products.
static FP8: Image = image!("fp8");

/// Which product the prototype runs, `ARES_FP8`: `1` or `2` terms of FP8, `int8`; else none.
pub(crate) fn fp8_mode() -> Option<u32> {
    match std::env::var("ARES_FP8").ok()?.as_str() {
        "int8" => Some(0),
        "1" => Some(1),
        "2" => Some(2),
        _ => None,
    }
}

/// The shape of a block (`TERMS`, `BATCH`, `BR`, `THREADS` and `Shared` in `kernels/fp4.cuh`).
const TERMS: u32 = 2;
const BATCH_ROWS: u32 = 128;
const WEIGHT_ROWS: u32 = 128;
const THREADS: u32 = 384;
const FP8_SHARED: u32 = 90 << 10;
const SHARED: u32 = 3 * (256 + 128) * 64 + 2 * 256 * 16 + 3 * 128 * 8 + 128;

/// The arguments of `ares_fp4_product`, field by field those of `Params`.
#[repr(C)]
struct Product {
    a_codes: CUtensorMap,
    a_scales: CUtensorMap,
    w: u64,
    row_scale: u64,
    y: u64,
    n_batch: i32,
    n_in: i32,
    n_out: i32,
    batch_tiles: i32,
    factor: f32,
}

/// The FP4 kernels on a device of class 12.0.
#[derive(Clone, Debug)]
pub struct Fp4 {
    device: Device,
    product: Function,
    quantize: Function,
    /// The mode of the prototype for class 8.9.
    fp8: Option<u32>,
}

impl Kernels {
    /// Whether `n_rows` rows of `n_in` values take the FP4 product with matrices of `ty`
    /// ([`Kernels::product_fp4`]): from the rows on from which [`Kernels::measure_fp4`] found it
    /// faster than the path of the tile kernels, the rounding of its rows counted. A caller that prepares one input for several matrices takes it
    /// where all of them do.
    pub fn takes_fp4(&self, ty: GgmlType, n_in: u32, n_rows: u32) -> bool {
        self.prefill.fp4.is_some()
            && Fp4::reads(ty, n_in)
            && self.prefill_choice(ty).is_ok_and(|c| c.fp4_from().is_some_and(|at| n_rows >= at))
    }

    fn fp4(&self) -> Result<&Fp4> {
        self.prefill.fp4.as_ref().ok_or(Error::Invalid {
            what: "FP4 product",
            detail: "the device has no FP4 instruction".into(),
        })
    }

    /// Prepares `n_rows` rows of `n_in` f32 values at `x` for [`Kernels::product_fp4`]. From 64
    /// rows on they take no more room than the f16 rows of [`Kernels::prefill_activation_bytes`].
    ///
    /// # Safety
    ///
    /// As [`Fp4::quantize`].
    pub unsafe fn prepare_fp4(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.fp4()?.quantize(stream, x, out, n_in, n_rows) }
    }

    /// `y[b] = W x[b]` for an NVFP4 matrix as the file stores it and rows that
    /// [`Kernels::prepare_fp4`] prepared.
    ///
    /// # Safety
    ///
    /// As [`Fp4::product`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn product_fp4(
        &self,
        stream: &Stream,
        w: impl Into<WeightPtr>,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.fp4()?.product(stream, w.into(), act, y, n_in, n_out, n_rows) }
    }
}

impl Fp4 {
    /// Whether the product reads matrices of `ty` with rows of `n_in` values.
    pub fn reads(ty: GgmlType, n_in: u32) -> bool {
        ty == GgmlType::NVFP4 && n_in != 0 && n_in.is_multiple_of(256)
    }

    /// The kernels, `None` on a device or in a build without them.
    pub fn load(device: &Device) -> Result<Option<Self>> {
        if device.info().compute_capability == (8, 9) {
            return match fp8_mode() {
                Some(mode) => Self::load_fp8(device, mode).map(Some),
                None => Ok(None),
            };
        }
        if device.info().compute_capability != (12, 0) || IMAGE.cuda.is_empty() {
            return Ok(None);
        }
        let module = Module::built(device, &IMAGE)?;
        let product = module.function("ares_fp4_product")?;
        product.allow_dynamic_shared(SHARED)?;
        let quantize = module.function("ares_fp4_quantize")?;
        Ok(Some(Self { device: device.clone(), product, quantize, fp8: None }))
    }

    /// The prototype for class 8.9 in `mode` (`fp8_mode`).
    pub fn load_fp8(device: &Device, mode: u32) -> Result<Self> {
        // For trying kernels without a build: a fat binary in place of the crate's own.
        let module = match std::env::var_os("ARES_FP8_IMAGE") {
            Some(path) => Module::load(device, &std::fs::read(path).expect("ARES_FP8_IMAGE"))?,
            None => Module::built(device, &FP8)?,
        };
        let product = module.function(&format!("ares_fp8_product_{mode}"))?;
        product.allow_dynamic_shared(FP8_SHARED)?;
        let quantize = module.function(&format!("ares_fp8_quantize_{mode}"))?;
        Ok(Self { device: device.clone(), product, quantize, fp8: Some(mode) })
    }

    /// The offsets of the scales and of the rows' factors in `n_batch` prepared rows, and their
    /// bytes.
    fn sections(n_in: u32, n_batch: u32) -> (u64, u64, u64) {
        let (n_in, n_batch) = (u64::from(n_in), u64::from(n_batch));
        let terms = u64::from(TERMS);
        let scales = terms * n_batch.next_multiple_of(16) * n_in / 2;
        let rows = scales + terms * n_batch.next_multiple_of(BATCH_ROWS.into()) * n_in / 16;
        (scales, rows, rows + 4 * n_batch)
    }

    /// The bytes [`Fp4::quantize`] writes.
    pub fn activation_bytes(n_in: u32, n_batch: u32) -> u64 {
        // The prototype's rows: one or two of FP8 with its pitch, and a factor.
        let terms = fp8_mode().map_or(0, |mode| u64::from(mode.max(1)));
        let fp8 = u64::from(n_batch.next_multiple_of(8))
            * terms
            * (u64::from((n_in.div_ceil(64) + 1) | 1) * 64 + 4);
        Self::sections(n_in, n_batch).2.max(fp8)
    }

    /// Rounds `n_batch` rows of `n_in` f32 values to two terms of FP4 each.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `x` must address the rows, `out`
    /// [`Fp4::activation_bytes`] bytes, both 16-byte aligned (checked).
    pub unsafe fn quantize(
        &self,
        stream: &Stream,
        x: DevicePtr,
        out: DevicePtr,
        n_in: u32,
        n_batch: u32,
    ) -> Result<()> {
        Self::check(n_in, n_batch)?;
        check_align("activations", x, 16)?;
        check_align("prepared activations", out, 16)?;
        if let Some(mode) = self.fp8 {
            let args = Args::new().ptr(x).ptr(out).u32(n_in).u32(n_batch);
            let (blocks, threads) =
                if mode == 0 { ((n_in / 64 * n_batch).div_ceil(8), 256) } else { (n_batch, 512) };
            // SAFETY: the argument list matches ares_fp8_quantize_*; the ranges are the caller's.
            return unsafe {
                self.quantize.launch(stream, [blocks, 1, 1], [threads, 1, 1], 0, args)
            };
        }
        let (scales, rows, _) = Self::sections(n_in, n_batch);
        let args = Args::new()
            .ptr(x)
            .ptr(out)
            .ptr(out.offset(scales))
            .ptr(out.offset(rows))
            .u32(n_in)
            .u32(n_batch);
        // A warp a row, the rows of the last tile that are none of the call too.
        let blocks = n_batch.next_multiple_of(BATCH_ROWS).div_ceil(8);
        // SAFETY: the argument list matches ares_fp4_quantize; the ranges are the caller's.
        unsafe { self.quantize.launch(stream, [blocks, 1, 1], [256, 1, 1], 0, args) }
    }

    fn check(n_in: u32, n_batch: u32) -> Result<()> {
        if !Self::reads(GgmlType::NVFP4, n_in) || n_batch == 0 {
            return Err(Error::Invalid {
                what: "FP4 product",
                detail: format!(
                    "{n_batch} rows of {n_in} values: not whole steps of 256, or empty"
                ),
            });
        }
        Ok(())
    }

    /// `y[b] = W x[b]` for `n_batch` rows that [`Fp4::quantize`] has rounded into `act`, and the
    /// NVFP4 matrix `w` as the file stores it.
    ///
    /// # Safety
    ///
    /// On the stream's device and alive until the launch has run: `w` must address `n_out` rows of
    /// `n_in` values, 8-byte aligned, `act` the prepared rows, 16-byte aligned (both checked), and
    /// `y` `n_batch * n_out` f32 values.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn product(
        &self,
        stream: &Stream,
        w: WeightPtr,
        act: DevicePtr,
        y: DevicePtr,
        n_in: u32,
        n_out: u32,
        n_batch: u32,
    ) -> Result<()> {
        Self::check(n_in, n_batch)?;
        check_align("weight matrix", w.at, 8)?;
        check_align("prepared activations", act, 16)?;
        if let Some(mode) = self.fp8 {
            let rows = if mode == 2 { n_batch.next_multiple_of(8) * 2 } else { n_batch };
            let tiles = rows.div_ceil(128);
            let l2 = self.device.info().l2_cache_bytes;
            let group = super::layout::group_of(l2, 128 * u64::from(n_in), tiles);
            let args = Args::new().ptr(w.at).ptr(act).ptr(y).u32(n_in).u32(n_out).u32(n_batch);
            let args = args.u32(group).f32(w.factor);
            let blocks = n_out.div_ceil(128) * tiles;
            // SAFETY: the argument list matches ares_fp8_product_*; the ranges are the caller's.
            return unsafe {
                self.product.launch(stream, [blocks, 1, 1], [256, 1, 1], FP8_SHARED, args)
            };
        }
        let (scales, rows, _) = Self::sections(n_in, n_batch);
        let k = u64::from(n_in);
        let batch_tiles = n_batch.div_ceil(BATCH_ROWS);
        let (swizzled, plain) = (CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_NONE);
        let terms = u64::from(TERMS * n_batch.next_multiple_of(16));
        let tiles = u64::from(batch_tiles) * k / 256 * 16;
        let args = Product {
            a_codes: self.map(act, [k / 2, terms], [64, TERMS * BATCH_ROWS], swizzled)?,
            a_scales: self.map(act.offset(scales), [256, tiles], [256, 16], plain)?,
            w: w.at.as_raw(),
            row_scale: act.offset(rows).as_raw(),
            y: y.as_raw(),
            n_batch: n_batch as i32,
            n_in: n_in as i32,
            n_out: n_out as i32,
            batch_tiles: batch_tiles as i32,
            factor: w.factor,
        };
        let blocks = n_out.div_ceil(WEIGHT_ROWS) * batch_tiles;
        // SAFETY: `Product` is the kernel's one argument; the ranges are the caller's.
        unsafe { self.product.launch_with(stream, [blocks, 1, 1], [THREADS, 1, 1], SHARED, &args) }
    }

    /// The map of a matrix of bytes, `[columns, rows]` side by side, for tensor copies of `tile`.
    fn map(
        &self,
        at: DevicePtr,
        size: [u64; 2],
        tile: [u32; 2],
        swizzle: i32,
    ) -> Result<CUtensorMap> {
        let driver = self.device.bind()?;
        let mut map = CUtensorMap::default();
        let (strides, steps) = ([size[0]], [1u32, 1]);
        // SAFETY: the map is valid for the write, the arrays hold two values (one stride) as a map
        // of rank 2 reads them; the address is only encoded.
        driver.check("cuTensorMapEncodeTiled", unsafe {
            (driver.api.tensor_map_encode_tiled)(
                &mut map,
                0, // CU_TENSOR_MAP_DATA_TYPE_UINT8
                2,
                at.as_raw() as *mut c_void,
                size.as_ptr(),
                strides.as_ptr(),
                tile.as_ptr(),
                steps.as_ptr(),
                0, // CU_TENSOR_MAP_INTERLEAVE_NONE
                swizzle,
                0, // CU_TENSOR_MAP_L2_PROMOTION_NONE
                0, // CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
            )
        })?;
        Ok(map)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Fp4Times, PrefillPath};
    use super::*;

    #[test]
    fn the_prepared_rows_fit_where_f16_rows_do() {
        for n_in in [256, 1024, 4096, 12288] {
            for n_rows in Fp4Times::ROWS[0]..2100 {
                let f16 = Kernels::prefill_activation_bytes(PrefillPath::F16, n_in, n_rows);
                assert!(Fp4::activation_bytes(n_in, n_rows) <= f16, "{n_rows} rows of {n_in}");
            }
        }
    }
}
