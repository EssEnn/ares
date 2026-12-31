//! The prototype of FP8 and int8 products for NVFP4 matrices on class 8.9 (`kernels/fp8.cu`, #444)
//! beside the f16 kernels that read them today: each against the exact product and against the
//! product of the operands it rounds to, then the times, all in turn.
//!
//! ```sh
//! cargo run --release -p ares-cuda --example fp8_bench -- [--rows 128,512] [--shape 12288x4096]
//! ```
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_core::GgmlType;
use ares_cuda::{Device, DeviceBuffer, Event, Fp4, Kernels, Lent, Result, Stream, Wait, WeightPtr};
use ares_testing::{Rng, blocks};

const TY: GgmlType = GgmlType::NVFP4;
const NAMES: [&str; 5] = ["f16 tiles", "f16 gang", "fp8", "fp8 x2", "int8"];

/// The nearest E4M3 number, to the even code from the middle.
fn e4m3(v: f64) -> f64 {
    let m = v.abs();
    if m == 0.0 {
        return 0.0;
    }
    let step = 2f64.powi((m.log2().floor() as i32).max(-6) - 3);
    ((m / step).round_ties_even() * step).min(448.0).copysign(v)
}

/// What an implementation makes of a row of activations and of one of weights.
fn acts(name: &str, x: &[f32]) -> Vec<f64> {
    let largest = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let up = 2f64.powi(f64::from(largest).log2().floor() as i32);
    match name {
        "fp8" => x.iter().map(|v| e4m3(f64::from(*v) / up) * up).collect(),
        "fp8 x2" => x
            .iter()
            .map(|v| {
                let v = f64::from(*v) / up;
                (e4m3(v) + e4m3(v - e4m3(v))) * up
            })
            .collect(),
        "int8" => (x.chunks(64))
            .flat_map(|g| {
                let d = f64::from(g.iter().fold(0.0f32, |m, v| m.max(v.abs()))) / 127.0;
                g.iter().map(move |v| (f64::from(*v) / d).round_ties_even() * d)
            })
            .collect(),
        _ => x.iter().map(|v| f64::from(*v)).collect(),
    }
}

fn weights(name: &str, w: &[f32], blocks: &[u8]) -> Vec<f64> {
    match name {
        "fp8" | "fp8 x2" => w.iter().map(|v| e4m3(f64::from(*v) / 8.0) * 8.0).collect(),
        "int8" => (w.chunks(64).zip(blocks.chunks(36)))
            .flat_map(|(g, block)| {
                let scale = |b: &u8| match b & 0x7f {
                    0x7f => 0.0,
                    c if c < 8 => f64::from(c) / 512.0,
                    c => (1.0 + f64::from(c & 7) / 8.0) * 2f64.powi(i32::from(c >> 3) - 7),
                };
                let d = block[..4].iter().map(scale).fold(0.0, f64::max) * 6.0 / 127.0;
                g.iter().map(move |v| if d > 0.0 { (f64::from(*v) / d).round() * d } else { 0.0 })
            })
            .collect(),
        _ => w.iter().map(|v| f64::from(*v)).collect(),
    }
}

struct Bench {
    stream: Stream,
    kernels: Kernels,
    modes: [Fp4; 3],
    status: DeviceBuffer,
}

impl Bench {
    fn prepare(
        &self,
        k: usize,
        x: &DeviceBuffer,
        act: &DeviceBuffer,
        n_in: u32,
        n: u32,
    ) -> Result<()> {
        let (s, x, act) = (&self.stream, x.ptr(), act.ptr());
        unsafe {
            match k {
                0 | 1 => {
                    let path = self.kernels.prefill_choice(TY)?.path;
                    self.kernels.prepare_prefill_activations(s, path, x, act, n_in, n)
                }
                _ => self.modes[k - 2].quantize(s, x, act, n_in, n),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        k: usize,
        w: WeightPtr,
        act: &DeviceBuffer,
        y: &DeviceBuffer,
        ring: &DeviceBuffer,
        (n_in, n_out, n): (u32, u32, u32),
    ) -> Result<()> {
        let (s, act, y) = (&self.stream, act.ptr(), y.ptr());
        let path = self.kernels.prefill_choice(TY)?.path;
        unsafe {
            match k {
                0 => self.kernels.matmul(s, TY, path, w, act, y, n_in, n_out, n),
                1 => {
                    let lent =
                        Lent { at: ring.ptr(), bytes: ring.len(), status: self.status.ptr() };
                    let ran =
                        self.kernels.matmul_gang(s, TY, path, w, act, y, n_in, n_out, n, lent)?;
                    assert!(ran, "the gang did not run");
                    Ok(())
                }
                _ => self.modes[k - 2].product(s, w, act, y, n_in, n_out, n),
            }
        }
    }
}

fn main() -> Result<()> {
    let (mut rows, mut shape) = (vec![64u32, 128, 256, 512, 1024], (12288u32, 4096u32));
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = args.next().expect("a value");
        match arg.as_str() {
            "--rows" => rows = value.split(',').map(|v| v.parse().unwrap()).collect(),
            "--shape" => {
                let (o, i) = value.split_once('x').unwrap();
                shape = (o.parse().unwrap(), i.parse().unwrap());
            }
            other => panic!("unknown option {other}"),
        }
    }
    let device = Device::open(0, Wait::Block)?;
    let kernels = Kernels::load(&device)?;
    println!("{}: {:?}", device.info().name, kernels.measure_prefill_path(TY)?);
    let modes = [1, 2, 0].map(|m| Fp4::load_fp8(&device, m).expect("the prototype"));
    let status = DeviceBuffer::new(&device, 64)?;
    let stream = Stream::new(&device, 0)?;
    unsafe { stream.fill(status.ptr(), 0, 64)? };
    let bench = Bench { stream, kernels, modes, status };
    let ring = DeviceBuffer::new(&device, 256 << 20)?;
    let mut rng = Rng(0x5eed_0f98);

    for (n_in, n_out, n) in [(256usize, 128usize, 1usize), (1024, 397, 300), (4096, 640, 512)] {
        let mut w = blocks::random_blocks(&mut rng, TY, n_out * n_in / 64);
        // Scales as a converter leaves them: within a few powers of two of the largest.
        for b in w.as_chunks_mut::<36>().0 {
            b[..4].iter_mut().for_each(|s| *s = 0x50 + *s % 0x28);
        }
        let x: Vec<f32> = (0..n * n_in).map(|_| rng.activation()).collect();
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (dw, dx) = (
            DeviceBuffer::new(&device, w.len() as u64)?,
            DeviceBuffer::new(&device, bytes.len() as u64)?,
        );
        dw.write(0, &w)?;
        dx.write(0, &bytes)?;
        let act = DeviceBuffer::new(&device, Fp4::activation_bytes(n_in as u32, n as u32) + 4096)?;
        let y = DeviceBuffer::new(&device, 4 * (n * n_out) as u64)?;
        let mut plain = vec![0f32; n_out * n_in];
        ares_quant::dequantize(TY, &w, &mut plain).unwrap();
        let factor = 2f32.powi(-7);
        for (k, name) in NAMES.iter().enumerate() {
            unsafe { bench.stream.fill(y.ptr(), 0xff, 4 * n * n_out)? };
            bench.prepare(k, &dx, &act, n_in as u32, n as u32)?;
            let at = WeightPtr { at: dw.ptr(), factor };
            bench.product(k, at, &act, &y, &ring, (n_in as u32, n_out as u32, n as u32))?;
            bench.stream.synchronize()?;
            let mut out = vec![0u8; 4 * n * n_out];
            y.read(0, &mut out)?;
            let got: Vec<f32> =
                out.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            assert!(got.iter().all(|v| v.is_finite()), "{name}: a value was not written");
            let rounded = weights(name, &plain, &w);
            // From the exact product, and from that of the rounded operands: rms over rms.
            let (mut exact_off, mut own_off, mut size) = (0f64, 0f64, 0f64);
            for c in [0, n / 3, n / 2, n - 1] {
                let row = &x[c * n_in..][..n_in];
                let own = acts(name, row);
                for r in 0..n_out {
                    let (a, b) = (&plain[r * n_in..][..n_in], &rounded[r * n_in..][..n_in]);
                    let exact: f64 =
                        a.iter().zip(row).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum();
                    let mine: f64 = b.iter().zip(&own).map(|(w, x)| w * x).sum();
                    let got = f64::from(got[c * n_out + r]) / f64::from(factor);
                    exact_off += (got - exact).powi(2);
                    own_off += (got - mine).powi(2);
                    size += exact.powi(2);
                }
            }
            println!(
                "RES {n_out} x {n_in}, {n} rows, {name}: {:.4} % from exact, {:.4} % from its own operands' product",
                100.0 * (exact_off / size).sqrt(),
                100.0 * (own_off / size).sqrt()
            );
        }
    }

    let (n_out, n_in) = shape;
    let bytes = TY.bytes_for(u64::from(n_out) * u64::from(n_in)).unwrap();
    let copies = (u64::from(device.info().l2_cache_bytes) * 2).div_ceil(bytes).max(2);
    let w = DeviceBuffer::new(&device, bytes * copies)?;
    let mut host = blocks::random_blocks(&mut rng, TY, (bytes / 36) as usize);
    for b in host.as_chunks_mut::<36>().0 {
        b[..4].iter_mut().for_each(|s| *s = 0x50 + *s % 0x28);
    }
    (0..copies).try_for_each(|i| w.write(i * bytes, &host))?;
    let (start, end) = (Event::timed(&device)?, Event::timed(&device)?);
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!("{n_out} x {n_in}, load {}", load.trim());
    for n in rows {
        let x: Vec<u8> = (0..n * n_in).flat_map(|_| rng.activation().to_le_bytes()).collect();
        let dx = DeviceBuffer::new(&device, x.len() as u64)?;
        dx.write(0, &x)?;
        let act = DeviceBuffer::new(&device, Fp4::activation_bytes(n_in, n) + 4096)?;
        let y = DeviceBuffer::new(&device, 4 * u64::from(n) * u64::from(n_out))?;
        // Each in turn, seven rounds of ten launches; the first round warms up. The median.
        let mut ms = vec![[Vec::new(), Vec::new()]; NAMES.len()];
        for round in 0..8 {
            for k in 0..NAMES.len() {
                for (part, ms) in ms[k].iter_mut().enumerate() {
                    start.record(&bench.stream)?;
                    for i in 0..10u64 {
                        if part == 0 {
                            bench.prepare(k, &dx, &act, n_in, n)?;
                        } else {
                            let at =
                                WeightPtr { at: w.ptr().offset(i % copies * bytes), factor: 1.0 };
                            bench.product(k, at, &act, &y, &ring, (n_in, n_out, n))?;
                        }
                    }
                    end.record(&bench.stream)?;
                    end.synchronize()?;
                    if round > 0 {
                        ms.push(end.elapsed_ms_since(&start)? / 10.0);
                    }
                }
            }
        }
        for (k, name) in NAMES.iter().enumerate() {
            let mid = |v: &Vec<f32>| {
                let mut v = v.clone();
                v.sort_by(f32::total_cmp);
                (v[v.len() / 2], v[0], v[v.len() - 1])
            };
            let ((p, ..), (m, lo, hi)) = (mid(&ms[k][0]), mid(&ms[k][1]));
            let tops = 2.0 * f64::from(n) * f64::from(n_in) * f64::from(n_out) / f64::from(m) / 1e9;
            println!(
                "RES {n:5} rows {name:10} product {m:.4} ms ({lo:.4} to {hi:.4}), {tops:.0} TOPS, rounding {p:.4} ms"
            );
        }
    }
    Ok(())
}
