//! Standalone GPU vs CPU-FP32 verification binary for `chug`'s kernels.
//!
//! Run on `bly` with:
//!   ./scripts/bly.sh test-kernels

use std::error::Error;
use std::sync::Arc;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D, LaunchConfig2D};

use chug::dtype::{Bf16, FloatElem};
use chug::kernels::{attention, elemwise, load_module, rmsnorm, rope, swiglu};

fn pseudo_rand(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            unit * 2.0 - 1.0
        })
        .collect()
}

fn to_elem_vec<T: FloatElem>(xs: &[f32]) -> Vec<T> {
    xs.iter().copied().map(T::from_f32).collect()
}

fn max_abs_err<T: FloatElem>(got: &[T], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want.iter())
        .map(|(g, &w)| (g.to_f32() - w).abs())
        .fold(0.0f32, f32::max)
}

fn check_err(name: &str, err: f32, tol: f32) -> Result<(), Box<dyn Error>> {
    if err.is_nan() || err > tol {
        return Err(format!("{name}: FAILED (max_abs_err = {err:.6e} > tol {tol:.6e})").into());
    }
    println!("  [PASS] {name:<36} max_abs_err = {err:.6e} (tol {tol:.1e})");
    Ok(())
}

fn test_add_inplace<T: FloatElem>(
    tag: &str,
    tol: f32,
    stream: &Arc<cuda_core::CudaStream>,
    mod_elem: &elemwise::gpu::LoadedModule,
) -> Result<(), Box<dyn Error>> {
    let n = 5120 * 3;
    let dst_in = to_elem_vec::<T>(&pseudo_rand(1, n));
    let src_in = to_elem_vec::<T>(&pseudo_rand(2, n));
    let want: Vec<f32> = dst_in
        .iter()
        .zip(src_in.iter())
        .map(|(a, b)| a.to_f32() + b.to_f32())
        .collect();

    let mut dst_dev = DeviceBuffer::from_host(stream, &dst_in)?;
    let src_dev = DeviceBuffer::from_host(stream, &src_in)?;

    let launch =
        mod_elem.prepare_add_inplace::<T>(LaunchConfig1D::new((n as u32).div_ceil(256), 256, 0))?;
    mod_elem.add_inplace::<T>(stream, &launch, &mut dst_dev, &src_dev)?;

    let got = dst_dev.to_host_vec(stream)?;
    check_err(
        &format!("add_inplace<{tag}>"),
        max_abs_err(&got, &want),
        tol,
    )
}

fn test_swiglu<T: FloatElem>(
    tag: &str,
    tol: f32,
    stream: &Arc<cuda_core::CudaStream>,
    mod_swiglu: &swiglu::gpu::LoadedModule,
) -> Result<(), Box<dyn Error>> {
    let n_tokens = 4usize;
    let d = 256usize;
    let gate_up_in = to_elem_vec::<T>(&pseudo_rand(3, n_tokens * 2 * d));

    let mut want = vec![0.0f32; n_tokens * d];
    for t in 0..n_tokens {
        for c in 0..d {
            let g = gate_up_in[t * 2 * d + c].to_f32();
            let u = gate_up_in[t * 2 * d + d + c].to_f32();
            want[t * d + c] = (g / (1.0 + (-g).exp())) * u;
        }
    }

    let gate_up_dev = DeviceBuffer::from_host(stream, &gate_up_in)?;
    let mut out_dev = DeviceBuffer::<T>::zeroed(stream, n_tokens * d)?;

    let launch = mod_swiglu.prepare_swiglu::<T>(LaunchConfig1D::new(
        ((n_tokens * d) as u32).div_ceil(256),
        256,
        0,
    ))?;
    mod_swiglu.swiglu::<T>(stream, &launch, &gate_up_dev, &mut out_dev, d as u32)?;

    let got = out_dev.to_host_vec(stream)?;
    check_err(&format!("swiglu<{tag}>"), max_abs_err(&got, &want), tol)
}

fn test_rope<T: FloatElem>(
    tag: &str,
    tol: f32,
    stream: &Arc<cuda_core::CudaStream>,
    mod_rope: &rope::gpu::LoadedModule,
) -> Result<(), Box<dyn Error>> {
    let n_tokens = 5usize;
    let n_q_heads = 16usize;
    let n_kv_heads = 2usize;
    let head_dim = 128usize;
    let half = head_dim / 2;
    let theta = 1_000_000.0f32;
    let positions: Vec<i64> = vec![0, 1, 7, 1024, 1_000_000];

    let q_in = to_elem_vec::<T>(&pseudo_rand(4, n_tokens * n_q_heads * head_dim));
    let k_in = to_elem_vec::<T>(&pseudo_rand(5, n_tokens * n_kv_heads * head_dim));

    let mut want_q: Vec<f32> = q_in.iter().map(|v| v.to_f32()).collect();
    let mut want_k: Vec<f32> = k_in.iter().map(|v| v.to_f32()).collect();

    for (t, &pos) in positions.iter().enumerate() {
        for p in 0..half {
            let inv_freq = (theta as f64).powf(-2.0 * (p as f64) / (head_dim as f64));
            let (sin, cos) = ((pos as f64) * inv_freq).sin_cos();
            let (sin, cos) = (sin as f32, cos as f32);
            for h in 0..n_q_heads {
                let base = (t * n_q_heads + h) * head_dim;
                let lo = want_q[base + p];
                let hi = want_q[base + p + half];
                want_q[base + p] = lo * cos - hi * sin;
                want_q[base + p + half] = hi * cos + lo * sin;
            }
            for kh in 0..n_kv_heads {
                let base = (t * n_kv_heads + kh) * head_dim;
                let lo = want_k[base + p];
                let hi = want_k[base + p + half];
                want_k[base + p] = lo * cos - hi * sin;
                want_k[base + p + half] = hi * cos + lo * sin;
            }
        }
    }

    let mut q_dev = DeviceBuffer::from_host(stream, &q_in)?;
    let mut k_dev = DeviceBuffer::from_host(stream, &k_in)?;
    let pos_dev = DeviceBuffer::from_host(stream, &positions)?;

    let launch = mod_rope.prepare_rope_neox::<T>(LaunchConfig2D::new(
        (n_tokens as u32, (n_q_heads + n_kv_heads) as u32),
        (half as u32, 1),
        0,
    ))?;

    mod_rope.rope_neox::<T>(
        stream,
        &launch,
        &mut q_dev,
        &mut k_dev,
        &pos_dev,
        n_tokens as u32,
        n_q_heads as u32,
        n_kv_heads as u32,
        head_dim as u32,
        theta,
    )?;

    let got_q = q_dev.to_host_vec(stream)?;
    let got_k = k_dev.to_host_vec(stream)?;
    check_err(
        &format!("rope_neox<{tag}> [Q]"),
        max_abs_err(&got_q, &want_q),
        tol,
    )?;
    check_err(
        &format!("rope_neox<{tag}> [K]"),
        max_abs_err(&got_k, &want_k),
        tol,
    )
}

fn test_rmsnorm<T: FloatElem>(
    tag: &str,
    label: &str,
    n_rows: usize,
    hidden_dim: usize,
    block_size: u32,
    tol: f32,
    stream: &Arc<cuda_core::CudaStream>,
    mod_rms: &rmsnorm::gpu::LoadedModule,
) -> Result<(), Box<dyn Error>> {
    let eps = 1e-6f32;
    let x_in = to_elem_vec::<T>(&pseudo_rand(6 + hidden_dim as u64, n_rows * hidden_dim));
    let w_in = to_elem_vec::<T>(&pseudo_rand(7 + hidden_dim as u64, hidden_dim));

    let mut want = vec![0.0f32; n_rows * hidden_dim];
    for r in 0..n_rows {
        let row = &x_in[r * hidden_dim..(r + 1) * hidden_dim];
        let sum_sq: f32 = row
            .iter()
            .map(|v| {
                let f = v.to_f32();
                f * f
            })
            .sum();
        let inv_rms = 1.0 / (sum_sq / (hidden_dim as f32) + eps).sqrt();
        for c in 0..hidden_dim {
            want[r * hidden_dim + c] = (row[c].to_f32() * inv_rms) * w_in[c].to_f32();
        }
    }

    let x_dev = DeviceBuffer::from_host(stream, &x_in)?;
    let w_dev = DeviceBuffer::from_host(stream, &w_in)?;
    let mut out_dev = DeviceBuffer::<T>::zeroed(stream, n_rows * hidden_dim)?;

    let launch = mod_rms.prepare_rmsnorm::<T>(LaunchConfig1D::new(n_rows as u32, block_size, 0))?;
    mod_rms.rmsnorm::<T>(
        stream,
        &launch,
        &x_dev,
        &w_dev,
        &mut out_dev,
        hidden_dim as u32,
        eps,
    )?;

    let got = out_dev.to_host_vec(stream)?;
    check_err(
        &format!("rmsnorm<{tag}> [{label}]"),
        max_abs_err(&got, &want),
        tol,
    )
}

fn test_gqa_attention<T: FloatElem>(
    tag: &str,
    label: &str,
    n_q_tokens: usize,
    past_len: usize,
    tol: f32,
    stream: &Arc<cuda_core::CudaStream>,
    mod_attn: &attention::gpu::LoadedModule,
) -> Result<(), Box<dyn Error>> {
    let n_q_heads = 16usize;
    let n_kv_heads = 2usize;
    let head_dim = 128usize;
    let seq_len = past_len + n_q_tokens;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let group_size = n_q_heads / n_kv_heads;

    let q_in = to_elem_vec::<T>(&pseudo_rand(
        10 + seq_len as u64,
        n_q_tokens * n_q_heads * head_dim,
    ));
    let k_in = to_elem_vec::<T>(&pseudo_rand(
        20 + seq_len as u64,
        seq_len * n_kv_heads * head_dim,
    ));
    let v_in = to_elem_vec::<T>(&pseudo_rand(
        30 + seq_len as u64,
        seq_len * n_kv_heads * head_dim,
    ));

    let mut want = vec![0.0f32; n_q_tokens * n_q_heads * head_dim];
    for t in 0..n_q_tokens {
        let active_len = past_len + t + 1;
        for qh in 0..n_q_heads {
            let kvh = qh / group_size;
            let q_base = (t * n_q_heads + qh) * head_dim;

            let mut scores = vec![0.0f32; active_len];
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..active_len {
                let kv_base = (s * n_kv_heads + kvh) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_in[q_base + d].to_f32() * k_in[kv_base + d].to_f32();
                }
                let sc = dot * scale;
                scores[s] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }

            let mut sum_exp = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                sum_exp += *sc;
            }

            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for s in 0..active_len {
                    let kv_base = (s * n_kv_heads + kvh) * head_dim;
                    acc += (scores[s] / sum_exp) * v_in[kv_base + d].to_f32();
                }
                want[q_base + d] = acc;
            }
        }
    }

    let q_dev = DeviceBuffer::from_host(stream, &q_in)?;
    let k_dev = DeviceBuffer::from_host(stream, &k_in)?;
    let v_dev = DeviceBuffer::from_host(stream, &v_in)?;
    let mut out_dev = DeviceBuffer::<T>::zeroed(stream, n_q_tokens * n_q_heads * head_dim)?;

    let launch = mod_attn.prepare_gqa_attention::<T>(LaunchConfig2D::new(
        (n_q_tokens as u32, n_q_heads as u32),
        (head_dim as u32, 1),
        0,
    ))?;

    mod_attn.gqa_attention::<T>(
        stream,
        &launch,
        &q_dev,
        &k_dev,
        &v_dev,
        &mut out_dev,
        n_q_heads as u32,
        n_kv_heads as u32,
        head_dim as u32,
        n_q_tokens as u32,
        past_len as u32,
        scale,
    )?;

    let got = out_dev.to_host_vec(stream)?;
    check_err(
        &format!("gqa_attention<{tag}> [{label}]"),
        max_abs_err(&got, &want),
        tol,
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = load_module(&ctx)?;

    let (mod_elem, mod_swiglu, mod_rope, mod_rms, mod_attn) = unsafe {
        (
            elemwise::gpu::from_module(Arc::clone(&module))?,
            swiglu::gpu::from_module(Arc::clone(&module))?,
            rope::gpu::from_module(Arc::clone(&module))?,
            rmsnorm::gpu::from_module(Arc::clone(&module))?,
            attention::gpu::from_module(Arc::clone(&module))?,
        )
    };

    println!("=== chug kernel self-test (GPU 0) ===");

    for (run_f32, tag, tol) in [(true, "f32", 1e-5f32), (false, "Bf16", 2e-2f32)] {
        if run_f32 {
            test_add_inplace::<f32>(tag, tol, &stream, &mod_elem)?;
            test_swiglu::<f32>(tag, tol, &stream, &mod_swiglu)?;
            test_rope::<f32>(tag, tol, &stream, &mod_rope)?;
            test_rmsnorm::<f32>(tag, "qk_norm 128", 16, 128, 128, tol, &stream, &mod_rms)?;
            test_rmsnorm::<f32>(tag, "hidden 5120", 4, 5120, 1024, tol, &stream, &mod_rms)?;
            test_gqa_attention::<f32>(tag, "prefill 8", 8, 0, tol, &stream, &mod_attn)?;
            test_gqa_attention::<f32>(tag, "decode past=37", 1, 37, tol, &stream, &mod_attn)?;
            test_gqa_attention::<f32>(tag, "chunked 4+13", 4, 13, tol, &stream, &mod_attn)?;
        } else {
            test_add_inplace::<Bf16>(tag, tol, &stream, &mod_elem)?;
            test_swiglu::<Bf16>(tag, tol, &stream, &mod_swiglu)?;
            test_rope::<Bf16>(tag, tol, &stream, &mod_rope)?;
            test_rmsnorm::<Bf16>(tag, "qk_norm 128", 16, 128, 128, tol, &stream, &mod_rms)?;
            test_rmsnorm::<Bf16>(tag, "hidden 5120", 4, 5120, 1024, tol, &stream, &mod_rms)?;
            test_gqa_attention::<Bf16>(tag, "prefill 8", 8, 0, tol, &stream, &mod_attn)?;
            test_gqa_attention::<Bf16>(tag, "decode past=37", 1, 37, tol, &stream, &mod_attn)?;
            test_gqa_attention::<Bf16>(tag, "chunked 4+13", 4, 13, tol, &stream, &mod_attn)?;
        }
    }

    println!("=== ALL 16 KERNEL CHECKS PASSED ===");
    Ok(())
}
