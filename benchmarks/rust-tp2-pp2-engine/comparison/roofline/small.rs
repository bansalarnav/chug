//! Compare small-batch GQA implementations on both complete tiles and tails.
//! The token -> KV slot map is deliberately reversed.
use chug::{
    dtype::Bf16,
    kernels::{self, fused},
};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig2D};

fn data(count: usize, mut seed: u32) -> Vec<Bf16> {
    (0..count)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            Bf16::from_f32((seed as i32) as f32 / 1073741824.)
        })
        .collect()
}

pub fn run() -> Result<(), String> {
    let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
    let stream = ctx.new_stream().map_err(|e| e.to_string())?;
    let module = kernels::load_module(&ctx).map_err(|e| e.to_string())?;
    let module = unsafe { fused::gpu::from_module(module) }.map_err(|e| e.to_string())?;
    println!(
        "rows,heads,kv_heads,context,ragged,base_us,variant,us,elements,diff,max_abs_delta,fp64_error,parts"
    );
    for &(m, q, kv) in &[
        (1, 16, 2),
        (1, 32, 4),
        (1, 64, 8),
        (3, 32, 4),
        (7, 16, 4),
        (15, 8, 4),
    ] {
        for &len in &[1, 3, 31, 32, 33, 127, 256, 513, 1024, 2049, 4096, 8191] {
            let n = m * q * 128;
            let ragged = m != 1 && len % 2 == 1;
            let p: Vec<u32> = (0..m)
                .map(|i| {
                    if ragged && i > 0 {
                        ((i * 197 + 17) % len) as u32
                    } else {
                        (len - 1) as u32
                    }
                })
                .collect();
            let s: Vec<u32> = (0..m as u32).rev().collect();
            let queries = data(n, 394573);
            let keys = data(m * kv * len * 128, 8891);
            let values = data(m * kv * len * 128, 99412);
            let from =
                |data: &[Bf16]| DeviceBuffer::from_host(&stream, data).map_err(|e| e.to_string());
            let x = from(&queries)?;
            let k = from(&keys)?;
            let v = from(&values)?;
            let pos = DeviceBuffer::from_host(&stream, &p).map_err(|e| e.to_string())?;
            let seq = DeviceBuffer::from_host(&stream, &s).map_err(|e| e.to_string())?;
            let make = || LaunchConfig2D::new((m as u32, q as u32), (128, 1), 0);
            let normal = module
                .prepare_batched_gqa_attention_small_m(make())
                .map_err(|e| e.to_string())?;
            let read = module
                .prepare_prefetch_gqa_attention(make())
                .map_err(|e| e.to_string())?;
            let scale = 1.0f32 / 128.0f32.sqrt();
            let mut base = 0.0;
            let mut reference: Vec<Bf16> = Vec::new();
            // Keep workspace sized for long requests even if the current
            // row is short. Sentinels catch a merge of an inactive partition.
            let parts = fused::kv_chunks(m, q, 8192, 1 << 22) as u32;
            let mut temp = from(&vec![Bf16::from_bits(0xffff); m * q * 264 * parts as usize])?;
            let partial = module
                .prepare_partial_gqa_attention(LaunchConfig2D::new(
                    (m as u32, q as u32 * parts),
                    (128, 1),
                    0,
                ))
                .map_err(|e| e.to_string())?;
            let merge = module
                .prepare_merge_gqa_attention(LaunchConfig2D::new((m as u32, q as u32), (32, 1), 0))
                .map_err(|e| e.to_string())?;
            for variant in ["base", "prefetch", "split-kv"] {
                let mut y = from(&vec![Bf16::from_bits(0xffff); n])?;
                let mut invoke = || {
                    if variant == "split-kv" {
                        module
                            .partial_gqa_attention(
                                &stream, &partial, &x, &k, &v, &pos, &seq, &mut temp, m as u32,
                                q as u32, kv as u32, 128, len as u32, scale, parts,
                            )
                            .map_err(|e| e.to_string())?;
                        module
                            .merge_gqa_attention(
                                &stream, &merge, &temp, &pos, &mut y, m as u32, q as u32, parts,
                            )
                            .map_err(|e| e.to_string())
                    } else if variant == "prefetch" {
                        module
                            .prefetch_gqa_attention(
                                &stream, &read, &x, &k, &v, &pos, &seq, &mut y, m as u32, q as u32,
                                kv as u32, 128, len as u32, scale,
                            )
                            .map_err(|e| e.to_string())
                    } else {
                        module
                            .batched_gqa_attention_small_m(
                                &stream, &normal, &x, &k, &v, &pos, &seq, &mut y, m as u32,
                                q as u32, kv as u32, 128, len as u32, scale,
                            )
                            .map_err(|e| e.to_string())
                    }
                };
                for _ in 0..3 {
                    invoke()?;
                }
                let iter = (128000 / (len * m)).clamp(4, 32);
                let mut times = [0.; 7];
                for time in &mut times {
                    let start = stream.record_event(Some(0)).map_err(|e| e.to_string())?;
                    for _ in 0..iter {
                        invoke()?;
                    }
                    let end = stream.record_event(Some(0)).map_err(|e| e.to_string())?;
                    end.synchronize().map_err(|e| e.to_string())?;
                    *time = start.elapsed_ms(&end).map_err(|e| e.to_string())? as f64 * 1000.
                        / iter as f64;
                }
                times.sort_by(f64::total_cmp);
                let us = times[3];
                let output = y.to_host_vec(&stream).map_err(|e| e.to_string())?;
                assert!(output.iter().all(|x| x.to_f32().is_finite()));
                if variant == "base" {
                    base = us;
                    reference = output;
                    continue;
                }
                let diff = reference
                    .iter()
                    .zip(&output)
                    .filter(|(a, b)| a != b)
                    .count();
                let mut sum = 0.;
                let mut accum = [0f64; 128];
                for j in 0..len {
                    let i = ((m - 1) * len + j) * kv * 128;
                    let dot: f64 = (0..128)
                        .map(|d| queries[d].to_f32() as f64 * keys[i + d].to_f32() as f64)
                        .sum();
                    let prob = (dot * scale as f64).exp();
                    sum += prob;
                    for d in 0..128 {
                        accum[d] += prob * values[i + d].to_f32() as f64;
                    }
                }
                let error = (0..128)
                    .map(|d| (output[d].to_f32() as f64 - accum[d] / sum).abs())
                    .fold(0., f64::max);
                let delta = reference
                    .iter()
                    .zip(&output)
                    .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                    .fold(0., f32::max);
                println!(
                    "{m},{q},{kv},{len},{},{base:.5},{variant},{us:.5},{n},{diff},{delta:.9},{error:.9},{parts}",
                    usize::from(ragged),
                );
                if error > 0.01 || delta > 0.01 || (variant == "prefetch" && diff > 0) {
                    return Err("reference attention mismatch".into());
                }
            }
        }
    }
    Ok(())
}

/// The same queries are scattered to both contiguous and strided KV slots.
/// Unwritten regions are compared as well, so an extra store is an error.
pub fn rope() -> Result<(), String> {
    let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
    let stream = ctx.new_stream().map_err(|e| e.to_string())?;
    let module = kernels::load_module(&ctx).map_err(|e| e.to_string())?;
    let module = unsafe { fused::gpu::from_module(module) }.map_err(|e| e.to_string())?;
    println!("rows,heads,kv_heads,norm,theta,elements,diff,base_us,warp_us");
    for &(m, q, kv) in &[
        (1, 16, 2),
        (13, 8, 2),
        (127, 12, 3),
        (320, 32, 4),
        (512, 64, 8),
        (1024, 16, 2),
        (2051, 24, 6),
    ] {
        let from = |x: &[Bf16]| DeviceBuffer::from_host(&stream, x).map_err(|e| e.to_string());
        let x = from(&data(m * (q + 2 * kv) * 128, 56239))?;
        let wq = from(&data(128, 1985))?;
        let wk = from(&data(128, 25834))?;
        let slots = m.min(3);
        let len = m.div_ceil(slots) + if m == 1 { 16384 } else { 5 };
        let positions: Vec<_> = (0..m).map(|i| (len - 1 - i / slots) as u32).collect();
        let seqs: Vec<_> = (0..m).map(|i| (i % slots) as u32).collect();
        let pos = DeviceBuffer::from_host(&stream, &positions).map_err(|e| e.to_string())?;
        let seq = DeviceBuffer::from_host(&stream, &seqs).map_err(|e| e.to_string())?;
        let block = module
            .prepare_qk_norm_rope_kv_scatter::<Bf16>(LaunchConfig2D::new(
                (m as u32, (q + kv) as u32),
                (128, 1),
                0,
            ))
            .map_err(|e| e.to_string())?;
        let warp = module
            .prepare_warp_qk_norm_rope(LaunchConfig2D::new(
                (m as u32, (q + kv).div_ceil(4) as u32),
                (128, 1),
                0,
            ))
            .map_err(|e| e.to_string())?;
        for (norm, theta) in [(1, 1e6f32), (0, 1e6), (1, 10000.0), (0, 500000.0)] {
            let mut reference = vec![];
            let mut ts = [0.0; 2];
            for route in 0..=1 {
                let mut y = from(&vec![Bf16::from_bits(0x3e81); m * q * 128])?;
                let mut k = from(&vec![Bf16::from_bits(0x3e81); slots * len * kv * 128])?;
                let mut v = from(&vec![Bf16::from_bits(0x3e81); slots * len * kv * 128])?;
                let mut invoke = || {
                    if route == 0 {
                        module
                            .qk_norm_rope_kv_scatter::<Bf16>(
                                &stream, &block, &x, &wq, &wk, &pos, &seq, &mut y, &mut k, &mut v,
                                m as u32, q as u32, kv as u32, 128, len as u32, norm, 1e-6, theta,
                            )
                            .map_err(|e| e.to_string())
                    } else {
                        module
                            .warp_qk_norm_rope(
                                &stream, &warp, &x, &wq, &wk, &pos, &seq, &mut y, &mut k, &mut v,
                                m as u32, q as u32, kv as u32, 128, len as u32, norm, 1e-6, theta,
                            )
                            .map_err(|e| e.to_string())
                    }
                };
                for _ in 0..4 {
                    invoke()?;
                }
                let mut times = [0.0; 7];
                for us in &mut times {
                    let start = stream.record_event(Some(0)).map_err(|e| e.to_string())?;
                    for _ in 0..16 {
                        invoke()?;
                    }
                    let end = stream.record_event(Some(0)).map_err(|e| e.to_string())?;
                    end.synchronize().map_err(|e| e.to_string())?;
                    *us = start.elapsed_ms(&end).map_err(|e| e.to_string())? as f64 * 1000. / 16.;
                }
                times.sort_by(f64::total_cmp);
                ts[route] = times[3];
                let mut buf = vec![];
                for arr in [&y, &k, &v] {
                    buf.extend(arr.to_host_vec(&stream).map_err(|e| e.to_string())?);
                }
                if route == 0 {
                    reference = buf;
                } else {
                    let n = reference.len();
                    let diff = reference.iter().zip(&buf).filter(|(a, b)| a != b).count();
                    println!(
                        "{m},{q},{kv},{norm},{theta},{n},{diff},{:.5},{:.5}",
                        ts[0], ts[1]
                    );
                    if diff != 0 {
                        return Err("warp RoPE did not reproduce the original kernel".into());
                    }
                }
            }
        }
    }
    Ok(())
}
