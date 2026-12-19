//! Keep two or more sets of rows in flight through *whole* sublayers.
//!
//! On the compute stream, A attention, B attention, A MLP, B MLP ... Each
//! output projection releases its own rows to the reduction stream. Rejoin
//! just before those same rows enter their next sublayer. Intermediate GEMM
//! scratch is shared on the compute stream. Hidden and projection rows are
//! disjoint until the rejoin. We never split a projection's output dimension.
use super::*;
use cuda_core::DeviceBuffer;
use std::ops::Range;

struct Lane {
    start: usize,
    rows: usize,
    tree: Option<[crate::kernels::cuda_ffi::Tp4Reduce; 2]>,
    norm: DeviceBuffer<Bf16>,
    hidden: DeviceBuffer<Bf16>,
    delta: [DeviceBuffer<Bf16>; 2],
    seq: DeviceBuffer<u32>,
    pos: DeviceBuffer<u32>,
    spans: Vec<PrefillSpan>,
    ready: Option<CudaEvent>,
}

// The generated Rust kernel wrappers expect DeviceBuffer. Clone the typed
// slice's backing storage, preserving the allocation tracker and ownership.
// Safety: callers here use initialized disjoint row slices of the same type.
// All compute uses a single stream; raw NCCL writes are fenced explicitly.
unsafe fn view<T>(buf: &DeviceBuffer<T>, range: Range<usize>) -> Result<DeviceBuffer<T>, String> {
    let slice = buf.slice(range).map_err(|e| e.to_string())?;
    unsafe { DeviceBuffer::from_storage(slice.storage().clone(), slice.len()) }
        .map_err(|e| e.to_string())
}

fn clip(spans: &[PrefillSpan], first: usize, end: usize) -> Vec<PrefillSpan> {
    spans
        .iter()
        .filter_map(|s| {
            let base = s.offset as usize;
            let start = first.max(base);
            let stop = end.min(base + s.length as usize);
            (start < stop).then(|| PrefillSpan {
                offset: (start - first) as u32,
                seq: s.seq,
                position: s.position + (start - base) as u32,
                length: (stop - start) as u32,
            })
        })
        .collect()
}

fn wait(stream: &CudaStream, event: &CudaEvent) -> Result<(), String> {
    stream_wait_event_cross_ctx(stream, event).map_err(|e| e.to_string())
}

impl GpuWorker {
    pub(super) fn interleave(
        &mut self,
        slot: usize,
        rows: usize,
        layers: Range<usize>,
        spans: &[PrefillSpan],
    ) -> Result<bool, String> {
        let decode = spans.is_empty();
        let Some((groups, width)) = self.plan.lanes(rows, decode) else {
            return Ok(false);
        };
        if self.cfg.head_dim != 128 || layers.is_empty() {
            return Ok(false);
        }
        let pair = if self.placement.tp_size == 2 && self.plan.tp2_prompt() && !decode {
            Some((
                self.tp2_peer.as_ref().ok_or("missing TP2 peer")?,
                self.fence.as_ref().ok_or("missing TP2 fence")?,
            ))
        } else if self.nccl.is_none() && !self.plan.tree4 {
            return Ok(false);
        } else {
            None
        };
        let h = self.cfg.hidden_size;
        let tp = self.placement.tp_size;
        let q = self.cfg.num_attention_heads / tp;
        let kv = self.cfg.num_key_value_heads / tp;
        let hd = self.cfg.head_dim;
        let inter = self.cfg.intermediate_size / tp;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1. / (hd as f32).sqrt();
        let mut lanes = Vec::with_capacity(groups);
        for group in 0..groups {
            let start = group * width;
            let end = if group + 1 == groups {
                rows
            } else {
                start + width
            };
            let range = start * h..end * h;
            let sc = &self.scratch;
            // Views are never accessed through their parents while in flight.
            lanes.push(unsafe {
                Lane {
                    start,
                    rows: end - start,
                    tree: if self.plan.tree4 {
                        Some([
                            self.tree_args(start, end - start, 0)?,
                            self.tree_args(start, end - start, 1)?,
                        ])
                    } else {
                        None
                    },
                    norm: view(&sc.norm_buf, range.clone())?,
                    hidden: view(&sc.hidden_slots[slot], range.clone())?,
                    delta: [
                        view(&sc.proj_out_bufs[0], range.clone())?,
                        view(&sc.proj_out_bufs[1], range)?,
                    ],
                    seq: view(&sc.seq_ids, start..end)?,
                    pos: view(&sc.positions, start..end)?,
                    spans: clip(spans, start, end),
                    ready: None,
                }
            });
        }
        let compute = &self.stream;
        let reduce = if self.plan.serial {
            compute
        } else {
            &self.reduction_stream
        };
        let exchange = if self.plan.tree_copy {
            Some(Exchange {
                peer: self.tp4_peer.as_ref().ok_or("missing TP4 peer")?,
                fast: self.fence.as_ref().ok_or("missing TP4 sibling fence")?,
                slow: self
                    .pcie_fence
                    .as_ref()
                    .ok_or("missing TP4 cross-pair fence")?,
                lib: self.cuda_lib,
            })
        } else {
            None
        };
        let module = &self.fused_mod;
        let sc = &mut self.scratch;
        let mut comm = self.nccl.as_mut();
        let mut gemm =
            |x: &DeviceBuffer<Bf16>, w: &DeviceBuffer<Bf16>, y: &DeviceBuffer<Bf16>, m, n, k| {
                unsafe {
                    self.cublas.linear_raw::<Bf16>(
                        compute,
                        x.cu_deviceptr(),
                        w.cu_deviceptr(),
                        y.cu_deviceptr(),
                        m,
                        n,
                        k,
                        1.,
                        0.,
                    )
                }
                .map_err(|e| e.to_string())
            };
        for layer in layers.clone() {
            let w = &self.weights.layers[layer];
            for sub in 0..2 {
                for lane in &mut lanes {
                    let m = lane.rows;
                    let n = m as u32;
                    if let Some(event) = lane.ready.take() {
                        wait(compute, &event)?;
                    }
                    if sub != 0 || layer != layers.start {
                        let weight = if sub == 0 {
                            &w.input_layernorm
                        } else {
                            &w.post_attention_layernorm
                        };
                        if pair.is_some() {
                            unsafe {
                                self.cuda_lib.p2p_add2_rmsnorm_vec8(
                                    compute,
                                    lane.hidden.cu_deviceptr(),
                                    lane.delta[1 - sub].cu_deviceptr(),
                                    sc.embed_buf.cu_deviceptr() + (lane.start * h * 2) as u64,
                                    weight.cu_deviceptr(),
                                    lane.norm.cu_deviceptr(),
                                    m,
                                    h,
                                    eps,
                                )?;
                            }
                        } else {
                            let launch = module
                                .prepare_add_rmsnorm::<Bf16>(LaunchConfig1D::new(
                                    n,
                                    if h >= 512 { 512 } else { 256 },
                                    0,
                                ))
                                .map_err(|e| e.to_string())?;
                            module
                                .add_rmsnorm::<Bf16>(
                                    compute,
                                    &launch,
                                    &mut lane.hidden,
                                    &lane.delta[1 - sub],
                                    weight,
                                    &mut lane.norm,
                                    n,
                                    h as u32,
                                    eps,
                                )
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    if sub == 0 {
                        gemm(
                            &lane.norm,
                            &w.qkv_weight,
                            &sc.qkv_buf,
                            m,
                            (q + 2 * kv) * hd,
                            h,
                        )?;
                        if self.plan.warp_rope {
                            let launch = module
                                .prepare_warp_qk_norm_rope(LaunchConfig2D::new(
                                    (n, (q + kv).div_ceil(4) as u32),
                                    (hd as u32, 1),
                                    0,
                                ))
                                .map_err(|e| e.to_string())?;
                            module
                                .warp_qk_norm_rope(
                                    compute,
                                    &launch,
                                    &sc.qkv_buf,
                                    &w.q_norm,
                                    &w.k_norm,
                                    &lane.pos,
                                    &lane.seq,
                                    &mut sc.q_buf,
                                    &mut self.kv.k[layer],
                                    &mut self.kv.v[layer],
                                    n,
                                    q as u32,
                                    kv as u32,
                                    hd as u32,
                                    self.kv.seq_stride as u32,
                                    u32::from(w.has_qk_norm),
                                    eps,
                                    self.cfg.rope_theta,
                                )
                                .map_err(|e| e.to_string())?;
                        } else {
                            let launch = module
                                .prepare_qk_norm_rope_kv_scatter::<Bf16>(LaunchConfig2D::new(
                                    (n, (q + kv) as u32),
                                    (hd as u32, 1),
                                    0,
                                ))
                                .map_err(|e| e.to_string())?;
                            module
                                .qk_norm_rope_kv_scatter::<Bf16>(
                                    compute,
                                    &launch,
                                    &sc.qkv_buf,
                                    &w.q_norm,
                                    &w.k_norm,
                                    &lane.pos,
                                    &lane.seq,
                                    &mut sc.q_buf,
                                    &mut self.kv.k[layer],
                                    &mut self.kv.v[layer],
                                    n,
                                    q as u32,
                                    kv as u32,
                                    hd as u32,
                                    self.kv.seq_stride as u32,
                                    u32::from(w.has_qk_norm),
                                    eps,
                                    self.cfg.rope_theta,
                                )
                                .map_err(|e| e.to_string())?;
                        }
                        // A span may cross a lane boundary. Earlier K/V scatter
                        // and all attention stay in prompt order on compute.
                        unsafe {
                            let (x, k, v, o) = (
                                sc.q_buf.cu_deviceptr(),
                                self.kv.k[layer].cu_deviceptr(),
                                self.kv.v[layer].cu_deviceptr(),
                                sc.attn_out_buf.cu_deviceptr(),
                            );
                            if decode {
                                self.cuda_lib.flash_decode_gqa_bf16_hd128(
                                    compute,
                                    x,
                                    k,
                                    v,
                                    lane.pos.cu_deviceptr(),
                                    lane.seq.cu_deviceptr(),
                                    o,
                                    m,
                                    q,
                                    kv,
                                    self.kv.seq_stride,
                                    scale,
                                    self.plan.decode_parts,
                                )?;
                            } else {
                                self.cuda_lib.packed_prefill(
                                    compute,
                                    x,
                                    k,
                                    v,
                                    o,
                                    &lane.spans,
                                    lane.pos.cu_deviceptr(),
                                    lane.seq.cu_deviceptr(),
                                    self.plan.hybrid,
                                    self.plan.decode_parts,
                                    q,
                                    kv,
                                    self.kv.seq_stride,
                                    scale,
                                )?;
                            }
                        }
                        gemm(&sc.attn_out_buf, &w.o_proj, &lane.delta[0], m, h, q * hd)?;
                    } else {
                        gemm(
                            &lane.norm,
                            &w.gate_up_weight,
                            &sc.gate_up_buf,
                            m,
                            2 * inter,
                            h,
                        )?;
                        let units = if inter % 4 == 0 {
                            m * inter / 4
                        } else {
                            m * inter
                        };
                        let launch = module
                            .prepare_swiglu_n::<Bf16>(LaunchConfig1D::new(
                                units.div_ceil(256) as u32,
                                256,
                                0,
                            ))
                            .map_err(|e| e.to_string())?;
                        module
                            .swiglu_n::<Bf16>(
                                compute,
                                &launch,
                                &sc.gate_up_buf,
                                &mut sc.swiglu_buf,
                                n,
                                inter as u32,
                            )
                            .map_err(|e| e.to_string())?;
                        gemm(&sc.swiglu_buf, &w.down_proj, &lane.delta[1], m, h, inter)?;
                    }
                    if !self.plan.serial {
                        wait(
                            reduce,
                            &compute.record_event(None).map_err(|e| e.to_string())?,
                        )?;
                    }
                    if let Some((peer, fence)) = pair {
                        // A release event from each rank precedes the pull. Both
                        // consumers have read the previous sublayer before the
                        // next exchange, so one local receive row per hidden
                        // row suffices. Projections alternate two source buffers.
                        // The first rendezvous protects the last embedding read.
                        fence.rendezvous_into(compute, reduce)?;
                        let offset = (lane.start * h * 2) as u64;
                        unsafe {
                            memcpy_peer_async(
                                sc.embed_buf.cu_deviceptr() + offset,
                                &self.ctx,
                                peer.proj_out_ptrs[sub] + offset,
                                &peer.context,
                                m * h * 2,
                                reduce,
                            )
                        }
                        .map_err(|e| format!("TP2 projection copy: {e}"))?;
                    } else if let Some(args) = lane.tree {
                        if let Some(xfer) = &exchange {
                            xfer.sum(compute, reduce, args[sub])?;
                        } else {
                            unsafe {
                                self.cuda_lib.tp4_reduce(
                                    reduce,
                                    args[sub],
                                    self.copy_pipe.as_ref(),
                                )?
                            };
                        }
                    } else {
                        let delta = lane.delta[sub].cu_deviceptr();
                        unsafe {
                            comm.as_mut()
                                .ok_or("missing TP communicator")?
                                .all_reduce_raw::<Bf16>(delta, delta, m * h, NcclRedOp::Sum, reduce)
                        }
                        .map_err(|e| e.to_string())?;
                    }
                    if !self.plan.serial {
                        lane.ready = Some(reduce.record_event(None).map_err(|e| e.to_string())?);
                    }
                }
            }
        }
        for mut lane in lanes {
            if let Some(event) = lane.ready {
                wait(compute, &event)?;
            }
            let elems = (lane.rows * h) as u32;
            if pair.is_some() {
                let launch = module
                    .prepare_p2p_add2_inplace_n::<Bf16>(LaunchConfig1D::new(
                        elems.div_ceil(256),
                        256,
                        0,
                    ))
                    .map_err(|e| e.to_string())?;
                module
                    .p2p_add2_inplace_n::<Bf16>(
                        compute,
                        &launch,
                        &mut lane.hidden,
                        &lane.delta[1],
                        sc.embed_buf.cu_deviceptr() + (lane.start * h * 2) as u64,
                        elems,
                    )
                    .map_err(|e| e.to_string())?;
                continue;
            }
            let launch = module
                .prepare_add_inplace_n::<Bf16>(LaunchConfig1D::new(elems.div_ceil(256), 256, 0))
                .map_err(|e| e.to_string())?;
            module
                .add_inplace_n::<Bf16>(compute, &launch, &mut lane.hidden, &lane.delta[1], elems)
                .map_err(|e| e.to_string())?;
        }
        Ok(true)
    }
}

// All transfers go through the DMA engines, including the ones within a
// fast pair. Each rank is responsible for half the output. Event exchange
// orders the copies without a polling CTA competing with the next GEMM.
// As in the push version, attention and MLP have separate receive buffers.
pub(super) struct Exchange<'a> {
    pub peer: &'a Tp4Peer,
    pub fast: &'a PeerFence,
    pub slow: &'a PeerFence,
    pub lib: &'a ChugCudaLib,
}

impl Exchange<'_> {
    pub(super) fn sum(
        &self,
        compute: &CudaStream,
        transfer: &CudaStream,
        a: crate::kernels::cuda_ffi::Tp4Reduce,
    ) -> Result<(), String> {
        let bytes = a.elements as usize; // half of a BF16 tensor
        let local = transfer.context();
        let peer = &self.peer;
        let offset = ((a.rank & 1) as usize * bytes) as u64;
        let from_sibling = a.partial + bytes as u64;
        self.fast.rendezvous_into(compute, transfer)?;
        // The first half of partial holds this pair's local sum. Use the
        // other half for the reduction input fetched from the sibling.
        unsafe {
            memcpy_peer_async(
                from_sibling,
                local,
                a.sibling + offset,
                &peer.nvlink_ctx,
                bytes,
                transfer,
            )
            .map_err(|e| e.to_string())?;
            self.lib.p2p_pair_sum_vec8(
                transfer,
                a.local + offset,
                from_sibling,
                a.partial,
                bytes / 2,
            )?;
            memcpy_peer_async(a.remote, &peer.pcie_ctx, a.partial, local, bytes, transfer)
                .map_err(|e| e.to_string())?;
        }
        self.slow.rendezvous(transfer)?;
        // Write both replicas. Neither rank modifies its sibling's half.
        unsafe {
            self.lib.p2p_pair_sum_vec8(
                transfer,
                a.partial,
                a.incoming,
                a.local + offset,
                bytes / 2,
            )?;
            memcpy_peer_async(
                a.sibling + offset,
                &peer.nvlink_ctx,
                a.local + offset,
                local,
                bytes,
                transfer,
            )
            .map_err(|e| e.to_string())?;
        }
        self.fast.rendezvous(transfer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_keeps_original_kv_positions_and_local_offsets() {
        let spans = [
            PrefillSpan {
                offset: 0,
                seq: 8,
                position: 13,
                length: 5,
            },
            PrefillSpan {
                offset: 5,
                seq: 2,
                position: 0,
                length: 10,
            },
            PrefillSpan {
                offset: 15,
                seq: 8,
                position: 18,
                length: 2,
            },
        ];
        let clipped = clip(&spans, 3, 11);
        let parts: Vec<_> = clipped
            .iter()
            .map(|s| (s.offset, s.seq, s.position, s.length))
            .collect();
        assert_eq!(parts, [(0, 8, 16, 2), (2, 2, 0, 6)]);
        let end = clip(&spans, 11, 17);
        assert_eq!((end[0].offset, end[0].position, end[0].length), (0, 6, 4));
        assert_eq!((end[1].offset, end[1].position, end[1].length), (4, 18, 2));
    }

    #[test]
    fn independent_lane_widths_and_decode_threshold() {
        let mut plan = KernelPlan::parse("paired+dual=128").unwrap();
        assert_eq!(plan.lanes(512, false), None);
        plan.split = 247;
        assert_eq!(plan.lanes(512, false), Some((2, 247)));
        assert_eq!(plan.lanes(127, true), None);
        assert_eq!(plan.lanes(128, true), Some((2, 64)));
        assert_eq!(plan.lanes(145, true), Some((2, 80)));
        plan.split = usize::MAX;
        assert_eq!(plan.lanes(512, false), None);
        assert_eq!(KernelPlan::parse("paired").unwrap().lanes(512, true), None);
        assert_eq!(
            KernelPlan::parse("dual=128").unwrap().lanes(512, false),
            None
        );
    }

    #[test]
    fn rejects_conflicting_transports_and_schedules() {
        for bad in [
            "paired+interleave3",
            "serial9",
            "prompt1",
            "dual=63",
            "dual=77+interleave2",
            "staged+striped",
            "tree4-ce+tree4",
            "tree4-ce+tree4-stream",
            "push4+signal4",
            "tree4-copy+graph4",
            "unknown",
        ] {
            assert!(KernelPlan::parse(bad).is_err(), "{bad}");
        }
        let stream = KernelPlan::parse("paired+tree4-stream").unwrap();
        assert!(
            stream.tree_dma
                && stream.tree_stream
                && stream.tree4
                && stream.graph4
                && !stream.valid_for_link()
        );
        let ce = KernelPlan::parse("paired+tree4-ce").unwrap();
        assert!(ce.tree_dma && ce.tree4 && ce.graph4 && ce.pair_chunks);
    }
}
