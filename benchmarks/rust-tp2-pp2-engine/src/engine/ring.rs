//! One DMA staging area per outstanding pipeline slot. The coordinator
//! recycles a slot only after all final-stage ranks acknowledge completion.
use super::worker::WorkerOutput;
use crate::distributed::p2p::{memcpy_dtoh_async_prefix, memcpy_htod_prefix};
use crate::runtime::kv_cache::ScratchBuffers;
use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, DriverError, PinnedHostBuffer};
use std::sync::{
    Arc,
    mpsc::{self, Receiver, Sender},
};

pub(super) struct Slot {
    host: PinnedHostBuffer<u32>,
    tokens: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
    sequences: DeviceBuffer<u32>,
    indices: DeviceBuffer<u32>,
    vals: Option<DeviceBuffer<f32>>,
    ids: Option<DeviceBuffer<u32>>,
}
impl Slot {
    pub fn new(stream: &CudaStream, s: &ScratchBuffers) -> Result<Self, DriverError> {
        let n = s.max_batch_tokens;
        let m = s.max_sample_seqs;
        Ok(Self {
            host: PinnedHostBuffer::zeroed(stream.context(), 3 * n + m)?,
            tokens: DeviceBuffer::zeroed(stream, n)?,
            positions: DeviceBuffer::zeroed(stream, n)?,
            sequences: DeviceBuffer::zeroed(stream, n)?,
            indices: DeviceBuffer::zeroed(stream, m)?,
            vals: s
                .argmax_vals
                .as_ref()
                .map(|_| DeviceBuffer::zeroed(stream, m))
                .transpose()?,
            ids: s
                .argmax_ids
                .as_ref()
                .map(|_| DeviceBuffer::zeroed(stream, m))
                .transpose()?,
        })
    }
    // Keep each graph's device addresses stable, even when slots finish out of order.
    pub fn swap(&mut self, s: &mut ScratchBuffers) {
        use std::mem::swap;
        swap(&mut self.tokens, &mut s.token_ids);
        swap(&mut self.positions, &mut s.positions);
        swap(&mut self.sequences, &mut s.seq_ids);
        swap(&mut self.indices, &mut s.sample_indices);
        swap(&mut self.vals, &mut s.argmax_vals);
        swap(&mut self.ids, &mut s.argmax_ids);
    }
    pub fn upload(
        &mut self,
        stream: &CudaStream,
        s: &ScratchBuffers,
        inputs: [&[u32]; 4],
    ) -> Result<(), String> {
        let mut host = self.host.as_mut_slice();
        for (src, dst) in
            inputs
                .into_iter()
                .zip([&s.token_ids, &s.positions, &s.seq_ids, &s.sample_indices])
        {
            if src.is_empty() {
                continue;
            }
            if src.len() > dst.len() {
                return Err("slot input exceeds staging capacity".into());
            }
            let (part, tail) = host.split_at_mut(src.len());
            part.copy_from_slice(src);
            // The slot owns this pinned storage until downstream acknowledgement.
            unsafe { memcpy_htod_prefix(dst.cu_deviceptr(), part, stream, false) }
                .map_err(|e| e.to_string())?;
            host = tail;
        }
        Ok(())
    }
}

struct Samples {
    vals: PinnedHostBuffer<f32>,
    ids: PinnedHostBuffer<u32>,
}
struct Pending {
    ready: CudaEvent,
    samples: Samples,
    slot: usize,
    step_id: usize,
    count: usize,
}
pub(super) struct Drain {
    pool: Receiver<Samples>,
    submit: Option<Sender<Pending>>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Drain {
    pub fn new(
        ctx: &Arc<CudaContext>,
        slots: usize,
        capacity: usize,
        tp_rank: usize,
        coord: Sender<WorkerOutput>,
    ) -> Result<Self, String> {
        let (give, pool) = mpsc::channel();
        let (submit, work) = mpsc::channel::<Pending>();
        for _ in 0..slots {
            give.send(Samples {
                vals: PinnedHostBuffer::zeroed(ctx, capacity).map_err(|e| e.to_string())?,
                ids: PinnedHostBuffer::zeroed(ctx, capacity).map_err(|e| e.to_string())?,
            })
            .unwrap();
        }
        let thread = std::thread::Builder::new()
            .name("pp-completion".into())
            .spawn(move || {
                for Pending {
                    ready,
                    samples,
                    slot,
                    step_id,
                    count,
                } in work
                {
                    let result = match ready.synchronize() {
                        Err(e) => WorkerOutput::Error(e.to_string()),
                        Ok(()) if count == 0 => WorkerOutput::ChunkDone {
                            slot,
                            step_id,
                            tp_rank,
                        },
                        Ok(()) => WorkerOutput::Sampled {
                            slot,
                            step_id,
                            tp_rank,
                            vals: samples.vals.as_slice()[..count].to_vec(),
                            ids: samples.ids.as_slice()[..count].to_vec(),
                        },
                    };
                    let _ = give.send(samples);
                    let _ = coord.send(result);
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            pool,
            submit: Some(submit),
            thread: Some(thread),
        })
    }
    pub fn queue(
        &self,
        stream: &CudaStream,
        s: &ScratchBuffers,
        slot: usize,
        step_id: usize,
        count: usize,
    ) -> Result<(), String> {
        let mut samples = self.pool.recv().map_err(|_| "completion worker stopped")?;
        let mut copy = || -> Result<CudaEvent, String> {
            if count > 0 {
                // Ownership moves to the completion thread until both DMAs finish.
                unsafe {
                    memcpy_dtoh_async_prefix(
                        &mut samples.vals.as_mut_slice()[..count],
                        s.argmax_vals.as_ref().unwrap().cu_deviceptr(),
                        stream,
                    )
                    .map_err(|e| e.to_string())?;
                    memcpy_dtoh_async_prefix(
                        &mut samples.ids.as_mut_slice()[..count],
                        s.argmax_ids.as_ref().unwrap().cu_deviceptr(),
                        stream,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            stream.record_event(None).map_err(|e| e.to_string())
        };
        let ready = copy().inspect_err(|_| {
            let _ = stream.synchronize();
        })?;
        self.submit
            .as_ref()
            .unwrap()
            .send(Pending {
                ready,
                samples,
                slot,
                step_id,
                count,
            })
            .map_err(|_| {
                let _ = stream.synchronize();
                "completion worker stopped".to_string()
            })
    }
}
impl Drop for Drain {
    fn drop(&mut self) {
        self.submit.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
