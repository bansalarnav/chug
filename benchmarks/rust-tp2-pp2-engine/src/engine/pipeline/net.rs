//! Two-stage pipeline over ordered TCP connections, one per TP rank.
//! Use authenticated tunnels between trusted nodes. No CUDA pointers go on the wire.
use super::*;
use crate::distributed::p2p::{
    memcpy_dtoh_async_prefix, memcpy_htod_prefix, stream_wait_event_cross_ctx,
};
use cuda_core::{CudaStream, PinnedHostBuffer};
use std::{
    io::{Read, Write},
    net::{Shutdown, TcpStream},
    time::Duration,
};

#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct Link {
    /// Zero sends one complete activation. Otherwise send at most this many rows per tile.
    pub rows: usize,
    /// Aggregate simulated payload bandwidth across both ranks, zero for unpaced.
    pub mbps: u32,
    pub delay_us: u32,
}
type SharedLink = Arc<std::sync::RwLock<Link>>;
pub(super) struct Node {
    pub stage: usize,
    pub sockets: Vec<TcpStream>,
    pub link: SharedLink,
}

impl PipelineEngine {
    /// Logical TP2+PP2 with GPUs 0 and 1 local to this process. Receivers
    /// run until the first stage drains and closes both rank connections.
    pub fn run_node(
        path: &Path,
        stage: usize,
        sockets: Vec<TcpStream>,
        seqs: usize,
        len: usize,
        chunk: usize,
        drive: impl FnOnce(&mut Self, SharedLink) -> Result<(), String>,
    ) -> Result<(), String> {
        if stage > 1 || sockets.len() != 2 || seqs == 0 || chunk == 0 || len == 0 {
            return Err("expected two ranks and two stages".into());
        }
        for s in &sockets {
            s.set_nodelay(true).map_err(err)?;
            s.set_read_timeout(Some(Duration::from_secs(120)))
                .map_err(err)?;
            s.set_write_timeout(Some(Duration::from_secs(120)))
                .map_err(err)?;
        }
        let link = SharedLink::default();
        let node = Node {
            stage,
            sockets,
            link: link.clone(),
        };
        let cfg = ModelConfig::from_dir(path)?;
        cfg.validate_tp(2)?;
        let mut engine = Self::start(
            cfg,
            ParallelConfig::new(2, 2, vec![0, 1, 0, 1])?,
            seqs,
            len,
            chunk,
            Some(Arc::new(SafetensorsStore::open(path)?)),
            None,
            Some(node),
        )?;
        if stage == 0 {
            return drive(&mut engine, link);
        }
        // The backend sends samples directly on the rank sockets.
        match engine.coord_rx.recv() {
            Err(_) => Ok(()),
            Ok(WorkerOutput::Error(e)) => Err(e),
            _ => Err("unexpected local output".into()),
        }
    }
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn write<T: serde::Serialize>(socket: &mut TcpStream, v: &T) -> Result<(), String> {
    let bytes = serde_json::to_vec(v).map_err(err)?;
    socket
        .write_all(&(bytes.len() as u32).to_le_bytes())
        .map_err(err)?;
    socket.write_all(&bytes).map_err(err)
}
fn read<T: serde::de::DeserializeOwned>(socket: &mut TcpStream) -> Result<Option<T>, String> {
    let mut buf = [0; 4];
    socket.read_exact(&mut buf).map_err(err)?;
    let n = u32::from_le_bytes(buf) as usize;
    if n == 0 {
        return Ok(None);
    }
    if n > 1024 * 1024 {
        return Err("oversized metadata".into());
    }
    let mut data = vec![0; n];
    socket.read_exact(&mut data).map_err(err)?;
    serde_json::from_slice(&data).map(Some).map_err(err)
}
struct Io {
    stream: Arc<CudaStream>,
    slots: Vec<u64>,
    width: usize,
    seqs: usize,
    limit: usize,
    max: usize,
    link: SharedLink,
}
impl Io {
    fn send(
        &self,
        s: &mut TcpStream,
        rx: Receiver<StageHandoff>,
        buf: &mut PinnedHostBuffer<u8>,
    ) -> Result<(), String> {
        for StageHandoff {
            meta,
            ready_event,
            tiles,
        } in rx
        {
            let link = *self.link.read().map_err(err)?;
            let size = self.width * meta.n_tokens;
            let tile = if link.rows == 0 {
                size
            } else {
                link.rows.min(meta.n_tokens) * self.width
            };
            if tiles.is_empty() {
                stream_wait_event_cross_ctx(&self.stream, &ready_event).map_err(err)?;
            } else if tiles.len() != size.div_ceil(tile) {
                return Err("link changed mid-step".into());
            }
            let mut events = Vec::new();
            for (i, b) in buf.as_mut_slice()[..size].chunks_mut(tile).enumerate() {
                if let Some(e) = tiles.get(i) {
                    stream_wait_event_cross_ctx(&self.stream, e).map_err(err)?;
                }
                unsafe {
                    memcpy_dtoh_async_prefix(
                        b,
                        self.slots[meta.slot] + (i * tile) as u64,
                        &self.stream,
                    )
                }
                .map_err(err)?;
                events.push((b, self.stream.record_event(None).map_err(err)?));
            }
            write(s, &(link, &meta))?;
            let mut due = None;
            for (b, e) in events {
                e.synchronize().map_err(err)?;
                // Serialization time accumulates over a payload, latency once per message.
                let deadline = due.get_or_insert_with(|| {
                    Instant::now() + Duration::from_micros(link.delay_us as u64)
                });
                if link.mbps > 0 {
                    *deadline +=
                        Duration::from_secs_f64((b.len() * 16) as f64 / (link.mbps as f64 * 1e6));
                }
                thread::sleep(deadline.saturating_duration_since(Instant::now()));
                s.write_all(b).map_err(err)?;
            }
        }
        s.write_all(&[0; 4]).map_err(err)
    }
    fn receive(
        &self,
        s: &mut TcpStream,
        tx: Sender<StageHandoff>,
        buf: &mut PinnedHostBuffer<u8>,
    ) -> Result<(), String> {
        while let Some((link, meta)) = read::<(Link, MicrobatchMeta)>(s)? {
            let n = meta.n_tokens;
            if n == 0
                || n > self.max
                || meta.slot >= self.slots.len()
                || meta.positions.len() != n
                || meta.seq_ids.len() != n
                || meta.positions.iter().any(|&i| i as usize >= self.limit)
                || meta.seq_ids.iter().any(|&i| i as usize >= self.seqs)
                || meta.sample_indices.len() > self.seqs
                || meta.sample_indices.iter().any(|&i| i as usize >= n)
                || !meta.plan.valid_for_link()
                || meta.boundary != Boundary::Dma
                || meta.ring
                || (meta.sample_all_sequential && meta.sample_indices.len() != n)
            {
                return Err("invalid stage metadata".into());
            }
            self.stream.synchronize().map_err(err)?;
            let tile = if link.rows == 0 { n } else { link.rows.min(n) } * self.width;
            for (i, b) in buf.as_mut_slice()[..n * self.width]
                .chunks_mut(tile)
                .enumerate()
            {
                s.read_exact(b).map_err(err)?;
                unsafe {
                    memcpy_htod_prefix(
                        self.slots[meta.slot] + (i * tile) as u64,
                        b,
                        &self.stream,
                        false,
                    )
                }
                .map_err(err)?;
            }
            let ready_event = self.stream.record_event(None).map_err(err)?;
            tx.send(StageHandoff {
                meta,
                ready_event,
                tiles: vec![],
            })
            .map_err(err)?;
        }
        Ok(())
    }
}
pub(super) fn run(
    mut worker: GpuWorker,
    cmd: Option<Receiver<WorkerCommand>>,
    mut socket: TcpStream,
    link: SharedLink,
) -> Result<(), String> {
    let first = worker.placement.is_first_stage;
    let rank = worker.placement.tp_rank;
    let io = Io {
        stream: worker.ctx.new_stream().map_err(err)?,
        slots: worker
            .scratch
            .hidden_slots
            .iter()
            .map(|b| b.cu_deviceptr())
            .collect(),
        width: worker.cfg.hidden_size * 2,
        seqs: worker.kv.max_seqs,
        limit: worker.kv.max_seq_len,
        max: worker.scratch.max_batch_tokens,
        link: link.clone(),
    };
    let mut buf = PinnedHostBuffer::<u8>::zeroed(&worker.ctx, io.width * io.max).map_err(err)?;
    let mut reply = socket.try_clone().map_err(err)?;
    let stop = socket.try_clone().map_err(err)?;
    let coord = worker.coord_tx.clone();
    let (tx, rx) = mpsc::channel();
    let (results, replies) = mpsc::channel();
    let (mut to_gpu, mut from_gpu) = (None, None);
    let (mut inbox, mut outbox) = (None, None);
    if first {
        worker.net = Some(tx);
        worker.link = Some(link);
        from_gpu = Some(rx);
    } else {
        to_gpu = Some(tx);
        inbox = Some(rx);
        worker.coord_tx = results;
        outbox = Some(replies);
    }
    thread::scope(|scope| {
        let network = scope.spawn(move || {
            let result = if first {
                io.send(&mut socket, from_gpu.unwrap(), &mut buf)
            } else {
                io.receive(&mut socket, to_gpu.unwrap(), &mut buf)
            };
            let _ = io.stream.synchronize();
            if result.is_err() {
                let _ = socket.shutdown(Shutdown::Both);
            }
            result
        });
        let faults = coord.clone();
        let control = scope.spawn(move || -> Result<(), String> {
            let handle = move || -> Result<(), String> {
                if first {
                    while let Some(msg) = read::<WorkerOutput>(&mut reply)? {
                        match &msg {
                            WorkerOutput::Sampled {
                                tp_rank, vals, ids, ..
                            } if *tp_rank == rank && vals.len() == ids.len() => {}
                            WorkerOutput::ChunkDone { tp_rank, .. } if *tp_rank == rank => {}
                            WorkerOutput::Error(e) => return Err(e.clone()),
                            _ => return Err("invalid rank reply".into()),
                        }
                        coord.send(msg).map_err(err)?;
                    }
                } else {
                    for msg in outbox.unwrap() {
                        write(&mut reply, &msg)?;
                        if let WorkerOutput::Error(e) = msg {
                            return Err(e);
                        }
                    }
                    reply.write_all(&[0; 4]).map_err(err)?;
                }
                Ok(())
            };
            handle().inspect_err(|e| {
                let _ = faults.send(WorkerOutput::Error(e.clone()));
            })
        });
        worker.run_loop(cmd, inbox, None, None);
        worker.net.take();
        // Drop the backend's only result sender before joining its socket writer.
        if !first {
            worker.coord_tx = mpsc::channel().0;
        }
        let result = network
            .join()
            .map_err(|_| "activation transport panicked")?;
        if result.is_err() {
            let _ = stop.shutdown(Shutdown::Both);
        }
        result.and(control.join().map_err(|_| "sample transport panicked")?)
    })
}
