//! Optional vocab parallelism across the final two pipeline GPUs. The helper
//! owns the upper rows of the output weights. No weights move during
//! inference. Compare mode keeps a full table on the final stage as well.
//! Shard mode reads each row from the checkpoint on just one stage.
use super::*;
use cuda_core::DeviceBuffer;

pub(super) struct HeadHelper {
    stream: Arc<CudaStream>,
    cublas: CublasHandle,
    module: fused::gpu::LoadedModule,
    weight: Arc<DeviceBuffer<Bf16>>,
    input: DeviceBuffer<Bf16>,
    logits: DeviceBuffer<Bf16>,
    scores: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    width: usize,
}

impl GpuWorker {
    pub(crate) fn prepare_head(
        &mut self,
        helper: &Arc<CudaContext>,
        algos: AutotunedAlgos,
        shard: Option<Arc<DeviceBuffer<Bf16>>>,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let n = self.weights.vocab_end - self.weights.vocab_start;
        let width = n / 2;
        let m = self.scratch.max_sample_seqs;
        let stream = helper.new_stream().map_err(|e| e.to_string())?;
        let lm = self.weights.lm_head.as_ref().ok_or("missing LM head")?;
        let weight = if let Some(buf) = shard {
            if buf.len() != width * h || lm.len() != (n - width) * h {
                return Err("unexpected split LM head dimensions".into());
            }
            buf
        } else {
            if lm.len() != n * h {
                return Err("compare mode requires a complete LM head".into());
            }
            let weight =
                DeviceBuffer::<Bf16>::zeroed(&stream, width * h).map_err(|e| e.to_string())?;
            unsafe {
                memcpy_peer_async(
                    weight.cu_deviceptr(),
                    helper,
                    lm.cu_deviceptr() + ((n - width) * h * 2) as u64,
                    &self.ctx,
                    width * h * 2,
                    &stream,
                )
            }
            .map_err(|e| e.to_string())?;
            Arc::new(weight)
        };
        let module = crate::kernels::load_module(helper).map_err(|e| e.to_string())?;
        let module = unsafe { fused::gpu::from_module(module) }.map_err(|e| e.to_string())?;
        let cublas = CublasHandle::new(helper, algos).map_err(|e| e.to_string())?;
        self.head_helper = Some(HeadHelper {
            input: DeviceBuffer::zeroed(&stream, m * h).map_err(|e| e.to_string())?,
            logits: DeviceBuffer::zeroed(&stream, m * width).map_err(|e| e.to_string())?,
            scores: DeviceBuffer::zeroed(&stream, m).map_err(|e| e.to_string())?,
            ids: DeviceBuffer::zeroed(&stream, m).map_err(|e| e.to_string())?,
            stream: stream.clone(),
            cublas,
            module,
            weight,
            width,
        });
        stream.synchronize().map_err(|e| e.to_string())?;
        self.ctx.bind_to_thread().map_err(|e| e.to_string())?;
        eprintln!(
            "[chug] secondary LM head on penultimate stage: {width} rows, {:.2} MiB of weights",
            (width * h * 2) as f64 / 1048576.
        );
        Ok(())
    }

    /// Enqueued after graph replay. Both streams wait only on the GPU.
    pub(super) fn project_split(&mut self, count: usize, decode: bool) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let sc = &mut self.scratch;
        let side = self.head_helper.as_mut().ok_or("missing LM helper")?;
        let local = self.weights.vocab_end - self.weights.vocab_start - side.width;
        let rows = if decode && (9..128).contains(&count) {
            count
                .next_multiple_of(8)
                .min(sc.max_batch_tokens)
                .min(sc.max_sample_seqs)
        } else {
            count
        };
        let ready = self.stream.record_event(None).map_err(|e| e.to_string())?;
        stream_wait_event_cross_ctx(&side.stream, &ready).map_err(|e| e.to_string())?;
        // The helper stream owns separate scratch and weights. The ready
        // event is ordered after the previous merge and protects their reuse.
        unsafe {
            memcpy_peer_async(
                side.input.cu_deviceptr(),
                side.stream.context(),
                sc.norm_buf.cu_deviceptr(),
                &self.ctx,
                count * h * 2,
                &side.stream,
            )
        }
        .map_err(|e| e.to_string())?;
        project(
            &side.stream,
            self.cuda_lib,
            &mut side.cublas,
            &side.module,
            &side.input,
            &side.weight,
            &side.logits,
            &mut side.scores,
            &mut side.ids,
            count,
            rows,
            h,
            side.width,
            self.weights.vocab_start + local,
        )?;
        let done = side.stream.record_event(None).map_err(|e| e.to_string())?;
        self.ctx.bind_to_thread().map_err(|e| e.to_string())?;
        let vals = sc.argmax_vals.as_mut().ok_or("missing scores")?;
        let ids = sc.argmax_ids.as_mut().ok_or("missing ids")?;
        project(
            &self.stream,
            self.cuda_lib,
            &mut self.cublas,
            &self.fused_mod,
            &sc.norm_buf,
            self.weights.lm_head.as_ref().ok_or("missing LM head")?,
            sc.logits_buf.as_ref().ok_or("missing logits")?,
            vals,
            ids,
            count,
            rows,
            h,
            local,
            self.weights.vocab_start,
        )?;
        stream_wait_event_cross_ctx(&self.stream, &done).map_err(|e| e.to_string())?;
        unsafe {
            self.cuda_lib.merge_vocab(
                &self.stream,
                vals.cu_deviceptr(),
                ids.cu_deviceptr(),
                side.scores.cu_deviceptr(),
                side.ids.cu_deviceptr(),
                count,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn project(
    stream: &Arc<CudaStream>,
    cuda: &ChugCudaLib,
    blas: &mut CublasHandle,
    module: &fused::gpu::LoadedModule,
    input: &DeviceBuffer<Bf16>,
    weight: &DeviceBuffer<Bf16>,
    logits: &DeviceBuffer<Bf16>,
    scores: &mut DeviceBuffer<f32>,
    ids: &mut DeviceBuffer<u32>,
    count: usize,
    rows: usize,
    h: usize,
    width: usize,
    base: usize,
) -> Result<(), String> {
    unsafe {
        if count <= 4 && h % 256 == 0 {
            cuda.bf16_gemv_small_m(
                stream,
                input.cu_deviceptr(),
                weight.cu_deviceptr(),
                logits.cu_deviceptr(),
                count,
                width,
                h,
            )?;
        } else {
            blas.linear_raw::<Bf16>(
                stream,
                input.cu_deviceptr(),
                weight.cu_deviceptr(),
                logits.cu_deviceptr(),
                rows,
                width,
                h,
                1.,
                0.,
            )
            .map_err(|e| e.to_string())?;
        }
    }
    let launch = module
        .prepare_argmax_rows::<Bf16>(LaunchConfig1D::new(count as u32, 256, 0))
        .map_err(|e| e.to_string())?;
    module
        .argmax_rows::<Bf16>(
            stream,
            &launch,
            logits,
            scores,
            ids,
            count as u32,
            width as u32,
            base as u32,
        )
        .map_err(|e| e.to_string())
}
