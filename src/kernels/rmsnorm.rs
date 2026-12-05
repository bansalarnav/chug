use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {

    use cuda_device::{
        DisjointSlice, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
    };

    use crate::dtype::FloatElem;

    fn warp_reduce_sum(mut val: f32) -> f32 {
        val += warp::shuffle_xor_f32(val, 16);
        val += warp::shuffle_xor_f32(val, 8);
        val += warp::shuffle_xor_f32(val, 4);
        val += warp::shuffle_xor_f32(val, 2);
        val += warp::shuffle_xor_f32(val, 1);
        val
    }

    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (hidden_dim > 0, x.len() == out.len(), weight.len() >= hidden_dim),
    )]
    pub fn rmsnorm<T: FloatElem>(
        x: &[T],
        weight: &[T],
        mut out: DisjointSlice<T>,
        hidden_dim: u32,
        eps: f32,
    ) {
        let idx = thread::threadIdx_x();
        let block_dim = thread::blockDim_x();
        let block_id = thread::blockIdx_x();

        let mut local_sum = 0f32;
        let mut c = idx;
        while c < hidden_dim {
            let v = x[((hidden_dim * block_id) + c) as usize].to_f32();
            local_sum += v * v;
            c += block_dim;
        }

        static mut SMEM: SharedArray<f32, 32> = SharedArray::UNINIT;
        let smem = (&raw mut SMEM).cast::<f32>();

        local_sum = warp_reduce_sum(local_sum);

        if warp::lane_id() == 0 {
            unsafe {
                smem.add(warp::warp_id() as usize).write(local_sum);
            }
        }
        thread::sync_threads();

        unsafe {
            let mut global_sum = 0.0;
            if warp::warp_id() == 0 {
                if warp::lane_id() < block_dim.div_ceil(32) {
                    global_sum = smem.add(warp::lane_id() as usize).read()
                }
                global_sum = warp_reduce_sum(global_sum);
            }

            if idx == 0 {
                let inv_rms = 1.0 / ((global_sum / hidden_dim as f32) + eps).sqrt();
                smem.write(inv_rms);
            }
        }
        thread::sync_threads();

        let inv_rms;
        unsafe {
            inv_rms = smem.read();
        }

        c = idx;
        while c < hidden_dim {
            unsafe {
                *out.get_unchecked_mut((block_id * hidden_dim + c) as usize) = T::from_f32(
                    (x[(block_id * hidden_dim + c) as usize].to_f32() * inv_rms)
                        * weight[c as usize].to_f32(),
                );
                c += block_dim;
            }
        }
    }
}
