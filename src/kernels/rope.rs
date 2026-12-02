use cuda_device::cuda_module;

#[cuda_module]
#[allow(clippy::too_many_arguments)]
pub mod gpu {
    use cuda_device::{DisjointSlice, kernel, thread};

    use crate::{dtype::FloatElem, kernels::device_ops::rope::rope_neox_pair};

    /// Launch config:
    /// - `grid  = (n_tokens, n_q_heads + n_kv_heads, 1)`
    /// - `block = (head_dim / 2, 1, 1)`
    #[kernel]
    pub fn rope_neox<T: FloatElem>(
        mut q: DisjointSlice<T>,
        mut k: DisjointSlice<T>,
        positions: &[i64],
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        theta: f32,
    ) {
        let token = thread::blockIdx_x() as usize;
        let head = thread::blockIdx_y() as usize;
        let pair = thread::threadIdx_x() as usize;

        let hd = head_dim as usize;
        let half = hd / 2;
        let n_q = n_q_heads as usize;
        let n_kv = n_kv_heads as usize;
        if token >= n_tokens as usize || head >= n_q + n_kv || pair >= half {
            return;
        }

        let Some(&pos) = positions.get(token) else {
            return;
        };
        let inv_freq = theta.powf(-2.0 * (pair as f32) / (hd as f32));
        let (sin, cos) = ((pos as f32) * inv_freq).sin_cos();

        let (ptr, len, base) = if head < n_q {
            (q.as_mut_ptr(), q.len(), (token * n_q + head) * hd)
        } else {
            let kh = head - n_q;
            (k.as_mut_ptr(), k.len(), (token * n_kv + kh) * hd)
        };

        let lo_idx = base + pair;
        let hi_idx = lo_idx + half;
        if hi_idx >= len {
            return;
        }

        // SAFETY: Each (blockIdx.x, blockIdx.y, threadIdx.x) uniquely owns one
        // (token, head, pair) with pair < half, so lo_idx and hi_idx are distinct
        // and disjoint across all threads, and lo_idx < hi_idx < len.
        unsafe {
            let lo_ptr = ptr.add(lo_idx);
            let hi_ptr = ptr.add(hi_idx);
            let (new_lo, new_hi) = rope_neox_pair(*lo_ptr, *hi_ptr, cos, sin);
            *lo_ptr = new_lo;
            *hi_ptr = new_hi;
        }
    }
}
