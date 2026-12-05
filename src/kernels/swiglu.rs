use cuda_device::cuda_module;

#[cuda_module]
pub mod gpu {
    use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};

    use crate::{dtype::FloatElem, kernels::device_ops::swiglu::swiglu_elem};

    #[kernel]
    #[launch_bounds(1024)]
    #[launch_contract(
        domain = 1,
        dynamic_shared = 0,
        requires = (intermediate_dim > 0, gate_up.len() >= out.len() * 2),
    )]
    pub fn swiglu<T: FloatElem>(gate_up: &[T], mut out: DisjointSlice<T>, intermediate_dim: u32) {
        let d = intermediate_dim as usize;
        if d == 0 {
            return;
        }

        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(out_elem) = out.get_mut(idx) {
            let token = i / d;
            let col = i % d;
            let row_base = token * (2 * d);
            if let (Some(&gate), Some(&up)) =
                (gate_up.get(row_base + col), gate_up.get(row_base + d + col))
            {
                *out_elem = swiglu_elem(gate, up);
            }
        }
    }
}
