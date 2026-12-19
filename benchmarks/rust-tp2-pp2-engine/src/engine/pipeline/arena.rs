//! Contiguous reservations for variable-length KV histories. The coordinator
//! owns this metadata. All layers have exactly the same token offsets, so
//! neither page tables nor an extra GPU lookup are required. An allocation
//! remains live through the acknowledgement from every rank.
use std::ops::Range;

pub(super) struct Arena {
    capacity: usize,
    free: Vec<Range<usize>>,
    used: usize,
}

impl Arena {
    pub(super) fn new(tokens: usize) -> Self {
        Self {
            capacity: tokens,
            free: vec![0..tokens],
            used: 0,
        }
    }

    pub(super) fn used(&self) -> usize {
        self.used
    }

    /// Best fit. Keep holes ordered by address so release can merge both
    /// neighbors. Never relocate a sequence while kernels may still use it.
    pub(super) fn take(&mut self, n: usize) -> Option<u32> {
        if n == 0 || n > self.capacity - self.used {
            return None;
        }
        let (index, first) = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, gap)| gap.len() >= n)
            .min_by_key(|(_, gap)| gap.len())
            .map(|(i, gap)| (i, gap.start))?;
        self.free[index].start += n;
        if self.free[index].is_empty() {
            self.free.remove(index);
        }
        self.used += n;
        Some(first as u32)
    }

    pub(super) fn release(&mut self, offset: u32, n: usize) {
        let start = offset as usize;
        let end = start + n;
        let i = self.free.partition_point(|gap| gap.start < start);
        assert!(n > 0 && end <= self.capacity);
        assert!(i == 0 || self.free[i - 1].end <= start);
        assert!(i == self.free.len() || self.free[i].start >= end);
        self.used -= n;
        let left = i > 0 && self.free[i - 1].end == start;
        let right = i < self.free.len() && self.free[i].start == end;
        match (left, right) {
            (true, true) => {
                let gap = self.free.remove(i);
                self.free[i - 1].end = gap.end;
            }
            (true, false) => self.free[i - 1].end = end,
            (false, true) => self.free[i].start = start,
            (false, false) => self.free.insert(i, start..end),
        }
    }
}

/// Preflight a fixed burst in admission order before sending any work.
/// Reserve the output limit in full, including the final unconsumed token,
/// for the same capacity convention as a fixed-stride cache.
pub(super) fn offsets(
    prompts: &[Vec<u32>],
    limit: usize,
    tokens: usize,
) -> Result<Vec<u32>, String> {
    let mut cursor = 0usize;
    prompts.iter().map(|p| {
        let start=cursor;
        cursor=cursor.saturating_add(p.len()).saturating_add(limit);
        if cursor>tokens {
            return Err(format!("batch needs more than {tokens} KV tokens, use a smaller batch or live scheduling"));
        }
        Ok(start as u32)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_and_merge_holes() {
        let mut a = Arena::new(44);
        assert_eq!(a.take(11), Some(0));
        assert_eq!(a.take(13), Some(11));
        assert_eq!(a.take(9), Some(24));
        a.release(11, 13);
        assert_eq!(a.take(16), None);
        assert_eq!(a.take(10), Some(33));
        a.release(33, 10);
        a.release(24, 9);
        assert_eq!(a.take(33), Some(11));
        assert_eq!(a.take(1), None);
        a.release(0, 11);
        a.release(11, 33);
        assert_eq!(a.used(), 0);
        assert_eq!(a.take(44), Some(0));
    }

    #[test]
    fn random_trace_never_overlaps() {
        let mut a = Arena::new(1201);
        let mut live: Vec<(u32, usize)> = Vec::new();
        let mut seed = 57u32;
        for _ in 0..5000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let len = 1 + (seed as usize) % 105;
            let take = if seed % 3 == 0 { None } else { a.take(len) };
            if let Some(base) = take {
                assert!(
                    live.iter().all(|&(s, n)| s as usize + n <= base as usize
                        || base as usize + len <= s as usize)
                );
                live.push((base, len));
            } else if !live.is_empty() {
                let (s, n) = live.swap_remove(seed as usize % live.len());
                a.release(s, n);
            }
            assert_eq!(a.used(), live.iter().map(|&(_, n)| n).sum::<usize>());
            assert_eq!(
                a.used() + a.free.iter().map(|g| g.len()).sum::<usize>(),
                a.capacity
            );
            assert!(a.free.windows(2).all(|w| w[0].end < w[1].start));
        }
        for (s, n) in live {
            a.release(s, n);
        }
        assert_eq!(a.take(a.capacity), Some(0));
    }

    #[test]
    fn offsets_reject_before_dispatch() {
        let input = vec![vec![1; 7], vec![2; 1], vec![3; 11]];
        assert_eq!(offsets(&input, 3, 28).unwrap(), [0, 10, 14]);
        assert!(offsets(&input, 3, 27).is_err());
    }
}
