//! Frame ordering logic: sequential, coarse-to-fine, and custom lists.

use std::collections::{HashMap, HashSet};

use crate::types::{ErrorCode, FrameOrder, FrameSpec, JobError};

/// Validate frame uniqueness and return indices into `frames` in the requested order.
pub(crate) fn compute_order(
    frames: &[FrameSpec],
    order: &FrameOrder,
) -> Result<Vec<usize>, JobError> {
    let mut by_frame: HashMap<u32, usize> = HashMap::with_capacity(frames.len());
    for (idx, spec) in frames.iter().enumerate() {
        if by_frame.insert(spec.frame, idx).is_some() {
            return Err(JobError::new(
                ErrorCode::DuplicateFrame,
                format!(
                    "Frame {} appears more than once in JobSpec::frames.",
                    spec.frame
                ),
                format!(
                    "Remove duplicate entries for frame {} so each frame appears once.",
                    spec.frame
                ),
            ));
        }
    }

    let mut sequential: Vec<usize> = (0..frames.len()).collect();
    sequential.sort_unstable_by_key(|&i| frames[i].frame);

    match order {
        FrameOrder::Sequential => Ok(sequential),
        FrameOrder::CoarseToFine { initial_stride } => {
            let n = sequential.len();
            if let Some(0) = initial_stride {
                return Err(JobError::new(
                    ErrorCode::InvalidOrder,
                    "FrameOrder::CoarseToFine initial_stride cannot be 0.",
                    "Set initial_stride to at least 1, or None for automatic stride selection.",
                ));
            }
            if n <= 2 {
                return Ok(sequential);
            }

            let stride = match initial_stride {
                Some(s) => (*s as usize).min(n - 1).max(1),
                None => auto_coarse_stride(n),
            };

            let mut visited = vec![false; n];
            let mut out = Vec::with_capacity(n);
            let mut step = stride;
            loop {
                let mut pos = 0;
                while pos < n {
                    if !visited[pos] {
                        visited[pos] = true;
                        out.push(sequential[pos]);
                    }
                    pos += step;
                }
                if !visited[n - 1] {
                    visited[n - 1] = true;
                    out.push(sequential[n - 1]);
                }
                if step <= 1 {
                    break;
                }
                step /= 2;
            }
            debug_assert_eq!(out.len(), n);
            Ok(out)
        }
        FrameOrder::Custom(list) => {
            let mut seen = HashSet::with_capacity(list.len());
            let mut out = Vec::with_capacity(frames.len());
            for &frame_num in list {
                let Some(&idx) = by_frame.get(&frame_num) else {
                    return Err(JobError::new(
                        ErrorCode::UnknownFrameInOrder,
                        format!(
                            "Frame {} in FrameOrder::Custom is not present in JobSpec::frames.",
                            frame_num
                        ),
                        "Include only frame numbers that exist in JobSpec::frames.",
                    ));
                };
                if !seen.insert(frame_num) {
                    return Err(JobError::new(
                        ErrorCode::DuplicateFrameInOrder,
                        format!(
                            "Frame {} appears more than once in FrameOrder::Custom.",
                            frame_num
                        ),
                        format!(
                            "Remove duplicate frame {} from FrameOrder::Custom.",
                            frame_num
                        ),
                    ));
                }
                out.push(idx);
            }
            for idx in sequential {
                if seen.insert(frames[idx].frame) {
                    out.push(idx);
                }
            }
            debug_assert_eq!(out.len(), frames.len());
            Ok(out)
        }
    }
}

fn auto_coarse_stride(n: usize) -> usize {
    if n < 4 {
        return 1;
    }
    let target = (n / 4).max(2);
    // Largest power of two <= target.
    let shift = usize::BITS - 1 - target.leading_zeros();
    (1usize << shift).max(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frames(nums: &[u32]) -> Vec<FrameSpec> {
        nums.iter()
            .map(|&f| FrameSpec::new(f, f.to_le_bytes()))
            .collect()
    }

    #[test]
    fn sequential_sorts_ascending() {
        let frames = make_frames(&[5, 1, 3, 2, 4]);
        let idxs = compute_order(&frames, &FrameOrder::Sequential).unwrap();
        let ordered: Vec<u32> = idxs.into_iter().map(|i| frames[i].frame).collect();
        assert_eq!(ordered, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn coarse_to_fine_spans_whole_film_then_fills_gaps() {
        let frames = make_frames(&(0..16).collect::<Vec<_>>());
        let idxs = compute_order(&frames, &FrameOrder::coarse_to_fine_with_stride(4)).unwrap();
        let ordered: Vec<u32> = idxs.into_iter().map(|i| frames[i].frame).collect();
        assert_eq!(
            ordered,
            vec![0, 4, 8, 12, 15, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13]
        );
    }

    #[test]
    fn coarse_to_fine_auto_visits_every_frame_once() {
        let frames = make_frames(&(0..100).collect::<Vec<_>>());
        let idxs = compute_order(&frames, &FrameOrder::coarse_to_fine()).unwrap();
        let ordered: Vec<u32> = idxs.into_iter().map(|i| frames[i].frame).collect();
        assert_eq!(ordered.len(), 100);
        // First pass must include start and end of film early.
        assert_eq!(ordered[0], 0);
        assert!(ordered[..10].contains(&99));
        let set: HashSet<u32> = ordered.into_iter().collect();
        assert_eq!(set.len(), 100);
    }

    #[test]
    fn custom_order_respects_list_and_appends_omitted() {
        let frames = make_frames(&[10, 20, 30, 40]);
        let idxs = compute_order(&frames, &FrameOrder::Custom(vec![30, 10])).unwrap();
        let ordered: Vec<u32> = idxs.into_iter().map(|i| frames[i].frame).collect();
        assert_eq!(ordered, vec![30, 10, 20, 40]);
    }

    #[test]
    fn rejects_invalid_orders_and_duplicates() {
        let dup = make_frames(&[1, 2, 1]);
        assert_eq!(
            compute_order(&dup, &FrameOrder::Sequential)
                .unwrap_err()
                .code,
            ErrorCode::DuplicateFrame
        );

        let frames = make_frames(&[0, 1, 2]);
        assert_eq!(
            compute_order(&frames, &FrameOrder::coarse_to_fine_with_stride(0))
                .unwrap_err()
                .code,
            ErrorCode::InvalidOrder
        );
        assert_eq!(
            compute_order(&frames, &FrameOrder::Custom(vec![99]))
                .unwrap_err()
                .code,
            ErrorCode::UnknownFrameInOrder
        );
        assert_eq!(
            compute_order(&frames, &FrameOrder::Custom(vec![1, 1]))
                .unwrap_err()
                .code,
            ErrorCode::DuplicateFrameInOrder
        );
    }
}
