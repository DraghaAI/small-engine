//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/fused_sample.py
//!
//! Public fused-sample wrapper: temperature, stable top-p/top-k, log-softmax,
//! optional SplitMix64 sampling and optional speculative rejection sampling.
//! The CPU math is the already-ported reference in
//! crate::model_executor::layers::sampler_utils; this module adds the typed
//! kernel factory, shape validation, caller-owned output handling and backend
//! dispatch. SamplingParams from crate::sampling_params can be converted into
//! per-row transform inputs with greedy (temperature < SAMPLING_EPS) handling.
//! FIXME(gpu): fused_sample_tl's tiled histogram / grouped-tie / 32-slot sampler
//! and its lse_workspace are not implemented; accelerator backends error out.

use crate::device::{ComputeBackend, DeviceRuntime, DeviceTensor};
#[cfg(test)]
use crate::model_executor::layers::sampler_utils::SAMPLING_EPS_F32;
use crate::model_executor::layers::sampler_utils::{
    self, apply_temperature, apply_top_p_top_k, fused_sample_ref_with_outside_mass,
    FusedSampleOutput, LogitsTransformInputs, SamplingKernelInputs, DRAFT_PROB_PENALTY,
    MTP_SEED_OFFSET,
};
use crate::sampling_params::SamplingParams;

pub use crate::model_executor::layers::sampler_utils::{seed_offset_for_tag, DEFAULT_TAG, MTP_TAG};

/// _MTP_SEED_OFFSET (1000000007), also re-exported from sampler_utils.
pub const MTP_SEED_OFFSET_VALUE: u64 = MTP_SEED_OFFSET;
/// tilelang_ops.common.DRAFT_PROB_PENALTY (5e-5).
pub const DRAFT_PROB_PENALTY_VALUE: f32 = DRAFT_PROB_PENALTY;

/// Typed stand-in for ops.fused_sample_tl(vocab_size, do_sample, do_reject, has_outside_mass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedSampleKernel {
    pub vocab_size: usize,
    pub do_sample: bool,
    pub do_reject_sampling: bool,
    pub has_outside_mass: bool,
}

impl FusedSampleKernel {
    pub fn call(
        &self,
        args: &FusedSampleArgs,
        logprobs_out: Option<&mut [f32]>,
    ) -> Result<FusedSampleOutput, String> {
        self.call_with_outside_mass(args, None, logprobs_out)
    }

    pub fn call_with_outside_mass(
        &self,
        args: &FusedSampleArgs,
        draft_outside_mass: Option<&[u32]>,
        logprobs_out: Option<&mut [f32]>,
    ) -> Result<FusedSampleOutput, String> {
        if args.vocab_size != self.vocab_size
            || self.do_sample != args.sampling_inputs.is_some()
            || self.do_reject_sampling != args.last_nextn_token_logprobs.is_some()
            || self.has_outside_mass != draft_outside_mass.is_some()
        {
            return Err("fused_sample kernel: specialization mismatch".to_string());
        }
        fused_sample_with_outside_mass(args, draft_outside_mass, logprobs_out)
    }
}

pub fn fused_sample_tl(
    vocab_size: usize,
    do_sample: bool,
    do_reject_sampling: bool,
) -> FusedSampleKernel {
    fused_sample_tl_with_outside_mass(vocab_size, do_sample, do_reject_sampling, false)
}

pub fn fused_sample_tl_with_outside_mass(
    vocab_size: usize,
    do_sample: bool,
    do_reject_sampling: bool,
    has_outside_mass: bool,
) -> FusedSampleKernel {
    FusedSampleKernel {
        vocab_size,
        do_sample,
        do_reject_sampling,
        has_outside_mass,
    }
}

/// All kernel arguments in upstream order (excluding caller-owned output).
#[derive(Clone, Debug)]
pub struct FusedSampleArgs<'a> {
    pub logits: &'a [f32],
    pub num_rows: usize,
    pub vocab_size: usize,
    pub transform: &'a LogitsTransformInputs,
    /// Some -> do_sample (SamplingKernelInputs: logits + seeds + positions).
    pub sampling_inputs: Option<&'a SamplingKernelInputs>,
    pub tag: &'a str,
    pub is_verify: Option<&'a [bool]>,
    pub last_nextn_token_logprobs: Option<&'a [f32]>,
    /// Width of each draft-logprob row (pool rows may be larger than Q).
    pub last_nextn_token_logprobs_width: usize,
    pub last_next_n_token_ids: Option<&'a [i32]>,
    pub mtp_info_read_rows: Option<&'a [i32]>,
}

impl<'a> FusedSampleArgs<'a> {
    /// Validate all shape contracts asserted by the Python wrapper.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_rows == 0 || self.vocab_size == 0 {
            return Err("fused_sample: empty logits".to_string());
        }
        if self.logits.len() != self.num_rows * self.vocab_size {
            return Err("fused_sample: logits shape mismatch".to_string());
        }
        if self.transform.temperatures.len() < self.num_rows
            || self.transform.top_ps.len() < self.num_rows
            || self.transform.top_ks.len() < self.num_rows
        {
            return Err("fused_sample: transform inputs too short".to_string());
        }
        if let Some(kernel) = self.sampling_inputs {
            if kernel.seq_seeds.len() < self.num_rows
                || kernel.sample_positions.len() < self.num_rows
            {
                return Err("fused_sample: sampling kernel inputs too short".to_string());
            }
        }
        if self.last_nextn_token_logprobs.is_some() {
            if self.sampling_inputs.is_none() {
                return Err("Rejection sampling requires SamplingKernelInputs".to_string());
            }
            if self.is_verify.map_or(true, |v| v.len() < self.num_rows)
                || self
                    .last_next_n_token_ids
                    .map_or(true, |v| v.len() < self.num_rows)
            {
                return Err("fused_sample: rejection inputs missing".to_string());
            }
            let width = self.last_nextn_token_logprobs_width;
            if width == 0 || self.last_nextn_token_logprobs.unwrap().len() % width != 0 {
                return Err("fused_sample: draft logprob width mismatch".to_string());
            }
            let pool_rows = self.last_nextn_token_logprobs.unwrap().len() / width;
            if let Some(rows) = self.mtp_info_read_rows {
                if rows.len() < self.num_rows
                    || rows.iter().any(|&r| r < 0 || r as usize >= pool_rows)
                {
                    return Err("fused_sample: mtp_info_read_rows out of range".to_string());
                }
            } else if pool_rows < self.num_rows {
                return Err("fused_sample: draft pool too small".to_string());
            }
        }
        Ok(())
    }
}

/// fused_sample: run the CPU kernel with caller-owned logprobs buffer support.
pub fn fused_sample(
    args: &FusedSampleArgs,
    logprobs_out: Option<&mut [f32]>,
) -> Result<FusedSampleOutput, String> {
    fused_sample_with_outside_mass(args, None, logprobs_out)
}

/// fused_sample with optional `draft_outside_mass` (`[num_rows]` u32).
pub fn fused_sample_with_outside_mass(
    args: &FusedSampleArgs,
    draft_outside_mass: Option<&[u32]>,
    mut logprobs_out: Option<&mut [f32]>,
) -> Result<FusedSampleOutput, String> {
    args.validate()?;
    if let Some(om) = draft_outside_mass {
        if om.len() < args.num_rows {
            return Err("fused_sample: draft_outside_mass too short".to_string());
        }
    }
    if let Some(out) = logprobs_out.as_deref_mut() {
        if out.len() != args.logits.len() {
            return Err("fused_sample: logprobs_out shape mismatch".to_string());
        }
    }
    let out = fused_sample_ref_with_outside_mass(
        args.logits,
        args.num_rows,
        args.vocab_size,
        args.sampling_inputs,
        args.transform,
        args.tag,
        args.is_verify,
        args.last_nextn_token_logprobs,
        args.last_nextn_token_logprobs_width,
        args.last_next_n_token_ids,
        args.mtp_info_read_rows,
        draft_outside_mass,
    );
    if let Some(dst) = logprobs_out {
        dst.copy_from_slice(&out.logprobs);
    }
    Ok(out)
}

/// fused_sample_ref: PyTorch-equivalent reference path (same CPU math here).
pub fn fused_sample_ref(
    args: &FusedSampleArgs,
    logprobs_out: Option<&mut [f32]>,
) -> Result<FusedSampleOutput, String> {
    fused_sample_with_outside_mass(args, None, logprobs_out)
}

/// `fused_sample_ref` with optional `draft_outside_mass`.
pub fn fused_sample_ref_with_outside_mass_args(
    args: &FusedSampleArgs,
    draft_outside_mass: Option<&[u32]>,
    logprobs_out: Option<&mut [f32]>,
) -> Result<FusedSampleOutput, String> {
    fused_sample_with_outside_mass(args, draft_outside_mass, logprobs_out)
}

/// apply_top_p_top_k_ref: mask logits in place with stable top-p then top-k.
pub fn apply_top_p_top_k_ref(
    logits: &mut [f32],
    num_rows: usize,
    vocab_size: usize,
    top_p: &[f32],
    top_k: &[i32],
) -> Result<(), String> {
    if logits.len() != num_rows * vocab_size || top_p.len() < num_rows || top_k.len() < num_rows {
        return Err("apply_top_p_top_k_ref: shape mismatch".to_string());
    }
    for r in 0..num_rows {
        apply_top_p_top_k(
            &mut logits[r * vocab_size..(r + 1) * vocab_size],
            top_p[r],
            top_k[r],
        );
    }
    Ok(())
}

/// Temperature scaling (the first stage of fused_sample_ref).
pub fn apply_temperature_ref(
    logits: &mut [f32],
    num_rows: usize,
    vocab_size: usize,
    temperatures: &[f32],
) -> Result<(), String> {
    if logits.len() != num_rows * vocab_size || temperatures.len() < num_rows {
        return Err("apply_temperature_ref: shape mismatch".to_string());
    }
    for r in 0..num_rows {
        apply_temperature(
            &mut logits[r * vocab_size..(r + 1) * vocab_size],
            temperatures[r],
        );
    }
    Ok(())
}

/// Build LogitsTransformInputs from SamplingParams (greedy conversion is
/// already applied by SamplingParams::builder().build()).
pub fn transform_from_params(params: &SamplingParams, num_rows: usize) -> LogitsTransformInputs {
    LogitsTransformInputs {
        temperatures: vec![params.temperature as f32; num_rows],
        top_ps: vec![params.top_p as f32; num_rows],
        top_ks: vec![params.top_k; num_rows],
    }
}

/// Build SamplingKernelInputs from one SamplingParams row.
pub fn sampling_inputs_from_params(
    params: &SamplingParams,
    sample_position: i32,
) -> SamplingKernelInputs {
    sampler_utils::sampling_kernel_inputs_from_params(params, sample_position)
}

/// DeviceTensor carrier helpers (f32 logits/logprobs).
pub fn logits_to_tensor(
    logits: &[f32],
    num_rows: usize,
    vocab_size: usize,
) -> Result<DeviceTensor, String> {
    DeviceTensor::new(vec![num_rows, vocab_size], logits.to_vec())
}

pub fn logprobs_to_tensor(out: &FusedSampleOutput) -> DeviceTensor {
    DeviceTensor::new(vec![out.num_rows, out.width], out.logprobs.clone()).expect("checked shape")
}

fn ensure_cpu<B: ComputeBackend + ?Sized>(compute: &B) -> Result<(), String> {
    if compute.kind().is_gpu() {
        Err(format!(
            "FIXME(gpu): fused_sample needs a {:?} TileLang kernel",
            compute.kind()
        ))
    } else {
        Ok(())
    }
}

pub fn fused_sample_on<B: ComputeBackend + ?Sized>(
    compute: &B,
    args: &FusedSampleArgs,
    logprobs_out: Option<&mut [f32]>,
) -> Result<FusedSampleOutput, String> {
    ensure_cpu(compute)?;
    fused_sample(args, logprobs_out)
}

pub fn fused_sample_with_runtime(
    runtime: &DeviceRuntime,
    args: &FusedSampleArgs,
    logprobs_out: Option<&mut [f32]>,
) -> Result<FusedSampleOutput, String> {
    ensure_cpu(runtime.compute.as_ref())?;
    fused_sample(args, logprobs_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{CpuCompute, DeviceKind};

    fn transform(rows: usize) -> LogitsTransformInputs {
        LogitsTransformInputs {
            temperatures: vec![1.0; rows],
            top_ps: vec![1.0; rows],
            top_ks: vec![-1; rows],
        }
    }

    #[test]
    fn kernel_specialization_and_logprobs_sum() {
        let (rows, vocab) = (3, 8);
        let logits: Vec<f32> = (0..rows * vocab).map(|i| (i % 7) as f32 - 3.0).collect();
        let t = transform(rows);
        let args = FusedSampleArgs {
            logits: &logits,
            num_rows: rows,
            vocab_size: vocab,
            transform: &t,
            sampling_inputs: None,
            tag: DEFAULT_TAG,
            is_verify: None,
            last_nextn_token_logprobs: None,
            last_nextn_token_logprobs_width: vocab,
            last_next_n_token_ids: None,
            mtp_info_read_rows: None,
        };
        let kernel = fused_sample_tl(vocab, false, false);
        let out = kernel.call(&args, None).unwrap();
        assert_eq!(out.sample_result, None);
        assert_eq!(out.logprobs.len(), rows * vocab);
        for row in out.logprobs.chunks(vocab) {
            let sum: f32 = row.iter().map(|&lp| lp.exp()).sum();
            assert!((sum - 1.0).abs() < 2e-5, "{}", sum);
        }
        let mut buffer = vec![0.0f32; rows * vocab];
        let out2 = fused_sample_tl(vocab, false, false)
            .call(&args, Some(&mut buffer))
            .unwrap();
        assert_eq!(buffer, out2.logprobs);
        assert_eq!(
            logits_to_tensor(&logits, rows, vocab).unwrap().shape,
            vec![rows, vocab]
        );
        assert_eq!(logprobs_to_tensor(&out2).shape, vec![rows, vocab]);
    }

    #[test]
    fn sampling_is_deterministic_and_mtp_tag_changes_seed() {
        let (rows, vocab) = (4, 16);
        let logits: Vec<f32> = (0..rows * vocab).map(|i| (i % 5) as f32 * 0.3).collect();
        let t = transform(rows);
        let kernel_inputs = SamplingKernelInputs {
            logits: t.clone(),
            seq_seeds: vec![11, 22, 33, 44],
            sample_positions: vec![0, 1, 2, 3],
        };
        let args = FusedSampleArgs {
            logits: &logits,
            num_rows: rows,
            vocab_size: vocab,
            transform: &t,
            sampling_inputs: Some(&kernel_inputs),
            tag: DEFAULT_TAG,
            is_verify: None,
            last_nextn_token_logprobs: None,
            last_nextn_token_logprobs_width: vocab,
            last_next_n_token_ids: None,
            mtp_info_read_rows: None,
        };
        let a = fused_sample(&args, None).unwrap();
        let b = fused_sample_ref(&args, None).unwrap();
        assert_eq!(a, b);
        let mtp_args = FusedSampleArgs {
            tag: MTP_TAG,
            ..args.clone()
        };
        let mtp = fused_sample(&mtp_args, None).unwrap();
        assert_eq!(seed_offset_for_tag(MTP_TAG), MTP_SEED_OFFSET_VALUE);
        assert_eq!(seed_offset_for_tag(DEFAULT_TAG), 0);
        let fresh = a.sample_result.unwrap();
        let drafted = mtp.sample_result.unwrap();
        assert!(fresh.iter().zip(&drafted).any(|(x, y)| x != y));
    }

    #[test]
    fn reject_sampling_sentinels_and_mask() {
        let (rows, vocab) = (3, 8);
        let logits = vec![0.1f32; rows * vocab];
        let t = transform(rows);
        let kernel_inputs = SamplingKernelInputs {
            logits: t.clone(),
            seq_seeds: vec![1, 2, 3],
            sample_positions: vec![0, 1, 2],
        };
        let draft_lp = vec![0.1f32; rows * vocab];
        let draft_ids = vec![-1, 2, 3];
        let is_verify = vec![true, true, false];
        let args = FusedSampleArgs {
            logits: &logits,
            num_rows: rows,
            vocab_size: vocab,
            transform: &t,
            sampling_inputs: Some(&kernel_inputs),
            tag: DEFAULT_TAG,
            is_verify: Some(&is_verify),
            last_nextn_token_logprobs: Some(&draft_lp),
            last_nextn_token_logprobs_width: vocab,
            last_next_n_token_ids: Some(&draft_ids),
            mtp_info_read_rows: None,
        };
        let out = fused_sample_tl(vocab, true, true)
            .call(&args, None)
            .unwrap();
        let accepted = out.accept_verify.unwrap();
        assert!(!accepted[0], "sentinel -1 must force rejection");
        assert!(accepted[2], "verify=false rows always accept");
        assert_eq!(out.draft_selected_logprobs.unwrap()[0], f32::NEG_INFINITY);
        assert_eq!(out.accept_probs.unwrap()[2], 1.0);
    }

    #[test]
    fn top_p_top_k_helpers_and_greedy_params() {
        let mut logits = vec![0.0f32; 8];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = i as f32;
        }
        apply_temperature_ref(&mut logits, 1, 8, &[2.0]).unwrap();
        apply_top_p_top_k_ref(&mut logits, 1, 8, &[0.5], &[2]).unwrap();
        assert_eq!(logits.iter().filter(|&&v| v.is_finite()).count(), 2);
        let params = SamplingParams::builder().temperature(0.0).build().unwrap();
        let t = transform_from_params(&params, 2);
        assert_eq!(t.temperatures[0], SAMPLING_EPS_F32);
        assert_eq!(t.top_ps[0], 1.0);
        assert_eq!(t.top_ks[0], -1);
        let kernel = sampling_inputs_from_params(&params, 7);
        assert_eq!(kernel.sample_positions, vec![7]);
        assert_eq!(DRAFT_PROB_PENALTY_VALUE, DRAFT_PROB_PENALTY);
    }

    #[test]
    fn errors_and_backend_dispatch() {
        let logits = vec![1.0f32; 8];
        let t = transform(1);
        let mut args = FusedSampleArgs {
            logits: &logits,
            num_rows: 1,
            vocab_size: 8,
            transform: &t,
            sampling_inputs: None,
            tag: DEFAULT_TAG,
            is_verify: None,
            last_nextn_token_logprobs: None,
            last_nextn_token_logprobs_width: 8,
            last_next_n_token_ids: None,
            mtp_info_read_rows: None,
        };
        let mut bad = args.clone();
        bad.vocab_size = 7;
        assert!(fused_sample(&bad, None).is_err());
        args.last_nextn_token_logprobs = Some(&logits);
        assert!(fused_sample(&args, None).is_err());
        let rt = DeviceRuntime::for_kind(DeviceKind::Cuda);
        assert!(fused_sample_with_runtime(&rt, &args, None)
            .unwrap_err()
            .contains("FIXME(gpu)"));
        assert!(fused_sample_on(&CpuCompute, &args, None).is_err());
    }

    #[test]
    fn fused_sample_with_outside_mass_rejects_virtual_token() {
        let vocab = 4usize;
        let logits = vec![2.0f32, 1.0, 0.0, -1.0];
        let t = transform(1);
        let kernel_inputs = SamplingKernelInputs {
            logits: t.clone(),
            seq_seeds: vec![77],
            sample_positions: vec![3],
        };
        let draft_probs = [0.2f32, 0.2, 0.1, 0.0];
        let draft_lp: Vec<f32> = draft_probs
            .iter()
            .map(|&p| if p > 0.0 { p.ln() } else { f32::NEG_INFINITY })
            .collect();
        let draft_ids = [-1i32];
        let is_verify = [true];
        let outside = [1_073_741_824u32]; // 0.5 * 2^31
        let args = FusedSampleArgs {
            logits: &logits,
            num_rows: 1,
            vocab_size: vocab,
            transform: &t,
            sampling_inputs: Some(&kernel_inputs),
            tag: DEFAULT_TAG,
            is_verify: Some(&is_verify),
            last_nextn_token_logprobs: Some(&draft_lp),
            last_nextn_token_logprobs_width: vocab,
            last_next_n_token_ids: Some(&draft_ids),
            mtp_info_read_rows: None,
        };
        let kernel = fused_sample_tl_with_outside_mass(vocab, true, true, true);
        let out = kernel
            .call_with_outside_mass(&args, Some(&outside), None)
            .unwrap();
        assert_eq!(out.accept_verify, Some(vec![false]));
        let picked = out.sample_result.unwrap()[0];
        assert!(0 <= picked && (picked as usize) < vocab);
    }
}
