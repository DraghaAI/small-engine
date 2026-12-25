//! Ported from Python: dragha_engine/model_executor/layers/tilelang_ops/sampler.py
//!
//! Typed CPU reference for packed MTP verification rows. The Python module
//! builds per-row metadata, expands sampling parameters, aligns draft top-k
//! information, applies acceptance decisions and finalizes per-request payloads.
//! Here the `*_ref` math is the tested path and each `*_tl` factory is a typed
//! stand-in for the corresponding TileLang kernel. FIXME(gpu): all device
//! kernels, CUDA/NPU tensor views and JIT specializations are unavailable.

use crate::model_executor::layers::sampler::{DraghaEngineTopkInfo, SampledInfo};
use crate::model_executor::layers::sampler_utils::{
    expand_sampling_params as expand_sampling_params_cpu, map_lookup_by_index, map_lookup_by_key,
    prepare_verification_metadata as prepare_verification_metadata_cpu,
    remap_draft_topk as remap_draft_topk_cpu,
    remap_draft_topk_with_outside_mass as remap_draft_topk_with_outside_mass_cpu,
    SamplingKernelInputs,
};

/// Output returned by `finalize_sampling` / `finalize_sampling_ref`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TargetSamplingOutput {
    pub sampled: SampledInfo,
    pub verified: Option<SampledInfo>,
    pub sampled_token_ids_gpu: Vec<i32>,
    pub last_valid_offset: Vec<i32>,
    pub num_generated_tokens: Vec<i32>,
    pub num_verified_tokens: Vec<i32>,
    pub predicted_accept_rates: Option<Vec<f32>>,
    pub emitted_stop_token: Option<Vec<bool>>,
    pub first_token_positions: Option<Vec<i32>>,
    pub accepted_token_last_logprobs: Option<Vec<f32>>,
}

/// Factory names re-exported by the Python `ops` module for this wrapper.
pub const SAMPLER_KERNEL_FACTORIES: [&str; 6] = [
    "prepare_verification_metadata_tl",
    "expand_sampling_params_tl",
    "map_lookup_tl",
    "remap_draft_topk_tl",
    "get_accept_result_tl",
    "finalize_verification_tl",
];

/// Python `Literal["by_key", "by_index"]` for [`map_lookup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapLookupMode {
    ByKey,
    ByIndex,
}

impl Default for MapLookupMode {
    fn default() -> Self {
        Self::ByKey
    }
}

/// Python `value` tensor. Integer values are supported for `by_index` only,
/// matching the reference assertion that `by_key` requires floating-point data.
#[derive(Clone, Copy, Debug)]
pub enum LookupValue<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
}

/// Python `map_lookup` result: `[rows]` in the same dtype as `value`.
#[derive(Clone, Debug, PartialEq)]
pub enum LookupOutput {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

/// `get_accept_result*` outputs: `[total_q]` tokens and masks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceptanceResult {
    pub token_ids: Vec<i32>,
    pub effective_accept: Vec<bool>,
    pub is_final: Vec<bool>,
}

/// Python `FinalizedVerification` dataclass, with optional tensors as `Option`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FinalizedVerification {
    pub last_valid_offset: Vec<i32>,
    pub num_generated_tokens: Vec<i32>,
    pub num_verified_tokens: Vec<i32>,
    pub batch_confidence_error: f32,
    pub emitted_stop_token: Option<Vec<bool>>,
    pub sampled_token_ids: Vec<i32>,
    pub sampled_token_logprobs: Vec<f32>,
    pub sampled_sum_smaller_probs: Option<Vec<f32>>,
    pub sampled_top_logprobs: Option<Vec<f32>>,
    pub sampled_top_token_ids: Option<Vec<i32>>,
    pub verified_token_ids: Vec<i32>,
    pub verified_token_logprobs: Vec<f32>,
    pub verified_sum_smaller_probs: Option<Vec<f32>>,
    pub verified_top_logprobs: Option<Vec<f32>>,
    pub verified_top_token_ids: Option<Vec<i32>>,
}

/// Borrowed inputs for `finalize_verification*`; see the Python docstring for
/// the tensor shapes encoded by each field.
#[derive(Clone, Copy, Debug)]
pub struct FinalizeVerificationInputs<'a> {
    pub effective_accept: &'a [bool],
    pub is_final: &'a [bool],
    pub effective_token_ids: &'a [i32],
    pub token_logprobs: &'a [f32],
    pub sum_smaller_probs: Option<&'a [f32]>,
    pub top_logprobs: Option<&'a [f32]>,
    pub top_token_ids: Option<&'a [i32]>,
    pub ftp: &'a [i32],
    pub seqlen_q: &'a [i32],
    pub row_to_req: &'a [i32],
    pub is_verify: &'a [bool],
    pub num_steps: usize,
    pub accept_probs: Option<&'a [f32]>,
    pub confidence_pool: Option<&'a [f32]>,
    pub mtp_info_read_rows: Option<&'a [i32]>,
    pub stop_token_ids: Option<&'a [i32]>,
}

// ---------------------------------------------------------------------------
// Metadata / sampling parameter expansion
// ---------------------------------------------------------------------------

/// `prepare_verification_metadata_ref`. `num_steps` is part of the kernel API
/// only; the CPU expansion does not need a block size.
pub fn prepare_verification_metadata_ref(
    ftp: &[i32],
    seqlen_q: &[i32],
    total_q: usize,
) -> (Vec<i32>, Vec<i32>, Vec<bool>) {
    prepare_verification_metadata_cpu(ftp, seqlen_q, total_q)
}

/// `prepare_verification_metadata`. FIXME(gpu): replaces the `*_tl` kernel.
pub fn prepare_verification_metadata(
    ftp: &[i32],
    seqlen_q: &[i32],
    total_q: usize,
    num_steps: usize,
) -> (Vec<i32>, Vec<i32>, Vec<bool>) {
    assert!(num_steps > 0, "num_steps must be positive");
    prepare_verification_metadata_ref(ftp, seqlen_q, total_q)
}

/// `expand_sampling_params_ref`.
pub fn expand_sampling_params_ref(
    params: &SamplingKernelInputs,
    row_to_req: &[i32],
    local_step: &[i32],
) -> SamplingKernelInputs {
    expand_sampling_params_cpu(params, row_to_req, local_step)
}

/// `expand_sampling_params`. FIXME(gpu): replaces the `*_tl` kernel.
pub fn expand_sampling_params(
    params: &SamplingKernelInputs,
    row_to_req: &[i32],
    local_step: &[i32],
) -> SamplingKernelInputs {
    expand_sampling_params_ref(params, row_to_req, local_step)
}

// ---------------------------------------------------------------------------
// Lookup / draft remapping
// ---------------------------------------------------------------------------

/// `map_lookup_ref` and `map_lookup` share this CPU path.
pub fn map_lookup(
    key: Option<&[i32]>,
    value: LookupValue<'_>,
    num_rows: usize,
    width: usize,
    query: &[i32],
    mode: MapLookupMode,
) -> LookupOutput {
    assert_eq!(query.len(), num_rows, "query/value rows differ");
    let expected = num_rows
        .checked_mul(width)
        .expect("map_lookup shape overflow");
    match (mode, key, value) {
        (MapLookupMode::ByKey, Some(k), LookupValue::F32(v)) => {
            assert_eq!(k.len(), expected, "unexpected key length");
            assert_eq!(v.len(), expected, "unexpected value length");
            LookupOutput::F32(map_lookup_by_key(k, v, num_rows, width, query))
        }
        (MapLookupMode::ByKey, _, LookupValue::I32(_)) => {
            panic!("map_lookup by_key requires floating-point values")
        }
        (MapLookupMode::ByKey, None, _) => panic!("map_lookup by_key requires a key"),
        (MapLookupMode::ByIndex, _, LookupValue::F32(v)) => {
            assert_eq!(v.len(), expected, "unexpected value length");
            LookupOutput::F32(map_lookup_by_index(v, num_rows, width, query))
        }
        (MapLookupMode::ByIndex, _, LookupValue::I32(v)) => {
            assert_eq!(v.len(), expected, "unexpected value length");
            let mut out = Vec::with_capacity(num_rows);
            for (r, q) in query.iter().enumerate() {
                out.push(if *q >= 0 && (*q as usize) < width {
                    v[r * width + *q as usize]
                } else {
                    -1
                });
            }
            LookupOutput::I32(out)
        }
    }
}

/// Convenience form of [`map_lookup`] for f32 values with an explicit row width.
pub fn map_lookup_f32(
    key: Option<&[i32]>,
    value: &[f32],
    num_rows: usize,
    width: usize,
    query: &[i32],
    mode: MapLookupMode,
) -> Vec<f32> {
    assert_eq!(query.len(), num_rows, "query/value rows differ");
    assert_eq!(value.len(), num_rows * width, "unexpected value length");
    match mode {
        MapLookupMode::ByKey => {
            let k = key.expect("map_lookup by_key requires a key");
            assert_eq!(k.len(), value.len(), "key/value lengths differ");
            map_lookup_by_key(k, value, num_rows, width, query)
        }
        MapLookupMode::ByIndex => map_lookup_by_index(value, num_rows, width, query),
    }
}

/// `remap_draft_topk_ref` and `remap_draft_topk` share this CPU path.
#[allow(clippy::too_many_arguments)]
pub fn remap_draft_topk(
    draft_topk_index: &[i32],
    draft_topk_logprobs: &[f32],
    draft_token_ids_pool: &[i32],
    target_topk_index: &[i32],
    read_rows: &[i32],
    vocab_size: usize,
) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    assert!(!read_rows.is_empty(), "remap_draft_topk needs rows");
    let total_q = read_rows.len();
    assert_eq!(
        target_topk_index.len() % total_q,
        0,
        "target rows/read_rows differ"
    );
    let force_topk = target_topk_index.len() / total_q;
    remap_draft_topk_cpu(
        draft_topk_index,
        draft_topk_logprobs,
        draft_token_ids_pool,
        target_topk_index,
        read_rows,
        total_q,
        force_topk,
        vocab_size,
    )
}

/// `remap_draft_topk` returning `(aligned, draft_local_ids, identity_rows, outside_mass)`.
#[allow(clippy::too_many_arguments)]
pub fn remap_draft_topk_with_outside_mass(
    draft_topk_index: &[i32],
    draft_topk_logprobs: &[f32],
    draft_token_ids_pool: &[i32],
    target_topk_index: &[i32],
    read_rows: &[i32],
    vocab_size: usize,
) -> (Vec<f32>, Vec<i32>, Vec<i32>, Vec<u32>) {
    assert!(!read_rows.is_empty(), "remap_draft_topk needs rows");
    let total_q = read_rows.len();
    assert_eq!(
        target_topk_index.len() % total_q,
        0,
        "target rows/read_rows differ"
    );
    let force_topk = target_topk_index.len() / total_q;
    remap_draft_topk_with_outside_mass_cpu(
        draft_topk_index,
        draft_topk_logprobs,
        draft_token_ids_pool,
        target_topk_index,
        read_rows,
        total_q,
        force_topk,
        vocab_size,
    )
}

// ---------------------------------------------------------------------------
// Acceptance decisions
// ---------------------------------------------------------------------------

/// `get_accept_result_ref`: `draft_token_ids` is already gathered from the pool.
pub fn get_accept_result_ref(
    raw_accept: &[bool],
    golden: Option<&[i32]>,
    draft_token_ids: &[i32],
    candidate_token_ids: &[i32],
    is_verify: &[bool],
    ftp: &[i32],
    row_to_req: &[i32],
) -> AcceptanceResult {
    let total_q = raw_accept.len();
    assert_eq!(draft_token_ids.len(), total_q);
    assert_eq!(candidate_token_ids.len(), total_q);
    assert_eq!(is_verify.len(), total_q);
    assert_eq!(row_to_req.len(), total_q);

    let mut accept = raw_accept.to_vec();
    let mut tokens = candidate_token_ids.to_vec();
    if let Some(golden) = golden {
        assert_eq!(golden.len(), total_q);
        for r in 0..total_q {
            if golden[r] != -1 {
                accept[r] = golden[r] == draft_token_ids[r];
                tokens[r] = golden[r];
            }
        }
    }

    let mut blocked = vec![false; total_q];
    for r in 0..total_q {
        blocked[r] = !(is_verify[r] && accept[r]);
    }
    let mut prefix = vec![0i32; total_q + 1];
    for r in 0..total_q {
        prefix[r + 1] = prefix[r] + blocked[r] as i32;
    }

    let mut effective_accept = vec![false; total_q];
    let mut is_final = vec![false; total_q];
    for r in 0..total_q {
        let req = row_to_req[r] as usize;
        assert!(req < ftp.len(), "row_to_req out of range");
        let first = ftp[req] as usize;
        assert!(first < total_q, "ftp out of range");
        let alive = prefix[r] == prefix[first];
        effective_accept[r] = alive && is_verify[r] && accept[r];
        is_final[r] = alive && blocked[r];
    }

    AcceptanceResult {
        token_ids: tokens,
        effective_accept,
        is_final,
    }
}

/// `get_accept_result`: gathers `draft_token_ids` through `read_rows` before
/// applying the reference logic. FIXME(gpu): replaces `ops.get_accept_result_tl`.
#[allow(clippy::too_many_arguments)]
pub fn get_accept_result(
    raw_accept: &[bool],
    golden: Option<&[i32]>,
    draft_token_ids_pool: &[i32],
    read_rows: &[i32],
    candidate_token_ids: &[i32],
    is_verify: &[bool],
    ftp: &[i32],
    row_to_req: &[i32],
) -> AcceptanceResult {
    assert_eq!(read_rows.len(), raw_accept.len());
    let draft: Vec<i32> = read_rows
        .iter()
        .map(|&r| {
            assert!(r >= 0 && (r as usize) < draft_token_ids_pool.len());
            draft_token_ids_pool[r as usize]
        })
        .collect();
    get_accept_result_ref(
        raw_accept,
        golden,
        &draft,
        candidate_token_ids,
        is_verify,
        ftp,
        row_to_req,
    )
}

/// `get_accept_result*` outputs including optional `predicted_accept_rates`.
#[derive(Clone, Debug, PartialEq)]
pub struct AcceptanceResultWithConfidence {
    pub token_ids: Vec<i32>,
    pub effective_accept: Vec<bool>,
    pub is_final: Vec<bool>,
    pub predicted_accept_rates: Option<Vec<f32>>,
}

/// `get_accept_result_ref` with confidence prefix-product averaging (`predicted_accept_rates`).
#[allow(clippy::too_many_arguments)]
pub fn get_accept_result_ref_with_confidence(
    raw_accept: &[bool],
    golden: Option<&[i32]>,
    draft_token_ids: &[i32],
    candidate_token_ids: &[i32],
    is_verify: &[bool],
    ftp: &[i32],
    row_to_req: &[i32],
    num_steps: usize,
    confidence: Option<&[f32]>,
) -> AcceptanceResultWithConfidence {
    let base = get_accept_result_ref(
        raw_accept,
        golden,
        draft_token_ids,
        candidate_token_ids,
        is_verify,
        ftp,
        row_to_req,
    );
    let total_q = raw_accept.len();
    let predicted_accept_rates = if let Some(conf) = confidence {
        assert!(
            num_steps > 0,
            "num_steps must be positive when confidence is supplied"
        );
        assert_eq!(conf.len(), total_q);
        let num_reqs = ftp.len();
        let mut rates = vec![1.0f32; num_reqs * num_steps];
        for r in 0..total_q {
            if !is_verify[r] {
                continue;
            }
            let req = row_to_req[r] as usize;
            let pos = (r as i32 - ftp[req]) as usize;
            assert!(
                pos < num_steps,
                "get_accept_result_ref_with_confidence: step {pos} >= num_steps {num_steps}"
            );
            rates[req * num_steps + pos] = conf[r];
        }
        for req in 0..num_reqs {
            let mut prod = 1.0f32;
            for pos in 0..num_steps {
                prod *= rates[req * num_steps + pos];
                rates[req * num_steps + pos] = prod;
            }
        }
        let mut predicted_sum = vec![0.0f32; num_steps];
        let mut counts = vec![0usize; num_steps];
        for r in 0..total_q {
            if !is_verify[r] {
                continue;
            }
            let req = row_to_req[r] as usize;
            let pos = (r as i32 - ftp[req]) as usize;
            predicted_sum[pos] += rates[req * num_steps + pos];
            counts[pos] += 1;
        }
        Some(
            (0..num_steps)
                .map(|pos| predicted_sum[pos] / counts[pos].max(1) as f32)
                .collect(),
        )
    } else {
        None
    };

    AcceptanceResultWithConfidence {
        token_ids: base.token_ids,
        effective_accept: base.effective_accept,
        is_final: base.is_final,
        predicted_accept_rates,
    }
}

/// `get_accept_result` gathering both `draft_token_ids_pool` and optional `confidence_pool` via `read_rows`.
#[allow(clippy::too_many_arguments)]
pub fn get_accept_result_with_confidence(
    raw_accept: &[bool],
    golden: Option<&[i32]>,
    draft_token_ids_pool: &[i32],
    read_rows: &[i32],
    candidate_token_ids: &[i32],
    is_verify: &[bool],
    ftp: &[i32],
    row_to_req: &[i32],
    num_steps: usize,
    confidence_pool: Option<&[f32]>,
) -> AcceptanceResultWithConfidence {
    assert_eq!(read_rows.len(), raw_accept.len());
    let draft: Vec<i32> = read_rows
        .iter()
        .map(|&r| {
            assert!(r >= 0 && (r as usize) < draft_token_ids_pool.len());
            draft_token_ids_pool[r as usize]
        })
        .collect();
    let conf: Option<Vec<f32>> = confidence_pool.map(|pool| {
        read_rows
            .iter()
            .map(|&r| {
                assert!(r >= 0 && (r as usize) < pool.len());
                pool[r as usize]
            })
            .collect()
    });
    get_accept_result_ref_with_confidence(
        raw_accept,
        golden,
        &draft,
        candidate_token_ids,
        is_verify,
        ftp,
        row_to_req,
        num_steps,
        conf.as_deref(),
    )
}

/// Prefix acceptance and metadata for `finalize_sampling*`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerificationResult {
    pub num_steps: usize,
    pub effective_accept: Vec<bool>,
    pub is_final: Vec<bool>,
    pub first_token_positions: Vec<i32>,
    pub seqlens_q: Vec<i32>,
    pub row_to_req: Vec<i32>,
    pub is_verify: Vec<bool>,
    pub draft_token_logprobs: Option<Vec<f32>>,
    pub stop_token_ids: Option<Vec<i32>>,
}

/// Reference for speculative verification and ordinary row-wise sampling (`finalize_sampling_ref`).
pub fn finalize_sampling_ref(
    effective_token_ids: &[i32],
    token_logprobs: &[f32],
    sum_smaller_probs: Option<&[f32]>,
    top_logprobs: Option<&[f32]>,
    top_token_ids: Option<&[i32]>,
    topk_n: usize,
    verification_result: Option<&VerificationResult>,
) -> TargetSamplingOutput {
    let Some(vr) = verification_result else {
        let rows = effective_token_ids.len();
        return TargetSamplingOutput {
            sampled: SampledInfo {
                bs: Some(rows),
                nextn: 1,
                is_verified_token: false,
                token_ids: effective_token_ids.to_vec(),
                token_logprobs: token_logprobs.to_vec(),
                sum_smaller_probs: sum_smaller_probs.map(|v| v.to_vec()),
                topk_tokens: DraghaEngineTopkInfo {
                    topk: if topk_n > 0 { Some(topk_n) } else { None },
                    logps: top_logprobs.map(|v| v.to_vec()),
                    tokens: top_token_ids.map(|v| v.to_vec()),
                },
            },
            verified: None,
            sampled_token_ids_gpu: effective_token_ids.to_vec(),
            last_valid_offset: vec![0; rows],
            num_generated_tokens: Vec::new(),
            num_verified_tokens: Vec::new(),
            predicted_accept_rates: None,
            emitted_stop_token: None,
            first_token_positions: None,
            accepted_token_last_logprobs: None,
        };
    };

    assert!(vr.num_steps > 0, "finalize_sampling: num_steps must be > 0");
    let total_q = vr.effective_accept.len();
    assert_eq!(effective_token_ids.len(), total_q);
    assert_eq!(token_logprobs.len(), total_q);
    let req_cnt = vr.first_token_positions.len();

    let final_rows: Vec<usize> = (0..total_q).filter(|&r| vr.is_final[r]).collect();
    assert_eq!(
        final_rows.len(),
        req_cnt,
        "each request needs exactly one final row"
    );
    let mut last_valid_offset = Vec::with_capacity(req_cnt);
    for (req, &row) in final_rows.iter().enumerate() {
        last_valid_offset.push(row as i32 - vr.first_token_positions[req]);
    }

    let mut num_generated_tokens = vec![0i32; vr.num_steps];
    let mut num_verified_tokens = vec![0i32; vr.num_steps];
    for r in 0..total_q {
        let req = vr.row_to_req[r] as usize;
        let local_step = r as i32 - vr.first_token_positions[req];
        let step = (local_step.max(0) as usize).min(vr.num_steps - 1);
        if vr.effective_accept[r] {
            num_generated_tokens[step] += 1;
        }
        if vr.is_verify[r] {
            num_verified_tokens[step] += 1;
        }
    }

    let emitted_stop_token = vr.stop_token_ids.as_ref().map(|stops| {
        let num_stop_tokens = stops.len() / req_cnt.max(1);
        let mut hits = vec![false; req_cnt];
        for r in 0..total_q {
            if !(vr.effective_accept[r] || vr.is_final[r]) {
                continue;
            }
            let req = vr.row_to_req[r] as usize;
            let token = effective_token_ids[r];
            let stop_base = req * num_stop_tokens;
            if (0..num_stop_tokens).any(|c| stops[stop_base + c] == token) {
                hits[req] = true;
            }
        }
        hits
    });

    let mut sampled_token_ids = Vec::with_capacity(req_cnt);
    let mut sampled_token_logprobs = Vec::with_capacity(req_cnt);
    let mut sampled_ssp = sum_smaller_probs.map(|_| Vec::with_capacity(req_cnt));
    let mut sampled_top_lp = top_logprobs.map(|_| Vec::with_capacity(req_cnt * topk_n));
    let mut sampled_top_ids = top_token_ids.map(|_| Vec::with_capacity(req_cnt * topk_n));
    for &row in &final_rows {
        sampled_token_ids.push(effective_token_ids[row]);
        sampled_token_logprobs.push(token_logprobs[row]);
        if let (Some(ssp), Some(out)) = (sum_smaller_probs, sampled_ssp.as_mut()) {
            out.push(ssp[row]);
        }
        if let (Some(tlp), Some(out)) = (top_logprobs, sampled_top_lp.as_mut()) {
            out.extend_from_slice(&tlp[row * topk_n..(row + 1) * topk_n]);
        }
        if let (Some(tid), Some(out)) = (top_token_ids, sampled_top_ids.as_mut()) {
            out.extend_from_slice(&tid[row * topk_n..(row + 1) * topk_n]);
        }
    }

    let mut verified_token_ids = Vec::with_capacity(total_q);
    let mut verified_token_logprobs = Vec::with_capacity(total_q);
    let mut verified_ssp = sum_smaller_probs.map(|_| vec![0.0f32; total_q]);
    let mut verified_top_lp = top_logprobs.map(|_| vec![0.0f32; total_q * topk_n]);
    let mut verified_top_ids = top_token_ids.map(|_| vec![0i32; total_q * topk_n]);
    for r in 0..total_q {
        let accepted = vr.effective_accept[r];
        verified_token_ids.push(if accepted { effective_token_ids[r] } else { -1 });
        verified_token_logprobs.push(if accepted { token_logprobs[r] } else { 0.0 });
        if let (Some(ssp), Some(out)) = (sum_smaller_probs, verified_ssp.as_mut()) {
            out[r] = if accepted { ssp[r] } else { 0.0 };
        }
        if let (Some(tlp), Some(out)) = (top_logprobs, verified_top_lp.as_mut()) {
            for c in 0..topk_n {
                out[r * topk_n + c] = if accepted {
                    tlp[r * topk_n + c]
                } else {
                    0.0
                };
            }
        }
        if let (Some(tid), Some(out)) = (top_token_ids, verified_top_ids.as_mut()) {
            for c in 0..topk_n {
                out[r * topk_n + c] = if accepted { tid[r * topk_n + c] } else { 0 };
            }
        }
    }

    let sampled = SampledInfo {
        bs: Some(req_cnt),
        nextn: 1,
        is_verified_token: false,
        token_ids: sampled_token_ids.clone(),
        token_logprobs: sampled_token_logprobs,
        sum_smaller_probs: sampled_ssp,
        topk_tokens: DraghaEngineTopkInfo {
            topk: if topk_n > 0 { Some(topk_n) } else { None },
            logps: sampled_top_lp,
            tokens: sampled_top_ids,
        },
    };

    let verified = SampledInfo {
        bs: Some(req_cnt),
        nextn: 1,
        is_verified_token: true,
        token_ids: verified_token_ids,
        token_logprobs: verified_token_logprobs,
        sum_smaller_probs: verified_ssp,
        topk_tokens: DraghaEngineTopkInfo {
            topk: if topk_n > 0 { Some(topk_n) } else { None },
            logps: verified_top_lp,
            tokens: verified_top_ids,
        },
    };

    TargetSamplingOutput {
        sampled,
        verified: Some(verified),
        sampled_token_ids_gpu: sampled_token_ids,
        last_valid_offset,
        num_generated_tokens,
        num_verified_tokens,
        predicted_accept_rates: None,
        emitted_stop_token,
        first_token_positions: Some(vr.first_token_positions.clone()),
        accepted_token_last_logprobs: vr.draft_token_logprobs.clone(),
    }
}

/// Production entry point matching `finalize_sampling`.
pub fn finalize_sampling(
    effective_token_ids: &[i32],
    token_logprobs: &[f32],
    sum_smaller_probs: Option<&[f32]>,
    top_logprobs: Option<&[f32]>,
    top_token_ids: Option<&[i32]>,
    topk_n: usize,
    verification_result: Option<&VerificationResult>,
) -> TargetSamplingOutput {
    finalize_sampling_ref(
        effective_token_ids,
        token_logprobs,
        sum_smaller_probs,
        top_logprobs,
        top_token_ids,
        topk_n,
        verification_result,
    )
}

// ---------------------------------------------------------------------------
// Confidence / finalization
// ---------------------------------------------------------------------------

/// `compute_confidence_error_ref`: sum of absolute errors on verify rows only.
pub fn compute_confidence_error_ref(
    accept_probs: &[f32],
    confidence: &[f32],
    verify_masks: &[bool],
) -> f32 {
    assert_eq!(accept_probs.len(), confidence.len());
    assert_eq!(accept_probs.len(), verify_masks.len());
    accept_probs
        .iter()
        .zip(confidence.iter())
        .zip(verify_masks.iter())
        .filter(|(_, verify)| **verify)
        .map(|((a, c), _)| (a - c).abs())
        .sum()
}

/// `compute_confidence_error`. FIXME(gpu): replaces the kernel reduction.
pub fn compute_confidence_error(
    accept_probs: &[f32],
    confidence: &[f32],
    verify_masks: &[bool],
) -> f32 {
    compute_confidence_error_ref(accept_probs, confidence, verify_masks)
}

fn validate_finalize_inputs(inputs: &FinalizeVerificationInputs<'_>) -> (usize, usize, usize) {
    let total_q = inputs.effective_accept.len();
    assert!(total_q > 0, "finalize_verification needs packed rows");
    assert_eq!(inputs.is_final.len(), total_q);
    assert_eq!(inputs.effective_token_ids.len(), total_q);
    assert_eq!(inputs.token_logprobs.len(), total_q);
    assert_eq!(inputs.row_to_req.len(), total_q);
    assert_eq!(inputs.is_verify.len(), total_q);
    if let Some(ssp) = inputs.sum_smaller_probs {
        assert_eq!(ssp.len(), total_q);
    }
    assert_eq!(
        inputs.top_logprobs.is_some(),
        inputs.top_token_ids.is_some()
    );
    let topk_n = if let Some(top_lp) = inputs.top_logprobs {
        assert_eq!(top_lp.len() % total_q, 0);
        let n = top_lp.len() / total_q;
        assert_eq!(inputs.top_token_ids.unwrap().len(), top_lp.len());
        n
    } else {
        0
    };

    let req_cnt = inputs.ftp.len();
    assert!(req_cnt > 0, "finalize_verification needs requests");
    assert_eq!(inputs.seqlen_q.len(), req_cnt);

    let has_confidence = inputs.confidence_pool.is_some();
    assert_eq!(has_confidence, inputs.accept_probs.is_some());
    assert_eq!(has_confidence, inputs.mtp_info_read_rows.is_some());
    assert_eq!(has_confidence, inputs.stop_token_ids.is_some());
    if let Some(stops) = inputs.stop_token_ids {
        assert_eq!(stops.len() % req_cnt, 0);
    }
    if has_confidence {
        assert_eq!(inputs.accept_probs.unwrap().len(), total_q);
        assert_eq!(inputs.mtp_info_read_rows.unwrap().len(), total_q);
    }
    (total_q, req_cnt, topk_n)
}

/// `finalize_verification_ref`: produces both request-level sampled payloads
/// and row-level verified payloads from packed verification rows.
pub fn finalize_verification_ref(inputs: &FinalizeVerificationInputs<'_>) -> FinalizedVerification {
    let (total_q, req_cnt, topk_n) = validate_finalize_inputs(inputs);
    let rows: Vec<usize> = (0..total_q).collect();
    let final_rows: Vec<usize> = rows
        .iter()
        .copied()
        .filter(|&r| inputs.is_final[r])
        .collect();
    assert_eq!(
        final_rows.len(),
        req_cnt,
        "each request needs exactly one final row"
    );
    for (req, &row) in final_rows.iter().enumerate() {
        assert_eq!(
            inputs.row_to_req[row] as usize, req,
            "final rows out of order"
        );
    }

    let mut last_valid_offset = Vec::with_capacity(req_cnt);
    for (req, &row) in final_rows.iter().enumerate() {
        last_valid_offset.push(row as i32 - inputs.ftp[req]);
    }

    let mut num_generated_tokens = vec![0i32; inputs.num_steps];
    let mut num_verified_tokens = vec![0i32; inputs.num_steps];
    if inputs.num_steps > 0 {
        for r in 0..total_q {
            let req = inputs.row_to_req[r] as usize;
            assert!(req < req_cnt, "row_to_req out of range");
            let local_step = r as i32 - inputs.ftp[req];
            let step = (local_step.max(0) as usize).min(inputs.num_steps - 1);
            if inputs.effective_accept[r] {
                num_generated_tokens[step] += 1;
            }
            if inputs.is_verify[r] {
                num_verified_tokens[step] += 1;
            }
        }
    }

    let mut batch_confidence_error = 0.0f32;
    let mut emitted_stop_token: Option<Vec<bool>> = None;
    if let (Some(accept_probs), Some(confidence_pool), Some(read_rows), Some(stop_token_ids)) = (
        inputs.accept_probs,
        inputs.confidence_pool,
        inputs.mtp_info_read_rows,
        inputs.stop_token_ids,
    ) {
        let num_stop_tokens = stop_token_ids.len() / req_cnt;
        let confidence: Vec<f32> = read_rows
            .iter()
            .map(|&r| {
                assert!(r >= 0 && (r as usize) < confidence_pool.len());
                confidence_pool[r as usize]
            })
            .collect();
        batch_confidence_error =
            compute_confidence_error_ref(accept_probs, &confidence, inputs.is_verify);

        let mut hits = vec![false; req_cnt];
        for r in 0..total_q {
            if !(inputs.effective_accept[r] || inputs.is_final[r]) {
                continue;
            }
            let req = inputs.row_to_req[r] as usize;
            let token = inputs.effective_token_ids[r];
            let stop_base = req * num_stop_tokens;
            if (0..num_stop_tokens).any(|c| stop_token_ids[stop_base + c] == token) {
                hits[req] = true;
            }
        }
        emitted_stop_token = Some(hits);
    }

    let mut sampled_token_ids = Vec::with_capacity(req_cnt);
    let mut sampled_token_logprobs = Vec::with_capacity(req_cnt);
    let mut sampled_sum_smaller_probs = inputs
        .sum_smaller_probs
        .map(|_| Vec::with_capacity(req_cnt));
    let mut sampled_top_logprobs = inputs
        .top_logprobs
        .map(|_| Vec::with_capacity(req_cnt * topk_n));
    let mut sampled_top_token_ids = inputs
        .top_token_ids
        .map(|_| Vec::with_capacity(req_cnt * topk_n));
    for &row in &final_rows {
        sampled_token_ids.push(inputs.effective_token_ids[row]);
        sampled_token_logprobs.push(inputs.token_logprobs[row]);
        if let (Some(ssp), Some(out)) =
            (inputs.sum_smaller_probs, sampled_sum_smaller_probs.as_mut())
        {
            out.push(ssp[row]);
        }
        if let (Some(top_lp), Some(out)) = (inputs.top_logprobs, sampled_top_logprobs.as_mut()) {
            out.extend_from_slice(&top_lp[row * topk_n..(row + 1) * topk_n]);
        }
        if let (Some(top_ids), Some(out)) = (inputs.top_token_ids, sampled_top_token_ids.as_mut()) {
            out.extend_from_slice(&top_ids[row * topk_n..(row + 1) * topk_n]);
        }
    }

    let mut verified_token_ids = Vec::with_capacity(total_q);
    let mut verified_token_logprobs = Vec::with_capacity(total_q);
    let mut verified_sum_smaller_probs = inputs.sum_smaller_probs.map(|_| vec![0.0f32; total_q]);
    let mut verified_top_logprobs = inputs.top_logprobs.map(|_| vec![0.0f32; total_q * topk_n]);
    let mut verified_top_token_ids = inputs.top_token_ids.map(|_| vec![0i32; total_q * topk_n]);
    for r in 0..total_q {
        let accepted = inputs.effective_accept[r];
        verified_token_ids.push(if accepted {
            inputs.effective_token_ids[r]
        } else {
            -1
        });
        verified_token_logprobs.push(if accepted {
            inputs.token_logprobs[r]
        } else {
            0.0
        });
        if let (Some(ssp), Some(out)) = (
            inputs.sum_smaller_probs,
            verified_sum_smaller_probs.as_mut(),
        ) {
            out[r] = if accepted { ssp[r] } else { 0.0 };
        }
        if let (Some(top_lp), Some(out)) = (inputs.top_logprobs, verified_top_logprobs.as_mut()) {
            for c in 0..topk_n {
                out[r * topk_n + c] = if accepted {
                    top_lp[r * topk_n + c]
                } else {
                    0.0
                };
            }
        }
        if let (Some(top_ids), Some(out)) = (inputs.top_token_ids, verified_top_token_ids.as_mut())
        {
            for c in 0..topk_n {
                out[r * topk_n + c] = if accepted { top_ids[r * topk_n + c] } else { 0 };
            }
        }
    }

    FinalizedVerification {
        last_valid_offset,
        num_generated_tokens,
        num_verified_tokens,
        batch_confidence_error,
        emitted_stop_token,
        sampled_token_ids,
        sampled_token_logprobs,
        sampled_sum_smaller_probs,
        sampled_top_logprobs,
        sampled_top_token_ids,
        verified_token_ids,
        verified_token_logprobs,
        verified_sum_smaller_probs,
        verified_top_logprobs,
        verified_top_token_ids,
    }
}

/// `finalize_verification`. FIXME(gpu): replaces `ops.finalize_verification_tl`.
pub fn finalize_verification(inputs: &FinalizeVerificationInputs<'_>) -> FinalizedVerification {
    assert!(inputs.num_steps > 0, "num_steps must be positive");
    finalize_verification_ref(inputs)
}

// ---------------------------------------------------------------------------
// Typed kernel factories (CPU dispatch)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrepareVerificationKernel {
    pub num_steps: usize,
}

/// FIXME(gpu): `ops.prepare_verification_metadata_tl(num_steps)`.
pub fn prepare_verification_metadata_tl(num_steps: usize) -> PrepareVerificationKernel {
    PrepareVerificationKernel { num_steps }
}

impl PrepareVerificationKernel {
    pub fn call(
        &self,
        ftp: &[i32],
        seqlen_q: &[i32],
        total_q: usize,
    ) -> (Vec<i32>, Vec<i32>, Vec<bool>) {
        prepare_verification_metadata(ftp, seqlen_q, total_q, self.num_steps)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpandSamplingParamsKernel;

/// FIXME(gpu): `ops.expand_sampling_params_tl()`.
pub fn expand_sampling_params_tl() -> ExpandSamplingParamsKernel {
    ExpandSamplingParamsKernel
}

impl ExpandSamplingParamsKernel {
    pub fn call(
        &self,
        params: &SamplingKernelInputs,
        row_to_req: &[i32],
        local_step: &[i32],
    ) -> SamplingKernelInputs {
        expand_sampling_params(params, row_to_req, local_step)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapLookupKernel {
    pub mode: MapLookupMode,
    pub width: usize,
}

/// FIXME(gpu): `ops.map_lookup_tl(width, mode=..., value_dtype=...)`.
pub fn map_lookup_tl(width: usize, mode: MapLookupMode) -> MapLookupKernel {
    MapLookupKernel { mode, width }
}

impl MapLookupKernel {
    pub fn call(&self, key: Option<&[i32]>, value: LookupValue<'_>, query: &[i32]) -> LookupOutput {
        map_lookup(key, value, query.len(), self.width, query, self.mode)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RemapDraftTopkKernel {
    pub force_topk: usize,
    pub vocab_size: usize,
}

/// FIXME(gpu): `ops.remap_draft_topk_tl(force_topk, vocab_size)`.
pub fn remap_draft_topk_tl(force_topk: usize, vocab_size: usize) -> RemapDraftTopkKernel {
    RemapDraftTopkKernel {
        force_topk,
        vocab_size,
    }
}

impl RemapDraftTopkKernel {
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        draft_topk_index: &[i32],
        draft_topk_logprobs: &[f32],
        draft_token_ids_pool: &[i32],
        target_topk_index: &[i32],
        read_rows: &[i32],
    ) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
        let _ = self.force_topk;
        remap_draft_topk(
            draft_topk_index,
            draft_topk_logprobs,
            draft_token_ids_pool,
            target_topk_index,
            read_rows,
            self.vocab_size,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GetAcceptResultKernel {
    pub has_golden: bool,
}

/// FIXME(gpu): `ops.get_accept_result_tl(has_golden)`.
pub fn get_accept_result_tl(has_golden: bool) -> GetAcceptResultKernel {
    GetAcceptResultKernel { has_golden }
}

impl GetAcceptResultKernel {
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        raw_accept: &[bool],
        golden: Option<&[i32]>,
        draft_token_ids_pool: &[i32],
        read_rows: &[i32],
        candidate_token_ids: &[i32],
        is_verify: &[bool],
        ftp: &[i32],
        row_to_req: &[i32],
    ) -> AcceptanceResult {
        let golden = if self.has_golden { golden } else { None };
        get_accept_result(
            raw_accept,
            golden,
            draft_token_ids_pool,
            read_rows,
            candidate_token_ids,
            is_verify,
            ftp,
            row_to_req,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinalizeVerificationKernel {
    pub has_sum_smaller_probs: bool,
    pub has_confidence: bool,
    pub num_steps: usize,
    pub num_stop_tokens: usize,
}

/// FIXME(gpu): `ops.finalize_verification_tl(has_ssp, has_confidence, steps, stops)`.
pub fn finalize_verification_tl(
    has_sum_smaller_probs: bool,
    has_confidence: bool,
    num_steps: usize,
    num_stop_tokens: usize,
) -> FinalizeVerificationKernel {
    FinalizeVerificationKernel {
        has_sum_smaller_probs,
        has_confidence,
        num_steps,
        num_stop_tokens,
    }
}

impl FinalizeVerificationKernel {
    pub fn call(&self, inputs: &FinalizeVerificationInputs<'_>) -> FinalizedVerification {
        assert_eq!(
            self.has_sum_smaller_probs,
            inputs.sum_smaller_probs.is_some()
        );
        assert_eq!(self.has_confidence, inputs.confidence_pool.is_some());
        if self.num_steps != 0 {
            assert_eq!(self.num_steps, inputs.num_steps);
        }
        finalize_verification(inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_executor::layers::sampler_utils::{
        LogitsTransformInputs, SamplingKernelInputs,
    };

    fn sampling_inputs() -> SamplingKernelInputs {
        SamplingKernelInputs {
            logits: LogitsTransformInputs {
                temperatures: vec![0.5, 1.5],
                top_ps: vec![0.9, 0.8],
                top_ks: vec![10, 20],
            },
            seq_seeds: vec![7, 11],
            sample_positions: vec![3, 9],
        }
    }

    #[test]
    fn kernel_factory_names_are_declared() {
        assert_eq!(SAMPLER_KERNEL_FACTORIES.len(), 6);
        assert!(SAMPLER_KERNEL_FACTORIES.contains(&"finalize_verification_tl"));
        let kernel = finalize_verification_tl(false, false, 2, 0);
        assert_eq!(kernel.num_steps, 2);
    }

    #[test]
    fn preparation_and_expansion_match_reference_helpers() {
        let (row_to_req, local_step, is_verify) =
            prepare_verification_metadata_tl(3).call(&[0, 2], &[2, 3], 5);
        assert_eq!(row_to_req, vec![0, 0, 1, 1, 1]);
        assert_eq!(local_step, vec![0, 1, 0, 1, 2]);
        assert_eq!(is_verify, vec![true, false, true, true, false]);

        let expanded =
            expand_sampling_params_tl().call(&sampling_inputs(), &row_to_req, &local_step);
        assert_eq!(expanded.logits.temperatures, vec![0.5, 0.5, 1.5, 1.5, 1.5]);
        assert_eq!(expanded.seq_seeds, vec![7, 7, 11, 11, 11]);
        assert_eq!(
            expanded.sample_positions,
            vec![3, 3 + 10_000_019, 9, 9 + 10_000_019, 9 + 20_000_038]
        );
    }

    #[test]
    fn map_lookup_handles_both_modes_and_integer_values() {
        let key = [11, 12, 21, 22];
        let values = [0.25f32, 0.75, 1.25, 1.75];
        assert_eq!(
            map_lookup_f32(Some(&key), &values, 2, 2, &[12, 99], MapLookupMode::ByKey),
            vec![0.75, f32::NEG_INFINITY]
        );
        assert_eq!(
            map_lookup_f32(None, &values, 2, 2, &[1, 2], MapLookupMode::ByIndex),
            vec![0.75, f32::NEG_INFINITY]
        );
        let ints = [5, 6, 7, 8];
        assert_eq!(
            map_lookup(
                None,
                LookupValue::I32(&ints),
                2,
                2,
                &[0, 3],
                MapLookupMode::ByIndex,
            ),
            LookupOutput::I32(vec![5, -1])
        );
    }

    #[test]
    fn remap_draft_topk_follows_existing_reference() {
        let draft_index = [1, 2];
        let draft_lp = [0.1f32, 0.2];
        let pool = [1, 2];
        let target = [1, 2];
        let (aligned, local, identity) =
            remap_draft_topk_tl(2, 3).call(&draft_index, &draft_lp, &pool, &target, &[0]);
        assert_eq!(aligned, vec![0.1, 0.2]);
        assert_eq!(local, vec![0]);
        assert_eq!(identity, vec![0]);
    }

    #[test]
    fn accept_result_applies_golden_and_prefix_acceptance() {
        let raw = [true, false, true, true];
        let golden = [-1, 42, -1, -1];
        let draft_pool = [10, 42, 30, 40];
        let read_rows = [0, 1, 2, 3];
        let candidate = [10, 42, 30, 40];
        let is_verify = [true, true, true, false];
        let ftp = [0, 2];
        let row_to_req = [0, 0, 1, 1];
        let result = get_accept_result_tl(true).call(
            &raw,
            Some(&golden),
            &draft_pool,
            &read_rows,
            &candidate,
            &is_verify,
            &ftp,
            &row_to_req,
        );
        assert_eq!(result.token_ids, vec![10, 42, 30, 40]);
        assert_eq!(result.effective_accept, vec![true, true, true, false]);
        assert_eq!(result.is_final, vec![false, false, false, true]);
    }

    #[test]
    fn confidence_error_only_counts_verify_rows() {
        let accept = [0.2f32, 0.3, 0.4];
        let confidence = [0.5f32, 0.3, 0.9];
        let verify = [true, false, true];
        assert!((compute_confidence_error(&accept, &confidence, &verify) - 0.8).abs() < 1e-6);
    }

    fn finalize_inputs<'a>(
        accept: &'a [bool],
        is_final: &'a [bool],
        token_ids: &'a [i32],
        logprobs: &'a [f32],
        ssp: Option<&'a [f32]>,
        top_lp: Option<&'a [f32]>,
        top_ids: Option<&'a [i32]>,
        ftp: &'a [i32],
        seqlen_q: &'a [i32],
        row_to_req: &'a [i32],
        is_verify: &'a [bool],
        num_steps: usize,
        accept_probs: Option<&'a [f32]>,
        confidence_pool: Option<&'a [f32]>,
        confidence_rows: Option<&'a [i32]>,
        stops: Option<&'a [i32]>,
    ) -> FinalizeVerificationInputs<'a> {
        FinalizeVerificationInputs {
            effective_accept: accept,
            is_final,
            effective_token_ids: token_ids,
            token_logprobs: logprobs,
            sum_smaller_probs: ssp,
            top_logprobs: top_lp,
            top_token_ids: top_ids,
            ftp,
            seqlen_q,
            row_to_req,
            is_verify,
            num_steps,
            accept_probs,
            confidence_pool,
            mtp_info_read_rows: confidence_rows,
            stop_token_ids: stops,
        }
    }

    #[test]
    fn finalize_verification_builds_sampled_and_verified_payloads() {
        let accept = [true, false, false, true];
        let is_final = [false, true, false, true];
        let tokens = [11, 12, 21, 22];
        let logprobs = [0.1f32, 0.2, 0.3, 0.4];
        let ssp = [0.5f32, 0.6, 0.7, 0.8];
        let top_lp = [1.0f32, 0.9, 2.0, 1.9, 3.0, 2.9, 4.0, 3.9];
        let top_ids = [101, 102, 201, 202, 301, 302, 401, 402];
        let ftp = [0, 2];
        let seqlen_q = [2, 2];
        let row_to_req = [0, 0, 1, 1];
        let is_verify = [true, false, true, false];
        let inputs = finalize_inputs(
            &accept,
            &is_final,
            &tokens,
            &logprobs,
            Some(&ssp),
            Some(&top_lp),
            Some(&top_ids),
            &ftp,
            &seqlen_q,
            &row_to_req,
            &is_verify,
            2,
            None,
            None,
            None,
            None,
        );
        let out = finalize_verification_tl(true, false, 2, 0).call(&inputs);
        assert_eq!(out.last_valid_offset, vec![1, 1]);
        assert_eq!(out.num_generated_tokens, vec![1, 1]);
        assert_eq!(out.num_verified_tokens, vec![2, 0]);
        assert_eq!(out.batch_confidence_error, 0.0);
        assert_eq!(out.emitted_stop_token, None);
        assert_eq!(out.sampled_token_ids, vec![12, 22]);
        assert_eq!(out.sampled_token_logprobs, vec![0.2, 0.4]);
        assert_eq!(out.sampled_sum_smaller_probs, Some(vec![0.6, 0.8]));
        assert_eq!(out.verified_token_ids, vec![11, -1, -1, 22]);
        assert_eq!(
            out.verified_top_logprobs,
            Some(vec![1.0, 0.9, 0.0, 0.0, 0.0, 0.0, 4.0, 3.9])
        );
        assert_eq!(out.sampled_top_token_ids, Some(vec![201, 202, 401, 402]));
    }

    #[test]
    fn finalize_verification_tracks_stop_tokens_and_confidence() {
        let accept = [true, true, false, false];
        let is_final = [false, true, false, true];
        let tokens = [11, 12, 21, 22];
        let logprobs = [0.1f32, 0.2, 0.3, 0.4];
        let ftp = [0, 2];
        let seqlen_q = [2, 2];
        let row_to_req = [0, 0, 1, 1];
        let is_verify = [true, false, true, false];
        let accept_probs = [0.7f32, 0.8, 0.6, 0.9];
        let confidence_pool = [0.5f32, 0.75, 0.65, 0.4];
        let confidence_rows = [0, 1, 3, 2];
        let stops = [12, -1, 99, -1];
        let inputs = finalize_inputs(
            &accept,
            &is_final,
            &tokens,
            &logprobs,
            None,
            None,
            None,
            &ftp,
            &seqlen_q,
            &row_to_req,
            &is_verify,
            2,
            Some(&accept_probs),
            Some(&confidence_pool),
            Some(&confidence_rows),
            Some(&stops),
        );
        let out = finalize_verification_tl(false, true, 2, 2).call(&inputs);
        assert_eq!(out.sampled_token_ids, vec![12, 22]);
        assert_eq!(out.emitted_stop_token, Some(vec![true, false]));
        assert!((out.batch_confidence_error - 0.4).abs() < 1e-6);
        assert_eq!(out.num_generated_tokens, vec![1, 1]);
    }

    #[test]
    fn get_accept_result_with_confidence_computes_prefix_product_means() {
        // Req 0: 2 verify steps + 1 fresh (conf 0.8, 0.5 -> prefix [0.8, 0.4]).
        // Req 1: 1 verify step + 1 fresh (conf 0.6 -> prefix [0.6]).
        let raw_accept = [true, false, true, false, true];
        let draft_pool = [10, 20, 30, 40];
        let conf_pool = [0.8f32, 0.5, 0.6, 0.9];
        let read_rows = [0, 1, 0, 2, 0];
        let cand = [10, 99, 12, 40, 50];
        let is_verify = [true, true, false, true, false];
        let ftp = [0, 3];
        let row_to_req = [0, 0, 0, 1, 1];
        let res = get_accept_result_with_confidence(
            &raw_accept,
            None,
            &draft_pool,
            &read_rows,
            &cand,
            &is_verify,
            &ftp,
            &row_to_req,
            2,
            Some(&conf_pool),
        );
        let rates = res.predicted_accept_rates.unwrap();
        assert_eq!(rates.len(), 2);
        // pos 0: mean(0.8, 0.6) = 0.7; pos 1: mean(0.4) = 0.4
        assert!((rates[0] - 0.7).abs() < 1e-6);
        assert!((rates[1] - 0.4).abs() < 1e-6);
        assert_eq!(res.effective_accept, vec![true, false, false, false, false]);
        assert_eq!(res.is_final, vec![false, true, false, true, false]);
    }

    #[test]
    fn finalize_sampling_ordinary_and_speculative() {
        let ord = finalize_sampling(&[5, 6], &[-0.1, -0.2], None, None, None, 0, None);
        assert!(ord.verified.is_none());
        assert_eq!(ord.sampled.token_ids, vec![5, 6]);
        assert_eq!(ord.last_valid_offset, vec![0, 0]);

        let vr = VerificationResult {
            num_steps: 2,
            effective_accept: vec![true, false, false],
            is_final: vec![false, true, false],
            first_token_positions: vec![0],
            seqlens_q: vec![3],
            row_to_req: vec![0, 0, 0],
            is_verify: vec![true, true, false],
            draft_token_logprobs: Some(vec![-0.2, -0.5, 0.0]),
            stop_token_ids: Some(vec![9, -1]),
        };
        let spec = finalize_sampling(&[10, 9, 12], &[-0.1, -0.3, -0.4], None, None, None, 0, Some(&vr));
        assert_eq!(spec.sampled.token_ids, vec![9]);
        assert_eq!(spec.last_valid_offset, vec![1]);
        assert_eq!(spec.emitted_stop_token, Some(vec![true]));
        assert_eq!(spec.num_generated_tokens, vec![1, 0]);
        assert_eq!(spec.num_verified_tokens, vec![1, 1]);
    }
}
