//! Greedy speculative decoding with multi-token target verification.
//!
//! The target model verifies a batch of draft candidates in one forward and
//! returns logits for every position. The first mismatch becomes the target
//! fallback. The fallback is carried as the first token of the next verification
//! batch, so a round costs one target forward rather than a separate fallback
//! decode.
//!
//! This module is deliberately restricted to greedy sampling. Exact
//! distribution-preserving speculative sampling for temperature/top-k/top-p is
//! not implemented; callers must reject those configurations.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::forgecore::{ForgeCoreAdapterError, ForgeCoreLogits, ForgeCoreSession};
use crate::sampling::validate_finite_logits;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeConfig {
    pub max_draft_tokens: u32,
    pub max_tokens: u32,
    /// Adjust the draft length between rounds from observed acceptance.
    /// Disabled by default so existing benchmark identities remain comparable.
    pub adaptive: bool,
    /// Lower bound for adaptive K. Ignored when `adaptive` is false.
    pub min_draft_tokens: u32,
    /// True when the target weights exceed the resident memory window, so a
    /// verification batch is dominated by one weight read rather than
    /// per-position compute. Adaptive mode starts at the maximum K in this
    /// regime; the cost model still lowers it if acceptance does not justify it.
    pub storage_bound: bool,
    /// Prompt tokens already resident in both contexts' KV cache. The caller
    /// must have trimmed KV to exactly this prefix before the call.
    pub prefix_reused_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeRound {
    pub round: u32,
    pub candidates: u32,
    pub accepted: u32,
    pub rejected: u32,
    pub fallback: u32,
    pub target_evaluated: u32,
    pub target_ns: u64,
    pub draft_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeStats {
    pub prompt_tokens: u64,
    pub emitted_tokens: u64,
    pub rounds: u64,
    pub draft_tokens_generated: u64,
    pub target_positions_evaluated: u64,
    pub accepted_tokens: u64,
    pub rejected_tokens: u64,
    pub fallback_tokens: u64,
    pub target_only_tokens: u64,
    pub target_forwards: u64,
    pub acceptance_rate_bps: u32,
    pub avg_accepted_per_round_x100: u32,
    pub target_forward_ns: u64,
    pub draft_forward_ns: u64,
    pub used_target_only_fallback: bool,
    pub prompt_ns: u64,
    pub first_token_ns: Option<u64>,
    pub total_ns: u64,
    pub stop_reason: String,
    pub rounds_detail: Vec<SpeculativeRound>,
    /// Number of candidate positions tested at each draft index. Length is
    /// `max_draft_tokens`; late rounds may test fewer.
    #[serde(default)]
    pub position_attempts: Vec<u64>,
    /// Number of candidates accepted at each draft index.
    #[serde(default)]
    pub position_accepts: Vec<u64>,
    /// Prompt tokens served from a retained KV prefix.
    #[serde(default)]
    pub prompt_reused_tokens: u64,
    /// True when the draft length was adjusted between rounds.
    #[serde(default)]
    pub adaptive: bool,
    /// Draft length used in each round.
    #[serde(default)]
    pub k_history: Vec<u32>,
    /// Controller decisions, including unchanged rounds.
    #[serde(default)]
    pub k_decisions: Vec<SpeculationDecision>,
}

/// One adaptive-K decision. Kept in the stats so a benchmark can explain why
/// the draft length changed instead of reporting only a final number.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculationDecision {
    pub round: u32,
    pub previous_k: u32,
    pub chosen_k: u32,
    pub accepted_last_round: u32,
    pub candidates_last_round: u32,
    pub reason: String,
}

/// Bounded acceptance-driven K controller.
///
/// The controller is intentionally conservative:
/// - it starts at `min_k`, so a low-acceptance workload pays almost no draft
///   cost while the first measurement is collected;
/// - `choose_k_from_measurements` then selects K by maximizing expected
///   emitted tokens per estimated round time, using measured acceptance and
///   target/draft costs;
/// - every change is clamped to `[min_k, max_k]` and requires a 2% predicted
///   improvement, so a noisy round cannot collapse or explode the draft
///   length.
///
/// Acceptance is measured, not assumed. The controller never changes target
/// verification semantics and never changes the draft model.
#[derive(Debug, Clone)]
pub struct SpeculationController {
    min_k: u32,
    max_k: u32,
    k: u32,
    full_streak: u32,
    low_streak: u32,
}

impl SpeculationController {
    pub fn new(min_k: u32, max_k: u32) -> Self {
        let max_k = max_k.max(1);
        let min_k = min_k.max(1).min(max_k);
        Self {
            min_k,
            max_k,
            k: min_k,
            full_streak: 0,
            low_streak: 0,
        }
    }

    pub fn k(&self) -> u32 {
        self.k
    }

    pub fn min_k(&self) -> u32 {
        self.min_k
    }

    pub fn max_k(&self) -> u32 {
        self.max_k
    }

    /// Draft length to use for the next round, additionally bounded by the
    /// remaining context/output budget computed by the decoder.
    /// Force the next draft length, clamped to the controller's bounds.
    pub fn set_k(&mut self, k: u32) {
        self.k = k.max(1).min(self.max_k).max(self.min_k);
    }

    pub fn next_k(&self, limit: u32) -> u32 {
        self.k.min(limit.max(1)).max(1)
    }

    /// True once at least one round has produced target and draft timings.
    pub fn has_cost_measurements(&self, stats: &SpeculativeStats) -> bool {
        stats.target_forwards > 0
            && stats.draft_tokens_generated > 0
            && stats.target_forward_ns > 0
            && stats.draft_forward_ns > 0
    }

    /// Choose K by maximizing expected accepted tokens per estimated round
    /// time, using measured per-position acceptance and measured target/draft
    /// costs.
    ///
    /// Target cost is modeled as `T_last * ((K+1)/(K_last+1))^0.6`: verification
    /// batches amortize weight reads but still grow with the number of
    /// positions. The exponent is a measured-shape approximation, not a
    /// universal constant; the current K is retained unless the new estimate
    /// is at least 2% better.
    pub fn choose_k_from_measurements(
        &mut self,
        stats: &SpeculativeStats,
        candidates_last_round: u32,
        accepted_last_round: u32,
        limit: u32,
        min_k: u32,
    ) -> SpeculationDecision {
        let previous_k = self.k;
        let hard_max = limit.min(self.max_k).max(1);
        let floor = min_k.max(1).min(hard_max);
        if !self.has_cost_measurements(stats) || stats.k_history.is_empty() {
            self.k = self.k.min(hard_max).max(floor);
            return SpeculationDecision {
                round: stats.rounds as u32,
                previous_k,
                chosen_k: self.k,
                accepted_last_round,
                candidates_last_round,
                reason: "insufficient timing data; keep current draft length".to_string(),
            };
        }
        let last_k = *stats.k_history.last().unwrap_or(&self.k) as f64;
        let t_last = stats.target_forward_ns as f64 / stats.target_forwards.max(1) as f64;
        let d = stats.draft_forward_ns as f64 / stats.draft_tokens_generated.max(1) as f64;
        if !t_last.is_finite() || !d.is_finite() || t_last <= 0.0 || d <= 0.0 {
            return SpeculationDecision {
                round: stats.rounds as u32,
                previous_k,
                chosen_k: self.k,
                accepted_last_round,
                candidates_last_round,
                reason: "timing values are not usable; keep current draft length".to_string(),
            };
        }
        let global_p = if stats.draft_tokens_generated == 0 {
            0.0
        } else {
            stats.accepted_tokens as f64 / stats.draft_tokens_generated as f64
        }
        .clamp(0.0, 1.0);
        // Last position that actually produced observations. Unseen positions
        // decay from that rate instead of inheriting the global average, which
        // would make an untested long draft look as good as the first token.
        let last_observed = stats
            .position_attempts
            .iter()
            .rposition(|attempts| *attempts > 0);
        let probability = |position: usize| -> f64 {
            let attempts = stats.position_attempts.get(position).copied().unwrap_or(0);
            let accepts = stats.position_accepts.get(position).copied().unwrap_or(0);
            if attempts > 0 {
                // Laplace-smoothed Bernoulli estimate.
                ((accepts as f64) + 1.0) / ((attempts as f64) + 2.0)
            } else {
                let (anchor, anchor_position) = match last_observed {
                    Some(index) => {
                        let a = stats.position_accepts.get(index).copied().unwrap_or(0) as f64;
                        let n = stats.position_attempts.get(index).copied().unwrap_or(0) as f64;
                        (((a + 1.0) / (n + 2.0)), index)
                    }
                    None => (global_p, 0),
                };
                let gap = position.saturating_sub(anchor_position) as i32;
                (anchor * 0.75_f64.powi(gap.max(0))).clamp(0.0, 1.0)
            }
        };
        // Verification cost shape depends on what dominates the target
        // forward. A memory-resident model pays per-position compute, while an
        // out-of-core model pays roughly one weight read per batch regardless
        // of K. Measure the per-position target time and use a flatter exponent
        // for the storage-bound regime instead of assuming one universal curve.
        let positions_per_forward = if stats.target_forwards == 0 {
            1.0
        } else {
            (stats.target_positions_evaluated as f64 / stats.target_forwards as f64).max(1.0)
        };
        let per_position_ns = t_last / positions_per_forward;
        let cost_exponent = if per_position_ns >= 300_000_000.0 {
            0.2
        } else {
            0.6
        };
        let score = |k: u32| -> (f64, f64) {
            let mut expected = 1.0;
            for position in 0..k as usize {
                expected += probability(position);
            }
            let target = t_last * (((k + 1) as f64) / (last_k + 1.0)).powf(cost_exponent);
            let total = target + d * k as f64;
            if total <= 0.0 {
                (0.0, expected)
            } else {
                (expected / total, expected)
            }
        };
        // Explore upward gradually. A large jump charges the full draft cost
        // before its acceptance can be measured, which is exactly the failure
        // this controller exists to avoid.
        let explore_max = if self.k < hard_max {
            (self.k.saturating_add(4)).min(hard_max)
        } else {
            hard_max
        };
        let mut best_k = floor;
        let mut best = score(floor);
        for k in (floor + 1)..=explore_max.max(floor) {
            let candidate = score(k);
            if candidate.0 > best.0 {
                best = candidate;
                best_k = k;
            }
        }
        let current = score(self.k.min(hard_max).max(floor));
        if best.0 <= current.0 * 1.02 {
            best_k = self.k.min(hard_max).max(floor);
        }
        self.k = best_k;
        let reason = if best_k == previous_k {
            "cost model keeps the current draft length".to_string()
        } else {
            format!(
                "cost model selects K={best_k} from measured acceptance and target/draft timings (predicted {:.3} emitted tokens/ms vs {:.3})",
                best.0 * 1000.0,
                current.0 * 1000.0
            )
        };
        SpeculationDecision {
            round: stats.rounds as u32,
            previous_k,
            chosen_k: best_k,
            accepted_last_round,
            candidates_last_round,
            reason,
        }
    }

    /// Observe the outcome of one verification round and update the state.
    pub fn observe(&mut self, round: u32, candidates: u32, accepted: u32) -> SpeculationDecision {
        let previous_k = self.k;
        let mut reason = "steady".to_string();
        if candidates > 0 && accepted >= candidates {
            self.full_streak = self.full_streak.saturating_add(1);
            self.low_streak = 0;
        } else if candidates > 0 && accepted <= 1 {
            self.low_streak = self.low_streak.saturating_add(1);
            self.full_streak = 0;
        } else {
            self.full_streak = 0;
            self.low_streak = 0;
        }
        if self.full_streak >= 2 && self.k < self.max_k {
            self.k = self.k.saturating_add(2).min(self.max_k);
            self.full_streak = 0;
            reason = "all candidates accepted twice; increase draft length".to_string();
        } else if self.low_streak >= 2 && self.k > self.min_k {
            self.k = self.k.saturating_sub(2).max(self.min_k);
            self.low_streak = 0;
            reason = "at most one candidate accepted twice; reduce draft length".to_string();
        }
        SpeculationDecision {
            round,
            previous_k,
            chosen_k: self.k,
            accepted_last_round: accepted,
            candidates_last_round: candidates,
            reason,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeOutput {
    pub token_ids: Vec<u32>,
    pub stats: SpeculativeStats,
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_value = values.first().copied().unwrap_or(f32::NEG_INFINITY);
    for (index, value) in values.iter().enumerate().skip(1) {
        if *value > best_value {
            best = index;
            best_value = *value;
        }
    }
    best as u32
}

fn finite_argmax(values: &[f32]) -> Result<u32, ForgeCoreAdapterError> {
    validate_finite_logits(values)
        .map_err(|error| ForgeCoreAdapterError::Logits(format!("sampling failed: {error}")))?;
    Ok(argmax(values))
}

/// Pure acceptance logic shared by the decoder and unit tests.
///
/// `target_logits` has one entry per candidate when there is no pending token,
/// or one extra entry for the pending token at index 0. `prompt_logits` predicts
/// the token after the already-decoded context and is used only when there is no
/// pending token.
fn verify_candidates(
    candidates: &[u32],
    has_pending: bool,
    prompt_logits: &[f32],
    target_logits: &[&[f32]],
) -> Result<(u32, u32), ForgeCoreAdapterError> {
    validate_finite_logits(prompt_logits)
        .map_err(|error| ForgeCoreAdapterError::Logits(format!("sampling failed: {error}")))?;
    for logits in target_logits {
        validate_finite_logits(logits)
            .map_err(|error| ForgeCoreAdapterError::Logits(format!("sampling failed: {error}")))?;
    }
    let pending_offset = usize::from(has_pending);
    let mut accepted = 0u32;
    let fallback: u32;
    let mut previous: &[f32] = if has_pending {
        target_logits.first().copied().unwrap_or(&[])
    } else {
        prompt_logits
    };
    for (index, candidate) in candidates.iter().enumerate() {
        let target = argmax(previous);
        if *candidate == target {
            accepted += 1;
            previous = target_logits
                .get(index + pending_offset)
                .copied()
                .unwrap_or(&[]);
        } else {
            fallback = target;
            return Ok((accepted, fallback));
        }
    }
    fallback = target_logits.last().copied().map(argmax).unwrap_or(0);
    Ok((accepted, fallback))
}

/// Run one greedy speculative generation.
///
/// `prompt_tokens` are decoded into both contexts at position 0. The sessions
/// must be opened with `n_outputs_max_per_seq >= max_draft_tokens + 1` and a KV
/// dtype supported by the backend. The draft vocabulary must be a compatible
/// subset of the target vocabulary; this is validated by the caller from GGUF
/// metadata.
pub fn generate_speculative<F>(
    target: &mut ForgeCoreSession,
    draft: &mut ForgeCoreSession,
    prompt_tokens: &[u32],
    config: SpeculativeConfig,
    eos: Option<u32>,
    mut on_token: F,
) -> Result<SpeculativeOutput, ForgeCoreAdapterError>
where
    F: FnMut(u32) -> Result<(), ForgeCoreAdapterError>,
{
    if prompt_tokens.is_empty() {
        return Err(ForgeCoreAdapterError::Configuration(
            "speculative prompt is empty".to_string(),
        ));
    }
    if config.max_draft_tokens == 0 {
        return Err(ForgeCoreAdapterError::Configuration(
            "max draft tokens must be greater than zero".to_string(),
        ));
    }
    if config.max_tokens == 0 {
        return Err(ForgeCoreAdapterError::Configuration(
            "max tokens must be greater than zero".to_string(),
        ));
    }
    let target_batch = target.effective_batch_tokens();
    let draft_batch = draft.effective_batch_tokens();
    if config.max_draft_tokens.saturating_add(1) > target_batch {
        return Err(ForgeCoreAdapterError::Configuration(format!(
            "draft length {} plus pending token exceeds target n_batch {}",
            config.max_draft_tokens, target_batch
        )));
    }
    if config.max_draft_tokens > draft_batch {
        return Err(ForgeCoreAdapterError::Configuration(format!(
            "draft length {} exceeds draft n_batch {}",
            config.max_draft_tokens, draft_batch
        )));
    }
    let max_context = target.context_length().min(draft.context_length());
    if prompt_tokens.len() as u32 >= max_context {
        return Err(ForgeCoreAdapterError::Configuration(format!(
            "prompt has {} tokens but effective context is {}",
            prompt_tokens.len(),
            max_context
        )));
    }

    let generation_started = Instant::now();
    let draft_vocab = draft.vocab_size();
    if prompt_tokens.iter().any(|token| *token >= draft_vocab) {
        return Err(ForgeCoreAdapterError::Configuration(
            "prompt contains tokens outside the draft vocabulary; use ordinary decoding"
                .to_string(),
        ));
    }
    if config.prefix_reused_tokens as usize >= prompt_tokens.len() {
        return Err(ForgeCoreAdapterError::Configuration(
            "prefix reuse must leave at least one prompt token to decode".to_string(),
        ));
    }
    let reused = config.prefix_reused_tokens as usize;
    let prompt_started = Instant::now();
    let prompt_logits = target.decode_tokens(&prompt_tokens[reused..], reused as u32)?;
    let mut draft_logits = draft.decode_tokens(&prompt_tokens[reused..], reused as u32)?;
    let prompt_ns = prompt_started.elapsed().as_nanos() as u64;

    let mut token_ids = Vec::new();
    let mut rounds_detail = Vec::new();
    let mut stats = SpeculativeStats {
        prompt_tokens: prompt_tokens.len() as u64,
        emitted_tokens: 0,
        rounds: 0,
        draft_tokens_generated: 0,
        target_positions_evaluated: 0,
        accepted_tokens: 0,
        rejected_tokens: 0,
        fallback_tokens: 0,
        target_only_tokens: 0,
        target_forwards: 0,
        acceptance_rate_bps: 0,
        avg_accepted_per_round_x100: 0,
        target_forward_ns: 0,
        draft_forward_ns: 0,
        used_target_only_fallback: false,
        prompt_ns,
        first_token_ns: None,
        total_ns: 0,
        stop_reason: String::new(),
        rounds_detail: Vec::new(),
        position_attempts: vec![0; config.max_draft_tokens as usize],
        position_accepts: vec![0; config.max_draft_tokens as usize],
        prompt_reused_tokens: reused as u64,
        adaptive: config.adaptive,
        k_history: Vec::new(),
        k_decisions: Vec::new(),
    };

    let mut controller = config
        .adaptive
        .then(|| SpeculationController::new(config.min_draft_tokens, config.max_draft_tokens));
    if config.storage_bound {
        if let Some(controller) = controller.as_mut() {
            controller.set_k(config.max_draft_tokens);
        }
    }

    let mut target_position = prompt_tokens.len() as u32;
    let mut draft_position = prompt_tokens.len() as u32;
    let mut pending: Option<u32> = None;
    let mut prompt_target_logits: Option<ForgeCoreLogits> = Some(prompt_logits);
    let mut hit_eos = false;

    while token_ids.len() < config.max_tokens as usize && target_position < max_context {
        if token_ids.len() >= config.max_tokens as usize {
            break;
        }
        let pending_for_target = pending.take();
        if let Some(token) = pending_for_target {
            if token >= draft_vocab {
                // The target emitted a token that the draft cannot represent.
                // Finish with ordinary greedy target decoding without losing
                // the already-emitted prefix.
                stats.used_target_only_fallback = true;
                let started = Instant::now();
                let mut logits = target.decode_token(token, target_position)?;
                stats.target_forward_ns = stats
                    .target_forward_ns
                    .saturating_add(started.elapsed().as_nanos() as u64);
                stats.target_forwards += 1;
                stats.target_positions_evaluated += 1;
                target_position += 1;
                while token_ids.len() < config.max_tokens as usize && target_position < max_context
                {
                    let next = finite_argmax(logits.values())?;
                    if Some(next) == eos {
                        hit_eos = true;
                        break;
                    }
                    if stats.first_token_ns.is_none() {
                        stats.first_token_ns = Some(generation_started.elapsed().as_nanos() as u64);
                    }
                    on_token(next)?;
                    token_ids.push(next);
                    stats.target_only_tokens += 1;
                    if token_ids.len() >= config.max_tokens as usize {
                        break;
                    }
                    let started = Instant::now();
                    logits = target.decode_token(next, target_position)?;
                    stats.target_forward_ns = stats
                        .target_forward_ns
                        .saturating_add(started.elapsed().as_nanos() as u64);
                    stats.target_forwards += 1;
                    stats.target_positions_evaluated += 1;
                    target_position += 1;
                }
                break;
            }
            let started = Instant::now();
            draft_logits = draft.decode_token(token, draft_position)?;
            stats.draft_forward_ns = stats
                .draft_forward_ns
                .saturating_add(started.elapsed().as_nanos() as u64);
            draft_position += 1;
        }
        let candidate_start = target_position + u32::from(pending_for_target.is_some());

        let remaining_context = max_context.saturating_sub(candidate_start);
        let remaining_output = config
            .max_tokens
            .saturating_sub(token_ids.len() as u32)
            .saturating_sub(1);
        let hard_limit = config
            .max_draft_tokens
            .min(remaining_context)
            .min(remaining_output.max(1));
        let draft_limit = match controller.as_mut() {
            Some(controller) => {
                if stats.rounds > 0 {
                    let (candidates_last, accepted_last) = stats
                        .rounds_detail
                        .last()
                        .map(|round| (round.candidates, round.accepted))
                        .unwrap_or((0, 0));
                    let decision = controller.choose_k_from_measurements(
                        &stats,
                        candidates_last,
                        accepted_last,
                        hard_limit,
                        config.min_draft_tokens,
                    );
                    if decision.reason != "cost model keeps the current draft length"
                        && !decision.reason.contains("insufficient timing data")
                    {
                        stats.k_decisions.push(decision.clone());
                    }
                    decision.chosen_k
                } else {
                    controller.next_k(hard_limit)
                }
            }
            None => hard_limit,
        };
        stats.k_history.push(draft_limit);
        let mut candidates = Vec::new();
        let mut drafted_ns = 0u64;
        for _ in 0..draft_limit {
            let token = finite_argmax(draft_logits.values())?;
            candidates.push(token);
            let started = Instant::now();
            draft_logits = draft.decode_token(token, draft_position)?;
            drafted_ns = drafted_ns.saturating_add(started.elapsed().as_nanos() as u64);
            draft_position += 1;
            if Some(token) == eos {
                break;
            }
        }
        stats.draft_forward_ns = stats.draft_forward_ns.saturating_add(drafted_ns);
        if candidates.is_empty() {
            break;
        }

        let mut batch =
            Vec::with_capacity(candidates.len() + usize::from(pending_for_target.is_some()));
        if let Some(token) = pending_for_target {
            batch.push(token);
        }
        batch.extend_from_slice(&candidates);
        let started = Instant::now();
        let verified = target.decode_tokens_all_logits(&batch, target_position)?;
        let target_ns = started.elapsed().as_nanos() as u64;
        stats.target_forward_ns = stats.target_forward_ns.saturating_add(target_ns);
        stats.target_forwards += 1;
        stats.target_positions_evaluated = stats
            .target_positions_evaluated
            .saturating_add(batch.len() as u64);
        stats.draft_tokens_generated = stats
            .draft_tokens_generated
            .saturating_add(candidates.len() as u64);

        let prompt_values = prompt_target_logits
            .as_ref()
            .map(|logits| logits.values())
            .unwrap_or(&[]);
        let verified_values: Vec<&[f32]> = verified.iter().map(|logits| logits.values()).collect();
        let (accepted, fallback) = verify_candidates(
            &candidates,
            pending_for_target.is_some(),
            prompt_values,
            &verified_values,
        )?;

        for (position, _) in candidates.iter().enumerate() {
            if let Some(attempts) = stats.position_attempts.get_mut(position) {
                *attempts += 1;
            }
            if position < accepted as usize {
                if let Some(accepts) = stats.position_accepts.get_mut(position) {
                    *accepts += 1;
                }
            }
        }

        let mut round_stop = false;
        for &token in &candidates[..accepted as usize] {
            if token_ids.len() >= config.max_tokens as usize {
                round_stop = true;
                break;
            }
            if Some(token) == eos {
                round_stop = true;
                hit_eos = true;
                break;
            }
            if stats.first_token_ns.is_none() {
                stats.first_token_ns = Some(generation_started.elapsed().as_nanos() as u64);
            }
            on_token(token)?;
            token_ids.push(token);
            stats.accepted_tokens += 1;
        }
        stats.rejected_tokens += u64::from(candidates.len() as u32 - accepted);

        let keep_end = candidate_start + accepted;
        if keep_end < candidate_start + candidates.len() as u32 {
            target.remove_kv_range(0, keep_end, Some(candidate_start + candidates.len() as u32))?;
            draft.remove_kv_range(0, keep_end, Some(candidate_start + candidates.len() as u32))?;
        }

        let mut fallback_emitted = false;
        if !round_stop && token_ids.len() < config.max_tokens as usize {
            if Some(fallback) == eos {
                round_stop = true;
                hit_eos = true;
            } else {
                if stats.first_token_ns.is_none() {
                    stats.first_token_ns = Some(generation_started.elapsed().as_nanos() as u64);
                }
                on_token(fallback)?;
                token_ids.push(fallback);
                stats.fallback_tokens += 1;
                fallback_emitted = true;
            }
        }

        rounds_detail.push(SpeculativeRound {
            round: stats.rounds as u32,
            candidates: candidates.len() as u32,
            accepted,
            rejected: candidates.len() as u32 - accepted,
            fallback: u32::from(fallback_emitted),
            target_evaluated: batch.len() as u32,
            target_ns,
            draft_ns: drafted_ns,
        });
        stats.rounds += 1;

        if round_stop {
            break;
        }
        if fallback_emitted {
            pending = Some(fallback);
            target_position = keep_end;
            draft_position = keep_end;
        } else {
            break;
        }
        prompt_target_logits = None;
    }

    stats.stop_reason = if hit_eos {
        "eos"
    } else if token_ids.len() >= config.max_tokens as usize {
        "max_tokens"
    } else {
        "context_length"
    }
    .to_string();
    stats.emitted_tokens = token_ids.len() as u64;
    stats.total_ns = generation_started.elapsed().as_nanos() as u64;
    stats.acceptance_rate_bps = if stats.draft_tokens_generated == 0 {
        0
    } else {
        u32::try_from(
            stats
                .accepted_tokens
                .saturating_mul(10_000)
                .checked_div(stats.draft_tokens_generated)
                .unwrap_or(0),
        )
        .unwrap_or(u32::MAX)
    };
    stats.avg_accepted_per_round_x100 = if stats.rounds == 0 {
        0
    } else {
        u32::try_from(
            stats
                .accepted_tokens
                .saturating_mul(100)
                .checked_div(stats.rounds)
                .unwrap_or(0),
        )
        .unwrap_or(u32::MAX)
    };
    stats.rounds_detail = rounds_detail;
    Ok(SpeculativeOutput { token_ids, stats })
}

/// Validate that the draft tokenizer is a safe prefix of the target tokenizer.
///
/// Speculative verification compares raw token ids, so a draft upcast or a
/// different vocabulary would silently produce wrong candidates. The draft token
/// list and merges must match the target exactly over the draft's length; extra
/// target-only tokens are allowed because the target fallback can still emit
/// them.
pub fn draft_vocabulary_compatible(
    draft: &ramforge_core::GgufModel,
    target: &ramforge_core::GgufModel,
) -> Result<(), String> {
    let draft_meta = &draft.metadata;
    let target_meta = &target.metadata;
    for key in ["tokenizer.ggml.model", "tokenizer.ggml.pre"] {
        let a = metadata_string(draft_meta, key);
        let b = metadata_string(target_meta, key);
        if a != b {
            return Err(format!(
                "draft/target tokenizer mismatch for {key}: {:?} vs {:?}",
                a, b
            ));
        }
    }
    for key in ["tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"] {
        let a = metadata_u64(draft_meta, key);
        let b = metadata_u64(target_meta, key);
        if a != b {
            return Err(format!(
                "draft/target special-token mismatch for {key}: {:?} vs {:?}",
                a, b
            ));
        }
    }
    let draft_tokens = metadata_strings(draft_meta, "tokenizer.ggml.tokens")
        .ok_or_else(|| "draft tokenizer token list is unavailable".to_string())?;
    let target_tokens = metadata_strings(target_meta, "tokenizer.ggml.tokens")
        .ok_or_else(|| "target tokenizer token list is unavailable".to_string())?;
    if draft_tokens.len() > target_tokens.len() {
        return Err(format!(
            "draft vocabulary {} is larger than target vocabulary {}",
            draft_tokens.len(),
            target_tokens.len()
        ));
    }
    if !prefix_matches(&draft_tokens, &target_tokens) {
        return Err("draft token list is not an exact prefix of the target token list".to_string());
    }
    if let (Some(draft_merges), Some(target_merges)) = (
        metadata_strings(draft_meta, "tokenizer.ggml.merges"),
        metadata_strings(target_meta, "tokenizer.ggml.merges"),
    ) {
        if draft_merges.len() > target_merges.len()
            || !prefix_matches(&draft_merges, &target_merges)
        {
            return Err(
                "draft merge list is not an exact prefix of the target merge list".to_string(),
            );
        }
    }
    if let (Some(draft_types), Some(target_types)) = (
        metadata_u32s(draft_meta, "tokenizer.ggml.token_type"),
        metadata_u32s(target_meta, "tokenizer.ggml.token_type"),
    ) {
        if draft_types.len() > target_types.len() || !prefix_matches(&draft_types, &target_types) {
            return Err(
                "draft token-type list is not an exact prefix of the target list".to_string(),
            );
        }
    }
    Ok(())
}

fn prefix_matches<T: PartialEq>(draft: &[T], target: &[T]) -> bool {
    target.starts_with(draft)
}

fn metadata_string(
    metadata: &std::collections::BTreeMap<String, ramforge_core::MetadataValue>,
    key: &str,
) -> Option<String> {
    match metadata.get(key)? {
        ramforge_core::MetadataValue::String(value) => Some(value.clone()),
        _ => None,
    }
}

fn metadata_u64(
    metadata: &std::collections::BTreeMap<String, ramforge_core::MetadataValue>,
    key: &str,
) -> Option<u64> {
    match metadata.get(key)? {
        ramforge_core::MetadataValue::UInt64(value) => Some(*value),
        ramforge_core::MetadataValue::UInt32(value) => Some(u64::from(*value)),
        ramforge_core::MetadataValue::Int64(value) => u64::try_from(*value).ok(),
        ramforge_core::MetadataValue::Int32(value) => u64::try_from(*value).ok(),
        _ => None,
    }
}

fn metadata_strings(
    metadata: &std::collections::BTreeMap<String, ramforge_core::MetadataValue>,
    key: &str,
) -> Option<Vec<String>> {
    match metadata.get(key)? {
        ramforge_core::MetadataValue::Array(array) => array
            .values
            .iter()
            .map(|value| match value {
                ramforge_core::MetadataValue::String(value) => Some(value.clone()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn metadata_u32s(
    metadata: &std::collections::BTreeMap<String, ramforge_core::MetadataValue>,
    key: &str,
) -> Option<Vec<u32>> {
    match metadata.get(key)? {
        ramforge_core::MetadataValue::Array(array) => array
            .values
            .iter()
            .map(|value| match value {
                ramforge_core::MetadataValue::UInt32(value) => Some(*value),
                ramforge_core::MetadataValue::Int32(value) => u32::try_from(*value).ok(),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_compatibility_is_exact() {
        assert!(prefix_matches(&["a", "b"], &["a", "b", "c"]));
        assert!(!prefix_matches(&["a", "c"], &["a", "b", "c"]));
        assert!(!prefix_matches(&["a"], &[]));
    }

    #[test]
    fn argmax_uses_first_maximum() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[5.0]), 0);
    }

    #[test]
    fn verifies_all_candidates_and_returns_next_fallback() {
        // prompt predicts 2; after 2 the target predicts 0; after 0 it predicts 1.
        let prompt = [0.0, 0.0, 1.0];
        let l0 = [2.0, 0.0, 0.0];
        let l1 = [0.0, 1.0, 0.0];
        let logits: Vec<&[f32]> = vec![&l0, &l1];
        let (accepted, fallback) = verify_candidates(&[2, 0], false, &prompt, &logits).unwrap();
        assert_eq!(accepted, 2);
        assert_eq!(fallback, 1); // argmax of l1
    }

    #[test]
    fn verifies_partial_acceptance() {
        // prompt predicts 2; after candidate 2 the target predicts 2 again,
        // so candidate 1 at the next position is rejected.
        let prompt = [0.0, 0.0, 1.0];
        let l0 = [0.0, 0.0, 2.0];
        let logits: Vec<&[f32]> = vec![&l0];
        let (accepted, fallback) = verify_candidates(&[2, 1], false, &prompt, &logits).unwrap();
        assert_eq!(accepted, 1);
        assert_eq!(fallback, 2); // target argmax after candidate 2
    }

    #[test]
    fn verifies_non_finite_logits_are_rejected_before_argmax() {
        for (invalid, label) in [
            (f32::NAN, "NaN"),
            (f32::INFINITY, "+Inf"),
            (f32::NEG_INFINITY, "-Inf"),
        ] {
            let error = finite_argmax(&[0.0, invalid, 1.0]).unwrap_err();
            assert!(matches!(error, ForgeCoreAdapterError::Logits(_)));
            assert!(error
                .to_string()
                .contains(&format!("logits contain {label} at index 1")));
            let error = verify_candidates(&[1], false, &[0.0, invalid], &[]).unwrap_err();
            assert!(error
                .to_string()
                .contains(&format!("logits contain {label} at index 1")));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stats_for_cost(
        attempts: Vec<u64>,
        accepts: Vec<u64>,
        target_ns: u64,
        target_forwards: u64,
        draft_ns: u64,
        draft_tokens: u64,
        k_history: Vec<u32>,
        accepted: u64,
    ) -> SpeculativeStats {
        SpeculativeStats {
            prompt_tokens: 8,
            emitted_tokens: 8,
            rounds: 4,
            draft_tokens_generated: draft_tokens,
            target_positions_evaluated: 20,
            accepted_tokens: accepted,
            rejected_tokens: draft_tokens.saturating_sub(accepted),
            fallback_tokens: 4,
            target_only_tokens: 0,
            target_forwards,
            acceptance_rate_bps: 0,
            avg_accepted_per_round_x100: 0,
            target_forward_ns: target_ns,
            draft_forward_ns: draft_ns,
            used_target_only_fallback: false,
            prompt_ns: 1,
            first_token_ns: None,
            total_ns: 1,
            stop_reason: String::new(),
            rounds_detail: Vec::new(),
            position_attempts: attempts,
            position_accepts: accepts,
            prompt_reused_tokens: 0,
            adaptive: true,
            k_history,
            k_decisions: Vec::new(),
        }
    }

    #[test]
    fn cost_model_reduces_k_when_draft_cost_outweighs_acceptance() {
        // Shape measured on the 7B CPU target with a 1.5B draft: acceptance
        // decays and each draft token costs about 30 ms.
        let stats = stats_for_cost(
            vec![12, 12, 12, 12, 10, 9, 9, 9, 9, 9, 8, 7],
            vec![7, 6, 4, 3, 1, 0, 0, 0, 0, 0, 0, 0],
            2_359_330_750,
            12,
            1_434_255_603,
            48,
            vec![4],
            20,
        );
        let mut controller = SpeculationController::new(1, 12);
        let decision = controller.choose_k_from_measurements(&stats, 4, 3, 12, 1);
        assert!(decision.chosen_k <= 4, "chosen K={}", decision.chosen_k);
        assert!(decision.reason.contains("cost model"));
    }

    #[test]
    fn storage_bound_seed_starts_at_maximum() {
        let mut controller = SpeculationController::new(1, 12);
        assert_eq!(controller.k(), 1);
        controller.set_k(12);
        assert_eq!(controller.k(), 12);
        controller.set_k(99);
        assert_eq!(controller.k(), 12);
    }

    #[test]
    fn storage_bound_verification_does_not_penalize_large_k() {
        // Shape measured on the 32B out-of-core CPU target: a verification
        // batch of 8 costs about the same as 4 because weights dominate.
        let stats = stats_for_cost(
            vec![2, 1, 1, 1, 1, 1, 1, 0],
            vec![2, 1, 1, 1, 1, 1, 0, 0],
            15_104_074_495,
            2,
            721_997_157,
            8,
            vec![7],
            7,
        );
        let mut controller = SpeculationController::new(4, 8);
        controller.k = 7;
        let decision = controller.choose_k_from_measurements(&stats, 7, 7, 8, 4);
        assert!(
            decision.chosen_k >= 7,
            "storage-bound cost should not shrink K: {}",
            decision.chosen_k
        );
    }

    #[test]
    fn cost_model_keeps_or_raises_k_when_acceptance_is_high_and_draft_is_cheap() {
        let stats = stats_for_cost(
            vec![10, 10, 10, 10, 10, 10],
            vec![10, 10, 10, 10, 10, 10],
            2_000_000_000,
            10,
            100_000_000,
            100,
            vec![6],
            60,
        );
        let mut controller = SpeculationController::new(1, 12);
        controller.k = 6;
        let decision = controller.choose_k_from_measurements(&stats, 6, 6, 12, 1);
        assert!(decision.chosen_k >= 6, "chosen K={}", decision.chosen_k);
    }

    #[test]
    fn cost_model_waits_for_measurements() {
        let stats = stats_for_cost(vec![0; 4], vec![0; 4], 0, 0, 0, 0, Vec::new(), 0);
        let mut controller = SpeculationController::new(2, 8);
        let decision = controller.choose_k_from_measurements(&stats, 0, 0, 8, 2);
        assert_eq!(decision.chosen_k, 2, "starts at the requested floor");
        assert!(decision.reason.contains("insufficient timing data"));
    }

    #[test]
    fn controller_raises_k_after_two_full_rounds() {
        let mut controller = SpeculationController::new(4, 8);
        assert_eq!(controller.k(), 4);
        let _ = controller.observe(0, 8, 8);
        let decision = controller.observe(1, 8, 8);
        assert_eq!(decision.chosen_k, 6);
        let mut controller = SpeculationController::new(2, 4);
        assert_eq!(controller.k(), 2);
        let _ = controller.observe(0, 4, 4);
        let decision = controller.observe(1, 4, 4);
        assert_eq!(decision.chosen_k, 4);
    }

    #[test]
    fn controller_lowers_k_after_two_low_acceptance_rounds() {
        let mut controller = SpeculationController::new(4, 20);
        controller.k = 20;
        let _ = controller.observe(0, 20, 1);
        let decision = controller.observe(1, 20, 0);
        assert_eq!(decision.chosen_k, 18);
        assert!(decision.reason.contains("reduce"));
        let _ = controller.observe(2, 18, 0);
        let decision = controller.observe(3, 18, 0);
        assert_eq!(decision.chosen_k, 16);
    }

    #[test]
    fn controller_never_leaves_bounds_and_resets_streaks() {
        let mut controller = SpeculationController::new(6, 10);
        controller.k = 10;
        let _ = controller.observe(0, 10, 0);
        let _ = controller.observe(1, 10, 0);
        assert_eq!(controller.k(), 8);
        // One good round resets the low streak; K stays.
        let _ = controller.observe(2, 8, 5);
        assert_eq!(controller.k(), 8);
        let _ = controller.observe(3, 8, 0);
        let _ = controller.observe(4, 8, 0);
        assert_eq!(controller.k(), 6);
        let _ = controller.observe(5, 6, 0);
        let _ = controller.observe(6, 6, 0);
        assert_eq!(controller.k(), 6, "minimum bound holds");
    }

    #[test]
    fn pending_token_shifts_logits_by_one() {
        // l0 is after the pending token and predicts draft 1; l1 is after 1
        // and predicts draft 2. The fallback after 2 is the argmax of l1.
        let l0 = [0.0, 1.0, 0.0];
        let l1 = [0.0, 0.0, 1.0];
        let logits: Vec<&[f32]> = vec![&l0, &l1];
        let (accepted, fallback) = verify_candidates(&[1, 2], true, &[], &logits).unwrap();
        assert_eq!(accepted, 2);
        assert_eq!(fallback, 2);
    }
}
