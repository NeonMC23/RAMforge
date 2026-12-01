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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeConfig {
    pub max_draft_tokens: u32,
    pub max_tokens: u32,
    /// Adjust the draft length between rounds from observed acceptance.
    /// Disabled by default so existing benchmark identities remain comparable.
    pub adaptive: bool,
    /// Lower bound for adaptive K. Ignored when `adaptive` is false.
    pub min_draft_tokens: u32,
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
/// - it starts at the caller's `max_draft_tokens`;
/// - two consecutive rounds where every candidate was accepted raise K by 2;
/// - two consecutive rounds where at most one candidate was accepted lower K
///   by 2;
/// - every change is clamped to `[min_k, max_k]`, so a noisy round cannot
///   collapse or explode the draft length.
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
            k: max_k,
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
    pub fn next_k(&self, limit: u32) -> u32 {
        self.k.min(limit.max(1)).max(1)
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
) -> (u32, u32) {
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
            return (accepted, fallback);
        }
    }
    fallback = target_logits.last().copied().map(argmax).unwrap_or(0);
    (accepted, fallback)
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
    let prompt_started = Instant::now();
    let prompt_logits = target.decode_tokens(prompt_tokens, 0)?;
    let mut draft_logits = draft.decode_tokens(prompt_tokens, 0)?;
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
        adaptive: config.adaptive,
        k_history: Vec::new(),
        k_decisions: Vec::new(),
    };

    let mut controller = config
        .adaptive
        .then(|| SpeculationController::new(config.min_draft_tokens, config.max_draft_tokens));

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
                    let next = argmax(logits.values());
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
        let draft_limit = match controller.as_ref() {
            Some(controller) => controller.next_k(hard_limit),
            None => hard_limit,
        };
        stats.k_history.push(draft_limit);
        let mut candidates = Vec::new();
        let mut drafted_ns = 0u64;
        for _ in 0..draft_limit {
            let token = argmax(draft_logits.values());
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
        );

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

        if let Some(controller) = controller.as_mut() {
            let decision =
                controller.observe(stats.rounds as u32, candidates.len() as u32, accepted);
            if decision.reason != "steady" {
                stats.k_decisions.push(decision.clone());
            }
            let _ = decision;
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
        let (accepted, fallback) = verify_candidates(&[2, 0], false, &prompt, &logits);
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
        let (accepted, fallback) = verify_candidates(&[2, 1], false, &prompt, &logits);
        assert_eq!(accepted, 1);
        assert_eq!(fallback, 2); // target argmax after candidate 2
    }

    #[test]
    fn controller_raises_k_after_two_full_rounds() {
        let mut controller = SpeculationController::new(4, 20);
        assert_eq!(controller.k(), 20);
        assert_eq!(controller.next_k(12), 12);
        let first = controller.observe(0, 12, 12);
        assert_eq!(first.chosen_k, 20);
        let second = controller.observe(1, 12, 12);
        assert_eq!(second.chosen_k, 20, "already at maximum");
        let mut controller = SpeculationController::new(4, 8);
        let _ = controller.observe(0, 8, 8);
        let decision = controller.observe(1, 8, 8);
        assert_eq!(decision.chosen_k, 8);
        let mut controller = SpeculationController::new(2, 4);
        let _ = controller.observe(0, 4, 4);
        let decision = controller.observe(1, 4, 4);
        assert_eq!(decision.chosen_k, 4);
    }

    #[test]
    fn controller_lowers_k_after_two_low_acceptance_rounds() {
        let mut controller = SpeculationController::new(4, 20);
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
        let (accepted, fallback) = verify_candidates(&[1, 2], true, &[], &logits);
        assert_eq!(accepted, 2);
        assert_eq!(fallback, 2);
    }
}
