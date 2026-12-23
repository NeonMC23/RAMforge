//! Authoritative provider-native tokenizer contract for loaded models.
//!
//! The pure-Rust `ramforge_core::Tokenizer` is retained for metadata/pre-load
//! fallback and for architectures where its generic implementation is correct.
//! Once a model is loaded through forgeCORE, text encoding, decoding and
//! streaming decode use the provider's native tokenizer so model-specific
//! pre-tokenizers (notably `tekken-num3`) are never interpreted by the generic
//! implementation.

use std::fmt;

use crate::forgecore::{ForgeCoreAdapterError, ForgeCoreModel, ForgeCoreTokenizerInfo};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerContractError {
    Provider(String),
    VocabularyMismatch { provider: u32, model: u32 },
    EmittedPrefixChanged,
}

impl TokenizerContractError {
    fn is_incomplete_utf8(&self) -> bool {
        matches!(self, Self::Provider(message) if message.contains("UTF-8"))
    }
}

impl fmt::Display for TokenizerContractError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Provider(message) => formatter.write_str(message),
            Self::VocabularyMismatch { provider, model } => write!(
                formatter,
                "provider tokenizer vocabulary {provider} does not match loaded model vocabulary {model}"
            ),
            Self::EmittedPrefixChanged => formatter.write_str(
                "native tokenizer decoding changed a previously emitted prefix",
            ),
        }
    }
}

impl std::error::Error for TokenizerContractError {}

impl From<ForgeCoreAdapterError> for TokenizerContractError {
    fn from(error: ForgeCoreAdapterError) -> Self {
        Self::Provider(error.to_string())
    }
}

/// Validated, provider-native tokenizer view for one loaded model.
#[derive(Debug, Clone)]
pub struct TokenizerContract<'a> {
    model: &'a ForgeCoreModel,
    info: ForgeCoreTokenizerInfo,
}

impl<'a> TokenizerContract<'a> {
    pub fn new(model: &'a ForgeCoreModel) -> Result<Self, TokenizerContractError> {
        let info = model.tokenizer_info()?;
        let model_vocab = model.metadata().vocab_size;
        if model_vocab != 0 && info.n_vocab != model_vocab {
            return Err(TokenizerContractError::VocabularyMismatch {
                provider: info.n_vocab,
                model: model_vocab,
            });
        }
        Ok(Self { model, info })
    }

    pub fn info(&self) -> &ForgeCoreTokenizerInfo {
        &self.info
    }

    pub fn eos_id(&self) -> Option<u32> {
        self.info.eos_id
    }

    pub fn encode(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<u32>, TokenizerContractError> {
        self.model
            .tokenize_text(text, add_special, parse_special)
            .map_err(TokenizerContractError::from)
    }

    /// Prompt encoding contract used by all loaded-model text paths:
    /// model-configured BOS/EOS addition, no parsing of special-token spellings.
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, TokenizerContractError> {
        self.encode(text, true, false)
    }

    pub fn decode(
        &self,
        tokens: &[u32],
        remove_special: bool,
        unparse_special: bool,
    ) -> Result<String, TokenizerContractError> {
        self.model
            .detokenize_text(tokens, remove_special, unparse_special)
            .map_err(TokenizerContractError::from)
    }

    pub fn streaming_decoder(&self) -> ProviderStreamingDecoder<'a> {
        ProviderStreamingDecoder {
            contract: self.clone(),
            tokens: Vec::new(),
            emitted: String::new(),
        }
    }
}

/// Incremental provider-native decoder for streaming generation output.
///
/// It decodes the complete generated token prefix with the provider tokenizer
/// and emits only the newly completed suffix. An incomplete UTF-8 sequence is
/// held until later tokens complete it; an unfinished trailing sequence at
/// finish emits one replacement marker.
#[derive(Debug, Clone)]
pub struct ProviderStreamingDecoder<'a> {
    contract: TokenizerContract<'a>,
    tokens: Vec<u32>,
    emitted: String,
}

impl<'a> ProviderStreamingDecoder<'a> {
    pub fn new(model: &'a ForgeCoreModel) -> Result<Self, TokenizerContractError> {
        Ok(TokenizerContract::new(model)?.streaming_decoder())
    }

    pub fn push(&mut self, token: u32) -> Result<String, TokenizerContractError> {
        self.tokens.push(token);
        match self.contract.decode(&self.tokens, false, false) {
            Ok(full) if full.starts_with(self.emitted.as_str()) => {
                let piece = full[self.emitted.len()..].to_string();
                self.emitted = full;
                Ok(piece)
            }
            Ok(_) => Err(TokenizerContractError::EmittedPrefixChanged),
            Err(error) if error.is_incomplete_utf8() => Ok(String::new()),
            Err(error) => Err(error),
        }
    }

    pub fn finish(&mut self) -> Result<String, TokenizerContractError> {
        if self.tokens.is_empty() {
            return Ok(String::new());
        }
        match self.contract.decode(&self.tokens, false, false) {
            Ok(full) if full.starts_with(self.emitted.as_str()) => {
                let piece = full[self.emitted.len()..].to_string();
                self.emitted = full;
                Ok(piece)
            }
            Ok(_) => Err(TokenizerContractError::EmittedPrefixChanged),
            Err(error) if error.is_incomplete_utf8() => Ok("\u{FFFD}".to_string()),
            Err(error) => Err(error),
        }
    }
}
