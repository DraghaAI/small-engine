//! Ported from Python: `dragha_engine/structure_output/so_matcher_builder.py`.
//!
//! `SOMatcherBuilder` builds [`XGrammarMatcher`]s from structured-output args.
//!
//! # `so_args`
//! The Python original takes `so_args: dict`. With no dynamic map type in
//! Rust we accept a [`serde_json::Value`] object (the crate already depends on
//! `serde_json`). Recognized keys:
//! * `schema_type` (string, required): `"json"` / `"regex"` / `"ebnf"`.
//! * `schema` (string, required).
//! * `trigger_token_ids` (optional list of non-negative ints; absent / `null`
//!   -> `[]`).
//! * `bound_token_id` (optional non-negative int; absent / `null` -> `None`).
//! * **`serialized`** (any value): rejected — `Offline structured output does
//!   not accept serialized grammars; provide schema_type and schema`.
//! * **`bound_token_ids`** (any value): rejected — `bound_token_ids is no
//!   longer supported; use bound_token_id with a single non-negative integer`.
//!
//! # `build` (`build(so_args, replay_tokens)`)
//! Original `build` returns an `XGrammarMatcherFuture`; see **Synchronous CPU
//! port** below. Ported steps:
//! 1. reject `"serialized"` -> synchronous [`XGrammarError::Rejected`].
//! 2. reject `"bound_token_ids"` -> synchronous [`XGrammarError::Rejected`].
//! 3. `schema = so_args["schema"]`, `schema_type = so_args["schema_type"]`
//!    (missing -> synchronous [`XGrammarError::Rejected`]; Python raises
//!    `KeyError`).
//! 4. `trigger_tokens = so_args.get("trigger_token_ids") or []`; then
//!    `validate_trigger_bound(trigger_tokens, bound_token_id)`. On failure the
//!    original returns a **failed future resolving to
//!    `XGrammarMatcher.aborted_matcher(str(exc))`** (it does NOT raise); we
//!    return `Ok(XGrammarMatcher::aborted_matcher(msg))`. A non-integer
//!    trigger / bound likewise yields an aborted matcher.
//! 5. `ctx = compiler.dispatch_and_compile(schema_type, schema)`. In Python
//!    compilation happens on a worker thread and any error becomes an aborted
//!    matcher; here compile errors produce `Ok(aborted_matcher(msg))`.
//! 6. `XGrammarMatcher::from_compiled(ctx, vocab_size, eos_id, trigger_tokens,
//!    bound_token_id, inner_matcher)`. The original constructs xgrammar's
//!    inner `GrammarMatcher(ctx, max_rollback_tokens=MAX_ROLLBACK_TOKENS)`;
//!    since no xgrammar is linked, the inner matcher is produced by the
//!    injected [`GrammarMatcherFactory`], passed `max_rollback_tokens`.
//! 7. `replay_tokens` (`list[int]`; absent -> `[]` in caller): for each
//!    `token`, `matcher.accept_token(token)`; if it returns `false`, the
//!    original raises `RuntimeError("SO replay failed: token {token} (idx
//!    {i}/{len}) rejected during matcher state restore")` inside the worker ->
//!    aborted matcher. Here `Ok(aborted_matcher(msg))`.
//!
//! # Synchronous CPU port
//! The original uses `concurrent.futures.ThreadPoolExecutor` (`max_workers`,
//! optional `bind_cpus` thread-affinity initializer) and returns
//! `XGrammarMatcherFuture`. Rust matcher construction here needs no GIL and no
//! native tokenizer; this is a **documented synchronous** port:
//! * `build` runs compilation + replay inline and returns `XGrammarMatcher`
//!   (not a future). Synchronous `Err`s are only the `"serialized"` /
//!   `"bound_token_ids"` / missing-field rejects.
//! * `submit(seq, so_args, on_ready, replay_tokens)` calls `build`, then queues
//!   a dispatch; `pump()` runs queued dispatches. The original `pump` polls
//!   non-blockingly and keeps not-yet-ready futures; since `submit` has
//!   already finished building synchronously, every queued item is ready, and
//!   `pump` drains all of them. `seq.so_matcher = matcher; on_ready(seq)` is
//!   preserved via [`Sequence::set_so_matcher`].
//! * `max_workers` / `bind_cpus` (thread pool + CPU affinity) are not
//!   applicable; omitted.
//! * `shutdown()` clears pending dispatches (original `future.release()`s
//!   them) and closes the compiler.
//!
//! CPU-only: no torch, no tokenizer, no `concurrent.futures`.

use std::sync::{Arc, Mutex, PoisonError};

use serde_json::Value;

use crate::hugging_face::tokenizer::TokenizerInfo;
use crate::structure_output::compiler::{XGrammarCompiler, XGrammarError};
use crate::structure_output::matcher::max_rollback_tokens;
use crate::structure_output::{
    validate_trigger_bound, CompiledGrammar, GrammarMatcher, XGrammarMatcher,
};

/// `XGrammarMatcher.aborted_matcher` message prefix used by the original when
/// an inner build fails; kept for callers inspecting `aborted_msg`.
pub const SO_REPLAY_FAILED: &str = "SO replay failed";

/// `Offline structured output does not accept serialized grammars; provide schema_type and schema`.
pub const SERIALIZED_REJECTED: &str =
    "Offline structured output does not accept serialized grammars; provide schema_type and schema";
/// `bound_token_ids is no longer supported; use bound_token_id with a single non-negative integer`.
pub const BOUND_TOKEN_IDS_REJECTED: &str =
    "bound_token_ids is no longer supported; use bound_token_id with a single non-negative integer";
/// `trigger_token_ids must be a list of non-negative integers`.
pub const TRIGGER_TOKENS_INVALID: &str =
    "trigger_token_ids must be a list of non-negative integers";
/// `bound_token_id must be a non-negative integer`.
pub const BOUND_TOKEN_ID_INVALID: &str = "bound_token_id must be a non-negative integer";
/// `bound_token_id requires non-empty trigger_token_ids`.
pub const BOUND_TOKEN_ID_REQUIRES_TRIGGERS: &str =
    "bound_token_id requires non-empty trigger_token_ids";

/// Factory for inner grammar matchers (xgrammar `GrammarMatcher` analogue).
///
/// The original `from_compiled` does `InnerMatcher(ctx,
/// max_rollback_tokens=MAX_ROLLBACK_TOKENS)`. No xgrammar is linked, so the
/// inner matcher is injected.
pub trait GrammarMatcherFactory: Send + Sync {
    /// Build an inner matcher for `compiled`, retaining `max_rollback_tokens`
    /// rollback history.
    fn create_matcher(
        &self,
        compiled: Arc<dyn CompiledGrammar>,
        max_rollback_tokens: usize,
    ) -> Box<dyn GrammarMatcher>;
}

/// A schedulable sequence. Original sets `seq.so_matcher = matcher` before
/// `on_ready(seq)`.
pub trait Sequence {
    /// Attach the built matcher (`seq.so_matcher = matcher`).
    fn set_so_matcher(&mut self, matcher: XGrammarMatcher);
}

/// Raw-byte tokenizer descriptor for XGrammar (`TokenizerInfo::tiktoken_bytes()`).
///
/// Pitfall #10: XGrammar must receive the raw tiktoken byte sequences from
/// [`TokenizerInfo::tiktoken_bytes()`], never GPT-2 `byte_encoder` surface
/// strings or lossy UTF-8 re-encodings that drop non-UTF-8 byte tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XGrammarTokenizerInfo {
    /// Raw token byte sequences indexed by token id (`0..vocab_size`).
    pub encoded_vocab: Vec<Vec<u8>>,
    /// Vocabulary size (`encoded_vocab.len()`).
    pub vocab_size: usize,
    /// Stop token ids forwarded to XGrammar (derived from `eos_token_id`).
    pub stop_token_ids: Vec<i32>,
}

impl XGrammarTokenizerInfo {
    /// Construct from [`TokenizerInfo`] using raw [`TokenizerInfo::tiktoken_bytes()`].
    pub fn from_tiktoken(info: &TokenizerInfo) -> Result<Self, XGrammarError> {
        let encoded_vocab = info.tiktoken_bytes();
        if encoded_vocab.is_empty() {
            return Err(XGrammarError::InvalidInput(
                "tiktoken_bytes vocabulary must not be empty".to_string(),
            ));
        }
        let mut stop_token_ids = Vec::new();
        if let Some(eos) = info.eos_token_id {
            let eos_i32 = i32::try_from(eos).map_err(|_| {
                XGrammarError::InvalidInput(format!("eos_token_id {eos} out of i32 range"))
            })?;
            stop_token_ids.push(eos_i32);
        }
        Ok(Self {
            vocab_size: encoded_vocab.len(),
            encoded_vocab,
            stop_token_ids,
        })
    }
}

/// `SOMatcherBuilder`. Synchronous CPU port; see module docs.
///
/// Implements `Send + Sync`: [`Self::build`] only accesses immutable fields
/// and the `Send + Sync` compiler/factory (so concurrent `Arc<SOMatcherBuilder>::build`
/// calls are lock-free), while the pending dispatch queue is protected by a
/// [`Mutex`].
pub struct SOMatcherBuilder {
    compiler: XGrammarCompiler,
    matcher_factory: Arc<dyn GrammarMatcherFactory>,
    vocab_size: usize,
    eos_id: i32,
    tokenizer_info: Option<XGrammarTokenizerInfo>,
    /// Pending `(seq, matcher, on_ready)` as type-erased dispatches; original
    /// `self._pending: list[tuple[object, XGrammarMatcherFuture, Callable]]`.
    pending: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
}

impl SOMatcherBuilder {
    /// Original `__init__(tokenizer, vocab_size, eos_id, *, max_workers=1,
    /// bind_cpus=None)`. `matcher_factory` builds inner grammar matchers
    /// (xgrammar `GrammarMatcher`). For Qwen4 Tiktoken tokenizers, prefer
    /// [`Self::from_tiktoken`] or [`Self::with_tokenizer_info`] so raw
    /// [`TokenizerInfo::tiktoken_bytes()`] are attached.
    pub fn new(
        compiler: XGrammarCompiler,
        vocab_size: usize,
        eos_id: i32,
        matcher_factory: Arc<dyn GrammarMatcherFactory>,
    ) -> Self {
        SOMatcherBuilder {
            compiler,
            matcher_factory,
            vocab_size,
            eos_id,
            tokenizer_info: None,
            pending: Mutex::new(Vec::new()),
        }
    }

    /// Build a [`SOMatcherBuilder`] directly from a Qwen4 [`TokenizerInfo`],
    /// wiring raw [`TokenizerInfo::tiktoken_bytes()`] into `compiler_factory`
    /// instead of GPT-2 surface strings (Pitfall #10).
    pub fn from_tiktoken<F>(
        info: &TokenizerInfo,
        eos_id_override: Option<i32>,
        compiler_factory: F,
        matcher_factory: Arc<dyn GrammarMatcherFactory>,
    ) -> Result<Self, XGrammarError>
    where
        F: FnOnce(&XGrammarTokenizerInfo) -> Result<XGrammarCompiler, XGrammarError>,
    {
        let xg_info = XGrammarTokenizerInfo::from_tiktoken(info)?;
        let eos_id = eos_id_override
            .or_else(|| xg_info.stop_token_ids.first().copied())
            .ok_or_else(|| {
                XGrammarError::InvalidInput(
                    "tokenizer_info is missing eos_token_id and no override was provided".to_string(),
                )
            })?;
        let vocab_size = xg_info.vocab_size;
        let compiler = compiler_factory(&xg_info)?;
        Ok(SOMatcherBuilder {
            compiler,
            matcher_factory,
            vocab_size,
            eos_id,
            tokenizer_info: Some(xg_info),
            pending: Mutex::new(Vec::new()),
        })
    }

    /// Attach raw [`TokenizerInfo::tiktoken_bytes()`] metadata to an existing builder.
    pub fn with_tokenizer_info(mut self, info: &TokenizerInfo) -> Result<Self, XGrammarError> {
        self.tokenizer_info = Some(XGrammarTokenizerInfo::from_tiktoken(info)?);
        Ok(self)
    }

    /// Raw-byte XGrammar tokenizer info, if constructed/attached from Tiktoken.
    pub fn tokenizer_info(&self) -> Option<&XGrammarTokenizerInfo> {
        self.tokenizer_info.as_ref()
    }

    /// Raw tiktoken byte slices indexed by token id (`TokenizerInfo::tiktoken_bytes()`).
    pub fn tiktoken_bytes(&self) -> Option<&[Vec<u8>]> {
        self.tokenizer_info
            .as_ref()
            .map(|info| info.encoded_vocab.as_slice())
    }

    /// `vocab_size`.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    /// `eos_id`.
    pub fn eos_id(&self) -> i32 {
        self.eos_id
    }

    /// `build(so_args, replay_tokens=None)`.
    ///
    /// `replay_tokens` defaults to `[]` in Python; pass `&[]`. `token` ints
    /// are `i32`. See module docs for `so_args`, rejects, `validate_trigger_bound`,
    /// compile, `from_compiled`, and replay semantics.
    pub fn build(
        &self,
        so_args: &Value,
        replay_tokens: &[i32],
    ) -> Result<XGrammarMatcher, XGrammarError> {
        let obj = match so_args {
            Value::Object(map) => map,
            _ => {
                return Err(XGrammarError::Rejected(
                    "so_args must be a JSON object".to_string(),
                ))
            }
        };

        // `if "serialized" in so_args: raise ValueError(...)`
        if obj.contains_key("serialized") {
            return Err(XGrammarError::Rejected(SERIALIZED_REJECTED.to_string()));
        }
        // `if "bound_token_ids" in so_args: raise ValueError(...)`
        if obj.contains_key("bound_token_ids") {
            return Err(XGrammarError::Rejected(
                BOUND_TOKEN_IDS_REJECTED.to_string(),
            ));
        }

        // `schema = so_args["schema"]` (KeyError if missing)
        let schema = match obj.get("schema") {
            Some(Value::String(s)) => s.as_str(),
            Some(_) => {
                return Err(XGrammarError::Rejected(
                    "schema must be a string".to_string(),
                ))
            }
            None => {
                return Err(XGrammarError::Rejected(
                    "missing required key 'schema'".to_string(),
                ))
            }
        };
        // `schema_type = so_args["schema_type"]`
        let schema_type = match obj.get("schema_type") {
            Some(Value::String(s)) => s.as_str(),
            Some(_) => {
                return Err(XGrammarError::Rejected(
                    "schema_type must be a string".to_string(),
                ))
            }
            None => {
                return Err(XGrammarError::Rejected(
                    "missing required key 'schema_type'".to_string(),
                ))
            }
        };

        // `trigger_tokens = so_args.get("trigger_token_ids") or []`;
        // `if trigger_tokens is None: trigger_tokens = []`.
        let mut trigger_tokens_i64: Vec<i64> = Vec::new();
        let mut trigger_tokens_valid = true;
        match obj.get("trigger_token_ids") {
            None | Some(Value::Null) => {}
            Some(Value::Array(arr)) => {
                for v in arr {
                    match v.as_i64() {
                        Some(n) => trigger_tokens_i64.push(n),
                        None => {
                            trigger_tokens_valid = false;
                            break;
                        }
                    }
                }
            }
            Some(_) => trigger_tokens_valid = false,
        }

        // `bound_token_id = so_args.get("bound_token_id")`; `None` if absent/null.
        let mut bound_token_id_i64: Option<i64> = None;
        let mut bound_token_id_valid = true;
        match obj.get("bound_token_id") {
            None | Some(Value::Null) => {}
            Some(v) => match v.as_i64() {
                Some(n) => bound_token_id_i64 = Some(n),
                None => bound_token_id_valid = false,
            },
        }

        // `try: validate_trigger_bound(trigger_tokens, bound_token_id)
        //  except ValueError as exc: return aborted matcher (not raised)`.
        if !trigger_tokens_valid {
            return Ok(XGrammarMatcher::aborted_matcher(TRIGGER_TOKENS_INVALID));
        }
        if !bound_token_id_valid {
            return Ok(XGrammarMatcher::aborted_matcher(BOUND_TOKEN_ID_INVALID));
        }
        if let Err(msg) = validate_trigger_bound(&trigger_tokens_i64, bound_token_id_i64) {
            return Ok(XGrammarMatcher::aborted_matcher(&msg));
        }

        // Convert to matcher's i32 trigger / bound (non-negative validated above;
        // clamp huge ids so `XGrammarMatcher::new`'s re-validation can't panic).
        let trigger_tokens: Vec<i32> = trigger_tokens_i64
            .iter()
            .map(|&t| t.clamp(0, i32::MAX as i64) as i32)
            .collect();
        let bound_token_id: Option<i32> =
            bound_token_id_i64.map(|b| b.clamp(0, i32::MAX as i64) as i32);

        // `_build`: compile -> from_compiled -> replay; errors -> aborted matcher.
        let ctx = match self.compiler.dispatch_and_compile(schema_type, schema) {
            Ok(ctx) => ctx,
            Err(e) => return Ok(XGrammarMatcher::aborted_matcher(&e.to_string())),
        };

        let inner_matcher = self
            .matcher_factory
            .create_matcher(ctx.clone(), max_rollback_tokens());

        let mut matcher = XGrammarMatcher::from_compiled(
            ctx,
            self.vocab_size,
            self.eos_id,
            trigger_tokens,
            bound_token_id,
            inner_matcher,
        );

        // `for i, token in enumerate(replay_tokens): if not accept_token(...) raise RuntimeError(...)`
        let total = replay_tokens.len();
        for (i, &token) in replay_tokens.iter().enumerate() {
            if !matcher.accept_token(token) {
                let msg = format!(
                    "{}: token {} (idx {}/{}) rejected during matcher state restore",
                    SO_REPLAY_FAILED, token, i, total
                );
                return Ok(XGrammarMatcher::aborted_matcher(&msg));
            }
        }

        Ok(matcher)
    }

    /// `submit(seq, so_args, on_ready, *, replay_tokens=None)`.
    ///
    /// Synchronous port: `build` runs inline; on success a dispatch is queued
    /// (`pending`); `pump` later sets `seq.so_matcher` and calls
    /// `on_ready(seq)`. `replay_tokens` defaults to `&[]`. Synchronous rejects
    /// (`"serialized"` / `"bound_token_ids"` / missing fields) propagate as
    /// `Err`, as in Python `submit` -> `build`.
    pub fn submit<S, F>(
        &mut self,
        mut seq: S,
        so_args: &Value,
        on_ready: F,
        replay_tokens: &[i32],
    ) -> Result<(), XGrammarError>
    where
        S: Sequence + Send + 'static,
        F: FnOnce(S) + Send + 'static,
    {
        let matcher = self.build(so_args, replay_tokens)?;
        let dispatch: Box<dyn FnOnce() + Send> = Box::new(move || {
            seq.set_so_matcher(matcher);
            on_ready(seq);
        });
        self.pending
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .push(dispatch);
        Ok(())
    }

    /// `pump`. Synchronously run all queued dispatches. Original keeps
    /// not-yet-ready futures pending; here every queued item is already ready.
    pub fn pump(&mut self) {
        let pending = std::mem::take(
            self.pending
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        for dispatch in pending {
            dispatch();
        }
    }

    /// `has_pending`.
    pub fn has_pending(&self) -> bool {
        !self
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    /// `get_num_pending`.
    pub fn get_num_pending(&self) -> usize {
        self.pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// `shutdown`. Clear pending (original `future.release()`s + `[]`) and
    /// `compiler.close()`.
    pub fn shutdown(&mut self) {
        let pending = std::mem::take(
            self.pending
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        drop(pending);
        self.compiler.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Debug)]
    struct FakeCompiled;
    impl CompiledGrammar for FakeCompiled {
        fn name(&self) -> &str {
            "fake"
        }
    }

    #[derive(Default)]
    struct FakeCompiler;
    impl crate::structure_output::compiler::GrammarCompiler for FakeCompiler {
        fn compile_json_schema(
            &self,
            _s: &str,
            _strict: bool,
        ) -> Result<Arc<dyn CompiledGrammar>, crate::structure_output::compiler::GrammarCompilerError>
        {
            Ok(Arc::new(FakeCompiled))
        }
        fn compile_regex(
            &self,
            _r: &str,
        ) -> Result<Arc<dyn CompiledGrammar>, crate::structure_output::compiler::GrammarCompilerError>
        {
            Ok(Arc::new(FakeCompiled))
        }
        fn compile_grammar(
            &self,
            _g: &str,
        ) -> Result<Arc<dyn CompiledGrammar>, crate::structure_output::compiler::GrammarCompilerError>
        {
            Ok(Arc::new(FakeCompiled))
        }
        fn clear_cache(&self) {}
        fn close(&self) {}
    }

    struct FakeMatcher {
        accept: bool,
    }
    impl GrammarMatcher for FakeMatcher {
        fn accept_token(&mut self, _token: i32, _debug_print: bool) -> bool {
            self.accept
        }
        fn fill_next_token_bitmask(
            &mut self,
            _vocab_mask: &mut [i32],
            _idx: usize,
            _debug_print: bool,
        ) -> bool {
            true
        }
        fn rollback(&mut self, _steps: usize) {}
    }

    struct FakeFactory {
        accept: bool,
    }
    impl GrammarMatcherFactory for FakeFactory {
        fn create_matcher(
            &self,
            _compiled: Arc<dyn CompiledGrammar>,
            _max_rollback_tokens: usize,
        ) -> Box<dyn GrammarMatcher> {
            Box::new(FakeMatcher {
                accept: self.accept,
            })
        }
    }

    fn builder(accept: bool) -> SOMatcherBuilder {
        let compiler = XGrammarCompiler::new(Arc::new(FakeCompiler));
        SOMatcherBuilder::new(compiler, 16, 0, Arc::new(FakeFactory { accept }))
    }

    #[derive(Default)]
    struct Seq {
        so_matcher: Option<XGrammarMatcher>,
        ready: bool,
    }
    impl Sequence for Seq {
        fn set_so_matcher(&mut self, matcher: XGrammarMatcher) {
            self.so_matcher = Some(matcher);
        }
    }

    #[test]
    fn rejects_serialized_and_bound_token_ids() {
        let b = builder(true);
        let base = json!({"schema_type": "json", "schema": "{}"});

        let mut serialized = base.clone();
        serialized["serialized"] = json!("anything");
        let err = b.build(&serialized, &[]).unwrap_err();
        assert_eq!(err.to_string(), SERIALIZED_REJECTED);

        let mut bound = base.clone();
        bound["bound_token_ids"] = json!([1, 2]);
        let err = b.build(&bound, &[]).unwrap_err();
        assert_eq!(err.to_string(), BOUND_TOKEN_IDS_REJECTED);
    }

    #[test]
    fn missing_required_keys_rejected() {
        let b = builder(true);
        assert!(b.build(&json!({"schema_type": "json"}), &[]).is_err());
        assert!(b.build(&json!({"schema": "{}"}), &[]).is_err());
    }

    #[test]
    fn invalid_trigger_or_bound_yields_aborted_matcher() {
        let b = builder(true);

        let m = b
            .build(
                &json!({"schema_type":"json","schema":"{}","trigger_token_ids":[-1]}),
                &[],
            )
            .unwrap();
        assert!(m.is_aborted());
        assert_eq!(m.aborted_msg.as_deref(), Some(TRIGGER_TOKENS_INVALID));

        // bound requires non-empty triggers
        let m = b
            .build(
                &json!({"schema_type":"json","schema":"{}","bound_token_id":3}),
                &[],
            )
            .unwrap();
        assert!(m.is_aborted());
        assert_eq!(
            m.aborted_msg.as_deref(),
            Some(BOUND_TOKEN_ID_REQUIRES_TRIGGERS)
        );

        // negative bound
        let m = b.build(&json!({"schema_type":"json","schema":"{}","trigger_token_ids":[1],"bound_token_id":-1}), &[]).unwrap();
        assert!(m.is_aborted());
        assert_eq!(m.aborted_msg.as_deref(), Some(BOUND_TOKEN_ID_INVALID));

        // non-integer trigger
        let m = b
            .build(
                &json!({"schema_type":"json","schema":"{}","trigger_token_ids":[1.5]}),
                &[],
            )
            .unwrap();
        assert!(m.is_aborted());
        assert_eq!(m.aborted_msg.as_deref(), Some(TRIGGER_TOKENS_INVALID));
    }

    #[test]
    fn unknown_schema_type_yields_aborted_matcher() {
        // dispatch_and_compile UnsupportedGrammarType -> async -> aborted matcher
        let b = builder(true);
        let m = b
            .build(&json!({"schema_type":"nope","schema":"x"}), &[])
            .unwrap();
        assert!(m.is_aborted());
        assert!(m
            .aborted_msg
            .as_deref()
            .unwrap()
            .contains("Unsupported Grammar Type"));
    }

    #[test]
    fn valid_build_compiles_from_compiled_and_replays() {
        let b = builder(true);
        let m = b
            .build(
                &json!({"schema_type":"json","schema":"{}","trigger_token_ids":[1,2]}),
                &[1, 2],
            )
            .unwrap();
        assert!(!m.is_aborted());
        // trigger tokens replayed; matcher state restored.
        assert!(m.constrained());
    }

    #[test]
    fn replay_rejected_token_yields_aborted_matcher() {
        let b = builder(false); // inner rejects everything; replay will fail
        let m = b
            .build(&json!({"schema_type":"json","schema":"{}"}), &[5])
            .unwrap();
        assert!(m.is_aborted());
        let msg = m.aborted_msg.as_deref().unwrap();
        assert!(msg.starts_with(SO_REPLAY_FAILED), "msg={msg}");
        assert!(msg.contains("token 5"), "msg={msg}");
        assert!(msg.contains("idx 0/1"), "msg={msg}");
        assert!(
            msg.contains("rejected during matcher state restore"),
            "msg={msg}"
        );
    }

    #[test]
    fn submit_pump_pending_lifecycle() {
        let mut b = builder(true);
        let args = json!({"schema_type":"json","schema":"{}"});

        assert!(!b.has_pending());
        assert_eq!(b.get_num_pending(), 0);

        b.submit(
            Seq::default(),
            &args,
            |mut seq: Seq| {
                seq.ready = true;
            },
            &[],
        )
        .unwrap();
        assert!(b.has_pending());
        assert_eq!(b.get_num_pending(), 1);

        b.pump();
        assert!(!b.has_pending());
        assert_eq!(b.get_num_pending(), 0);

        b.submit(Seq::default(), &args, |_seq: Seq| {}, &[])
            .unwrap();
        assert_eq!(b.get_num_pending(), 1);
        b.shutdown();
        assert!(!b.has_pending());
        assert_eq!(b.get_num_pending(), 0);
    }

    #[test]
    fn submit_attaches_matcher_and_calls_on_ready() {
        let mut b = builder(true);
        let args = json!({"schema_type":"json","schema":"{}"});
        let (tx, rx) = std::sync::mpsc::channel();
        b.submit(
            Seq::default(),
            &args,
            move |seq: Seq| {
                tx.send((seq.ready, seq.so_matcher.is_some())).unwrap();
            },
            &[],
        )
        .unwrap();
        b.pump();
        let (ready, has_matcher) = rx.recv().unwrap();
        assert!(has_matcher);
        let _ = ready;
    }

    #[test]
    fn concurrent_arc_builder_build_across_threads() {
        let b = Arc::new(builder(true));
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for tid in 0..8 {
                let b = Arc::clone(&b);
                handles.push(s.spawn(move || {
                    assert!(!b.has_pending());
                    assert_eq!(b.get_num_pending(), 0);
                    let args = match tid % 3 {
                        0 => json!({"schema_type": "json", "schema": "{}"}),
                        1 => json!({
                            "schema_type": "regex",
                            "schema": "[a-z]+",
                            "trigger_token_ids": [1, 2]
                        }),
                        _ => json!({"schema_type": "ebnf", "schema": "root ::= 'a'"}),
                    };
                    for _ in 0..10 {
                        let m = b.build(&args, &[]).unwrap();
                        assert!(!m.is_aborted());
                    }
                    let aborted = b
                        .build(&json!({"schema_type": "unknown", "schema": "x"}), &[])
                        .unwrap();
                    assert!(aborted.is_aborted());
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    fn shutdown_drops_pending_without_invoking_on_ready_and_closes_compiler() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut b = builder(true);
        let called = Arc::new(AtomicBool::new(false));
        let called_flag = Arc::clone(&called);
        let args = json!({"schema_type": "json", "schema": "{}"});

        b.submit(
            Seq::default(),
            &args,
            move |_seq: Seq| {
                called_flag.store(true, Ordering::SeqCst);
            },
            &[],
        )
        .unwrap();
        assert_eq!(b.get_num_pending(), 1);
        b.shutdown();
        assert!(!b.has_pending());
        assert!(!called.load(Ordering::SeqCst));

        // After shutdown, compiler is closed so build yields an aborted matcher.
        let m = b.build(&args, &[]).unwrap();
        assert!(m.is_aborted());
    }

    #[test]
    fn from_tiktoken_wires_raw_tiktoken_bytes_not_gpt2_surface_strings() {
        use std::collections::HashMap;
        use std::sync::Mutex as StdMutex;

        // Build a TokenizerInfo containing:
        // - raw non-UTF-8 byte tokens (0x80, 0xFF) absent from `vocab`/`id_to_token`
        // - space-prefixed UTF-8 token b" hello" (must stay raw b" hello", NOT GPT-2 "Ġhello")
        // - multi-byte UTF-8 fragment + special EOS token
        let mut tiktoken_bytes = HashMap::new();
        tiktoken_bytes.insert(0, b"a".to_vec());
        tiktoken_bytes.insert(1, b" hello".to_vec());
        tiktoken_bytes.insert(2, vec![0x80u8]);
        tiktoken_bytes.insert(3, vec![0xFFu8]);
        tiktoken_bytes.insert(4, b"<|endoftext|>".to_vec());

        let mut vocab = HashMap::new();
        vocab.insert("a".to_string(), 0);
        vocab.insert(" hello".to_string(), 1);
        vocab.insert("<|endoftext|>".to_string(), 4);
        let id_to_token: HashMap<i64, String> =
            vocab.iter().map(|(k, &v)| (v, k.clone())).collect();

        let info = TokenizerInfo {
            vocab,
            id_to_token,
            tiktoken_bytes,
            eos_token: Some("<|endoftext|>".to_string()),
            eos_token_id: Some(4),
            ..Default::default()
        };

        let captured = Arc::new(StdMutex::new(None::<XGrammarTokenizerInfo>));
        let captured_clone = Arc::clone(&captured);

        let b = SOMatcherBuilder::from_tiktoken(
            &info,
            None,
            move |xg_info| {
                *captured_clone.lock().unwrap() = Some(xg_info.clone());
                Ok(XGrammarCompiler::new(Arc::new(FakeCompiler)))
            },
            Arc::new(FakeFactory { accept: true }),
        )
        .unwrap();

        let seen = captured.lock().unwrap().clone().unwrap();
        assert_eq!(seen.vocab_size, 5);
        assert_eq!(seen.stop_token_ids, vec![4]);
        assert_eq!(seen.encoded_vocab, info.tiktoken_bytes());
        assert_eq!(seen.encoded_vocab[1], b" hello".to_vec());
        assert_eq!(seen.encoded_vocab[2], vec![0x80u8]);
        assert_eq!(seen.encoded_vocab[3], vec![0xFFu8]);
        assert_eq!(seen.encoded_vocab[4], b"<|endoftext|>".to_vec());

        assert_eq!(b.vocab_size(), 5);
        assert_eq!(b.eos_id(), 4);
        assert_eq!(b.tiktoken_bytes().unwrap(), info.tiktoken_bytes().as_slice());

        let m = b
            .build(&json!({"schema_type": "json", "schema": "{}"}), &[0, 1])
            .unwrap();
        assert!(!m.is_aborted());
    }

    #[test]
    fn from_tiktoken_rejects_empty_vocab_and_missing_eos() {
        let empty = TokenizerInfo::default();
        let err = SOMatcherBuilder::from_tiktoken(
            &empty,
            None,
            |_| Ok(XGrammarCompiler::new(Arc::new(FakeCompiler))),
            Arc::new(FakeFactory { accept: true }),
        )
        .err()
        .unwrap();
        assert!(matches!(err, XGrammarError::InvalidInput(_)));

        let mut no_eos = TokenizerInfo::default();
        no_eos.tiktoken_bytes.insert(0, b"a".to_vec());
        let err = SOMatcherBuilder::from_tiktoken(
            &no_eos,
            None,
            |_| Ok(XGrammarCompiler::new(Arc::new(FakeCompiler))),
            Arc::new(FakeFactory { accept: true }),
        )
        .err()
        .unwrap();
        assert!(matches!(err, XGrammarError::InvalidInput(_)));
    }
}
