//! Ported from Python: `dragha_engine/structure_output/compiler.py`.
//!
//! `XGrammarCompiler` wraps an inner grammar compiler. In the original Python
//! this inner compiler is `xgrammar.GrammarCompiler`, a native library; here it
//! is abstracted as the [`GrammarCompiler`] trait. `dispatch_and_compile`
//! compiles a schema string into an `Arc<dyn CompiledGrammar>`.
//!
//! # Cache knobs
//! The Python original reads `DRAGHAENGINE_XGRAMMAR_DISABLE_CACHE` /
//! `DRAGHAENGINE_XGRAMMAR_CACHE_LIMIT_BYTES` and forwards `cache_enabled`,
//! `cache_limit_bytes`, `max_threads` to `xgrammar.GrammarCompiler`, and
//! `num_threads` selects `max_threads`. In Rust the inner [`GrammarCompiler`]
//! is constructed externally, so cache sizing / thread count must be applied
//! by whoever builds it. We still read the same environment variables into
//! [`XGrammarCompiler::is_cache_disabled`] / [`XGrammarCompiler::cache_limit_bytes`]
//! for parity; `clear()` always calls inner `clear_cache()` and `close()`
//! calls inner `close()`, matching the original `clear` / `close`.
//!
//! # Closing
//! `close()` (and `Drop`, mirroring `__del__` with `contextlib.suppress`)
//! clears the cache, calls inner `close()`, and drops the inner compiler.
//! Calling `dispatch_and_compile` after `close()` returns
//! [`XGrammarError::Closed`]. Everything here is infallible at the FFI level,
//! so `Drop` cannot propagate errors.

use std::fmt;
use std::sync::Arc;

use crate::environ::Envs;
use crate::structure_output::CompiledGrammar;

/// Inner grammar compiler (xgrammar `GrammarCompiler` analogue).
///
/// The original wraps `xgrammar.GrammarCompiler`, whose `compile_*` raise
/// `RuntimeError` / `ValueError`; those are modelled here as
/// [`GrammarCompilerError`]. `clear_cache` / `close` are infallible.
pub trait GrammarCompiler: Send + Sync {
    /// Compile a JSON schema. `strict_mode` mirrors xgrammar `strict_mode`
    /// (`dispatch_and_compile` always passes `true` for `"json"`).
    fn compile_json_schema(
        &self,
        schema: &str,
        strict_mode: bool,
    ) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError>;
    /// Compile a regex.
    fn compile_regex(&self, regex: &str) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError>;
    /// Compile an EBNF grammar.
    fn compile_grammar(
        &self,
        grammar: &str,
    ) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError>;
    /// Clear any compilation cache (`xgrammar.GrammarCompiler.clear_cache`).
    fn clear_cache(&self);
    /// Release inner resources. Called once by [`XGrammarCompiler::close`].
    fn close(&self);
}

/// Error raised by a [`GrammarCompiler`], mirroring xgrammar's Python
/// exception categories so [`XGrammarCompiler::dispatch_and_compile`] can wrap
/// them the same way the original wraps `RuntimeError` / `ValueError` / other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarCompilerError {
    /// `RuntimeError` -> wrapped as `xgrammar compilation RE: {e}`.
    Runtime(String),
    /// `ValueError` -> wrapped as `xgrammar invalid input: {e}`.
    Value(String),
    /// any other exception -> wrapped as `xgrammar unknown error: {e}`.
    Other(String),
}

impl fmt::Display for GrammarCompilerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GrammarCompilerError::Runtime(e) => write!(f, "{e}"),
            GrammarCompilerError::Value(e) => write!(f, "{e}"),
            GrammarCompilerError::Other(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for GrammarCompilerError {}

/// Error from [`XGrammarCompiler::dispatch_and_compile`], mirroring the
/// `RuntimeError`s raised by the Python original (which itself wraps
/// xgrammar's `RuntimeError` / `ValueError` / other).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XGrammarError {
    /// `schema_type` was not `"json"`, `"regex"`, or `"ebnf"`.
    /// Python: `ValueError("Unsupported Grammar Type")` (which the original
    /// re-wraps as `xgrammar invalid input: Unsupported Grammar Type`); the
    /// message here is exactly `Unsupported Grammar Type`.
    UnsupportedGrammarType,
    /// xgrammar `RuntimeError` -> `xgrammar compilation RE: {e}`.
    Compilation(String),
    /// xgrammar `ValueError` -> `xgrammar invalid input: {e}`.
    InvalidInput(String),
    /// any other exception -> `xgrammar unknown error: {e}`.
    Unknown(String),
    /// `dispatch_and_compile` called after `close()`.
    Closed,
    /// Synchronous rejection raised *outside* the wrapping `try` in Python
    /// (e.g. `SOMatcherBuilder`'s `ValueError` for `"serialized"` /
    /// `"bound_token_ids"`). Carries the bare message; not re-wrapped.
    Rejected(String),
}

impl fmt::Display for XGrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            XGrammarError::UnsupportedGrammarType => write!(f, "Unsupported Grammar Type"),
            XGrammarError::Compilation(e) => write!(f, "xgrammar compilation RE: {e}"),
            XGrammarError::InvalidInput(e) => write!(f, "xgrammar invalid input: {e}"),
            XGrammarError::Unknown(e) => write!(f, "xgrammar unknown error: {e}"),
            XGrammarError::Closed => write!(f, "xgrammar compiler is closed"),
            XGrammarError::Rejected(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for XGrammarError {}

/// `XGrammarCompiler`. Wraps an inner [`GrammarCompiler`].
pub struct XGrammarCompiler {
    inner_compiler: Option<Arc<dyn GrammarCompiler>>,
    /// `DRAGHAENGINE_XGRAMMAR_DISABLE_CACHE`. kill switch; in Python this sets
    /// inner `cache_enabled=false`. Advisory here; see module docs.
    disable_cache: bool,
    /// `DRAGHAENGINE_XGRAMMAR_CACHE_LIMIT_BYTES`. `<= 0` means unbounded (with a
    /// warning in Python). Advisory here; see module docs.
    cache_limit_bytes: i64,
}

#[derive(Clone, Copy)]
enum SchemaKind {
    Json,
    Regex,
    Ebnf,
}

impl XGrammarCompiler {
    /// Wrap an already-constructed inner [`GrammarCompiler`].
    ///
    /// The Python `__init__(tokenizer_info, num_threads)` builds the inner
    /// `xgrammar.GrammarCompiler`; in Rust the caller builds it and passes it
    /// in. Cache/thread env knobs are read for parity (see module docs).
    pub fn new(inner_compiler: Arc<dyn GrammarCompiler>) -> Self {
        XGrammarCompiler {
            inner_compiler: Some(inner_compiler),
            disable_cache: Envs::dragha_engine_xgrammar_disable_cache(),
            cache_limit_bytes: Envs::dragha_engine_xgrammar_cache_limit_bytes(),
        }
    }

    // `self.vocab_size` in Python comes from `tokenizer_info`; in Rust it is
    // not needed for compilation, so it is not stored.

    /// `disable_cache`.
    pub fn is_cache_disabled(&self) -> bool {
        self.disable_cache
    }

    /// `cache_limit_bytes`.
    pub fn cache_limit_bytes(&self) -> i64 {
        self.cache_limit_bytes
    }

    /// `clear`. Calls inner `clear_cache()` if the inner compiler is present.
    pub fn clear(&self) {
        if let Some(inner) = self.inner_compiler.as_ref() {
            inner.clear_cache();
        }
    }

    /// `close`. `clear()`, call inner `close()`, drop the inner compiler.
    pub fn close(&mut self) {
        self.clear();
        if let Some(inner) = self.inner_compiler.take() {
            inner.close();
        }
    }

    /// Whether `close()` has been called (inner compiler dropped).
    pub fn is_closed(&self) -> bool {
        self.inner_compiler.is_none()
    }

    /// `dispatch_and_compile`.
    ///
    /// * `"json"` -> inner `compile_json_schema(schema, strict_mode=true)`
    /// * `"regex"` -> inner `compile_regex(schema)`
    /// * `"ebnf"` -> inner `compile_grammar(schema)`
    /// * anything else -> [`XGrammarError::UnsupportedGrammarType`]
    ///   (`Unsupported Grammar Type`)
    ///
    /// Inner errors are wrapped: `Runtime` -> `xgrammar compilation RE: {e}`,
    /// `Value` -> `xgrammar invalid input: {e}`, `Other` -> `xgrammar unknown
    /// error: {e}`.
    pub fn dispatch_and_compile(
        &self,
        schema_type: &str,
        schema: &str,
    ) -> Result<Arc<dyn CompiledGrammar>, XGrammarError> {
        // `schema_type` check happens before touching inner (see Python `try`),
        // so unsupported types error even when closed.
        let schema_kind = match schema_type {
            "json" => SchemaKind::Json,
            "regex" => SchemaKind::Regex,
            "ebnf" => SchemaKind::Ebnf,
            _ => return Err(XGrammarError::UnsupportedGrammarType),
        };

        let inner = self.inner_compiler.as_ref().ok_or(XGrammarError::Closed)?;

        let result = match schema_kind {
            SchemaKind::Json => inner.compile_json_schema(schema, true),
            SchemaKind::Regex => inner.compile_regex(schema),
            SchemaKind::Ebnf => inner.compile_grammar(schema),
        };

        match result {
            Ok(ctx) => Ok(ctx),
            // The prefix is added by `XGrammarError`'s `Display`, so store the
            // bare inner message here to avoid double-prefixing.
            Err(GrammarCompilerError::Runtime(e)) => Err(XGrammarError::Compilation(e)),
            Err(GrammarCompilerError::Value(e)) => Err(XGrammarError::InvalidInput(e)),
            Err(GrammarCompilerError::Other(e)) => Err(XGrammarError::Unknown(e)),
        }
    }
}

/// `__del__` with `suppress(Exception)`: best-effort `close()`.
impl Drop for XGrammarCompiler {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct FakeCompiled(&'static str);
    impl CompiledGrammar for FakeCompiled {
        fn name(&self) -> &str {
            self.0
        }
    }

    #[derive(Default)]
    struct FakeCompiler {
        cleared: std::sync::atomic::AtomicBool,
        closed: std::sync::atomic::AtomicBool,
        last_strict_mode: std::sync::atomic::AtomicBool,
        fail_with: std::sync::Mutex<Option<GrammarCompilerError>>,
    }

    impl GrammarCompiler for FakeCompiler {
        fn compile_json_schema(
            &self,
            _schema: &str,
            strict_mode: bool,
        ) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError> {
            self.last_strict_mode
                .store(strict_mode, std::sync::atomic::Ordering::SeqCst);
            if let Some(e) = self.fail_with.lock().unwrap().clone() {
                return Err(e);
            }
            Ok(Arc::new(FakeCompiled("json")))
        }
        fn compile_regex(
            &self,
            _regex: &str,
        ) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError> {
            if let Some(e) = self.fail_with.lock().unwrap().clone() {
                return Err(e);
            }
            Ok(Arc::new(FakeCompiled("regex")))
        }
        fn compile_grammar(
            &self,
            _grammar: &str,
        ) -> Result<Arc<dyn CompiledGrammar>, GrammarCompilerError> {
            if let Some(e) = self.fail_with.lock().unwrap().clone() {
                return Err(e);
            }
            Ok(Arc::new(FakeCompiled("ebnf")))
        }
        fn clear_cache(&self) {
            self.cleared
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        fn close(&self) {
            self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn dispatch_maps_schema_types() {
        let inner = Arc::new(FakeCompiler::default());
        let c = XGrammarCompiler::new(inner.clone() as Arc<dyn GrammarCompiler>);

        let g = c.dispatch_and_compile("json", "{}").unwrap();
        assert_eq!(g.name(), "json");
        assert!(
            inner
                .last_strict_mode
                .load(std::sync::atomic::Ordering::SeqCst),
            "json uses strict_mode=true"
        );

        assert_eq!(
            c.dispatch_and_compile("regex", "a+").unwrap().name(),
            "regex"
        );
        assert_eq!(
            c.dispatch_and_compile("ebnf", "root ::= 'a'")
                .unwrap()
                .name(),
            "ebnf"
        );

        let err = c.dispatch_and_compile("nope", "x").unwrap_err();
        assert_eq!(err, XGrammarError::UnsupportedGrammarType);
        assert_eq!(err.to_string(), "Unsupported Grammar Type");
    }

    #[test]
    fn dispatch_wraps_inner_errors() {
        let inner = Arc::new(FakeCompiler::default());
        let c = XGrammarCompiler::new(inner.clone() as Arc<dyn GrammarCompiler>);

        *inner.fail_with.lock().unwrap() = Some(GrammarCompilerError::Runtime("boom".into()));
        assert_eq!(
            c.dispatch_and_compile("json", "{}")
                .unwrap_err()
                .to_string(),
            "xgrammar compilation RE: boom"
        );

        *inner.fail_with.lock().unwrap() = Some(GrammarCompilerError::Value("bad".into()));
        assert_eq!(
            c.dispatch_and_compile("regex", "(")
                .unwrap_err()
                .to_string(),
            "xgrammar invalid input: bad"
        );

        *inner.fail_with.lock().unwrap() = Some(GrammarCompilerError::Other("weird".into()));
        assert_eq!(
            c.dispatch_and_compile("ebnf", "x").unwrap_err().to_string(),
            "xgrammar unknown error: weird"
        );
    }

    #[test]
    fn unsupported_type_checked_before_inner() {
        let inner = Arc::new(FakeCompiler::default());
        let mut c = XGrammarCompiler::new(inner as Arc<dyn GrammarCompiler>);
        c.close();
        assert!(c.is_closed());
        assert_eq!(
            c.dispatch_and_compile("nope", "x").unwrap_err(),
            XGrammarError::UnsupportedGrammarType
        );
        assert_eq!(
            c.dispatch_and_compile("json", "{}").unwrap_err(),
            XGrammarError::Closed
        );
    }

    #[test]
    fn clear_and_close_delegate_to_inner() {
        let inner = Arc::new(FakeCompiler::default());
        let mut c = XGrammarCompiler::new(inner.clone() as Arc<dyn GrammarCompiler>);
        c.clear();
        assert!(inner.cleared.load(std::sync::atomic::Ordering::SeqCst));
        c.close();
        assert!(inner.closed.load(std::sync::atomic::Ordering::SeqCst));
        assert!(c.is_closed());
    }

    #[test]
    fn concurrent_dispatch_and_compile() {
        let inner = Arc::new(FakeCompiler::default());
        let compiler = Arc::new(XGrammarCompiler::new(
            inner.clone() as Arc<dyn GrammarCompiler>
        ));
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for tid in 0..6 {
                let c = Arc::clone(&compiler);
                handles.push(s.spawn(move || {
                    for iter in 0..20 {
                        let (kind, expected) = match (tid + iter) % 3 {
                            0 => ("json", "json"),
                            1 => ("regex", "regex"),
                            _ => ("ebnf", "ebnf"),
                        };
                        let compiled = c.dispatch_and_compile(kind, "{}").unwrap();
                        assert_eq!(compiled.name(), expected);
                    }
                    c.clear();
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
        assert!(inner.cleared.load(std::sync::atomic::Ordering::SeqCst));
    }
}
