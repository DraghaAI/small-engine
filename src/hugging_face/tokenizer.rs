//! Qwen4 Tiktoken BPE tokenizer.
//!
//! Loads the Qwen4 checkpoint tokenizer files:
//! - `tiktoken.model`: one `BASE64_RANK` entry per line, where `BASE64` is the
//!   standard-alphabet base64 encoding of the token's raw bytes and `RANK` is
//!   its integer merge rank (248,044 base tokens; lower rank merges first).
//! - `tokenizer_config.json`: `added_tokens_decoder` mapping string ids
//!   `248044..248319` (276 special/reserved tokens, total vocab 248,320) to
//!   `{ "content": ... }` records, plus `bos_token` / `eos_token` /
//!   `pad_token` and `add_bos_token` / `add_eos_token`.
//!
//! Reference: `QWEN4_MIGRATION_PLAN.md` Phase 1 item 3 and the
//! `Qwen4Tokenizer` / `encoding_qwen4.py` / `tokenization_qwen4.py` behavior:
//! exact pre-tokenization with `Qwen4Tokenizer.pat_str`, byte-level BPE rank
//! merging, exact UTF-8 byte decoding, and Qwen4 chat formatting.
//!
//! Pre-tokenization uses `pretokenize_by_alternatives`, which implements
//! Qwen4's exact `pat_str` including Unicode `L`, `M`, and `N` classes via
//! `unicode-general-category` and the `\s+(?!\S)` lookahead without relying on
//! `regex::Regex` (which rejects lookahead).
//!
//!
//! Special tokens from `added_tokens_decoder` are matched greedily
//! longest-first and emitted as single ids, never merged. Merges are
//! rank-ordered pairs of byte sequences derived from the base vocab: for every
//! base token, each split whose halves are also in the vocab is a merge rule
//! prioritized by that token's rank. Unknown bytes fall back to single-byte
//! tokens (the base vocab is required at load to cover all 256 bytes).
//!
//! `TokenizerInfo::tiktoken_bytes` exposes raw byte strings per token id for
//! the XGrammar hook (`structure_output/so_matcher_builder.rs`): raw tiktoken
//! bytes must be used, never a re-encoded surface string.
//!
//! There is no Python/Transformers runtime in this crate and no remote-code
//! execution: checkpoint `auto_map` classes are not read or retained.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use serde_json::Value;
use unicode_general_category::GeneralCategory;

/// Total Qwen4 vocabulary size: 248,044 base + 276 special/reserved tokens.
pub const QWEN4_VOCAB_SIZE: usize = 248320;
/// Number of base (non-special) tokens in `tiktoken.model`.
pub const QWEN4_BASE_VOCAB: usize = 248044;
/// `<|endoftext|>` control token id.
pub const QWEN4_ENDOFTEXT_ID: i64 = 248044;
/// `<|im_start|>` control token id.
pub const QWEN4_IM_START_ID: i64 = 248045;
/// `<|im_end|>` control token id.
pub const QWEN4_IM_END_ID: i64 = 248046;
/// `<|vision_start|>` control token id (accepted, unused in text phases).
pub const QWEN4_VISION_START_ID: i64 = 248053;
/// `<|vision_end|>` control token id (accepted, unused in text phases).
pub const QWEN4_VISION_END_ID: i64 = 248054;
/// `<|image_pad|>` control token id (accepted, unused in text phases).
pub const QWEN4_IMAGE_PAD_ID: i64 = 248056;
/// `<|video_pad|>` control token id (accepted, unused in text phases).
pub const QWEN4_VIDEO_PAD_ID: i64 = 248057;
/// `<|im_start|>` control token text.
pub const QWEN4_IM_START: &str = "<|im_start|>";
/// `<|im_end|>` control token text.
pub const QWEN4_IM_END: &str = "<|im_end|>";
/// Reasoning start control token text (an `added_tokens_decoder` entry;
/// no special-casing is needed in encode/decode).
pub const QWEN4_THINK_OPEN: &str = "<think>";
/// Reasoning end control token text (an `added_tokens_decoder` entry;
/// no special-casing is needed in encode/decode).
pub const QWEN4_THINK_CLOSE: &str = "</think>";

/// Tokenizer metadata parsed from `tiktoken.model` + `tokenizer_config.json`.
#[derive(Clone, Debug, Default)]
pub struct TokenizerInfo {
    /// String token -> id for tokens representable as UTF-8 (all specials
    /// plus every base token whose raw bytes are valid UTF-8).
    pub vocab: HashMap<String, i64>,
    /// Inverse of [`Self::vocab`].
    pub id_to_token: HashMap<i64, String>,
    /// Rank-ordered BPE merges over byte sequences, derived from the base vocab.
    pub merges: BpeMerges,
    /// Raw token bytes -> merge rank for every base token.
    pub byte_ranks: HashMap<Vec<u8>, i64>,
    /// Special token text -> id from `added_tokens_decoder`.
    pub specials: HashMap<String, i64>,
    /// Token id -> raw bytes (base64-decoded base tokens plus UTF-8 bytes of
    /// every special token). Backs decoding and the XGrammar raw-byte hook.
    pub tiktoken_bytes: HashMap<i64, Vec<u8>>,
    pub bos_token: Option<String>,
    pub bos_token_id: Option<i64>,
    pub eos_token: Option<String>,
    pub eos_token_id: Option<i64>,
    pub pad_token: Option<String>,
    pub pad_token_id: Option<i64>,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
    /// Free-form tokenizer policy tag. Qwen4 checkpoints carry no
    /// `tokenizer_compatibility` flag; this reads `tokenizer_config.json`'s
    /// `tokenizer_compatibility` string when present and defaults to `"qwen4"`.
    pub compatibility: String,
}

impl TokenizerInfo {
    /// Full vocabulary size: every id with known raw bytes (base + special).
    pub fn len(&self) -> usize {
        self.tiktoken_bytes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tiktoken_bytes.is_empty()
    }

    /// Raw tiktoken byte strings indexed by token id (missing ids yield an
    /// empty byte string). XGrammar hook: feed these raw bytes, never a
    /// re-encoded surface string.
    pub fn tiktoken_bytes(&self) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        if let Some(&max) = self.tiktoken_bytes.keys().max() {
            out.resize(max as usize + 1, Vec::new());
        }
        for (&id, bytes) in &self.tiktoken_bytes {
            out[id as usize] = bytes.clone();
        }
        out
    }

    /// Insert a UTF-8 token spelling into the string maps, keeping the reverse
    /// map in sync. (Byte maps are populated by the loader, not here.)
    pub fn insert(&mut self, token: &str, id: i64) {
        self.vocab.insert(token.to_string(), id);
        self.id_to_token.insert(id, token.to_string());
    }
}

/// One BPE merge rule over raw bytes: `(left, right) -> merged`, where
/// `merged == left ++ right`. Merge priority is the token rank stored in
/// [`BpeMerges`], not the position in `rules`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BpeMerge {
    pub left: Vec<u8>,
    pub right: Vec<u8>,
    pub merged: Vec<u8>,
}

/// Rank-ordered BPE merge table over byte sequences, derived from the
/// `tiktoken.model` vocab: every base token contributes one rule per split
/// whose halves are also in the vocab, prioritized by that token's rank.
#[derive(Clone, Debug, Default)]
pub struct BpeMerges {
    /// One rule per unique mergeable byte pair (derivation order, not priority).
    pub rules: Vec<BpeMerge>,
    /// Fast lookup: `(left, right)` -> tiktoken merge rank.
    ranks: HashMap<(Vec<u8>, Vec<u8>), usize>,
    /// Interned byte-string IDs covering all rule inputs and outputs.
    symbol_to_id: HashMap<Vec<u8>, u32>,
    id_to_symbol: Vec<Vec<u8>>,
    /// Packed `(left_id << 32) | right_id` -> `(rank, merged_id)`.
    pair_ranks: HashMap<u64, (usize, u32)>,
}

impl BpeMerges {
    #[inline]
    fn intern_symbol(
        symbol_to_id: &mut HashMap<Vec<u8>, u32>,
        id_to_symbol: &mut Vec<Vec<u8>>,
        s: &[u8],
    ) -> u32 {
        if let Some(&id) = symbol_to_id.get(s) {
            return id;
        }
        let id = id_to_symbol.len() as u32;
        id_to_symbol.push(s.to_vec());
        symbol_to_id.insert(s.to_vec(), id);
        id
    }

    #[inline]
    fn pack_pair(left: u32, right: u32) -> u64 {
        ((left as u64) << 32) | (right as u64)
    }

    /// Parse a tiktoken vocab object: `{ base64_bytes: rank }`.
    /// `None` yields an empty table.
    pub fn parse(value: Option<&Value>) -> Result<Self, TokenizerError> {
        let mut out = Self::default();
        let Some(value) = value else {
            return Ok(out);
        };
        let Value::Object(map) = value else {
            return err(format!(
                "invalid tiktoken vocab: expected an object of base64 -> rank, got {value:?}"
            ));
        };
        let mut pairs = Vec::with_capacity(map.len());
        for (b64, rank) in map {
            let bytes = base64_decode(b64).map_err(|e| {
                TokenizerError::Message(format!("invalid tiktoken entry {b64:?}: {e}"))
            })?;
            let Some(rank) = rank.as_i64() else {
                return err(format!("invalid tiktoken rank for {b64:?}: {rank:?}"));
            };
            if rank < 0 {
                return err(format!(
                    "invalid negative tiktoken rank for {b64:?}: {rank}"
                ));
            }
            pairs.push((bytes, rank));
        }
        out.build(pairs)
    }

    /// Build the merge index from decoded `(bytes, rank)` pairs. Later
    /// duplicates of the same byte string keep the first rank. Ranks must be
    /// non-negative (checked by the caller).
    fn build(&mut self, pairs: Vec<(Vec<u8>, i64)>) -> Result<Self, TokenizerError> {
        let mut byte_to_rank: HashMap<Vec<u8>, i64> = HashMap::with_capacity(pairs.len());
        for (bytes, rank) in &pairs {
            if bytes.is_empty() {
                return err("invalid tiktoken vocab entry with empty bytes");
            }
            byte_to_rank.entry(bytes.clone()).or_insert(*rank);
        }
        for bytes in byte_to_rank.keys() {
            Self::intern_symbol(&mut self.symbol_to_id, &mut self.id_to_symbol, bytes);
        }
        // Every split of every vocab entry whose halves are also in the vocab
        // is a merge rule. A (left, right) pair determines its concatenation,
        // so each pair arises from exactly one entry: no dedup pass is needed.
        let mut count = 0usize;
        for bytes in byte_to_rank.keys() {
            for i in 1..bytes.len() {
                if byte_to_rank.contains_key(&bytes[..i]) && byte_to_rank.contains_key(&bytes[i..])
                {
                    count += 1;
                }
            }
        }
        self.rules.reserve(count);
        self.ranks.reserve(count);
        self.pair_ranks.reserve(count);
        for (bytes, rank) in &byte_to_rank {
            for i in 1..bytes.len() {
                let (left, right) = (bytes[..i].to_vec(), bytes[i..].to_vec());
                if byte_to_rank.contains_key(&left) && byte_to_rank.contains_key(&right) {
                    let lid =
                        Self::intern_symbol(&mut self.symbol_to_id, &mut self.id_to_symbol, &left);
                    let rid =
                        Self::intern_symbol(&mut self.symbol_to_id, &mut self.id_to_symbol, &right);
                    let mid =
                        Self::intern_symbol(&mut self.symbol_to_id, &mut self.id_to_symbol, bytes);
                    self.pair_ranks
                        .insert(Self::pack_pair(lid, rid), (*rank as usize, mid));
                    self.ranks
                        .insert((left.clone(), right.clone()), *rank as usize);
                    self.rules.push(BpeMerge {
                        left,
                        right,
                        merged: bytes.clone(),
                    });
                }
            }
        }
        Ok(std::mem::take(self))
    }

    /// Tiktoken rank of the `(left, right)` merge, if present.
    pub fn rank(&self, left: &[u8], right: &[u8]) -> Option<usize> {
        let lid = *self.symbol_to_id.get(left)?;
        let rid = *self.symbol_to_id.get(right)?;
        self.pair_ranks
            .get(&Self::pack_pair(lid, rid))
            .map(|&(rank, _)| rank)
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Apply rank-ordered BPE merges to byte-string pieces in $O(N \log N)$
    /// via an interned doubly-linked list and min-heap.
    ///
    /// At each step the adjacent pair with the lowest rank merges; ties break
    /// by earliest position. Stops when no adjacent pair has a merge rule.
    pub fn apply(&self, mut pieces: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        let n = pieces.len();
        if self.is_empty() || n <= 1 {
            return pieces;
        }

        let mut sym_ids: Vec<Option<u32>> = pieces
            .iter()
            .map(|p| self.symbol_to_id.get(&p[..]).copied())
            .collect();
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as isize } else { -1 })
            .collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];

        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let (Some(lid), Some(rid)) = (sym_ids[i], sym_ids[i + 1]) {
                if let Some(&(rank, _)) = self.pair_ranks.get(&Self::pack_pair(lid, rid)) {
                    heap.push(Reverse((rank, i, 0, 0)));
                }
            }
        }

        while let Some(Reverse((rank, left, lv, rv))) = heap.pop() {
            if !alive[left] || ver[left] != lv {
                continue;
            }
            let right_i = next[left];
            if right_i < 0 {
                continue;
            }
            let right = right_i as usize;
            if !alive[right] || ver[right] != rv {
                continue;
            }
            let (Some(lid), Some(rid)) = (sym_ids[left], sym_ids[right]) else {
                continue;
            };
            let Some(&(cur_rank, merged_id)) = self.pair_ranks.get(&Self::pack_pair(lid, rid))
            else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }

            sym_ids[left] = Some(merged_id);
            ver[left] = ver[left].wrapping_add(1);
            alive[right] = false;
            let right_next = next[right];
            next[left] = right_next;
            if right_next >= 0 {
                prev[right_next as usize] = left as isize;
            }

            let left_prev = prev[left];
            if left_prev >= 0 {
                let p = left_prev as usize;
                if let Some(pid) = sym_ids[p] {
                    if let Some(&(r_prev, _)) =
                        self.pair_ranks.get(&Self::pack_pair(pid, merged_id))
                    {
                        heap.push(Reverse((r_prev, p, ver[p], ver[left])));
                    }
                }
            }
            if right_next >= 0 {
                let rn = right_next as usize;
                if let Some(rnid) = sym_ids[rn] {
                    if let Some(&(r_next, _)) =
                        self.pair_ranks.get(&Self::pack_pair(merged_id, rnid))
                    {
                        heap.push(Reverse((r_next, left, ver[left], ver[rn])));
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(n);
        let mut cur: isize = 0;
        while cur >= 0 {
            let idx = cur as usize;
            let s = match sym_ids[idx] {
                Some(id) if ver[idx] > 0 => self.id_to_symbol[id as usize].clone(),
                _ => std::mem::take(&mut pieces[idx]),
            };
            out.push(s);
            cur = next[idx];
        }
        out
    }
}

/// Errors raised by the tokenizer loader.
#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Message(String),
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "tokenizer I/O error: {e}"),
            Self::Json(e) => write!(f, "invalid tokenizer JSON: {e}"),
            Self::Message(m) => write!(f, "{m}"),
        }
    }
}
impl std::error::Error for TokenizerError {}
impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
impl From<String> for TokenizerError {
    fn from(e: String) -> Self {
        Self::Message(e)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, TokenizerError> {
    Err(TokenizerError::Message(msg.into()))
}

/// Options corresponding to the Python keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct TokenizerOptions {
    pub trust_remote_code: bool,
    pub tokenizer_revision: Option<String>,
}

/// Tokenizer behaviour used by the engine. Trait objects allow a future
/// checkpoint-specific tokenizer to be plugged in without changing callers.
pub trait HfTokenizer: Send + Sync {
    fn info(&self) -> &TokenizerInfo;
    fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<i64>;
    fn decode(&self, ids: &[i64]) -> String;

    fn get_vocab(&self) -> &HashMap<String, i64> {
        &self.info().vocab
    }
    fn len(&self) -> usize {
        self.info().len()
    }
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn bos_token_id(&self) -> Option<i64> {
        self.info().bos_token_id
    }
    fn eos_token_id(&self) -> Option<i64> {
        self.info().eos_token_id
    }
    fn pad_token_id(&self) -> Option<i64> {
        self.info().pad_token_id
    }
    fn convert_tokens_to_ids(&self, tokens: &[&str]) -> Vec<Option<i64>> {
        tokens
            .iter()
            .map(|t| self.get_vocab().get(*t).copied())
            .collect()
    }
    /// Retained for API stability; always `None` (no `auto_map` execution).
    fn custom_class_source(&self) -> Option<&str> {
        None
    }
}

/// CPU Tiktoken tokenizer derived from `tiktoken.model` / `tokenizer_config.json`.
#[derive(Clone, Debug)]
pub struct BasicTokenizer {
    info: TokenizerInfo,
    /// Special token texts, longest-first (for greedy matching in `encode`).
    special_tokens: Vec<String>,
    /// First-byte -> indexes into `special_tokens`.
    special_first: HashMap<u8, Vec<usize>>,
    /// Retained for API stability; always `None` (no `auto_map` execution).
    pub custom_class: Option<String>,
}

impl BasicTokenizer {
    pub fn new(info: TokenizerInfo) -> Self {
        let mut special_tokens: Vec<String> = info
            .specials
            .keys()
            .filter(|t| !t.is_empty())
            .cloned()
            .collect();
        special_tokens.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let mut special_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (i, s) in special_tokens.iter().enumerate() {
            special_first.entry(s.as_bytes()[0]).or_default().push(i);
        }
        Self {
            info,
            special_tokens,
            special_first,
            custom_class: None,
        }
    }

    fn encode_normal(&self, text: &str, out: &mut Vec<i64>) {
        for pre in pretokenize(text) {
            out.extend(self.bpe_encode_bytes(pre.as_bytes()));
        }
    }

    /// Byte-level BPE: split into single bytes, merge greedily by lowest rank,
    /// then map pieces to ids. Single bytes hit their `tiktoken.model` rank
    /// (load-validated to cover all 256 values); a merged piece missing from
    /// the vocab falls back to its single bytes, and a truly unknown byte
    /// degrades to its raw value.
    fn bpe_encode_bytes(&self, bytes: &[u8]) -> Vec<i64> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let pieces: Vec<Vec<u8>> = bytes.iter().map(|&b| vec![b]).collect();
        let mut ids = Vec::with_capacity(pieces.len());
        for piece in self.info.merges.apply(pieces) {
            if let Some(&rank) = self.info.byte_ranks.get(&piece) {
                ids.push(rank);
                continue;
            }
            for &b in &piece {
                ids.push(self.single_byte_id(b));
            }
        }
        ids
    }

    fn single_byte_id(&self, b: u8) -> i64 {
        self.info
            .byte_ranks
            .get(&vec![b])
            .copied()
            .unwrap_or(b as i64)
    }
}

impl HfTokenizer for BasicTokenizer {
    fn info(&self) -> &TokenizerInfo {
        &self.info
    }

    fn custom_class_source(&self) -> Option<&str> {
        self.custom_class.as_deref()
    }

    fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<i64> {
        let mut out = Vec::new();
        if add_special_tokens && self.info.add_bos_token {
            if let Some(id) = self.info.bos_token_id {
                out.push(id);
            }
        }
        // Split exact special tokens (greedy longest-first); everything else
        // goes through pre-tokenization + byte-level BPE.
        let mut found: Vec<(usize, usize, i64)> = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            let mut matched: Option<(usize, i64)> = None;
            if let Some(cands) = self.special_first.get(&text.as_bytes()[pos]) {
                for &idx in cands {
                    let s = &self.special_tokens[idx];
                    if text[pos..].starts_with(s.as_str()) {
                        matched = Some((s.len(), self.info.specials[s.as_str()]));
                        break;
                    }
                }
            }
            match matched {
                Some((len, id)) => {
                    found.push((pos, len, id));
                    pos += len;
                }
                None => {
                    pos += text[pos..]
                        .chars()
                        .next()
                        .map(|c| c.len_utf8())
                        .unwrap_or(1);
                }
            }
        }
        let mut cursor = 0usize;
        for (mpos, mlen, id) in found {
            if mpos > cursor {
                self.encode_normal(&text[cursor..mpos], &mut out);
            }
            out.push(id);
            cursor = mpos + mlen;
        }
        if cursor < text.len() {
            self.encode_normal(&text[cursor..], &mut out);
        }
        if add_special_tokens && self.info.add_eos_token {
            if let Some(id) = self.info.eos_token_id {
                out.push(id);
            }
        }
        out
    }

    /// Exact UTF-8 byte decoding: concatenate raw bytes, then decode once so
    /// multi-byte characters split across token boundaries round-trip.
    /// Unknown ids decode to U+FFFD.
    fn decode(&self, ids: &[i64]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            match self.info.tiktoken_bytes.get(id) {
                Some(b) => bytes.extend_from_slice(b),
                None => bytes.extend_from_slice("\u{FFFD}".as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

// ---------------------------------------------------------------------------
// Pre-tokenization uses Qwen4's exact `pat_str`, including Unicode classes
// and the lookahead interaction between newline and whitespace alternatives,
// implemented in `pretokenize_by_alternatives` (`regex::Regex` rejects `(?!\S)`).
fn pretokenize(text: &str) -> Vec<&str> {
    pretokenize_by_alternatives(text)
}
// ---------------------------------------------------------------------------

#[inline]
fn is_letter(c: char) -> bool {
    matches!(unicode_general_category::get_general_category(c), GeneralCategory::UppercaseLetter | GeneralCategory::LowercaseLetter | GeneralCategory::TitlecaseLetter | GeneralCategory::ModifierLetter | GeneralCategory::OtherLetter)
}

#[inline]
fn is_number(c: char) -> bool {
    matches!(unicode_general_category::get_general_category(c), GeneralCategory::DecimalNumber | GeneralCategory::LetterNumber | GeneralCategory::OtherNumber)
}

/// Approximate `\p{M}` (combining marks) with the common combining ranges.
///
/// Covered: U+0300-U+036F, U+0483-U+0489, Hebrew points
/// (U+0591-U+059B, U+059F-U+05BD, U+05BF, U+05C1-U+05C2, U+05C4-U+05C5, U+05C7),
/// Arabic marks (U+0610-U+061A, U+064B-U+065F, U+0670, U+06D6-U+06ED), Syriac
/// (U+0730-U+074A), Thaana (U+07A6-U+07B0), Devanagari
/// (U+0900-U+0903, U+093A-U+094F, U+0951-U+0957, U+0962-U+0963), and the generic
/// combining blocks (U+1AB0-U+1AFF, U+1DC0-U+1DFF, U+20D0-U+20FF, U+FE20-U+FE2F).
/// Other mark blocks (Tibetan, Balinese, etc.) fall through to the symbol
/// alternative; full `\p{M}` needs a Unicode table crate.
fn is_mark(c: char) -> bool {
    matches!(unicode_general_category::get_general_category(c), GeneralCategory::NonspacingMark | GeneralCategory::SpacingMark | GeneralCategory::EnclosingMark)
}

#[allow(dead_code)]
fn ignored_is_mark(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F
        | 0x0483..=0x0489
        | 0x0591..=0x059B | 0x059F..=0x05BD | 0x05BF
        | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7
        | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED
        | 0x0730..=0x074A
        | 0x07A6..=0x07B0
        | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963
        | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)` — ASCII case-insensitive only.
fn match_contraction(text: &str, pos: usize) -> Option<usize> {
    let rest = &text[pos..];
    if !rest.starts_with('\'') {
        return None;
    }
    const TAILS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];
    for tail in TAILS {
        if rest.len() >= 1 + tail.len() && rest[1..].is_char_boundary(tail.len()) {
            let cand = &rest[1..1 + tail.len()];
            if cand.eq_ignore_ascii_case(tail) {
                return Some(1 + tail.len());
            }
        }
    }
    None
}

/// `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` — optional non-alnum prefix + letters/marks run.
fn match_letters(text: &str, pos: usize) -> Option<usize> {
    let mut idx = pos;
    if let Some(c) = text[idx..].chars().next() {
        if c != '\r' && c != '\n' && !is_letter(c) && !is_number(c) {
            idx += c.len_utf8();
        }
    }
    let mut end = idx;
    let mut any = false;
    while let Some(c) = text[end..].chars().next() {
        if !(is_letter(c) || is_mark(c)) {
            break;
        }
        end += c.len_utf8();
        any = true;
    }
    if any {
        Some(end - pos)
    } else {
        None
    }
}

/// `\p{N}` — one number char.
fn match_number(text: &str, pos: usize) -> Option<usize> {
    match text[pos..].chars().next() {
        Some(c) if is_number(c) => Some(c.len_utf8()),
        _ => None,
    }
}

/// ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` — optional space + symbol run + newlines.
fn match_symbols(text: &str, pos: usize) -> Option<usize> {
    let mut idx = pos;
    if text[idx..].starts_with(' ') {
        idx += 1;
    }
    let mut end = idx;
    let mut any = false;
    while let Some(c) = text[end..].chars().next() {
        if c.is_whitespace() || is_letter(c) || is_mark(c) || is_number(c) {
            break;
        }
        end += c.len_utf8();
        any = true;
    }
    if !any {
        return None;
    }
    while text[end..].starts_with('\r') || text[end..].starts_with('\n') {
        end += 1;
    }
    Some(end - pos)
}

/// `\s*[\r\n]+` — whitespace run through its last newline.
fn match_newline_run(text: &str, pos: usize) -> Option<usize> {
    let mut end = pos;
    let mut last_nl: Option<usize> = None;
    while let Some(c) = text[end..].chars().next() {
        if !c.is_whitespace() {
            break;
        }
        end += c.len_utf8();
        if c == '\r' || c == '\n' {
            last_nl = Some(end);
        }
    }
    last_nl.map(|nl| nl - pos)
}

/// `\s+(?!\S)` — whitespace run at end of string, else run minus one char.
fn match_ws_eol(text: &str, pos: usize) -> Option<usize> {
    let mut end = pos;
    while let Some(c) = text[end..].chars().next() {
        if !c.is_whitespace() {
            break;
        }
        end += c.len_utf8();
    }
    if end == pos {
        return None;
    }
    if end == text.len() {
        return Some(end - pos);
    }
    let last = text[pos..end].chars().next_back().unwrap();
    let prefix_len = end - pos - last.len_utf8();
    if prefix_len > 0 {
        return Some(prefix_len);
    }
    None
}

/// `\s+` — maximal whitespace run.
fn match_ws(text: &str, pos: usize) -> Option<usize> {
    let mut end = pos;
    while let Some(c) = text[end..].chars().next() {
        if !c.is_whitespace() {
            break;
        }
        end += c.len_utf8();
    }
    if end == pos {
        return None;
    }
    Some(end - pos)
}

/// Split text per `Qwen4Tokenizer.pat_str`, trying alternatives in priority
/// order at every position. Total coverage is guaranteed (every char matches
/// at least the symbol/whitespace alternatives); the `None` arm is defensive.
fn pretokenize_by_alternatives(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let len = match_contraction(text, pos)
            .or_else(|| match_letters(text, pos))
            .or_else(|| match_number(text, pos))
            .or_else(|| match_symbols(text, pos))
            .or_else(|| match_newline_run(text, pos))
            .or_else(|| match_ws_eol(text, pos))
            .or_else(|| match_ws(text, pos));
        match len {
            Some(l) if l > 0 => {
                out.push(&text[pos..pos + l]);
                pos += l;
            }
            _ => {
                let l = text[pos..]
                    .chars()
                    .next()
                    .map(|c| c.len_utf8())
                    .unwrap_or(1);
                out.push(&text[pos..pos + l]);
                pos += l;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Inline standard-alphabet base64 (no crate available)
// ---------------------------------------------------------------------------

fn base64_value(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a' + 26) as u32),
        b'0'..=b'9' => Some((c - b'0' + 52) as u32),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decode standard-alphabet base64 (padding required to a multiple of 4).
/// Rejects non-alphabet bytes, misplaced padding, and nonzero trailing bits.
fn base64_decode(s: &str) -> Result<Vec<u8>, TokenizerError> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return err(format!("invalid base64 length for {s:?}"));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let quads = bytes.len() / 4;
    for (qi, q) in bytes.chunks_exact(4).enumerate() {
        let last = qi + 1 == quads;
        let mut vals = [0u32; 4];
        let mut pad = 0usize;
        for (i, &c) in q.iter().enumerate() {
            if c == b'=' {
                if !last || i < 2 {
                    return err(format!("misplaced base64 padding in {s:?}"));
                }
                pad += 1;
                vals[i] = 0;
            } else {
                if pad > 0 {
                    return err(format!("misplaced base64 padding in {s:?}"));
                }
                vals[i] = base64_value(c).ok_or_else(|| {
                    TokenizerError::Message(format!("invalid base64 byte {c:?} in {s:?}"))
                })?;
            }
        }
        if pad > 2 {
            return err(format!("invalid base64 padding in {s:?}"));
        }
        let n = (vals[0] << 18) | (vals[1] << 12) | (vals[2] << 6) | vals[3];
        // Trailing bits shadowed by padding must be zero (canonical form):
        // `xxx=` leaves 2 unused bits, `xx==` leaves 4.
        if pad == 1 && n & 0xFF != 0 {
            return err(format!("non-canonical base64 trailing bits in {s:?}"));
        }
        if pad == 2 && n & 0xFFFF != 0 {
            return err(format!("non-canonical base64 trailing bits in {s:?}"));
        }
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad < 1 {
            out.push(n as u8);
        }
    }
    Ok(out)
}

fn special_value(v: Option<&Value>) -> Option<String> {
    match v {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Object(o)) => o.get("content").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

fn resolve_special_id(
    specials: &HashMap<String, i64>,
    vocab: &HashMap<String, i64>,
    token: &str,
) -> Option<i64> {
    specials
        .get(token)
        .copied()
        .or_else(|| vocab.get(token).copied())
}

/// Build metadata from a directory holding `tiktoken.model` and
/// `tokenizer_config.json`.
pub fn parse_tokenizer_files(dir: &Path) -> Result<TokenizerInfo, TokenizerError> {
    let model_path = dir.join("tiktoken.model");
    let config_path = dir.join("tokenizer_config.json");
    for path in [&model_path, &config_path] {
        if !path.is_file() {
            return Err(TokenizerError::Message(format!(
                "HF tokenizer file not found: {}",
                path.display()
            )));
        }
    }
    let model_text = std::fs::read_to_string(&model_path)?;
    let config: Value = serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;

    // `tiktoken.model`: one `BASE64 RANK` per line.
    let mut json_map = serde_json::Map::new();
    let mut decoded: Vec<(Vec<u8>, i64)> = Vec::new();
    for (lineno, raw) in model_text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let (b64, rank_s) = match (
            line.split_whitespace().next(),
            line.split_whitespace().nth(1),
            line.split_whitespace().nth(2),
        ) {
            (Some(a), Some(b), None) => (a, b),
            _ => {
                return err(format!(
                    "malformed tiktoken.model line {}: {line:?}",
                    lineno + 1
                ))
            }
        };
        if json_map.contains_key(b64) {
            return err(format!(
                "duplicate tiktoken.model entry on line {}: {b64:?}",
                lineno + 1
            ));
        }
        let bytes = base64_decode(b64).map_err(|e| {
            TokenizerError::Message(format!("tiktoken.model line {}: {e}", lineno + 1))
        })?;
        let rank: i64 = rank_s.parse().map_err(|_| {
            TokenizerError::Message(format!(
                "invalid tiktoken rank on line {}: {rank_s:?}",
                lineno + 1
            ))
        })?;
        if rank < 0 {
            return err(format!(
                "invalid negative tiktoken rank on line {}: {rank}",
                lineno + 1
            ));
        }
        json_map.insert(b64.to_string(), Value::from(rank));
        decoded.push((bytes, rank));
    }
    if decoded.is_empty() {
        return err("tiktoken.model contains no tokens");
    }
    let merges = BpeMerges::parse(Some(&Value::Object(json_map)))?;

    let mut byte_ranks: HashMap<Vec<u8>, i64> = HashMap::with_capacity(decoded.len());
    let mut tiktoken_bytes: HashMap<i64, Vec<u8>> = HashMap::with_capacity(decoded.len());
    for (bytes, rank) in &decoded {
        byte_ranks.entry(bytes.clone()).or_insert(*rank);
        match tiktoken_bytes.get(rank) {
            Some(prev) if *prev != *bytes => {
                return err(format!(
                    "token id {rank} assigned to conflicting byte strings"
                ));
            }
            _ => {
                tiktoken_bytes.insert(*rank, bytes.clone());
            }
        }
    }
    // The base vocab must cover all 256 single bytes; encode() relies on it.
    let missing: Vec<u8> = (0u16..256)
        .filter(|b| !byte_ranks.contains_key(&vec![*b as u8]))
        .map(|b| b as u8)
        .collect();
    if !missing.is_empty() {
        return err(format!(
            "tiktoken.model is missing {} single-byte tokens (base vocab must cover all 256 bytes)",
            missing.len()
        ));
    }

    // `added_tokens_decoder`: `{ "id": { "content": ... } }`.
    let mut specials: HashMap<String, i64> = HashMap::new();
    if let Some(decoder) = config.get("added_tokens_decoder") {
        let Some(obj) = decoder.as_object() else {
            return err("tokenizer_config.json added_tokens_decoder must be an object");
        };
        for (key, entry) in obj {
            let id: i64 = key.parse().map_err(|_| {
                TokenizerError::Message(format!("invalid added_tokens_decoder id {key:?}"))
            })?;
            if id < 0 {
                return err(format!("invalid negative added_tokens_decoder id {key:?}"));
            }
            let Some(content) = entry.get("content").and_then(Value::as_str) else {
                return err(format!(
                    "added_tokens_decoder entry {key:?} has no string content"
                ));
            };
            if content.is_empty() {
                return err(format!(
                    "added_tokens_decoder entry {key:?} has empty content"
                ));
            }
            if let Some(&prev) = specials.get(content) {
                if prev != id {
                    return err(format!("special token {content:?} maps to conflicting ids"));
                }
            }
            specials.insert(content.to_string(), id);
            match tiktoken_bytes.get(&id) {
                Some(prev) if prev.as_slice() != content.as_bytes() => {
                    return err(format!(
                        "special token {content:?} (id {id}) collides with a base token"
                    ));
                }
                _ => {
                    tiktoken_bytes.insert(id, content.as_bytes().to_vec());
                }
            }
        }
    }

    let mut vocab: HashMap<String, i64> = HashMap::with_capacity(decoded.len() + specials.len());
    for (bytes, rank) in &decoded {
        if let Ok(s) = std::str::from_utf8(bytes) {
            vocab.insert(s.to_string(), *rank);
        }
    }
    // Specials are authoritative over coincidental base spellings.
    for (text, id) in &specials {
        vocab.insert(text.clone(), *id);
    }
    let id_to_token: HashMap<i64, String> = vocab.iter().map(|(t, &id)| (id, t.clone())).collect();

    let bos_token = special_value(config.get("bos_token"));
    let eos_token = special_value(config.get("eos_token"));
    let pad_token = special_value(config.get("pad_token"));
    let info = TokenizerInfo {
        bos_token_id: bos_token
            .as_deref()
            .and_then(|t| resolve_special_id(&specials, &vocab, t)),
        eos_token_id: eos_token
            .as_deref()
            .and_then(|t| resolve_special_id(&specials, &vocab, t)),
        pad_token_id: pad_token
            .as_deref()
            .and_then(|t| resolve_special_id(&specials, &vocab, t)),
        bos_token,
        eos_token,
        pad_token,
        add_bos_token: config
            .get("add_bos_token")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        add_eos_token: config
            .get("add_eos_token")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        compatibility: config
            .get("tokenizer_compatibility")
            .and_then(Value::as_str)
            .unwrap_or("qwen4")
            .to_string(),
        vocab,
        id_to_token,
        merges,
        byte_ranks,
        specials,
        tiktoken_bytes,
    };
    Ok(info)
}

/// Load a Qwen4 Tiktoken tokenizer from a directory holding `tiktoken.model`
/// and `tokenizer_config.json`. No `tokenizer.json`, no `auto_map`, no
/// release fixups.
pub fn get_hf_tokenizer(
    tokenizer_name: &Path,
    _options: &TokenizerOptions,
) -> Result<Box<dyn HfTokenizer>, TokenizerError> {
    Ok(Box::new(BasicTokenizer::new(parse_tokenizer_files(
        tokenizer_name,
    )?)))
}

/// Qwen4 chat formatting: `<|im_start|>role\\ncontent<|im_end|>\\n` per message
/// plus an optional trailing `<|im_start|>assistant\\n` generation prompt.
/// `<think>` control tokens need no special-casing (they are plain specials).
pub fn apply_qwen4_chat_template(
    messages: &[(String, String)],
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str(QWEN4_IM_START);
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str(QWEN4_IM_END);
        out.push('\n');
    }
    if add_generation_prompt {
        out.push_str(QWEN4_IM_START);
        out.push_str("assistant\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Test-only base64 encoder (standard alphabet, canonical padding).
    fn b64encode(bytes: &[u8]) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = *chunk.get(1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(2).unwrap_or(&0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(ALPHABET[((n >> 18) & 63) as usize] as char);
            out.push(ALPHABET[((n >> 12) & 63) as usize] as char);
            if chunk.len() > 1 {
                out.push(ALPHABET[((n >> 6) & 63) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(ALPHABET[(n & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn tmp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("qwen4_tiktoken_test_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Tiny fixture: all 256 single bytes (rank = value), merge chains for
    /// "hello" and " world", and an `added_tokens_decoder` with chat + vision
    /// specials (plus "<|im", a strict prefix of "<|im_start|>", to pin down
    /// longest-first matching).
    fn write_tiny_tokenizer(dir: &Path, add_bos: bool, add_eos: bool) {
        let mut lines: Vec<String> = Vec::new();
        for b in 0u16..256 {
            lines.push(format!("{} {b}", b64encode(&[b as u8])));
        }
        let extra: &[(&[u8], i64)] = &[
            (b"hello", 256),
            (b" world", 257),
            (b"he", 258),
            (b"hel", 259),
            (b"hell", 260),
            (b" w", 261),
            (b" wo", 262),
            (b" wor", 263),
            (b" worl", 264),
        ];
        for (bytes, rank) in extra {
            lines.push(format!("{} {rank}", b64encode(bytes)));
        }
        std::fs::write(dir.join("tiktoken.model"), lines.join("\n") + "\n").unwrap();
        let config = json!({
            "bos_token": if add_bos { json!("<|im_start|>") } else { json!(null) },
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "add_bos_token": add_bos,
            "add_eos_token": add_eos,
            "added_tokens_decoder": {
                "1000": {"content": "<|endoftext|>", "special": true},
                "1001": {"content": "<|im_start|>", "special": true},
                "1002": {"content": "<|im_end|>", "special": true},
                "1003": {"content": "<|im>", "special": true},
                "1004": {"content": "<|vision_start|>", "special": true},
                "1005": {"content": "<|image_pad|>", "special": true}
            }
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn qwen4_id_and_size_consts() {
        assert_eq!(QWEN4_VOCAB_SIZE, 248320);
        assert_eq!(QWEN4_BASE_VOCAB, 248044);
        assert_eq!(QWEN4_ENDOFTEXT_ID, 248044);
        assert_eq!(QWEN4_IM_START_ID, 248045);
        assert_eq!(QWEN4_IM_END_ID, 248046);
        assert_eq!(QWEN4_VISION_START_ID, 248053);
        assert_eq!(QWEN4_VISION_END_ID, 248054);
        assert_eq!(QWEN4_IMAGE_PAD_ID, 248056);
        assert_eq!(QWEN4_VIDEO_PAD_ID, 248057);
        assert_eq!(QWEN4_THINK_OPEN, "<think>");
        assert_eq!(QWEN4_THINK_CLOSE, "</think>");
    }

    #[test]
    fn base64_decoder_vectors_and_rejections() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("TWE=").unwrap(), b"Ma");
        assert_eq!(base64_decode("TQ==").unwrap(), b"M");
        assert_eq!(base64_decode("AA==").unwrap(), vec![0u8]);
        assert!(base64_decode("").is_err());
        assert!(base64_decode("aGVsbG8").is_err());
        assert!(base64_decode("****").is_err());
        assert!(base64_decode("aGVsbG8===").is_err());
        assert!(base64_decode("=aGV").is_err());
        // Encoder/decoder round-trip over every single byte.
        for b in 0u16..256 {
            let enc = b64encode(&[b as u8]);
            assert_eq!(base64_decode(&enc).unwrap(), vec![b as u8]);
        }
    }

    #[test]
    fn load_reports_vocab_size_accounting() {
        let dir = tmp_dir("load");
        write_tiny_tokenizer(&dir, false, false);
        let info = parse_tokenizer_files(&dir).unwrap();
        // 256 singles + 9 merge tokens + 6 specials; the accessor vector is
        // sized max id + 1 (max special id 1005).
        assert_eq!(info.len(), 271);
        assert_eq!(info.tiktoken_bytes().len(), 1006);
        assert_eq!(info.byte_ranks.len(), 265);
        assert_eq!(info.specials.len(), 6);
        assert_eq!(info.specials["<|im_start|>"], 1001);
        assert_eq!(info.eos_token_id, Some(1002));
        assert_eq!(info.pad_token_id, Some(1000));
        assert_eq!(info.bos_token_id, None);
        assert!(!info.add_bos_token && !info.add_eos_token);
        assert_eq!(info.tiktoken_bytes[&256], b"hello".to_vec());
        assert_eq!(info.tiktoken_bytes[&1001], b"<|im_start|>".to_vec());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn encode_merges_byte_pieces_to_single_ids() {
        let dir = tmp_dir("encode");
        write_tiny_tokenizer(&dir, false, false);
        let tok = get_hf_tokenizer(&dir, &TokenizerOptions::default()).unwrap();
        // "hello" -> ["hello"], " world" -> [" world"]: full merge chains.
        assert_eq!(tok.encode("hello world", false), vec![256, 257]);
        // Single-step merges and unmerged tails.
        assert_eq!(tok.encode("he", false), vec![258]);
        assert_eq!(tok.encode("", false), vec![] as Vec<i64>);
        // Double space exercises `\s+(?!\S)` backtracking (" " + " world").
        assert_eq!(tok.encode("hello  world", false), vec![256, 32, 257]);
        // Round-trip through exact UTF-8 byte decoding.
        assert_eq!(tok.decode(&[256, 257]), "hello world");
        assert_eq!(tok.decode(&tok.encode("hello world", false)), "hello world");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn specials_emit_single_ids_longest_first() {
        let dir = tmp_dir("specials");
        write_tiny_tokenizer(&dir, false, false);
        let tok = get_hf_tokenizer(&dir, &TokenizerOptions::default()).unwrap();
        assert_eq!(
            tok.encode("<|im_start|>hello<|im_end|>", false),
            vec![1001, 256, 1002]
        );
        // "<|im" is a strict prefix of "<|im_start|>"; longest wins.
        assert_eq!(tok.encode("<|im_start|>", false), vec![1001]);
        assert_eq!(tok.encode("<|im>", false), vec![1003]);
        // Vision tokens are accepted as single ids (unused downstream).
        assert_eq!(
            tok.encode("<|vision_start|><|image_pad|>", false),
            vec![1004, 1005]
        );
        assert_eq!(
            tok.decode(&[1001, 256, 1002]),
            "<|im_start|>hello<|im_end|>"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bos_eos_flags_wrap_encodes() {
        let dir = tmp_dir("flags");
        write_tiny_tokenizer(&dir, true, true);
        let tok = get_hf_tokenizer(&dir, &TokenizerOptions::default()).unwrap();
        assert_eq!(tok.bos_token_id(), Some(1001));
        assert_eq!(tok.encode("he", true), vec![1001, 258, 1002]);
        assert_eq!(tok.encode("he", false), vec![258]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn chat_template_format() {
        let messages = vec![
            ("system".to_string(), "You are helpful.".to_string()),
            ("user".to_string(), "Hi".to_string()),
        ];
        assert_eq!(
            apply_qwen4_chat_template(&messages, true),
            "<|im_start|>system\nYou are helpful.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        assert_eq!(
            apply_qwen4_chat_template(&messages, false),
            "<|im_start|>system\nYou are helpful.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n"
        );
        assert_eq!(
            apply_qwen4_chat_template(&[], true),
            "<|im_start|>assistant\n"
        );
        assert_eq!(apply_qwen4_chat_template(&[], false), "");
    }

    #[test]
    fn pretokenizer_reproduces_pat_str_alternatives() {
        // Contractions split after the prefix word.
        assert_eq!(pretokenize("don't"), vec!["don", "'t"]);
        assert_eq!(pretokenize("we'll"), vec!["we", "'ll"]);
        // Letters, numbers, and space-prefixed words.
        assert_eq!(pretokenize("a1b"), vec!["a", "1", "b"]);
        assert_eq!(pretokenize("hello world"), vec!["hello", " world"]);
        assert_eq!(pretokenize("héllo wörld"), vec!["héllo", " wörld"]);
        // Combining marks stay glued to their letter run.
        assert_eq!(pretokenize("é"), vec!["é"]);
        // Symbols, trailing newlines, newline runs. Note ",b" stays glued:
        // the letters alternative allows one non-alnum prefix char.
        assert_eq!(pretokenize("a,b"), vec!["a", ",b"]);
        assert_eq!(pretokenize("a, b"), vec!["a", ",", " b"]);
        assert_eq!(pretokenize("a\n\nb"), vec!["a", "\n\n", "b"]);
        // `\s+(?!\S)` backtracks one char before a non-space ...
        assert_eq!(pretokenize("a  b"), vec!["a", " ", " b"]);
        // ... but matches the whole run at end of string.
        assert_eq!(pretokenize("a "), vec!["a", " "]);
        assert_eq!(pretokenize("a  "), vec!["a", "  "]);
    }

    #[test]
    fn bpe_merges_parse_rank_and_apply_over_bytes() {
        let merges = BpeMerges::parse(Some(&json!({
            "YQ==": 0, "Yg==": 1, "Yw==": 2, "ZA==": 3,
            "YWI=": 5, "Y2Q=": 4, "YWJjZA==": 6
        })))
        .unwrap();
        assert_eq!(merges.rules.len(), 3);
        assert_eq!(merges.rank(b"a", b"b"), Some(5));
        assert_eq!(merges.rank(b"c", b"d"), Some(4));
        assert_eq!(merges.rank(b"ab", b"cd"), Some(6));
        assert_eq!(merges.rank(b"a", b"c"), None);
        // Lowest rank merges first: (c,d) rank 4 before (a,b) rank 5.
        let pieces: Vec<Vec<u8>> = vec![b"b".to_vec(), b"c".to_vec(), b"d".to_vec()];
        assert_eq!(merges.apply(pieces), vec![b"b".to_vec(), b"cd".to_vec()]);
        // Full chain: (a,b) -> ab, (c,d) -> cd, then (ab,cd) -> abcd.
        let pieces: Vec<Vec<u8>> = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec(), b"d".to_vec()];
        assert_eq!(merges.apply(pieces), vec![b"abcd".to_vec()]);
        assert!(BpeMerges::parse(None).unwrap().is_empty());
        assert!(BpeMerges::parse(Some(&json!(["a b"]))).is_err());
        assert!(BpeMerges::parse(Some(&json!({"!!!": 0}))).is_err());
        assert!(BpeMerges::parse(Some(&json!({"YQ==": "x"}))).is_err());
        assert!(BpeMerges::parse(Some(&json!({"YQ==": -1}))).is_err());
    }

    #[test]
    fn missing_single_bytes_and_files_are_reported() {
        let dir = tmp_dir("missing_bytes");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tiktoken.model"),
            format!("{} 0\n", b64encode(b"hello")),
        )
        .unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        match parse_tokenizer_files(&dir) {
            Err(e) => assert!(e.to_string().contains("single-byte")),
            Ok(_) => panic!("expected missing single-byte error"),
        }
        std::fs::remove_dir_all(&dir).ok();

        let ghost = tmp_dir("ghost_no_files");
        std::fs::remove_dir_all(&ghost).ok();
        match get_hf_tokenizer(&ghost, &TokenizerOptions::default()) {
            Err(e) => assert!(e.to_string().contains("tokenizer file not found")),
            Ok(_) => panic!("expected missing file error"),
        }
    }

    #[test]
    fn unknown_ids_decode_to_replacement_char() {
        let dir = tmp_dir("unknown");
        write_tiny_tokenizer(&dir, false, false);
        let tok = get_hf_tokenizer(&dir, &TokenizerOptions::default()).unwrap();
        assert_eq!(tok.decode(&[99999]), "�");
        assert!(tok.convert_tokens_to_ids(&["<|im_end|>", "nope"]) == vec![Some(1002), None]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pretokenize_handles_multibyte_unicode_whitespace_without_looping() {
        let text = "hello\u{00A0}world\u{2003}foo\u{202F}bar\u{3000}baz\u{00A0}\u{00A0}123\u{00A0}end";
        let pieces = pretokenize(text);
        assert!(!pieces.is_empty());
        assert_eq!(pieces.concat(), text);
    }
}
