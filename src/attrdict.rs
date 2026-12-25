//! Attribute-access dictionaries with nested dicts normalized on writes.
//!
//! Port of `dragha_engine/attrdict.py`. Rust has no dynamic attribute access, so
//! attribute reads become `get`, `get_str`, `get_i64`, ... and attribute writes
//! become `set`. Nested JSON objects are stored as `Value::Object`, mirroring
//! the original wrapping nested dicts on writes. Lists and their elements are
//! left unchanged. `+` (recursive `merge`) maps to [`AttrDict::merged`] and
//! `|` (shallow union) maps to [`AttrDict::union`].

use serde_json::{Map, Value};

/// Recursively merge `right` into `target` in a single pass over `right`.
///
/// When both values at a key are objects, the nested object is merged in
/// place; otherwise the right-hand value replaces the left-hand one. This is
/// the hot path used by `AttrDict::merged` — a single clone of `left` plus one
/// pass over `right`, with no `contains_key`/`get` probes.
pub fn merge_into(target: &mut Map<String, Value>, right: &Map<String, Value>) {
    for (k, rv) in right {
        match (target.get_mut(k), rv) {
            (Some(Value::Object(l)), Value::Object(r)) => merge_into(l, r),
            (Some(slot), _) => *slot = rv.clone(),
            (None, _) => {
                target.insert(k.clone(), rv.clone());
            }
        }
    }
}

/// Recursively merge `left` and `right`; when both values at a key are objects,
/// merge recursively, otherwise prefer `right`. Mirrors `attrdict.merge`.
pub fn merge(left: &Map<String, Value>, right: &Map<String, Value>) -> Map<String, Value> {
    let mut result = left.clone();
    merge_into(&mut result, right);
    result
}

/// Wraps a JSON object. Nested objects are normalized to `Value::Object`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttrDict {
    inner: Map<String, Value>,
}

impl AttrDict {
    /// Construct an empty [`AttrDict`].
    pub fn new() -> Self {
        Self { inner: Map::new() }
    }

    /// Build from a `serde_json::Value::Object`, wrapping nested objects.
    /// Non-object inputs produce an empty `AttrDict`.
    pub fn from_value(value: Value) -> Self {
        match value {
            Value::Object(m) => Self { inner: m },
            _ => Self::new(),
        }
    }

    /// Build an [`AttrDict`] from an iterator of `(key, value)` pairs.
    pub fn from_pairs<I, K>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (K, Value)>,
        K: Into<String>,
    {
        let mut inner = Map::new();
        for (k, v) in pairs {
            inner.insert(k.into(), v);
        }
        Self { inner }
    }

    /// Return the number of top-level keys.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Return `true` if the dictionary contains no keys.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Return `true` if `key` exists at the top level.
    pub fn contains_key(&self, key: &str) -> bool {
        self.inner.contains_key(key)
    }

    /// Iterate over top-level keys in insertion order.
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.inner.keys()
    }

    /// Attribute read. Returns `None` if missing (Python raises `AttributeError`).
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.inner.get(key)
    }

    /// Read `key` as a string slice if present and JSON string.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.inner.get(key).and_then(Value::as_str)
    }

    /// Read `key` as `i64` if present and JSON integer.
    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.inner.get(key).and_then(Value::as_i64)
    }

    /// Read `key` as `f64` if present and JSON number.
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.inner.get(key).and_then(Value::as_f64)
    }

    /// Read `key` as `bool` if present and JSON boolean.
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.inner.get(key).and_then(Value::as_bool)
    }

    /// Read `key` as an object map if present and JSON object.
    pub fn get_object(&self, key: &str) -> Option<&Map<String, Value>> {
        self.inner.get(key).and_then(Value::as_object)
    }

    /// Read `key` as an array slice if present and JSON array.
    pub fn get_array(&self, key: &str) -> Option<&Vec<Value>> {
        self.inner.get(key).and_then(Value::as_array)
    }

    /// Attribute write. Nested objects are stored as `Value::Object`.
    pub fn set<K: Into<String>>(&mut self, key: K, value: Value) {
        self.inner.insert(key.into(), value);
    }

    /// Attribute delete. Returns `false` if missing (Python raises `AttributeError`).
    pub fn remove(&mut self, key: &str) -> bool {
        self.inner.remove(key).is_some()
    }

    /// `setdefault`: insert `default` if `key` is absent, return the value.
    pub fn setdefault<K: Into<String>>(&mut self, key: K, default: Value) -> &Value {
        let key = key.into();
        self.inner.entry(key).or_insert(default)
    }

    /// `update` with another object (keys wrapped).
    pub fn update(&mut self, other: &Map<String, Value>) {
        for (k, v) in other {
            self.inner.insert(k.clone(), v.clone());
        }
    }

    /// Recursive merge (`__add__` / `__iadd__`). Clones `self` once and walks
    /// `other` a single time via [`merge_into`] (no `contains_key`/`get` probes).
    pub fn merged(&self, other: &Map<String, Value>) -> AttrDict {
        AttrDict {
            inner: merge(&self.inner, other),
        }
    }

    /// Shallow union (`__or__`): keys in `other` override.
    pub fn union(&self, other: &Map<String, Value>) -> AttrDict {
        let mut result = self.clone();
        result.update(other);
        result
    }

    /// Remove all entries from the dictionary.
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    /// Borrow the underlying JSON map.
    pub fn as_map(&self) -> &Map<String, Value> {
        &self.inner
    }

    /// Consume `self` and return the underlying JSON map.
    pub fn into_map(self) -> Map<String, Value> {
        self.inner
    }

    /// `repr`: pretty-printed JSON without cloning the backing map.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(&self.inner).unwrap_or_default()
    }
}

impl From<Map<String, Value>> for AttrDict {
    fn from(m: Map<String, Value>) -> Self {
        AttrDict { inner: m }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn nested_wrapped_and_merged() {
        let mut d = AttrDict::from_value(json!({"a": {"x": 1}, "b": 2}));
        assert_eq!(d.get_i64("b"), Some(2));
        // nested object access
        let nested = d.get_object("a").unwrap();
        assert_eq!(nested.get("x").and_then(Value::as_i64), Some(1));
        // attribute write of nested object
        d.set("c", json!({"y": 3}));
        assert!(d.get_object("c").is_some());
        // recursive merge
        let merged = d.merged(json!({"a": {"z": 9}, "b": 5}).as_object().unwrap());
        let a = merged.get_object("a").unwrap();
        assert_eq!(a.get("x").and_then(Value::as_i64), Some(1));
        assert_eq!(a.get("z").and_then(Value::as_i64), Some(9));
        assert_eq!(merged.get_i64("b"), Some(5));
        // shallow union
        let u = d.union(json!({"a": {"q": 1}}).as_object().unwrap());
        assert!(u.get_object("a").unwrap().get("x").is_none());
        assert_eq!(
            u.get_object("a").unwrap().get("q").and_then(Value::as_i64),
            Some(1)
        );
    }

    #[test]
    fn setdefault_and_remove() {
        let mut d = AttrDict::new();
        assert_eq!(d.setdefault("k", json!(7)).as_i64(), Some(7));
        assert_eq!(d.get_i64("k"), Some(7));
        assert!(d.remove("k"));
        assert!(!d.remove("k"));
    }
}
