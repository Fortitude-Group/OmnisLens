//! The Python methods and `json.dumps` behaviour that Hugging Face chat templates rely on and
//! plain minijinja doesn't provide (we don't use `minijinja-contrib`).

use minijinja::value::{ValueKind, from_args};
use minijinja::{Error, ErrorKind, State, Value};

use super::chat::MAX_RENDERED_BYTES;

/// Unknown-method callback: `str.startswith/endswith/split/rsplit/strip/lstrip/rstrip/lower/
/// upper/replace/title/capitalize/find/count`, `dict.items/keys/values/get`.
pub fn call_method(state: &mut State, value: &Value, method: &str, args: &[Value]) -> Result<Value, Error> {
    if let Some(s) = value.as_str() {
        return string_method(s, method, args);
    }
    if value.kind() == ValueKind::Map {
        return match method {
            "items" | "keys" | "values" => {
                let _: () = from_args(args)?;
                let items = state.apply_filter("items", std::slice::from_ref(value))?;
                if method == "items" {
                    return Ok(items);
                }
                let idx = usize::from(method == "values");
                let mut out = Vec::new();
                for pair in items.try_iter()? {
                    out.push(pair.get_item_by_index(idx)?);
                }
                Ok(Value::from(out))
            }
            "get" => {
                let (key, default): (Value, Option<Value>) = from_args(args)?;
                let v = value.get_item(&key)?;
                Ok(if v.is_undefined() {
                    default.unwrap_or(Value::from(()))
                } else {
                    v
                })
            }
            _ => Err(Error::from(ErrorKind::UnknownMethod)),
        };
    }
    Err(Error::from(ErrorKind::UnknownMethod))
}

fn strip_set<'a>(s: &'a str, chars: Option<&str>, left: bool, right: bool) -> &'a str {
    let pred = |c: char| match chars {
        Some(set) => set.contains(c),
        None => c.is_whitespace(),
    };
    let s = if left { s.trim_start_matches(pred) } else { s };
    if right { s.trim_end_matches(pred) } else { s }
}

fn split(s: &str, sep: Option<&str>, maxsplit: Option<i64>, from_right: bool) -> Result<Vec<Value>, Error> {
    let limit = maxsplit.filter(|m| *m >= 0).map(|m| m as usize + 1);
    let parts: Vec<&str> = match sep {
        Some("") => return Err(Error::new(ErrorKind::InvalidOperation, "empty separator")),
        Some(sep) => match (limit, from_right) {
            (Some(n), false) => s.splitn(n, sep).collect(),
            (Some(n), true) => {
                let mut v: Vec<&str> = s.rsplitn(n, sep).collect();
                v.reverse();
                v
            }
            (None, _) => s.split(sep).collect(),
        },
        // Python's whitespace split: runs of whitespace, no empty strings.
        None => {
            let words: Vec<&str> = s.split_whitespace().collect();
            match limit {
                Some(n) if words.len() > n && !from_right => {
                    let mut out = words[..n - 1].to_vec();
                    let head_len: usize = {
                        let mut rest = s.trim_start();
                        for w in &out {
                            rest = rest[w.len()..].trim_start();
                        }
                        s.len() - rest.len()
                    };
                    out.push(&s[head_len..]);
                    out
                }
                _ => words,
            }
        }
    };
    Ok(parts.into_iter().map(Value::from).collect())
}

fn string_method(s: &str, method: &str, args: &[Value]) -> Result<Value, Error> {
    let v = match method {
        "startswith" | "endswith" => {
            let (prefix,): (Value,) = from_args(args)?;
            let options: Vec<String> = match prefix.as_str() {
                Some(p) => vec![p.to_owned()],
                None => prefix
                    .try_iter()?
                    .filter_map(|p| p.as_str().map(str::to_owned))
                    .collect(),
            };
            let hit = options.iter().any(|p| {
                if method == "startswith" {
                    s.starts_with(p.as_str())
                } else {
                    s.ends_with(p.as_str())
                }
            });
            Value::from(hit)
        }
        "split" | "rsplit" => {
            let (sep, maxsplit): (Option<Value>, Option<i64>) = from_args(args)?;
            let sep = sep.filter(|v| !v.is_none());
            let sep_str = match &sep {
                Some(v) => Some(
                    v.as_str()
                        .ok_or_else(|| Error::from(ErrorKind::InvalidOperation))?,
                ),
                None => None,
            };
            Value::from(split(s, sep_str, maxsplit, method == "rsplit")?)
        }
        "strip" | "lstrip" | "rstrip" => {
            let (chars,): (Option<Value>,) = from_args(args)?;
            let chars = chars.filter(|v| !v.is_none());
            let set = chars.as_ref().and_then(|v| v.as_str());
            Value::from(strip_set(s, set, method != "rstrip", method != "lstrip"))
        }
        "lower" => Value::from(s.to_lowercase()),
        "upper" => Value::from(s.to_uppercase()),
        "capitalize" => {
            let mut c = s.chars();
            Value::from(match c.next() {
                Some(f) => f
                    .to_uppercase()
                    .chain(c.flat_map(char::to_lowercase))
                    .collect::<String>(),
                None => String::new(),
            })
        }
        "title" => {
            let mut out = String::with_capacity(s.len());
            let mut prev_alpha = false;
            for c in s.chars() {
                if prev_alpha {
                    out.extend(c.to_lowercase());
                } else {
                    out.extend(c.to_uppercase());
                }
                prev_alpha = c.is_alphabetic();
            }
            Value::from(out)
        }
        "replace" => {
            let (old, new, count): (String, String, Option<i64>) = from_args(args)?;
            let count = count.filter(|c| *c >= 0).map(|c| c as usize);
            // Size the result before building it: fuel is charged after a call returns, so an
            // empty `old` on a long string could otherwise ask for gigabytes in one go.
            let found = if old.is_empty() {
                s.chars().count() + 1
            } else {
                s.matches(old.as_str()).count()
            };
            let n = count.map_or(found, |c| found.min(c));
            let len = (s.len() - n * old.len()).saturating_add(n.saturating_mul(new.len()));
            if len > MAX_RENDERED_BYTES {
                return Err(too_big("replace"));
            }
            Value::from(match count {
                Some(c) => s.replacen(old.as_str(), &new, c),
                None => s.replace(old.as_str(), &new),
            })
        }
        "find" => {
            let (needle,): (String,) = from_args(args)?;
            let idx = s.find(needle.as_str()).map(|b| s[..b].chars().count() as i64);
            Value::from(idx.unwrap_or(-1))
        }
        "count" => {
            let (needle,): (String,) = from_args(args)?;
            Value::from(s.matches(needle.as_str()).count())
        }
        _ => return Err(Error::from(ErrorKind::UnknownMethod)),
    };
    Ok(v)
}

/// Widest `tojson` indent a template may ask for (real templates use 2 or 4).
const MAX_INDENT: usize = 16;

fn too_big(what: &str) -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!("{what} would produce more than {MAX_RENDERED_BYTES} bytes"),
    )
}

/// Writes `value` as Python's `json.dumps(value, ensure_ascii=False, indent=indent)` would.
/// Stops with an error once `out` passes the render cap.
pub fn write_json(
    out: &mut String,
    value: &Value,
    indent: Option<usize>,
    sort_keys: bool,
    depth: usize,
) -> Result<(), Error> {
    if out.len() > MAX_RENDERED_BYTES {
        return Err(too_big("tojson"));
    }
    let indent = indent.map(|n| n.min(MAX_INDENT));
    let newline = |out: &mut String, depth: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * depth));
        }
    };
    let item_sep = if indent.is_some() { "," } else { ", " };
    match value.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if let Ok(i) = i64::try_from(value.clone()) {
                out.push_str(&i.to_string());
            } else {
                let f = f64::try_from(value.clone())?;
                if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 {
                    out.push_str(&format!("{f:.1}"));
                } else if f.is_finite() {
                    out.push_str(&format!("{f:?}"));
                } else {
                    out.push_str(if f.is_nan() {
                        "NaN"
                    } else if f > 0.0 {
                        "Infinity"
                    } else {
                        "-Infinity"
                    });
                }
            }
        }
        ValueKind::String => {
            let s = value.as_str().unwrap_or_default();
            out.push_str(
                &serde_json::to_string(s)
                    .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?,
            );
        }
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = value.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                write_json(out, item, indent, sort_keys, depth + 1)?;
            }
            newline(out, depth);
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Value> = value.try_iter()?.collect();
            if keys.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            if sort_keys {
                keys.sort();
            }
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, depth + 1);
                let k = match key.as_str() {
                    Some(s) => s.to_owned(),
                    None => key.to_string(),
                };
                write_json(out, &Value::from(k), indent, sort_keys, depth + 1)?;
                out.push_str(": ");
                write_json(out, &value.get_item(key)?, indent, sort_keys, depth + 1)?;
            }
            newline(out, depth);
            out.push('}');
        }
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("cannot serialise {} to JSON", value.kind()),
            ));
        }
    }
    Ok(())
}
