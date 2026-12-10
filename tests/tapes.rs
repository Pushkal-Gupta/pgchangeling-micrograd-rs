//! Replays every tape in `shadow/` through the adapter, in process, and requires every
//! call to match: the same result, or the same exception type.
//!
//! Results compare as `pgchangeling replay` compares them: two integers exactly, two
//! other numbers within a relative tolerance of 1e-9 or an absolute one of 1e-12
//! (`math.isclose`), booleans and strings exactly, lists in order, objects as maps.
//! `cargo test -- --nocapture` prints the count for each tape.
//!
//! micrograd sums gradients in the order of a set of nodes, which follows memory
//! addresses, so a few ill-conditioned calls get a different answer from the original
//! under another memory layout. Those calls are in `shadow/layouts/`, each with every
//! answer the original gave across nine layouts (fuzz/layouts.py); a port's answer
//! matches when it is any one of them. `shadow/long/` holds the one call too slow for a
//! 30-second replay (100 training steps), and `shadow/qa/` the release-testing tapes.
//! `shadow/known/` holds the calls the port is known to get wrong (see the README); they
//! are checked to still differ.

use std::fs;
use std::path::Path;

use pgchangeling_micrograd::adapter::answer;
use pgchangeling_micrograd::json::{self, Json};

const REL_TOL: f64 = 1e-9;
const ABS_TOL: f64 = 1e-12;

fn number(j: &Json) -> Option<f64> {
    match j {
        Json::Int(d) => d.parse().ok(),
        Json::Float(f) => Some(*f),
        _ => None,
    }
}

// math.isclose: exactly equal first, as Python checks it.
#[allow(clippy::float_cmp)]
fn isclose(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    if a.is_infinite() || b.is_infinite() {
        return false;
    }
    let diff = (a - b).abs();
    diff <= (REL_TOL * b.abs()).max(REL_TOL * a.abs()).max(ABS_TOL)
}

/// None when equal, else the path where they first differ.
#[must_use]
pub fn close(a: &Json, b: &Json, path: &str) -> Option<String> {
    match (a, b) {
        (Json::Int(x), Json::Int(y)) => (x != y).then(|| path.to_string()),
        (Json::Int(_) | Json::Float(_), Json::Int(_) | Json::Float(_)) => {
            let (x, y) = (number(a)?, number(b)?);
            (!isclose(x, y)).then(|| path.to_string())
        }
        (Json::Arr(x), Json::Arr(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}[len]"));
            }
            x.iter().zip(y).enumerate().find_map(|(i, (p, q))| close(p, q, &format!("{path}[{i}]")))
        }
        (Json::Obj(_), Json::Obj(_)) => {
            let mut keys: Vec<&String> = Vec::new();
            for side in [a, b] {
                if let Json::Obj(kv) = side {
                    for (k, _) in kv {
                        if !keys.contains(&k) {
                            keys.push(k);
                        }
                    }
                }
            }
            keys.sort();
            for k in keys {
                match (a.get(k), b.get(k)) {
                    (Some(p), Some(q)) => {
                        if let Some(w) = close(p, q, &format!("{path}.{k}")) {
                            return Some(w);
                        }
                    }
                    _ => return Some(format!("{path}.{k}")),
                }
            }
            None
        }
        _ => (a != b).then(|| path.to_string()),
    }
}

fn matches(want_error: Option<&str>, want: &Json, got: &Json) -> bool {
    match want_error {
        Some(err) => got.get("error") == Some(&Json::Str(err.to_string())),
        None => got.get("result").is_some_and(|r| close(want, r, "$").is_none()),
    }
}

/// (calls, failures) for a tape, or for a layouts file, whose lines carry `answers`:
/// every answer the original gave across memory layouts, any of which matches.
fn replay(path: &Path) -> (usize, Vec<String>) {
    let text = fs::read_to_string(path).expect("tape");
    let mut total = 0;
    let mut wrong = Vec::new();
    for line in text.split('\n').filter(|l| !l.trim().is_empty()) {
        total += 1;
        let call = json::parse(line).ok().expect("tape line");
        let got = answer(&call);
        let ok = match call.get("answers") {
            Some(Json::Arr(answers)) => answers.iter().any(|a| {
                matches(a.get("error").and_then(Json::as_str), a.get("result").unwrap_or(&Json::Null), &got)
            }),
            _ => matches(
                call.get("error").and_then(Json::as_str),
                call.get("result").unwrap_or(&Json::Null),
                &got,
            ),
        };
        if !ok && wrong.len() < 20 {
            let short: String = line.chars().take(400).collect();
            let g: String = got.to_string().chars().take(400).collect();
            wrong.push(format!("{short}\n    got {g}"));
        } else if !ok {
            wrong.push(String::new());
        }
    }
    (total, wrong)
}

fn jsonl_in(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.retain(|p: &std::path::PathBuf| p.extension().is_some_and(|x| x == "jsonl"));
    v.sort();
    v
}

#[test]
fn every_tape_matches() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shadow");
    if !dir.exists() {
        // The crate published on crates.io leaves the tapes out; the repository has them.
        println!("no shadow/ directory: the tapes are in the git repository");
        return;
    }
    // shadow/ledger.jsonl is the release gate's ledger, not a tape.
    let mut tapes = jsonl_in(&dir);
    tapes.retain(|p| p.file_name() != Some(std::ffi::OsStr::new("ledger.jsonl")));
    tapes.extend(jsonl_in(&dir.join("layouts")));
    tapes.extend(jsonl_in(&dir.join("long")));
    tapes.extend(jsonl_in(&dir.join("qa")));
    assert!(!tapes.is_empty(), "no tapes in shadow/");
    let mut failed = Vec::new();
    for tape in &tapes {
        let start = std::time::Instant::now();
        let (total, wrong) = replay(tape);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let name = tape.strip_prefix(&dir).unwrap_or(tape).display().to_string();
        println!("{name}: {} of {total} calls match ({ms:.0} ms in process)", total - wrong.len());
        if !wrong.is_empty() {
            for w in wrong.iter().filter(|w| !w.is_empty()) {
                println!("  {w}");
            }
            failed.push(format!("{name}: {} of {total} differ", wrong.len()));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("; "));
}

/// `shadow/known/` holds calls where the port is known to answer differently from the
/// original, each explained in the README. They must still differ: a change that makes
/// one match should move it back to a tape.
#[test]
fn known_differences_still_differ() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shadow").join("known");
    for tape in jsonl_in(&dir) {
        let (total, wrong) = replay(&tape);
        println!("{}: {} of {total} calls differ, as documented", tape.display(), wrong.len());
        assert_eq!(wrong.len(), total, "{}: a known difference now matches", tape.display());
    }
}

#[test]
fn tolerance_is_the_harness_tolerance() {
    let a = Json::Float(1.0);
    assert!(close(&a, &Json::Float(1.0 + 5e-10), "$").is_none());
    assert!(close(&a, &Json::Float(1.0 + 5e-9), "$").is_some());
    assert!(close(&Json::Float(0.0), &Json::Float(5e-13), "$").is_none());
    assert!(close(&Json::Int("0".into()), &Json::Float(0.0), "$").is_none());
    assert!(close(&Json::Str("nan".into()), &Json::Str("nan".into()), "$").is_none());
}
