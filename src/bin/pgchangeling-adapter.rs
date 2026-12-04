//! Shadow-replay adapter: one JSON request per line on stdin, one JSON answer per line on
//! stdout (see `pgchangeling_micrograd::adapter`).

use std::io::{self, BufRead, Write};

fn main() {
    let stdin = io::stdin();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let answer = pgchangeling_micrograd::adapter::answer_line(&line);
        if writeln!(out, "{answer}").and_then(|()| out.flush()).is_err() {
            break;
        }
    }
}
