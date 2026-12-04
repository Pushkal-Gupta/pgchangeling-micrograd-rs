#!/bin/sh
# The port's line and branch coverage while `cargo test` replays every tape and runs the
# unit tests, as LCOV, for qa/white_original.py (and `pgchangeling qa`).
#
#   qa/port_coverage.sh OUT.lcov
#
# Rust's branch coverage is behind -Z coverage-options=branch, an unstable option; this
# turns it on for this build with RUSTC_BOOTSTRAP=1 instead of a nightly toolchain. It
# needs llvm-profdata and llvm-cov of the LLVM version rustc uses (rustup's llvm-tools, or
# Homebrew's llvm, found below).
set -eu
cd "$(dirname "$0")/.."
out=$1
llvm=""
for d in "${LLVM_BIN:-}" /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin; do
    if [ -n "$d" ] && [ -x "$d/llvm-cov" ]; then llvm=$d; break; fi
done
[ -n "$llvm" ] || { echo "llvm-cov not found; set LLVM_BIN" >&2; exit 1; }
work=qa/work/cov
rm -rf "$work"
mkdir -p "$work"
RUSTC_BOOTSTRAP=1 RUSTFLAGS="-C instrument-coverage -Z coverage-options=branch" \
    CARGO_TARGET_DIR="$work/target" LLVM_PROFILE_FILE="$PWD/$work/p-%p-%m.profraw" \
    cargo test --release --quiet --lib --test tapes >/dev/null 2>&1
"$llvm/llvm-profdata" merge -sparse "$work"/*.profraw -o "$work/all.profdata"
objects=""
for b in $(ls "$work"/target/release/deps/pgchangeling_micrograd-* "$work"/target/release/deps/tapes-* | grep -v '\.d$' | grep -v '\.rlib$' | grep -v '\.rmeta$'); do
    objects="$objects -object $b"
done
# shellcheck disable=SC2086
"$llvm/llvm-cov" export -format=lcov -instr-profile="$work/all.profdata" $objects \
    --ignore-filename-regex='(/rustc/|/library/|/tests/|\.cargo/)' > "$out"
"$llvm/llvm-cov" --version | head -2 | tail -1 >&2
