#!/bin/sh
# Git Bash version of build.bat: build the Rust core, copy it next to the Python sources as ks_core.pyd
cd "$(dirname "$0")" || exit 1
KSBIN="$HOME/.cargo/ksbin"
if [ ! -f "$KSBIN/dlltool.exe" ]; then
  mkdir -p "$KSBIN"
  "$HOME/.cargo/bin/rustup" component add llvm-tools >/dev/null 2>&1
  cp "$("$HOME/.cargo/bin/rustc" --print sysroot)/lib/rustlib/x86_64-pc-windows-gnu/bin/llvm-ar.exe" "$KSBIN/dlltool.exe"
fi
export PATH="$HOME/.cargo/bin:$KSBIN:$PATH"
export PYO3_PYTHON="${PYO3_PYTHON:-$(cd ../.. && pwd)/dist/KineSim/python/python.exe}"
cargo build --release 2>&1 | grep -E "^(warning|error)|-->|Finished" -A3 | head -60
cp target/release/ks_core.dll "${KS_OUT:-../../ks_core.pyd}"
