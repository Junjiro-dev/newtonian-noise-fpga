#!/usr/bin/env bash
# Verify the simulation and synthesis toolchain. Exits non-zero on the first failure.
set -uo pipefail

fail() { echo "FAIL: $1"; exit 1; }
ok() { echo "OK:   $1"; }

ghdl_version=$(ghdl --version 2>/dev/null) || fail "ghdl not found"
grep -Eiq "llvm|gcc" <<<"$ghdl_version" || fail "ghdl backend is not LLVM or GCC (VPI needed)"
ok "$(head -n1 <<<"$ghdl_version") [$(grep -Ei 'code generator' <<<"$ghdl_version" | xargs)]"

yosys -q -m ghdl -p "help ghdl" >/dev/null 2>&1 || fail "yosys ghdl plugin does not load"
ok "$(yosys -V) with ghdl plugin"

nextpnr_version=$(nextpnr-ecp5 --version 2>&1) || fail "nextpnr-ecp5 not found"
ok "$nextpnr_version"

verilator_version=$(verilator --version 2>&1) || fail "verilator not found (needed by da4ml compile)"
ok "$verilator_version"

g++ --version >/dev/null 2>&1 || fail "g++ not found (needed by Verilator and hls4ml)"
ok "$(g++ --version | head -n1)"

cocotb_version=$(uv run python -c "import cocotb; print(cocotb.__version__)" 2>/dev/null) || fail "cocotb not importable"
[[ $cocotb_version == 2.* ]] || fail "cocotb $cocotb_version is not 2.x"
ok "cocotb $cocotb_version"

uv run cocotb-config --version >/dev/null 2>&1 || fail "cocotb-config failed"
ok "cocotb-config $(uv run cocotb-config --version)"

echo "Toolchain OK"
