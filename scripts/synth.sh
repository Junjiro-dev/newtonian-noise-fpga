#!/usr/bin/env bash
# Synthesise the Wiener core and the da4ml network for ECP5-85F, place and route at 100 MHz,
# write results/synth.txt. Every Yosys / nextpnr run goes through the memory cap.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/synth results
CELLS="LUT4 TRELLIS_FF DP16KD MULT18X18D"
MEMCAP="bash scripts/memcap.sh"

count() { awk -v c="$1" '$2 == c { print $1; f = 1 } END { if (!f) print 0 }' "$2"; }

# Run a capped command; print a reason and return non-zero if it fails.
capped() {
    local log=$1; shift
    $MEMCAP "$@" > "$log" 2>&1
    local rc=$?
    if [ $rc -eq 137 ] || grep -q "oom-kill\|Killed" "$log"; then echo "exceeded memory cap"; return 1; fi
    if [ $rc -ne 0 ]; then echo "failed (exit $rc, see $log)"; return 1; fi
}

nn_sources() {
    ls build/nn/src/static/*.vhd | grep -v lookup_table.vhd
    ls build/nn/src/nn_stage*.vhd | sort -V
    echo build/nn/src/nn.vhd
}

# synth CORE TOP "SOURCES" "NEXTPNR_EXTRA"
synth() {
    local core=$1 top=$2 sources=$3 extra=$4 b=build/synth/$1 status fmax
    if ! status=$(capped $b.yosys.log yosys -q -m ghdl -p "ghdl --std=08 $sources -e $top; synth_ecp5 -top $top -json $b.json; tee -q -o $b.stat stat"); then
        printf "%-12s %s\n" "$core" "yosys $status"
        return
    fi
    # The last Max frequency line is the post-route one; a missed 100 MHz target is not a failure.
    if status=$(capped $b.pnr.log nextpnr-ecp5 --85k --package CABGA381 --freq 100 --timing-allow-fail $extra --json $b.json); then
        fmax=$(sed -n "s/.*Max frequency.*': \([0-9.]*\) MHz.*/\1 MHz/p" $b.pnr.log | tail -1)
    else
        fmax="nextpnr $status"
    fi
    printf "%-12s %8s %10s %6s %10s  %s\n" "$core" $(for c in $CELLS; do count "$c" $b.stat; done) "${fmax:-not available}"
}

{
    echo "ECP5 LFE5U-85F CABGA381, yosys -m ghdl synth_ecp5 + nextpnr-ecp5 --freq 100 --timing-allow-fail"
    echo "nn: --out-of-context (its parallel input window exceeds the package pins)"
    echo
    printf "%-12s %8s %10s %6s %10s  %s\n" core $CELLS Fmax
    synth wiener_fir wiener_fir "build/gen/wiener_coeffs_pkg.vhd rtl/wiener_fir.vhd" ""
    synth nn nn "$(nn_sources | tr '\n' ' ')" "--out-of-context"
} | tee results/synth.txt
