"""Build the Wiener core with one coefficient set and run selected cocotb tests.

Usage: uv run python tb/runner.py {trained|random|max} TEST [TEST ...]
"""

import os
import sys

from cocotb_tools.check_results import get_results
from cocotb_tools.runner import get_runner

from coefs import ROOT, coef_set
from etnn.wiener import write_vhdl_package


def run(coefs: str, tests: list[str]) -> None:
    """Write the package for `coefs`, build rtl/wiener_fir.vhd and run `tests`; exit 1 on failure."""
    build_dir = ROOT / "build" / "sim" / coefs
    build_dir.mkdir(parents=True, exist_ok=True)
    coef, coef_frac, taps = coef_set(coefs)
    pkg = build_dir / "wiener_coeffs_pkg.vhd"
    write_vhdl_package(coef, coef_frac, taps, pkg)
    runner = get_runner("ghdl")
    runner.build(
        sources=[pkg, ROOT / "rtl" / "wiener_fir.vhd"],
        hdl_toplevel="wiener_fir",
        build_args=["--std=08"],
        build_dir=build_dir,
        always=True,
    )
    pythonpath = os.pathsep.join(filter(None, [str(ROOT / "tb"), os.environ.get("PYTHONPATH")]))
    results = runner.test(
        test_module="test_wiener",
        hdl_toplevel="wiener_fir",
        testcase=tests,
        test_args=["--std=08"],
        extra_env={"PYTHONPATH": pythonpath, "WIENER_COEFS": coefs},
    )
    num_tests, num_failed = get_results(results)
    if num_failed or num_tests != len(tests):
        sys.exit(f"{num_failed} of {num_tests} tests failed (expected {len(tests)} to run)")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
