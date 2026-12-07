"""Bit-exact cocotb tests: wiener_fir must emit exactly wiener_fixed's outputs, in order."""

import random

import cocotb
import numpy as np
from cocotb.triggers import FallingEdge

from coefs import ROOT, coef_set
from driver import drive_frames, reset, start_clock, start_monitor, wait_outputs
from etnn.fixed import quantize
from etnn.wiener import wiener_fixed


def golden(frames: np.ndarray) -> list[int]:
    coef, coef_frac, taps = coef_set()
    return wiener_fixed(frames, coef, coef_frac, taps).tolist()


def random_frames(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(-(2**15), 2**15, (n, 24))


async def run(dut, frames: np.ndarray, idle=lambda: 0):
    """Reset, drive frames, wait for all outputs; return the Stream."""
    start_clock(dut)
    await reset(dut)
    s, task = start_monitor(dut)
    await drive_frames(s, frames, idle)
    await wait_outputs(s, len(golden(frames)))
    task.cancel()
    return s


def log_latency(dut, s) -> None:
    taps = coef_set()[2]
    lat = {o - w for w, (o, _) in zip(s.last_word_cycles[taps - 1 :], s.outputs)}
    dut._log.info("latency from last accepted word to out_valid: %s cycles", sorted(lat))


@cocotb.test()
async def test_random_stream(dut):
    frames = random_frames(100, 1)
    rng = random.Random(2)
    s = await run(dut, frames, idle=lambda: rng.choice((0, 0, 0, 1, 2)))
    expected = golden(frames)
    assert s.values == expected
    assert 0 < sum(abs(v) < 32767 for v in expected) < len(expected)
    log_latency(dut, s)


@cocotb.test()
async def test_trained_stream(dut):
    with np.load(ROOT / "build/data/stationary_test.npz") as f:
        frames = quantize(f["sensors"][0, :200], 12, 16)
    s = await run(dut, frames)
    assert s.values == golden(frames)
    dut._log.info("compared %d outputs", len(s.values))
    log_latency(dut, s)


@cocotb.test()
async def test_saturation(dut):
    frames = np.full((20, 24), 32767)
    s = await run(dut, frames)
    assert s.values == golden(frames) == [32767] * (20 - coef_set()[2] + 1)


@cocotb.test()
async def test_reset_mid_stream(dut):
    first, second = random_frames(30, 3), random_frames(30, 4)
    start_clock(dut)
    await reset(dut)
    s, task = start_monitor(dut)
    await drive_frames(s, first)
    assert int(dut.in_ready.value) == 0  # MAC for frame 30 is busy
    await reset(dut)
    n_before = len(s.outputs)
    await drive_frames(s, second)
    await wait_outputs(s, n_before + len(golden(second)))
    task.cancel()
    assert s.values[:n_before] == golden(first)[:-1]
    assert s.values[n_before:] == golden(second)


@cocotb.test()
async def test_back_to_back_frames(dut):
    frames = random_frames(50, 5)
    s = await run(dut, frames)
    assert s.values == golden(frames)
    assert len(s.last_word_cycles) == 50
    log_latency(dut, s)
    await FallingEdge(dut.clk)
