"""cocotb driver for wiener_fir: frame words in with in_valid/in_ready, outputs collected with cycle stamps."""

import cocotb
from cocotb.clock import Clock
from cocotb.task import Task
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge


class Stream:
    """Cycle counter plus the accepted last-word cycles and (cycle, value) outputs."""

    def __init__(self, dut):
        self.dut = dut
        self.cycle = 0
        self.last_word_cycles: list[int] = []
        self.outputs: list[tuple[int, int]] = []

    @property
    def values(self) -> list[int]:
        return [v for _, v in self.outputs]


def start_clock(dut) -> None:
    """100 MHz clock on dut.clk."""
    Clock(dut.clk, 10, unit="ns").start()


async def reset(dut, cycles: int = 2) -> None:
    """Hold the synchronous reset, switching on falling edges."""
    dut.in_valid.value = 0
    dut.rst.value = 1
    for _ in range(cycles):
        await FallingEdge(dut.clk)
    dut.rst.value = 0


async def monitor(s: Stream) -> None:
    """Count rising edges; record out_data whenever out_valid is high."""
    while True:
        await RisingEdge(s.dut.clk)
        s.cycle += 1
        await ReadOnly()
        if int(s.dut.out_valid.value):
            s.outputs.append((s.cycle, s.dut.out_data.value.to_signed()))


def start_monitor(dut) -> tuple[Stream, Task]:
    s = Stream(dut)
    return s, cocotb.start_soon(monitor(s))


async def drive_frames(s: Stream, frames, idle=lambda: 0) -> None:
    """Offer words on falling edges; advance only when in_ready is high (accepted at the next rising edge).

    idle() gives the number of in_valid-low cycles inserted before each word.
    """
    dut = s.dut
    for frame in frames:
        for ch, word in enumerate(frame):
            for _ in range(idle()):
                await FallingEdge(dut.clk)
                dut.in_valid.value = 0
            while True:
                await FallingEdge(dut.clk)
                dut.in_valid.value = 1
                dut.in_data.value = int(word)
                if int(dut.in_ready.value):
                    break
            if ch == len(frame) - 1:
                s.last_word_cycles.append(s.cycle + 1)
    await FallingEdge(dut.clk)
    dut.in_valid.value = 0


async def wait_outputs(s: Stream, n: int, timeout_cycles: int = 2000) -> None:
    """Wait until n outputs have been seen or timeout_cycles pass without a new one."""
    seen, quiet = len(s.outputs), 0
    while len(s.outputs) < n and quiet < timeout_cycles:
        await RisingEdge(s.dut.clk)
        quiet = 0 if len(s.outputs) > seen else quiet + 1
        seen = len(s.outputs)
