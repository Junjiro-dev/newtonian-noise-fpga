"""Configuration dataclasses loaded from TOML."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rock:
    rho0: float
    c_p: float
    c_s: float


@dataclass(frozen=True)
class Array:
    half_side: float
    snr: float


@dataclass(frozen=True)
class Data:
    fs: float
    f_min: float
    f_max: float
    p_fraction: float
    amplitude: float
    segment_s: float
    n_train: int
    n_test: int
    n_stationary_waves: int
    packet_rate: float
    sigma_f_min: float
    sigma_f_max: float
    seed: int


@dataclass(frozen=True)
class Filter:
    taps: int
    ridge: float


@dataclass(frozen=True)
class Network:
    hidden: int
    epochs: int
    batch: int
    learning_rate: float
    beta0: float


@dataclass(frozen=True)
class Hardware:
    latency_cutoff: int
    clock_period_ns: float


@dataclass(frozen=True)
class Config:
    rock: Rock
    array: Array
    data: Data
    filter: Filter
    network: Network
    hardware: Hardware


def load_config(path: str | Path) -> Config:
    """Read a TOML config file into a frozen Config."""
    raw = tomllib.loads(Path(path).read_text())
    return Config(
        rock=Rock(**raw["rock"]),
        array=Array(**raw["array"]),
        data=Data(**raw["data"]),
        filter=Filter(**raw["filter"]),
        network=Network(**raw["network"]),
        hardware=Hardware(**raw["hardware"]),
    )
