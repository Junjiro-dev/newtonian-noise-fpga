"""HGQ2 quantization-aware MLP and its conversion to VHDL (da4ml) and HLS C++ (hls4ml)."""

from pathlib import Path

import keras
import numpy as np
from hgq.config import LayerConfigScope, QuantizerConfig, QuantizerConfigScope
from hgq.layers import QDense

from etnn.config import Config


def quantize_inputs(X: np.ndarray) -> np.ndarray:
    """Q4.12 round half-up and saturate, kept in float32 (equals quantize(X, 12, 16) / 4096)."""
    return np.clip(np.floor(X * np.float32(4096) + np.float32(0.5)), -32768, 32767).astype(np.float32) / np.float32(4096)


def build_mlp(n_in: int, hidden: int, beta0: float) -> keras.Model:
    """n_in -> hidden (ReLU) -> 1, quantizers KBI, EBOPs regularised by beta0.

    The input quantizer is fixed to Q4.12 (k=1, i=3, f=12, WRAP), the same 16-bit word the
    Wiener core takes; trainable input widths let pruned inputs drift to i ~ 32, which breaks
    the da4ml emulator (inputs wider than 32 bits).
    """
    q4_12 = QuantizerConfig("kif", "datalane", k0=1, i0=3, f0=12, overflow_mode="WRAP", trainable=False)
    with QuantizerConfigScope(place="all", default_q_type="kbi"), LayerConfigScope(enable_ebops=True, beta0=beta0):
        inp = keras.Input((n_in,))
        x = QDense(hidden, activation="relu", iq_conf=q4_12)(inp)
        out = QDense(1)(x)
    return keras.Model(inp, out)


def train_mlp(X: np.ndarray, y: np.ndarray, cfg: Config) -> keras.Model:
    """Seed with cfg.data.seed, build the MLP and fit it with Adam + MSE (settings from cfg.network)."""
    keras.utils.set_random_seed(cfg.data.seed)
    model = build_mlp(X.shape[1], cfg.network.hidden, cfg.network.beta0)
    model.compile(optimizer=keras.optimizers.Adam(cfg.network.learning_rate), loss="mse")
    model.fit(X, y, epochs=cfg.network.epochs, batch_size=cfg.network.batch, verbose=2)
    return model


def to_da4ml_vhdl(model: keras.Model, out_dir: Path, cfg: Config):
    """Trace with da4ml, write pipelined VHDL to out_dir and compile the Verilator emulator."""
    from da4ml.codegen import VHDLModel
    from da4ml.converter import trace_model
    from da4ml.trace import comb_trace

    inp, out = trace_model(model)
    rtl = VHDLModel(
        comb_trace(inp, out), "nn", out_dir,
        latency_cutoff=cfg.hardware.latency_cutoff, clock_period=cfg.hardware.clock_period_ns,
    )
    rtl.write()
    try:
        rtl.compile()
    except RuntimeError:
        # GHDL stamps analysed files with wall-clock time; when the WSL2 clock steps backwards
        # mid-analysis it reports units as "obsoleted". A recompile re-analyses with fresh stamps.
        rtl.compile()
    return rtl


def to_hls4ml(model: keras.Model, out_dir: Path):
    """Convert to an hls4ml Vitis io_parallel project and compile the C simulation."""
    import hls4ml

    hls = hls4ml.converters.convert_from_keras_model(model, output_dir=str(out_dir), backend="Vitis", io_type="io_parallel")
    hls.compile()
    return hls
