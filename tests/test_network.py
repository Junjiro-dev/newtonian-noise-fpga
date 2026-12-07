import dataclasses

import numpy as np
import pytest

from etnn.config import load_config
from etnn.fixed import quantize

CFG = load_config("configs/default.toml")


@pytest.fixture(scope="module")
def small_model():
    from etnn.network import train_mlp

    rng = np.random.default_rng(0)
    X = (quantize(rng.normal(size=(2000, 48)), 12, 16) / 4096).astype(np.float32)
    y = (X[:, :4].sum(axis=1) + 0.1 * rng.normal(size=2000)).astype(np.float32)
    cfg = dataclasses.replace(CFG, network=dataclasses.replace(CFG.network, epochs=2, hidden=4))
    model = train_mlp(X, y, cfg)
    return model, X[:300]


@pytest.mark.slow
def test_da4ml_bit_exact(small_model, build_tmp):
    from etnn.network import to_da4ml_vhdl

    model, X = small_model
    assert np.std(model.predict(X, verbose=0)) > 0
    rtl = to_da4ml_vhdl(model, build_tmp, CFG)
    diff = np.abs(rtl.predict(X).reshape(-1) - model.predict(X, verbose=0).reshape(-1))
    assert diff.max() == 0


@pytest.mark.slow
def test_hls4ml_bit_exact(small_model, build_tmp):
    from etnn.network import to_hls4ml

    model, X = small_model
    hls = to_hls4ml(model, build_tmp)
    diff = np.abs(hls.predict(X).reshape(-1) - model.predict(X, verbose=0).reshape(-1))
    assert diff.max() == 0


def test_quantize_inputs_matches_quantize():
    from etnn.network import quantize_inputs

    rng = np.random.default_rng(2)
    X = np.concatenate([rng.normal(scale=3, size=5000), [8.0, -8.0, 100.0, -100.0, 0.5 / 4096, -0.5 / 4096]]).astype(np.float32)
    q = quantize_inputs(X)
    assert q.dtype == np.float32
    assert np.array_equal(q, (quantize(X, 12, 16) / 4096).astype(np.float32))


def test_input_quantizer_is_fixed_q4_12():
    import keras

    from etnn.network import build_mlp

    model = build_mlp(48, 4, CFG.network.beta0)
    iq = model.layers[1].iq
    assert iq.trainable_weights == []
    x = np.array([[0.0, 1 / 4096, -8.0, 8 - 1 / 4096] + [0.5] * 44], dtype=np.float32)
    assert np.array_equal(keras.ops.convert_to_numpy(iq(x)), x)
    assert keras.ops.convert_to_numpy(iq(np.full((1, 48), 1 / 8192 + 1e-6, dtype=np.float32)))[0, 0] == 1 / 4096


def test_da4ml_compile_retried_once(monkeypatch, small_model, build_tmp):
    """WSL2 wall-clock steps backwards make GHDL see 'obsoleted' units; one recompile re-stamps them."""
    from da4ml.codegen import VHDLModel

    from etnn.network import to_da4ml_vhdl

    calls = []
    original = VHDLModel.compile

    def flaky(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("Compilation failed!!")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(VHDLModel, "compile", flaky)
    model, X = small_model
    rtl = to_da4ml_vhdl(model, build_tmp, CFG)
    assert len(calls) == 2
    assert np.abs(rtl.predict(X).reshape(-1) - model.predict(X, verbose=0).reshape(-1)).max() == 0


def test_training_is_reproducible():
    from etnn.network import train_mlp

    rng = np.random.default_rng(1)
    X = (quantize(rng.normal(size=(2000, 48)), 12, 16) / 4096).astype(np.float32)
    y = X[:, :4].sum(axis=1).astype(np.float32)
    cfg = dataclasses.replace(CFG, network=dataclasses.replace(CFG.network, epochs=2, hidden=4))
    a, b = (train_mlp(X, y, cfg).get_weights() for _ in range(2))
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_tensorflow_single_threaded():
    """Multithreaded CPU kernels made seeded training differ between processes."""
    import os

    import etnn  # noqa: F401

    assert os.environ["TF_NUM_INTRAOP_THREADS"] == os.environ["TF_NUM_INTEROP_THREADS"] == "1"
