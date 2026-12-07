"""Command-line pipeline: data | fit | train | convert | report."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from etnn.config import Config, load_config
from etnn.fixed import quantize
from etnn.metrics import asd, segment_residuals, suppression
from etnn.network import quantize_inputs, to_da4ml_vhdl, to_hls4ml, train_mlp
from etnn.plots import parse_synth, plot_asd, plot_residual_hist, summary_table
from etnn.simulate import simulate
from etnn.wiener import fit_wiener, quantize_coefficients, wiener_fixed, write_vhdl_package
from etnn.windows import fit_scales, make_windows

DATA = Path("build/data")
RESULTS = Path("results")
GEN = Path("build/gen")
PREDS = Path("build/preds")
MODELS = Path("build/models")
SCENARIOS = ("stationary", "transient")
SPLITS = ("train", "test")


def data(cfg: Config) -> None:
    """Simulate both scenarios and write windows, normalised streams and scales."""
    DATA.mkdir(parents=True, exist_ok=True)
    scales = {}
    for i, scenario in enumerate(SCENARIOS):
        segs = {
            split: simulate(cfg, scenario, n, cfg.data.seed + 2 * i + j)
            for j, (split, n) in enumerate(zip(SPLITS, (cfg.data.n_train, cfg.data.n_test)))
        }
        sc = fit_scales(segs["train"])
        scales[scenario] = asdict(sc)
        for split, ss in segs.items():
            X, y = make_windows(ss, sc, cfg.filter.taps)
            sensors = np.stack([s.sensors / sc.x for s in ss]).astype(np.float32)
            nn = np.stack([s.nn / sc.y for s in ss]).astype(np.float32)
            np.savez(DATA / f"{scenario}_{split}.npz", X=X, y=y, sensors=sensors, nn=nn)
    (DATA / "scales.json").write_text(json.dumps(scales, indent=2))


def load(scenario: str, split: str) -> dict[str, np.ndarray]:
    """Load one data file into memory."""
    with np.load(DATA / f"{scenario}_{split}.npz") as f:
        return dict(f)


def evaluate(y: np.ndarray, pred: np.ndarray, n_segments: int, cfg: Config) -> dict:
    """Suppression and per-segment residuals of a prediction on the test set."""
    nn, res = y.reshape(n_segments, -1), (y - pred).reshape(n_segments, -1)
    band = (cfg.data.f_min, cfg.data.f_max)
    return {
        "suppression": suppression(nn, res, cfg.data.fs, band),
        "segment_residuals": segment_residuals(nn, res).tolist(),
    }


def fixed_predict(sensors: np.ndarray, coef: np.ndarray, coef_frac: int, taps: int) -> np.ndarray:
    """Dequantised fixed-point Wiener output on normalised sensor streams (n_seg, T, 24)."""
    return np.concatenate([wiener_fixed(quantize(s, 12, 16), coef, coef_frac, taps) for s in sensors]) / 4096


def write_coefficients(coef: np.ndarray, coef_frac: int, taps: int) -> None:
    """VHDL package and JSON for the RTL core and its testbench."""
    GEN.mkdir(parents=True, exist_ok=True)
    write_vhdl_package(coef, coef_frac, taps, GEN / "wiener_coeffs_pkg.vhd")
    (GEN / "wiener_coeffs.json").write_text(json.dumps({"coef": coef.tolist(), "coef_frac": coef_frac, "taps": taps}))


def update_metrics(new: dict) -> None:
    """Merge top-level entries into results/metrics.json."""
    path = RESULTS / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    metrics.update(new)
    path.write_text(json.dumps(metrics, indent=2))


def fit(cfg: Config) -> None:
    """Fit the Wiener filter per scenario; write float and fixed-point metrics, predictions, coefficients."""
    RESULTS.mkdir(exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    metrics = {"wiener_float": {}, "wiener_fixed": {}}
    for scenario in SCENARIOS:
        train, test = load(scenario, "train"), load(scenario, "test")
        w = fit_wiener(train["X"], train["y"], cfg.filter.ridge)
        del train
        n_seg = len(test["nn"])
        pred = test["X"] @ w
        metrics["wiener_float"][scenario] = evaluate(test["y"], pred, n_seg, cfg)
        coef, coef_frac = quantize_coefficients(w)
        pred_fixed = fixed_predict(test["sensors"], coef, coef_frac, cfg.filter.taps)
        metrics["wiener_fixed"][scenario] = evaluate(test["y"], pred_fixed, n_seg, cfg)
        np.save(PREDS / f"{scenario}_wiener.npy", pred_fixed)
        if scenario == "stationary":
            write_coefficients(coef, coef_frac, cfg.filter.taps)
    update_metrics(metrics)


def train(cfg: Config, scenario: str) -> None:
    """Train the HGQ2 MLP for one scenario on Q4.12 inputs; write model, predictions and metrics."""
    MODELS.mkdir(parents=True, exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    tr = load(scenario, "train")
    X = quantize_inputs(tr.pop("X"))
    model = train_mlp(X, tr["y"], cfg)
    del tr, X
    model.save(MODELS / f"mlp_{scenario}.keras")
    test = load(scenario, "test")
    pred = model.predict(quantize_inputs(test["X"]), batch_size=4096, verbose=0).reshape(-1)
    np.save(PREDS / f"{scenario}_mlp.npy", pred)
    path = RESULTS / "metrics.json"
    mlp = json.loads(path.read_text()).get("mlp", {}) if path.exists() else {}
    mlp[scenario] = evaluate(test["y"], pred, len(test["nn"]), cfg)
    update_metrics({"mlp": mlp})


def convert(cfg: Config) -> None:
    """Convert the transient-scenario MLP to da4ml VHDL and hls4ml C++, check both bit-exact on its test set."""
    import keras

    model = keras.models.load_model(MODELS / "mlp_transient.keras")
    X = quantize_inputs(load("transient", "test")["X"])
    ref = model.predict(X, batch_size=4096, verbose=0).reshape(-1)
    rtl = to_da4ml_vhdl(model, Path("build/nn"), cfg)
    hls = to_hls4ml(model, Path("build/nn_hls"))
    update_metrics({"bit_exact": {
        "da4ml": float(np.abs(rtl.predict(X).reshape(-1) - ref).max()),
        "hls4ml": float(np.abs(hls.predict(X).reshape(-1) - ref).max()),
        "rows": len(X),
    }})


def report(cfg: Config) -> None:
    """ASD figures (NN and each available residual) and the transient per-segment residual histogram."""
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    for scenario in SCENARIOS:
        y = load(scenario, "test")["y"]
        n_seg = cfg.data.n_test
        f, a_nn = asd(y.reshape(n_seg, -1), cfg.data.fs)
        curves = {"NN": a_nn}
        for name in ("wiener", "mlp"):
            path = PREDS / f"{scenario}_{name}.npy"
            if path.exists():
                curves[f"{name} residual"] = asd((y - np.load(path)).reshape(n_seg, -1), cfg.data.fs)[1]
        plot_asd(f, curves, scenario, RESULTS / f"asd_{scenario}.png")
    hist = {k: metrics[k]["transient"]["segment_residuals"] for k in ("wiener_fixed", "mlp") if k in metrics}
    plot_residual_hist(hist, RESULTS / "residuals_transient.png")
    if (RESULTS / "synth.txt").exists():
        latency = {
            "wiener_fir": cfg.filter.taps * 24 + 3,  # one MAC per coefficient + 3 pipeline cycles (cocotb: 387)
            "nn": json.loads(Path("build/nn/metadata.json").read_text())["latency"],
        }
        synth = parse_synth((RESULTS / "synth.txt").read_text())
        (RESULTS / "summary.md").write_text(summary_table(metrics, synth, latency))


COMMANDS = {"data": data, "fit": fit, "train": train, "convert": convert, "report": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--scenario", choices=SCENARIOS, help="train only: scenario to train")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "train":
        train(cfg, args.scenario)
    else:
        COMMANDS[args.command](cfg)


if __name__ == "__main__":
    main()
