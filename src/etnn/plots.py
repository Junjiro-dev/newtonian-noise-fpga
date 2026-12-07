"""Figures for the results directory."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_asd(f: np.ndarray, curves: dict[str, np.ndarray], title: str, path: Path) -> None:
    """Log-log ASD of the NN and of each filter residual."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, a in curves.items():
        ax.loglog(f[1:], a[1:], label=label)
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("ASD [normalised / sqrt(Hz)]")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_residual_hist(residuals: dict[str, list[float]], path: Path) -> None:
    """Histogram of per-segment rms(residual) / rms(NN) for each filter."""
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, max(max(r) for r in residuals.values()) * 1.05, 20)
    for label, r in residuals.items():
        ax.hist(r, bins=bins, alpha=0.6, label=label)
    ax.set_xlabel("rms(residual) / rms(NN) per segment")
    ax.set_ylabel("segments")
    ax.set_title("transient")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


SYNTH_CELLS = ("LUT4", "TRELLIS_FF", "DP16KD", "MULT18X18D")
FILTERS = (("Wiener", "wiener_fixed", "wiener_fir"), ("MLP", "mlp", "nn"))


def parse_synth(text: str) -> dict[str, dict]:
    """Rows of results/synth.txt: cell counts and Fmax, or {'status': ...} for a failed run."""
    rows = {}
    lines = text.splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("core"))
    for line in lines[header + 1 :]:
        if not line.strip():
            continue
        core, rest = line.split(maxsplit=1)
        parts = rest.split(maxsplit=len(SYNTH_CELLS))
        if all(p.isdigit() for p in parts[: len(SYNTH_CELLS)]) and len(parts) > len(SYNTH_CELLS):
            rows[core] = {c: int(p) for c, p in zip(SYNTH_CELLS, parts)} | {"Fmax": parts[-1].strip()}
        else:
            rows[core] = {"status": rest.strip()}
    return rows


def summary_table(metrics: dict, synth: dict[str, dict], latency: dict[str, int]) -> str:
    """Markdown table: cancellation (suppression factor) against hardware cost per filter."""
    out = [
        "| Filter (core) | Stationary supp. | Transient supp. | LUT4 | FF | DSP | BRAM | Fmax | Latency [cycles] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, key, core in FILTERS:
        s = synth.get(core, {"status": "not run"})
        hw = (
            f"{s['LUT4']} | {s['TRELLIS_FF']} | {s['MULT18X18D']} | {s['DP16KD']} | {s['Fmax']}"
            if "status" not in s
            else f"{s['status']} | | | |"
        )
        m = metrics[key]
        out.append(
            f"| {name} ({core}) | {m['stationary']['suppression']:.2f} | {m['transient']['suppression']:.2f} | {hw} | {latency[core]} |"
        )
    return "\n".join(out) + "\n"
