from pathlib import Path

from etnn.plots import parse_synth, summary_table


def test_parse_synth():
    rows = parse_synth(Path("tests/fixtures/synth.txt").read_text())
    assert rows["wiener_fir"] == {"LUT4": 98, "TRELLIS_FF": 148, "DP16KD": 2, "MULT18X18D": 1, "Fmax": "59.69 MHz"}
    assert rows["nn"]["LUT4"] == 7700
    assert rows["nn"]["Fmax"] == "78.90 MHz"


def test_parse_synth_failed_row():
    text = "core LUT4 TRELLIS_FF DP16KD MULT18X18D  Fmax\nnn           yosys exceeded memory cap\n"
    assert parse_synth(text) == {"nn": {"status": "yosys exceeded memory cap"}}


def test_summary_table_has_both_filters():
    metrics = {
        "wiener_fixed": {"stationary": {"suppression": 1.2}, "transient": {"suppression": 1.4}},
        "mlp": {"stationary": {"suppression": 1.1}, "transient": {"suppression": 1.5}},
    }
    synth = parse_synth(Path("tests/fixtures/synth.txt").read_text())
    table = summary_table(metrics, synth, {"wiener_fir": 387, "nn": 13})
    assert "| Wiener (wiener_fir) | 1.20 | 1.40 | 98 | 148 | 1 | 2 | 59.69 MHz | 387 |" in table
    assert "| MLP (nn) | 1.10 | 1.50 | 7700 | 18481 | 0 | 0 | 78.90 MHz | 13 |" in table
