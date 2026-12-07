from etnn.config import load_config


def test_load_default():
    cfg = load_config("configs/default.toml")
    assert cfg.data.fs == 64.0
    assert cfg.filter.taps == 16
