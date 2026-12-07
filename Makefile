# Toolchain pins:
#   OSS CAD Suite 2026-11-09 (GHDL, Yosys + ghdl plugin, nextpnr-ecp5, Verilator)
#   cocotb 2.1.0 (dev dependency in pyproject.toml)

OSS_CAD_SUITE_TAG := 2026-11-09
OSS_CAD_SUITE ?= $(HOME)/.local/oss-cad-suite
export PATH := $(OSS_CAD_SUITE)/bin:$(PATH)

CONFIG ?= configs/default.toml
MEMCAP := bash scripts/memcap.sh
IMAGE ?= etnn-toolchain
CMD ?= bash

.PHONY: all check-toolchain test data fit train convert report sim synth docker-build docker-run

all: test data fit train convert sim synth report

check-toolchain:
	bash scripts/check_toolchain.sh

test:
	uv run pytest tests

data:
	uv run python -m etnn.pipeline data --config $(CONFIG)

fit:
	uv run python -m etnn.pipeline fit --config $(CONFIG)

train:
	for s in stationary transient; do $(MEMCAP) uv run python -m etnn.pipeline train --scenario $$s --config $(CONFIG) || exit 1; done

convert:
	$(MEMCAP) uv run python -m etnn.pipeline convert --config $(CONFIG)

report:
	uv run python -m etnn.pipeline report --config $(CONFIG)

sim:
	uv run python tb/runner.py random test_random_stream test_reset_mid_stream test_back_to_back_frames
	uv run python tb/runner.py trained test_trained_stream
	uv run python tb/runner.py max test_saturation

docker-build:
	docker build --build-arg OSS_CAD_SUITE_TAG=$(OSS_CAD_SUITE_TAG) -t $(IMAGE) .

docker-run:
	docker run --rm -i $$([ -t 0 ] && echo -t) --memory=1500m --memory-swap=1500m --user $$(id -u):$$(id -g) -v $(CURDIR):/work $(IMAGE) bash -c "$(CMD)"

synth:
	bash scripts/synth.sh
