# Newtonian-noise cancellation on a simulated FPGA

Seismic waves in the rock around an underground gravitational-wave detector move mass, and
the resulting gravity fluctuations pull directly on the test masses. This Newtonian noise
(NN) cannot be shielded; it has to be predicted from a seismometer array and subtracted.
For the Einstein Telescope (ET) the subtraction must run in real time, which makes an FPGA
a natural target.

This project shows that workflow in miniature: simulate an underground seismometer array
and the NN at one test mass, cancel the NN with a multichannel Wiener filter (the standard
baseline) and with a small quantization-aware neural network, and carry both filters to
FPGA RTL that is checked bit-exactly in simulation and synthesized with open-source tools.

## Relation to NNNN

The simulation setup follows NNNN (Kelleter et al., arXiv:2606.19907), which showed with
a toy body-wave simulation that CNN/GNN filters can beat the Wiener filter by factors of
15-80, but did not address hardware. Reproduced here: the infinite-medium body-wave toy,
the 8-sensor cube of 400 m around the mirror, the parameter ranges of their Table 1, SNR
15, and the stationary and transient (wave-packet) scenarios. New here: a network small
enough for an FPGA, fixed-point golden models, a hand-written VHDL Wiener core, da4ml and
hls4ml conversion of the network, and ECP5 resource and timing numbers.

## Pipeline

```
configs/default.toml
  -> simulator (src/etnn/simulate.py): plane P/S waves, 8 x 3-axis sensors, NN at mirror
    -> windows: 16 taps x 24 channels, Q4.12 (index = tap * 24 + ch, tap 0 = newest)
      -> Wiener filter: float fit -> 18-bit coefficients -> golden model (src/etnn/wiener.py)
           -> rtl/wiener_fir.vhd, cocotb + GHDL (tb/)       -> bit-exact vs golden model
      -> HGQ2 MLP 384 -> 8 (ReLU) -> 1 (src/etnn/network.py)
           -> da4ml VHDL (Verilator emulation), hls4ml C++  -> bit-exact vs Keras
        -> Yosys synth_ecp5 + nextpnr-ecp5 (LFE5U-85F)      -> LUT/FF/DSP/BRAM/Fmax
```

## Run

Python runs locally with [uv](https://docs.astral.sh/uv/); HDL tools come from OSS CAD
Suite 2026-11-09 under `~/.local/oss-cad-suite` (or set `OSS_CAD_SUITE`), checked by
`make check-toolchain`. The same pins are in the Docker image:

```sh
make all                                     # locally
make docker-build && make docker-run CMD="make all"
```

| Target | What it does | Time |
|---|---|---|
| `make test` | pytest, 32 Python tests (incl. da4ml/hls4ml bit-exact on a small model) | about 1 min |
| `make data` | simulate both scenarios, write windows to `build/data/` | about 2 min |
| `make fit` | Wiener fit, float and fixed-point metrics, VHDL coefficient package | under 1 min |
| `make train` | train the HGQ2 MLP per scenario | about 5 min |
| `make convert` | da4ml VHDL + hls4ml C++, bit-exact check on the transient test set | about 2 min |
| `make sim` | cocotb on `wiener_fir` with trained, random and saturating coefficients | about 1 min |
| `make synth` | Yosys + nextpnr for both cores, `results/synth.txt` | 7-15 min |
| `make report` | figures and `results/summary.md` | seconds |

A full `make all` takes 20-25 minutes on a laptop CPU, locally or in Docker, and gives
identical metrics and synthesis numbers in both.

The development machine gives WSL2 2.9 GB of RAM, so every Yosys, nextpnr and da4ml run,
and each training run, goes through `scripts/memcap.sh` (cgroup cap 1500 MB; in Docker,
`docker run --memory=1500m`). `results/` is not tracked; snapshots are in `docs/results/`.

## Physics model

- Infinite homogeneous rock: rho0 = 3000 kg/m^3, c_P = 6000 m/s, c_S = 4000 m/s; no free
  surface, reflections or mode conversion.
- Plane P and S waves, f0 uniform in 1-10 Hz, directions with cos(theta) uniform in [0, 1)
  (NNNN Table 1), 20 % P. S polarization uniform in the transverse plane.
- Stationary scenario: 10 continuous plane waves per 64 s segment. Transient scenario:
  Gaussian packets (Poisson, 0.5 per second, bandwidth 0.5-2 Hz). 40 train and 10 test
  segments each, sampled at 64 Hz; independent seeds for train and test.
- 8 three-axis sensors on the corners of a 400 m cube, mirror at the centre; white
  self-noise per channel at SNR 15.
- NN along the arm (x) at a test mass in a small spherical cavern (Harms, Living Rev.
  Relativ. 22, 6 (2019), Sec. 3.3; NNNN Sec. 2, Eqs. 3-4):

  a_x = (4 pi / 3) G rho0 (2 xi_P,x - xi_S,x)

  i.e. the bulk P-wave term +4 pi G rho0 xi_P,x plus the cavern-wall term
  -(4 pi / 3) G rho0 (xi_P,x + xi_S,x). Tested in `tests/test_physics.py`.

## Filters and hardware

Both filters see the same input: 16 samples x 24 channels, normalised and quantized to
Q4.12 (signed 16 bit), predicting the NN at the newest sample (causal, no extra delay).

- **Wiener** (`src/etnn/wiener.py`): ridge-regularised Wiener-Hopf solution on the training
  windows, coefficients quantized to signed 18 bit with the largest exponent that fits.
  The fixed-point golden model sums exact integer products, rounds half-up and saturates
  to 16 bit.
- **Wiener core** (`rtl/wiener_fir.vhd`, hand-written): frames arrive as 24 words with
  valid/ready; the history is one block RAM (slot * 32 + ch, 16 slots); after each frame one
  18x18 multiplier walks all 384 coefficients from a ROM in a two-stage pipeline (RAM read,
  multiply-accumulate into 48 bits), then rounds, shifts and saturates. Latency 387 cycles
  (6.5 us at the 59.7 MHz post-route Fmax, against a 15.6 ms sample period). The cocotb
  tests compare every output with the golden model: random streams with idle gaps, 200
  frames of real data with trained coefficients, saturation, reset while the MAC is busy,
  and back-to-back frames that respect `in_ready`.
- **Network** (`src/etnn/network.py`): HGQ2 MLP 384 -> 8 (ReLU) -> 1 with trainable
  per-weight bit widths (EBOP regularisation, beta0 = 1e-5). The input quantizer is fixed
  to Q4.12, the same word the Wiener core takes. da4ml turns it into a fully parallel
  pipelined VHDL core (14 cycles); hls4ml writes a Vitis HLS project whose C simulation is
  compiled with g++ (no Vivado needed). Both match Keras exactly on all 40 810 test rows.
- The network core takes its whole 384-sample window in parallel; the delay line that
  would feed it is assumed upstream. The Wiener core's history RAM is the natural shared
  front end: it already holds the last 16 frames.

## Results

ASD of the NN and the residuals on the test set:

![Stationary](docs/results/asd_stationary.png)
![Transient](docs/results/asd_transient.png)

Per-segment residual rms(residual) / rms(NN) for the transient scenario:

![Transient residuals](docs/results/residuals_transient.png)

Cancellation against hardware cost (suppression = sqrt of the band-averaged PSD ratio,
1-10 Hz; ECP5 LFE5U-85F, nextpnr post-route Fmax, network place-and-route out of context).
The Wiener ROM holds the stationary-scenario coefficients and the network core is the
transient-scenario model; both scenarios use the same architecture:

| Filter (core) | Stationary supp. | Transient supp. | LUT4 | FF | DSP | BRAM | Fmax | Latency [cycles] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wiener (wiener_fir) | 1.18 | 1.36 | 98 | 148 | 1 | 2 | 59.69 MHz | 387 |
| MLP (nn) | 1.17 | 1.52 | 8386 | 18242 | 0 | 0 | 95.85 MHz | 14 |

## Findings

- Neither filter cancels much in this setup: suppression factors are 1.2-1.5. The simulator
  is not at fault: in an early configuration (20 m cube, no sensor noise, all directions,
  c_S = 3464 m/s, 2-20 Hz) P-only fields are cancelled by a factor of about 600 and S-only
  fields by about 200; with the 20/80 P/S mix the factor drops to about 1.2. The NN weights
  P and S displacements with opposite signs (+8/3 and -4/3), and a causal 16-tap linear
  filter on 8 corner sensors cannot tell them apart for random directions; the 400 m cube is
  also coarse at the top of the band (S wavelength 400 m at 10 Hz). A centred (non-causal)
  window, more training data or stronger ridge did not change this.
- NNNN reports Wiener factors of 10-16 on its stationary set but below 2 on single plane
  waves and wave packets. Their Wiener filter sees whole 2 s events and its exact window is
  not stated, so the stationary gap is not resolved here.
- The small MLP ties the Wiener filter on stationary waves and is better on
  transients (1.52 vs 1.36). Most of NNNN's 15-80x network advantage does not survive at
  this size: 8 hidden units are far from their CNNs and GNNs.
- In hardware the Wiener core is tiny (about 100 LUTs, 1 DSP, 2 block RAMs for the history
  and the coefficient ROM) and needs 411 cycles per frame (24 to load, 387 to compute); the
  network costs about 85x the LUTs and 120x the flip-flops for 14-cycle latency. At a 64 Hz
  sample rate both are far below the throughput limit, so cost, not speed, decides.

## Limitations

- Toy infinite medium: no free surface, tunnels, dispersion or mode conversion; one mirror,
  one axis; white sensor noise.
- Causal filter, 16 taps (0.25 s), 8 sensors; no array optimisation.
- Transient residuals are per 64 s segment (about 32 packets each), not per event as in NNNN.
- ECP5 is not the likely production FPGA; Fmax is nextpnr's estimate, no board.
- Training is seeded (`data.seed`) and single-threaded, so it repeats exactly (multithreaded
  TensorFlow CPU kernels did not). Another seed changes the learned bit widths and with them
  the network core: LUTs, Fmax and nextpnr routing time (3 to 80 minutes in our runs).


## Future work

A CNN or streaming TCN within the memory budget, an adaptive (LMS) Wiener filter, array
geometry optimisation for body waves (Schillings and Erdmann, arXiv:2606.21110), separate
P/S inputs (e.g. from divergence and curl estimates of a denser array), and Vivado/Vitis
synthesis of the hls4ml project.

## References

- J. Kelleter et al., NNNN: Neural Networks for Newtonian Noise Mitigation at the Einstein
  Telescope, arXiv:2606.19907 (2026).
- P. Schillings, M. Erdmann, Optimization and robustness of cost-efficient seismic arrays
  for Newtonian noise cancellation at the Einstein Telescope, arXiv:2606.21110.
- J. Harms, Terrestrial gravity fluctuations, Living Rev. Relativ. 22, 6 (2019).
