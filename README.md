# AI-Driven FPGA PPA Prediction for an INT8 Neural-Network Accelerator

Running synthesis, place and route for every design choice is slow. This project
automates the Vivado flow over a design space, then trains machine-learning
models that predict area, power and timing in milliseconds instead of ~90 seconds.

## What it does
1. Takes the parameterized INT8 MNIST accelerator from Project 1
   (P parallel MAC lanes, accumulator width ACC_W, clock target).
2. Sweeps 5 lane counts x 3 accumulator widths x 3 clock targets = 45
   configurations through Vivado batch mode (synthesis, place, route) on xc7k70t.
3. Collects LUT, FF, BRAM, DSP, power, WNS and critical path per run.
4. Trains Linear, Polynomial-Ridge and Random Forest models (scikit-learn).
5. Uses the best models to choose the fastest design under an area/power budget,
   then verifies the pick with real Vivado.

## Results
Grouped cross-validation (all clock variants of a design held out together):

| Target | Best model | R2 | Mean error |
|---|---|---|---|
| LUT | Random Forest | 0.984 | 4.5% |
| FF | Random Forest | 0.925 | 5.7% |
| Power | Random Forest | 0.947 | 1.1% |
| Critical path | Random Forest | 0.825 | 2.9% |

Check on an unseen design (P=8, ACC_W=26, 7 ns), model vs real Vivado:
LUT 2.8%, FF 6.4%, power 5.4%, critical path 8.7% error.

Design-space findings:
- Lane count dominates area: 265 LUTs (P=1) to ~1800 LUTs (P=16).
- Latency falls from 25,577 to 1,610 cycles per image (about 16x) for about 7x the LUTs.
- Accumulator width has a smaller effect: 22 to 32 bits adds ~13% LUTs.
- Vivado mapped the 8x8 multipliers to LUTs (0 DSP); BRAM stays at 8.5-9 tiles.
- Budget example (LUT <= 1000, power <= 0.115 W): the model picks P=4, ACC_W=22, 6 ns.

## Repository structure
```
rtl/            configurable accelerator (nn_top_gen.v, layer_par.v, ...)
tb/             self-checking testbenches (bit-exact vs Python golden model)
ppa_sweep.py    automated Vivado batch sweep -> ppa/results.csv
ppa_model.py    ML training, evaluation, plots, design selection, --verify
ppa/results.csv all 45 measured results
ppa/plots/      predicted-vs-actual plots
```

## How to reproduce
```
py -3.12 ppa_sweep.py          # ~75 min, resumable
py -3.12 ppa_model.py          # train, evaluate, plot, pick a design
py -3.12 ppa_model.py --verify 8 26 7   # check the model against real Vivado
```
Requires Vivado 2025.2, Python 3.12, pandas, scikit-learn, matplotlib.

## Limitations
- One design family and one FPGA part; the model does not transfer to other designs.
- 45 data points, so the models are reliable inside the swept range and weak outside it.
  Trained on P<=8, a Random Forest predicted P=16 LUTs with 41% error.
- Timing is the hardest to predict (place-and-route is noisy): 8.7% error on the unseen point.
- Power is Vivado's vectorless estimate, so it is useful for comparing designs, not as an absolute value.
- Each configuration was run once; run-to-run variation (~0.1 ns WNS) was not averaged out.

## Possible improvements
More design parameters (layer sizes, quantization bit-width), repeated runs per
configuration, active learning to choose which configurations to run next,
and a second FPGA part.

## Author
Ragupathy S, final-year ECE student
