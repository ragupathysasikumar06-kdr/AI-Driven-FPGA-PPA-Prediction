"""Stage 4/5: train ML models on the Vivado sweep, evaluate honestly, pick a design."""
import os, sys, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(ROOT, "ppa", "results.csv")
PLOTS = os.path.join(ROOT, "ppa", "plots")
os.makedirs(PLOTS, exist_ok=True)

FEATURES = ["P", "ACC_W", "CLK_NS"]
TARGETS = ["LUT", "FF", "POWER_W", "CRIT_NS"]      # CRIT_NS = clock - WNS = real critical path

df = pd.read_csv(CSV)
df = df[df["STATUS"] == "OK"].copy()
df["CRIT_NS"] = df["CLK_NS"] - df["WNS_NS"]
X, n = df[FEATURES], len(df)
print(f"{n} measured configurations\n")

def models():
    return {
        "Linear":        make_pipeline(StandardScaler(), LinearRegression()),
        "Poly2+Ridge":   make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=0.1)),
        "RandomForest":  RandomForestRegressor(n_estimators=300, random_state=0),
    }

# ---- 1. Grouped cross-validation: hold out ALL clock variants of one (P, ACC_W) design ----
# (plain leave-one-out would be too easy: same design at another clock is a near-duplicate)
groups = df["P"].astype(str) + "_" + df["ACC_W"].astype(str)
print("=== Grouped cross-validation (the model never saw ANY clock variant of the held-out design) ===")
loo = {}
rows = []
for tgt in TARGETS:
    y = df[tgt]
    for name, m in models().items():
        pred = cross_val_predict(m, X, y, cv=LeaveOneGroupOut(), groups=groups)
        loo[(tgt, name)] = pred
        mape = np.mean(np.abs(pred - y) / np.abs(y)) * 100
        rows.append((tgt, name, r2_score(y, pred), mean_absolute_error(y, pred), mape))
res = pd.DataFrame(rows, columns=["target", "model", "R2", "MAE", "MAPE_%"])
print(res.round(3).to_string(index=False))
best = res.loc[res.groupby("target")["MAPE_%"].idxmin()]
print("\nBest model per target (lowest error):")
print(best[["target", "model", "R2", "MAPE_%"]].round(3).to_string(index=False))

# ---- 2. Extrapolation test: train on P<=8, predict the unseen P=16 ----
print("\n=== Extrapolation test: train on P<=8, test on P=16 (never seen) ===")
tr, te = df["P"] <= 8, df["P"] == 16
rows = []
for tgt in TARGETS:
    for name, m in models().items():
        m.fit(X[tr], df.loc[tr, tgt])
        p = m.predict(X[te]); y = df.loc[te, tgt]
        rows.append((tgt, name, np.mean(np.abs(p - y) / np.abs(y)) * 100))
ex = pd.DataFrame(rows, columns=["target", "model", "MAPE_%"])
print(ex.pivot(index="target", columns="model", values="MAPE_%").round(1).to_string())

# ---- 3. Predicted vs actual plot (best model per target, grouped-CV predictions) ----
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, tgt in zip(axes, TARGETS):
    mname = best.loc[best.target == tgt, "model"].iloc[0]
    y, p = df[tgt], loo[(tgt, mname)]
    ax.scatter(y, p, s=22, alpha=0.8)
    lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_title(f"{tgt}  ({mname}, R²={r2_score(y, p):.3f})", fontsize=10)
    ax.set_xlabel("actual (Vivado)"); ax.set_ylabel("predicted (ML)")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "pred_vs_actual.png"), dpi=150)
print("\nsaved ppa/plots/pred_vs_actual.png")

# ---- 4. Use the model: pick the fastest design under a LUT / power budget ----
LUT_BUDGET   = float(sys.argv[sys.argv.index("--lut") + 1]) if "--lut" in sys.argv else 1000
POWER_BUDGET = float(sys.argv[sys.argv.index("--power") + 1]) if "--power" in sys.argv else 0.115
final = {}
for tgt in TARGETS:
    mname = best.loc[best.target == tgt, "model"].iloc[0]
    final[tgt] = models()[mname].fit(X, df[tgt])

grid = pd.DataFrame(list(itertools.product([1, 2, 4, 8, 16], range(22, 33), np.arange(6.0, 10.01, 0.5))),
                    columns=FEATURES)       # ACC_W>=22 is the width verified bit-exact; ranges stay inside the sweep
for tgt in TARGETS:
    grid["pred_" + tgt] = final[tgt].predict(grid[FEATURES])
grid["CYCLES"] = (32 // grid["P"]) * 788 + 362
grid["pred_LAT_us"] = grid["CYCLES"] * grid["CLK_NS"] / 1000.0
ok = grid[(grid.pred_LUT <= LUT_BUDGET) & (grid.pred_POWER_W <= POWER_BUDGET) &
          (grid.CLK_NS - grid.pred_CRIT_NS > 0.3)]                      # keep >=0.3 ns predicted slack
print(f"\n=== Design choice: minimise latency with LUT <= {LUT_BUDGET:g}, power <= {POWER_BUDGET} W, slack >= 0.3 ns ===")
print(f"{len(ok)} of {len(grid)} candidate designs satisfy the budget")
if len(ok):
    pick = ok.sort_values(["pred_LAT_us", "pred_LUT"]).iloc[0]
    print(pick[["P", "ACC_W", "CLK_NS", "pred_LUT", "pred_FF", "pred_POWER_W", "pred_CRIT_NS", "CYCLES", "pred_LAT_us"]].round(3).to_string())
    pick.to_frame().T.to_csv(os.path.join(ROOT, "ppa", "pick.csv"), index=False)
    print(f"\nVerify the pick with the real Vivado flow:\n  py -3.12 ppa_model.py --verify {int(pick.P)} {int(pick.ACC_W)} {pick.CLK_NS:g}")

# ---- 5. Closing the loop: run Vivado on the model's pick and compare ----
if "--verify" in sys.argv:
    i = sys.argv.index("--verify")
    p, acc, clk = int(sys.argv[i + 1]), int(sys.argv[i + 2]), float(sys.argv[i + 3])
    import ppa_sweep
    row = ppa_sweep.run_one(p, acc, clk)
    ppa_sweep.append(row)
    q = pd.DataFrame([{"P": p, "ACC_W": acc, "CLK_NS": clk}])
    print("\n=== Prediction vs real Vivado result ===")
    for tgt, act in [("LUT", row["LUT"]), ("FF", row["FF"]), ("POWER_W", row["POWER_W"]),
                     ("CRIT_NS", clk - row["WNS_NS"])]:
        pr = float(final[tgt].predict(q)[0])
        print(f"{tgt:8s} predicted {pr:9.3f}   actual {act:9.3f}   error {abs(pr-act)/abs(act)*100:5.1f} %")