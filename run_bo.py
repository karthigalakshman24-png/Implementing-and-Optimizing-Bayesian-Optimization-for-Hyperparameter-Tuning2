"""
run_bo.py
Runs the BO loop from bo.py on the provided sample_data.csv and saves results + plots.
"""
import numpy as np, pandas as pd, os, json
from bo import bo_loop, random_search_baseline, sample_from_bounds
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

DATA_CSV = "sample_data.csv"
out_dir = "outputs"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(DATA_CSV)
X = df.drop("target", axis=1).values
y = df["target"].values

# Define hyperparameter bounds
bounds = {
    "n_estimators": (10, 200, "int"),
    "max_depth": (2, 20, "maybe_int"),  # allow None occasionally
    "min_samples_split": (2, 20, "int")
}

# Run BO and Random Search baseline
bo_history = bo_loop(X, y, bounds, init_points=4, n_iter=10, xi=0.01)
rs_history = random_search_baseline(X, y, bounds, n_iter=14)

# Save histories
with open(os.path.join(out_dir, "bo_history.json"), "w") as f:
    json.dump(bo_history, f, indent=2)
with open(os.path.join(out_dir, "rs_history.json"), "w") as f:
    json.dump(rs_history, f, indent=2)

# Plot comparison of best-so-far
def cumulative_best(scores):
    import numpy as np
    best = []
    m = -1
    for s in scores:
        if s>m: m=s
        best.append(m)
    return np.array(best)

bo_best = cumulative_best(bo_history["scores"])
rs_best = cumulative_best(rs_history["scores"])

plt.figure(figsize=(6,4))
plt.plot(bo_best, label="BayesOpt (best-so-far)")
plt.plot(rs_best, label="Random Search (best-so-far)")
plt.xlabel("Iteration")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "best_so_far.png"))
plt.close()

# Save raw scores CSV
pd.DataFrame({
    "bo_scores": bo_history["scores"],
    "rs_scores": list(rs_history["scores"])+[None]*(len(bo_history["scores"])-len(rs_history["scores"]))
}).to_csv(os.path.join(out_dir, "scores_comparison.csv"), index=False)

print("Run complete. Outputs saved to", out_dir)
