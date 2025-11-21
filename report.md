
# Report: Implementing and Optimizing Bayesian Optimization for Hyperparameter Tuning

## Project goal
Implement a full Bayesian Optimization pipeline from first principles (Gaussian Process surrogate, Expected Improvement acquisition) and use it to tune hyperparameters of a classification model. Compare performance vs. a Random Search baseline and analyze exploration vs. exploitation behavior.

## Implementation highlights
- **Gaussian Process (GP):** implemented using the closed-form posterior equations with an RBF kernel. Cholesky decomposition is used for numerical stability.
- **Acquisition function:** Expected Improvement (EI) is implemented in closed form using the predictive mean and standard deviation from the GP.
- **BO loop:** We start from several random initial points, fit the surrogate on observed (hyperparameter, score) pairs, then select the next candidate by maximizing EI on a random candidate pool (cheap approximation). New observations update the surrogate sequentially.
- **Baseline:** Random Search of hyperparameter space with the same evaluation budget.

## Dataset and model
- Synthetic 500-sample classification dataset saved in `sample_data.csv` (20 features).
- Model: `RandomForestClassifier` tuned over `n_estimators`, `max_depth`, and `min_samples_split`.

## Results (example)
Run `python run_bo.py` to reproduce. The script saves `outputs/best_so_far.png` which shows best-so-far accuracy progression for BO vs Random Search. It also saves raw histories in JSON and CSV.

## Discussion & further work
- The GP implementation here uses fixed kernel hyperparameters (length-scale, variance). A natural extension is to optimize these via marginal likelihood (type-II ML) or MAP.
- Expected Improvement favors points with high predicted mean and/or high predictive uncertainty; visualizing the acquisition surface helps explain exploration/exploitation trade-offs.
- For larger hyperparameter spaces, use Bayesian Optimization with smarter candidate generation (e.g., CMA-ES on acquisition, gradient-based methods if differentiable) and parallel evaluations.
- Productionizing: persist the surrogate, checkpoint best models, and add early stopping to expensive evaluations.

## Files included
See `README.md` for details.
