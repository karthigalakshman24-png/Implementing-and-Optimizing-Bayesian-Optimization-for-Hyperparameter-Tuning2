
# Bayesian Optimization Project - Complete Solution

This project implements a from-scratch Gaussian Process surrogate and Expected Improvement acquisition function to perform Bayesian Optimization (BO) for hyperparameter tuning of a RandomForest classifier. A Random Search baseline is included for comparison.

**Contents**
- `bo.py` - GP, EI, BO loop, and random search baseline implementation (pure numpy + scipy + sklearn).
- `run_bo.py` - Example script that runs BO on `sample_data.csv`, saves results and plots in `outputs/`.
- `sample_data.csv` - synthetic classification dataset used in examples.
- `outputs/` - created when you run `run_bo.py`; contains `bo_history.json`, `rs_history.json`, `best_so_far.png`, and `scores_comparison.csv`.
- `report.md` - analysis and explanation.
- `screenshot_project.png` - original project screenshot provided by user.

**How to run**
```bash
pip install -r requirements.txt
python run_bo.py
```
