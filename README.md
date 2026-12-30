# Motor Claim Risk

How often will a policy have a claim, what will it cost, and does each risk group pay for itself?

Claim frequency, claim cost and pure premium on 678'013 French motor liability policies (freMTPL2).

**The short version**

- The published claim counts are wrong for one part of the data. In the first 9'387 policies of the file **every** policy has a claim, but almost none of these claims has an amount. With repaired counts, predicted and actual cost agree (ratio 1.00). An earlier version of this project predicted 1.59 times the actual cost, mostly for this reason.
- LightGBM explains **6.5%** of the deviance in claim frequency, a neural network on top of a GLM 5.3%, a spline GLM 4.9% and a linear GLM 4.1%. Claims are mostly chance, so small numbers are normal.
- The features hardly say how expensive a claim gets (below 1% explained). Four standard amounts make up 41% of all claims, and 1% of the claims carry 38% of the cost.
- 31 of 32 risk groups lie within the interval of their actual cost. The exception matters: the premium for drivers up to 21 years is too low.

![Pipeline. The labels are repaired first. Then follow claim frequency and claim severity, and both together give the pure premium.](reports/diagrams/claims-process-pipeline.png)

Editable source: [`claims-process-pipeline.drawio`](reports/diagrams/claims-process-pipeline.drawio)

---

## Question

An insurer needs the expected claim cost of a policy per year, the **pure premium**. It is the product of claim frequency and average claim cost. The hard part is to know whether each group of customers pays for its own risk.

## Approach

### Repair the labels first

The data has two tables: policies with a claim count, and claims with an amount. They do not agree. 9'116 policies have a count but no amount, and nearly all of them are in one block at the start of the file.

![Share of policies with a claim along the file. The published count is 100% for the first 9'387 policies, the claims with an amount stay at about 4%.](reports/figures/01_block.png)

The project counts only claims with an amount and removes the block, because it was evidently selected by its claims. 668'626 policies and 26'137 claims remain.

### Models

| Part | Method |
|---|---|
| Frequency | Poisson models for claims per year, weighted by exposure: linear GLM, spline GLM, LightGBM, and a neural network that starts from the GLM (CANN) |
| Severity | Probability of a standard amount, Gamma GLM for ordinary claims, large claims above 20'000 spread evenly |
| Large claims | Generalised Pareto tail |
| Upper limits | Conformal prediction with [`pyconformal`](https://github.com/valeman/pyconformal) |

Five folds, and policies with identical features stay in the same fold. Exposure is a weight and never a feature, because nobody knows it when a policy is priced.

## Results

### How often

| Model | Deviance explained | 95% interval | Gini |
|---|---|---|---|
| **LightGBM** | **6.5%** | 6.2% to 6.7% | 0.330 |
| Neural network on GLM | 5.3% | 5.1% to 5.6% | 0.310 |
| Spline GLM | 4.9% | 4.6% to 5.1% | 0.298 |
| Linear GLM | 4.1% | 3.9% to 4.3% | 0.273 |

- **Calibration is not the problem.** Miscalibration is at most 0.0007, discrimination is 0.020 to 0.031. An extra recalibration step gains nothing.
- The earlier headline, an expected calibration error of 0.0005, was no achievement. A constant prediction scores as well, because all rates fall into one bin.

![Predicted and actual claims per year for ten groups. Both the spline GLM and LightGBM lie on the diagonal.](reports/figures/02_calibration.png)

### How expensive

- The median claim costs 1'172, the mean 2'267.
- A constant median has a smaller absolute error than the mean, but it covers only 52% of the total cost. For a premium, the mean counts.
- Claims above 20'000 are 0.8% of all claims and 29% of the cost. The tail is so heavy that the average cost of a large claim can hardly be estimated.

![Left: distribution of claim amounts with a peak at four standard amounts. Right: 1% of the claims carry 38% of the cost.](reports/figures/03_severity.png)

| Upper limit for a claim | Target | Share of new claims below it | Weakest age group |
|---|---|---|---|
| Quantile model | 99% | 98.7% | 98.3% |
| **Conformal** | 99% | 99.0% | 98.9% |
| One constant for all | 99% | 99.0% | 98.5% |

The conformal limit repairs the quantile model. It is hardly better than one constant for all, which again shows how little the features say about the cost.

### Pure premium

![Predicted and actual cost for ten groups of policies, with wide intervals in the highest group.](reports/figures/04_premium_lift.png)

- Predicted and actual cost of the portfolio agree (ratio 1.00). The average is 168 EUR per year.
- With claims capped at 20'000, the Gini index is 0.361. Frequency alone reaches 0.359, so nearly all of the separation comes from **how often** and not from how expensive.
- For drivers from 18 to 21 years, the model expects 362 EUR and the actual cost is 433 EUR (381 to 488).

### Demo

![Demo app. Sliders describe a policy, and the page shows claims per year, average claim cost, pure premium and the position in the portfolio.](reports/figures/demo.png)

## Limits

- **There is no policy date.** Along the file, claims per year fall. A model trained on the first part predicts 12% to 26% too many claims for the rest, also after the repair. The reason is unknown.
- The removed block may contain real claims. Without amounts they cannot be used.
- **Pure premium is not a price.** Costs, margin, safety loading, competition and rules about permitted features are missing.
- Bonus-malus reflects past claims, so it partly repeats what earlier pricing already knew.
- The upper limits hold on average over all claims and not for every group. `pyconformal` is a young package, so its version is pinned.
- An earlier version had a fraud model and claim routing. The data contains neither fraud labels nor process steps, so both are removed.

---

## How to run

Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). The data is downloaded once from OpenML.

```bash
uv sync --all-groups --all-extras
uv run pytest
uv run python -m claims.run_challenger    # optional neural network, about 15 minutes
uv run jupyter lab                        # notebooks 01 to 04, in this order
uv run streamlit run streamlit_app.py     # demo: premium of a single policy
```

| Notebook | Content |
|---|---|
| `01_data_repair` | The block, claim counts against amounts, effect on later policies |
| `02_frequency` | Four models, calibration, deviance decomposition |
| `03_severity` | Standard amounts, large claims, upper limits |
| `04_pure_premium` | Lift, risk groups, limits |

## References

- Noll, Salzmann, Wüthrich (2020). Case study: French motor third-party liability claims. *SSRN* 3164764.
- Schelldorfer, Wüthrich (2019). Nesting classical actuarial models into neural networks. *SSRN* 3320525.
- Wüthrich, Merz (2023). *Statistical Foundations of Actuarial Learning and its Applications*. Springer.
- Wüthrich, Ziegel (2024). Isotonic recalibration under a low signal-to-noise ratio. *Scandinavian Actuarial Journal*.
- Romano, Patterson, Candès (2019). Conformalized quantile regression. *NeurIPS*.

## License

This project is licensed under a custom Personal Use License.

**You are free to:**
- Use the code for personal or educational purposes
- Publish your own fork or modified version on GitHub with attribution

**You are not allowed to:**
- Use this code or its derivatives for commercial purposes
- Resell or redistribute the code as your own product
- Remove or change the license or attribution

For any use beyond personal or educational purposes, please contact the author for written permission.
