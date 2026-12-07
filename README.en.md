<img src="assets/banner.webp" width="100%" alt="Investigacion_Operativa banner"/>

<p align="center"><a href="README.md">Español</a> · <b>English</b></p>

# 🚀 Operations Research: from Simplex to Machine Learning

Teaching material for the **CONIPE 2025 – Data Science Literacy** course. It tells the story of how
Operations Research evolved, from the Simplex method (1947) to Machine Learning, using a case of
vessel allocation in a fishing fleet.

The central idea of the material:

> **Optimising and predicting answer different questions.**
> Simplex (linear programming, LP) **decides**: given certain coefficients and resources, how many vessels
> of each type should be sent out? Machine Learning (ML) **predicts**: given certain conditions, how much will
> be caught? ML contributes to the decision when it estimates uncertain parameters that then feed the optimisation.

## ⚠️ The data are synthetic

No data come from a real fishery. All of them are generated with known formulas plus random noise:

- **`nucleo_io.py`** (comparative analysis and Streamlit app): the yield of each vessel type
  (50, 120 and 200 kg per trip in calm weather) is multiplied by temperature, moon phase, month and
  wind factors. Wind penalises small vessels more than large ones. A fleet's catch is
  `Σ barcos_i · rendimiento_i(clima) · (1 + ε)`, with ε normal with a 10 % standard deviation. Salinity, wave
  height and market variables have no influence, on purpose.
- **`simplex_ml_optimizacion_pesquera.py`** and **`ml_prediccion_rutas_optimas.py`** generate their own data
  with formulas described in each script.

Consequence: a high R² only shows that a model recovers the generating formula, not that it works with
real data. That is why the analysis also shows the **ceiling** (the R² of the true formula without noise).

## 📁 Structure

```
Investigacion_Operativa/
├── nucleo_io.py                          # Synthetic world, LP (HiGHS) and shared metrics
├── analisis_comparativo_io.py            # Main analysis: decide, predict, predict-then-optimise
│   ├── reporte_ejecutivo_analisis_io.html    # → report (generated)
│   ├── analisis_comparativo_io_completo.html # → interactive charts (generated)
│   └── resultados_analisis_io.json           # → all the figures in the report (generated)
├── app_streamlit_io.py                   # Interactive application
├── simplex_ml_optimizacion_pesquera.py   # The "Don Carlos" problem: LP with shadow prices + ML with baselines
├── ml_prediccion_rutas_optimas.py        # ML models for routes (prediction)
├── animacion_evolucion_simplex_ml.py     # GIF of the historical evolution
├── storytelling_evolucion_io.md          # Teaching narrative (fictional characters)
├── presentacion_storytelling_io.py       # Generates presentacion_interactiva_io.html
├── tests/                                # Tests (pytest): LP, metrics and Streamlit app
├── .github/workflows/tests.yml           # CI: tests and scripts with minimum and latest versions
├── GUIA_STREAMLIT.md · GUIA_INSTALACION.md · PROMPT_VIDEO_STREAMLIT.md
└── requirements.txt
```

## 🛠️ Installation

Requires Python 3.10 or higher (required by Streamlit 1.51).

```bash
python -m venv env
source env/bin/activate          # Windows: env\Scripts\activate
pip install -r requirements.txt
```

## ▶️ How to run it

```bash
# 1. Main analysis (≈20 s): regenerates the report, the charts and the JSON
python analisis_comparativo_io.py

# 2. HTML presentation (reads the figures from the JSON in step 1)
python presentacion_storytelling_io.py

# 3. Interactive application
streamlit run app_streamlit_io.py

# 4. Complementary scripts
python simplex_ml_optimizacion_pesquera.py   # generates comparacion_metodos_io.png
python ml_prediccion_rutas_optimas.py        # generates visualizaciones_ml_rutas.html
python animacion_evolucion_simplex_ml.py     # generates evolucion_io_simplex_ml.gif

# 5. Tests (≈20 s): LP against reference calculations, unclipped R² and a full run through the app
pytest
```

## 🔎 What each part demonstrates

### 1. Deciding: linear programming (`analisis_comparativo_io.py`, section 1)

Maximise `50·P + 120·M + 200·G` kg subject to fuel (≤ 3.000 L), crew (≤ 150 people),
budget (≤ 125.000 $) and available vessels (P ≤ 20, M ≤ 15, G ≤ 10). It is solved with HiGHS.
It is evaluated by the solution, the binding resources, the **shadow prices** (`res.ineqlin.marginals`) and
the sensitivity, **not by R² or MSE**: LP does not predict anything.

| Result | Value |
|-----------|-------|
| Optimal plan (small / medium / large) | 20 / 6 / 10 vessels |
| Optimal catch | 3.720 kg |
| Binding resource | Crew: 24 kg per additional person, valid roughly between 120 and 195 people |
| Resources with slack (shadow price 0) | Fuel (1.300 L left over) and budget (40.000 $ left over) |
| Value of one more available vessel | Small: 2 kg · Large: 8 kg · Medium: 0 |

In this model the budget per vessel is exactly 50 times the fuel per vessel, so both constraints are
proportional and only the stricter one can be binding.

### 2. Predicting: Machine Learning (section 2)

Prediction of the total catch for 1.000 scenarios (700 for training, 300 for testing). R² **unclipped**:
a negative value means the model predicts worse than the mean.

| Model | Test R² | Cross-validation R² | Test MSE | Test MAE (kg) |
|--------|---------|-----------------------|----------|---------------|
| Mean (baseline) | −0,003 | −0,011 ± 0,010 | 906.277 | 734,7 |
| Linear regression (baseline) | 0,791 | 0,784 ± 0,034 | 189.058 | 330,8 |
| Random Forest | 0,826 | 0,789 ± 0,033 | 157.257 | 293,0 |
| **Gradient Boosting** | **0,892** | 0,862 ± 0,036 | 97.224 | 217,4 |
| SVM (RBF) | 0,673 | 0,655 ± 0,039 | 295.608 | 353,6 |
| Neural network (MLP) | 0,809 | 0,789 ± 0,044 | 173.009 | 320,9 |
| *Ceiling: true formula without noise* | *0,968* | — | *28.958* | *119,9* |

Linear regression **does not tie** with the best model: the catch is linear in the number of vessels but is
multiplied by climate factors, and a model that is linear in the original variables cannot represent that
product. No model exceeds the ceiling: ML only gets close to the formula the data were generated with.

### 3. Predicting and then optimising (section 3)

One model per vessel type estimates yield according to the weather (history of 3.000 trips). In 300
new scenarios, LP decides with those estimated yields and the decision is evaluated with the **true**
yields, as a percentage of the optimal catch. What is measured is the **quality of the decision**, not R².

| Source of the LP coefficients | % of optimum (mean) | Median | Worst case | Scenarios with optimal decision | kg lost (mean) |
|-------------------------------------|---------------------:|--------:|----------:|-------------------------------:|--------------------:|
| Nominal coefficients (no ML) | 91,16 % | 96,74 % | 43,5 % | 38,0 % | 156,2 |
| Linear regression + LP | 99,74 % | 100,00 % | 91,7 % | 91,0 % | 4,1 |
| Random Forest + LP | 99,74 % | 100,00 % | 89,1 % | 90,3 % | 5,0 |
| Gradient Boosting + LP | 99,79 % | 100,00 % | 88,2 % | 93,3 % | 3,8 |

The improvement exists because, in this synthetic world, wind affects each vessel type differently and
changes which combination is best. If the weather scaled all yields equally, the optimal decision would
not change and prediction would add nothing to the decision.

*(Figures obtained with `python analisis_comparativo_io.py`, seed 42, scikit-learn 1.9 and SciPy 1.18. With the
minimum versions in `requirements.txt` (scikit-learn 1.3, SciPy 1.11) LP gives exactly the same result and only
Random Forest and Gradient Boosting change, in the third decimal place.)*

### Other scripts

- **`app_streamlit_io.py`**: the same, interactively. The *Decidir vs. predecir* tab shows, for the
  weather chosen in the sidebar, the plan with nominal coefficients, with estimated coefficients and with
  the true ones.
- **`simplex_ml_optimizacion_pesquera.py`**: the "Don Carlos" problem from the story. LP gives 15 vessels of
  type 1 and 12.000 $; fuel is binding (4 $ per additional litre) and there are alternative optima (10 vessels
  of type 2 give the same). Separately, it predicts profit with ML against the mean and linear regression.
- **`ml_prediccion_rutas_optimas.py`**: predicts catch, profit and efficiency of routes with ML, against the
  mean and a linear regression. Linear regression comes close on profit (R² 0,89 versus 0,94) and falls far short on
  catch and efficiency. The "best routes" are candidates with the highest *predicted* profit, not results.
- **`storytelling_evolucion_io.md`** and the presentation: historical narrative with fictional characters; the
  technical figures they quote come from the scripts.

## 🎓 Recommendations drawn from the analysis

- Optimising and predicting answer different questions; they do not belong in the same accuracy table.
- To decide with a linear model, LP gives the optimum and also explains it (what is binding and what expanding it is worth).
- To predict, always compare against the mean and a linear regression, and be wary of a high R² on synthetic data.
- ML improves the decision when it estimates uncertain coefficients that depend on observable conditions.

## ✅ Checks

`pytest` runs 9 tests: the solution and shadow prices of the base LP against a vertex enumeration,
the dual problem and finite differences; that no R² is clipped; and a full run through the Streamlit app.
The GitHub Actions workflow (`.github/workflows/tests.yml`) repeats the tests and runs all the scripts with the
minimum versions in `requirements.txt` (Python 3.10) and with the latest ones (Python 3.13).

## ⚠️ Limitations

- Synthetic data with a structure chosen for the course: with a different structure, the figures would change.
- LP uses continuous variables (fractional vessels) and a single period; it does not model risk.
- Hyperparameters are not tuned: the goal is teaching.

## 📚 References

- Dantzig, G. B. (1963). *Linear Programming and Extensions*.
- Hillier, F. S., & Lieberman, G. J. *Introduction to Operations Research*.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*.
- Elmachtoub, A. N., & Grigas, P. (2022). Smart "Predict, then Optimize". *Management Science*, 68(1).
- [SciPy `linprog` (HiGHS)](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html) ·
  [scikit-learn](https://scikit-learn.org/stable/)

---

*CONIPE 2025 project – Data Science Literacy Course.*
