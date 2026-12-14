# Predictive maintenance on industrial robots

> Archived (2024).

A fleet of 12 robots performs nuclear fuel replacement. Each mission lasts six months and needs at least ten robots
in working order. Robots degrade as a crack grows in a critical part, and fail through one of three modes: infant
mortality, control board failure or fatigue crack. Two questions:

1. **Survival**: will a given robot fail within the next six months?
2. **Fleet**: before each mission, which robots should be replaced?

The scoring is asymmetric, as in real maintenance: a correct call earns 2, a missed failure costs 4, and replacing
a robot too early costs a fraction of the useful life thrown away.

## Approach

### 1. Denoising the crack measurements

Crack length is measured with noise. It is modelled as a logistic curve whose three parameters drift slowly over
time:

```
length(t) = β2 / (1 + exp(-(β0 + β1·t)))         measurement noise ~ N(0, 0.05)
βi(t) = βi(t-1) + ωi                             process noise ωi ~ N(0, σi), σ = (0.01, 0.001, 0.01)
```

A particle filter (1,000 particles) tracks β0, β1 and β2 for each robot as measurements arrive: particles are
propagated with the process noise, weighted by how well they explain the new observation, then resampled
(systematic resampling). The output is a filtered crack length and the current growth parameters, used downstream
as features.

### 2. Features

For each robot and month: rolling and cumulative statistics of time and filtered length, six monthly lags and their
ratios, and an STL decomposition (trend, seasonal, residual) of the filtered length. 39 features in total, growth
parameters included.

### 3. Survival prediction

A gradient boosting survival model (scikit-survival) estimates each robot's survival function. The probability of
failing within six months is read from that curve and thresholded. Hyperparameters were tuned with Optuna
(100 trials) on the concordance index.

A multitask LSTM was also tried, forecasting crack length six months ahead together with the probability of each
failure mode.

### 4. Fleet decision

Started, not finished: the replacement policy for phase II was never completed.

## Code

| Step | Code |
|---|---|
| Particle filter | [`core/particle_filter.py`](src/core/particle_filter.py) |
| Features | [`forecasting/preprocessing`](src/forecasting/preprocessing) |
| Survival model | [`rul_survival_predictor`](src/forecasting/models_base/rul_survival_predictor) |
| LSTM forecaster | [`lstm_based_crack_forecaster`](src/forecasting/models_base/lstm_based_crack_forecaster) |
| Fleet decision | [`fleet_management_predictor`](src/forecasting/models_base/fleet_management_predictor) |

A Streamlit app walks through each step, from exploration to fleet management.

## Run

### Data

The repository ships the training data (`failure_data.csv`, `degradation_data/`) and the testing data
(`data/input/testing_data/`). Two folders are missing and must be added by hand, from the
[Kaggle competition](https://www.kaggle.com/competitions/predictive-maintenance-for-industrial-robots-i/data):

```
data/input/training_data/
├── pseudo_testing_data/              # from Kaggle
└── pseudo_testing_data_with_truth/   # from Kaggle
```

Then install the dependencies, create the output folders and build the merged datasets once:

```bash
pip install -r requirements.txt
mkdir -p data/output/pseudo_testing data/output/testing
python -c "from src.core.utils import load_data; load_data()"
```

### App

```bash
streamlit run app.py
```

or with Docker:

```bash
docker build -t predictive-maintenance .
docker run -p 8501:8501 predictive-maintenance
```

Stack: Python, NumPy, scikit-survival, statsmodels, TensorFlow, Optuna, Streamlit.
