# Quantum battery health prediction

Can a small quantum neural network predict the health of a lithium-ion battery it has never seen, and does it do better than simple classical models? This project tests that on two batteries from the NASA ageing dataset.

**Short answer:** all the models learn useful signal from 20 minutes of discharge data, but the quantum model does not beat the classical ones here.

![Measured and predicted state of health for both test batteries](figures/predictions.png)

## Results

Each model is trained on one battery and tested on the other. The table shows root mean square error in state of health (lower is better), as mean ± standard deviation over 10 random seeds.

| Model | Tested on B0006 | Tested on B0005 |
|---|---|---|
| Predict the training mean | 0.151 | 0.134 |
| Ridge regression | 0.057 | **0.028** |
| Random forest | 0.056 ± 0.000 | 0.037 ± 0.000 |
| Small neural network (43 parameters) | **0.050 ± 0.009** | 0.034 ± 0.006 |
| VQNN (41 parameters) | 0.069 ± 0.010 | 0.036 ± 0.010 |
| VQNN without entanglement | 0.060 ± 0.002 | 0.051 ± 0.013 |

- Entanglement helped in one direction and hurt in the other, so there is no consistent benefit.
- The quantum model varies noticeably between seeds, so a single good run would be misleading.
- Battery B0006 ages further (to 0.57) than B0005 (0.69). Models trained on B0005 struggle beyond that point: the networks level off and ridge regression drops too fast.

R², mean absolute error and every individual run are in `results/`.

## Avoiding a hidden shortcut

State of health is the battery's current capacity divided by its first-cycle capacity. If capacity is an input, the model is handed the answer.

Leaving capacity out is not enough. The batteries discharge at a constant current, so the time they last gives capacity away almost perfectly (correlation 0.9999). Averages over a whole discharge share the problem.

This project uses only minutes 5 to 20 of each discharge, well before any of these cycles ends. From that window it takes four features:

- average voltage
- voltage drop
- curvature of the voltage curve
- temperature rise

These correlate strongly with capacity too, but legitimately: an aged battery's voltage falls faster, and this can be measured without emptying it.

## Method

- **Data:** 168 discharge cycles each from NASA batteries B0005 and B0006.
- **Quantum model:** a simulated 4-qubit circuit, one qubit per feature, that re-enters the data in each of 3 layers, followed by a linear readout.
- **Classical comparison:** ridge regression, a random forest, and a neural network of similar size to the circuit.
- **Fair settings:** the neural and quantum models share one training recipe, fixed before the test results were seen. Ridge chooses its penalty on the training battery only.

## Limits

- Two batteries are too few for general claims. Adding B0007 and B0018 is the obvious next step.
- No model was tuned extensively, so better settings may exist for any of them.
- The circuit runs on a noiseless simulator, not quantum hardware.
- State of health is relative to each battery's own first cycle, so differences between new batteries add error for every model.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m battery_health.experiment
pytest
```

The first run downloads the NASA dataset. If that fails, place `B0005.mat` and `B0006.mat` in `data/`. The experiment takes a few minutes on a laptop.

## Related publication

A. M. Mutua and R. de Fréin, "Quantum-Enhanced Battery Anomaly Detection in Smart Transportation Systems," *Applied Sciences*, 15(17), 9452, 2025. [doi:10.3390/app15179452](https://doi.org/10.3390/app15179452). That paper addresses anomaly detection; this repository is a separate experiment and does not reproduce its results.

## Data source

B. Saha and K. Goebel, Battery Data Set, NASA Prognostics Data Repository, NASA Ames Research Center.
