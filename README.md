# Data center cooling digital twin

[![Cooling controller checks](https://github.com/messlem99/datacenter-cooling/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/messlem99/datacenter-cooling/actions/workflows/checks.yml)

A computing workload can change faster than the equipment it heats. Earlier fan response can limit the temperature rise, but it affects both fan electricity and the load on shared cooling equipment. This project tests that tradeoff in a rack-level digital twin with heterogeneous racks, recirculated exhaust air, a common supply plenum, and a capacity-limited cooling coil.

The closed-loop comparison uses a tuned PID controller with workload feedforward and nonlinear model predictive control (MPC). MPC is evaluated with three workload forecasts, including a ridge model trained on a chronological partition of public Microsoft Azure inference traces. An independent experiment fits and evaluates a thermal model on public Temperature Control Lab measurements.

A virtual programmable logic controller (PLC) exposes rack telemetry and fan commands over loopback Modbus TCP. Its fault sequence covers missing temperature feedback, delayed commands, watchdog takeover, and a constrained actuator. [System design and results](https://github.com/messlem99/datacenter-cooling/wiki)

| Experiment | Result |
| --- | --- |
| Matched cooling comparison | Arrival-only MPC used 1.62% less cooling electricity than feedforward PID on the 12 May holdout, with peak temperatures within 0.04 °C. |
| Workload transfer | Two additional UTC windows test transfer with frozen tuning. Both expose sensitivity to the assumed conversion from tokens to heat. |
| Thermal identification | The second heater record reduced channel 2 holdout error from 3.62 °C to 1.69 °C. Rack-level measurement validation remains open. |
| Independent commissioning | The PLC watchdog requested full duty after controller termination and a separate TCP disconnect. Fresh commands recovered control after both events. |

<a href="https://github.com/messlem99/datacenter-cooling/wiki/Digital-twin"><img src="https://raw.githubusercontent.com/wiki/messlem99/datacenter-cooling/figures/12-digital-twin.svg" width="100%" alt="Cooling digital twin and the virtual PLC"></a>

## Run the digital twin

Use Python 3.12 from the repository root.

```sh
python3 -m pip install -r requirements-twin.txt
python3 -m cooling.campaign --output results/digital-twin
python3 -m cooling.validation --output results/digital-twin
python3 -m cooling.resilience --period 5 --output results/digital-twin/resilience.csv
```

The campaign reproduces the original token-total experiments, nine-rack capacity study, and illustrative cost scenario. The validation command uses arrival-only workload, tests two later date windows under fixed assumptions, and compares the two thermal fits. The resilience command runs the independent PLC and controller at the actual five-second cadence. Use `--hours` and `--pace` on the original campaign to change its replay duration and commissioning speed.

| Resource | Contents |
| --- | --- |
| [Digital twin results](results/digital-twin/) | Forecast errors, measured thermal fit, matched control results, economics, and commissioning records |
| [Dataset register](datasets/README.md) | Source records, attribution, checksums, and trace transformations |
| [Digital twin design](https://github.com/messlem99/datacenter-cooling/wiki/Digital-twin) | Energy balances, constraints, and operating assumptions |
| [Virtual commissioning](https://github.com/messlem99/datacenter-cooling/wiki/Virtual-commissioning) | Register map, watchdog, and fault timing |
| [Report](https://github.com/messlem99/datacenter-cooling/wiki/Report) | Findings across the forecast, thermal identification, and control experiments |

## Verification

```sh
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s tests/twin -v
```

The first suite covers the controller and reference experiments. The digital twin suite covers thermal energy conservation, chronological forecast partitions, parameter fitting, Modbus transactions, and the fault sequence. [Continuous integration](https://github.com/messlem99/datacenter-cooling/actions/workflows/checks.yml)

## Single-rack reference

The reference experiment isolates the behavior of the predictive controller and the conventional fan curve with one thermal mass. Run it independently with the standard library:

```sh
python3 -m cooling --output results
```

Run the ambient and airflow experiment separately:

```sh
python3 -m cooling.envelope --output results/envelope.csv
```

The experiments have no third-party dependencies. Each scenario produces paired traces, and the summary reports cooling energy, peak power, temperature variation, and response time. The [walkthrough](Cooling-Control.ipynb) follows a control update and compares the six cases. The [data dictionary](https://github.com/messlem99/datacenter-cooling/wiki/Experiment-data) defines the exported fields and their units.

## Model and control

At each 5 s update, the controller reads the reported workload as heat input, the ambient temperature, and the measured temperature of a modeled thermal mass. The workload and ambient temperature remain constant over each integration interval. The plant and predictor use the same equations with different coefficients.

The effective thermal conductance (G) combines natural heat loss and fan-assisted cooling:

```text
G(u) = G₀ + G₁u                                                  (1)
```

Here, (G₀) and (G₁) have units of W/K and (u) is fractional fan duty. Equation (1) determines the thermal time constant in the [plant update](cooling/model.py#L12).

For heat input (q), ambient temperature (T_a), thermal capacitance (C), and interval Δt, the temperature (T) follows the exact update for constant inputs:

```text
T_eq = T_a + q/G
T_next = T_eq + (T − T_eq) exp(−GΔt/C)                           (2)
```

Equation (2) moves the thermal mass toward the current equilibrium with time constant (C/G), as implemented in the [temperature update](cooling/model.py#L13).

A causal forecast uses the last two reports. At horizon index (k), starting with the current interval at index zero, the forecast is:

```text
q̂_k = clip(q_now + min(k, 4)(q_now − q_prior), 0, 55 W)           (3)
```

The [forecast](cooling/controller.py#L41) holds the current value when only one report is available. The clipping limits the forecast after sharp changes. The controller receives workload steps when they occur.

The [fan power model](cooling/model.py#L19) uses a constant draw and a cubic speed term:

```text
P_fan(u) = 0.5 + 9.5u³  W                                       (4)
```

The controller optimizes 24 separately adjustable fan commands over 120 s. Each sequence is propagated through the nonlinear thermal model. A feasible sequence keeps every predicted state below 44 °C with duty between 25% and 100%. The default objective is:

```text
J = Σᵢ [0.70 P_fan(uᵢ) + eᵢ² + 0.35(uᵢ − uᵢ₋₁)²] + 4 e₂₄²       (5)
eᵢ = max(0, Tᵢ − 37.25 °C)
```

The 37.25 °C planning target leaves 0.75 °C below the 38 °C reporting target. It is a tuning margin. The [optimizer](cooling/mpc.py) evaluates the gradient by reverse propagation through the predicted states. It projects trial duties into bounds and accepts only cost-reducing steps that satisfy the predicted temperature limit. The bounded search returns the best feasible sequence it visits. Only the first command is applied. The remaining sequence is shifted to start the next update. The [conventional controller](cooling/controller.py#L37) starts increasing duty above 33 °C and reaches full duty at 40.5 °C.

The [mode supervisor](cooling/controller.py#L71) uses the conventional curve during workload loss or a one-step prediction error above 0.9 °C. Loss of valid temperature, measured temperature at or above 44 °C, or a search that produces no feasible sequence commands full duty. The predictive controller uses the conventional curve for six healthy samples before resuming the search.

## Results

<a href="results/nominal.pdf"><img src="results/nominal.svg" width="100%" alt="Workload and temperature over the nominal run"></a>

**Figure 1.** Heat input and thermal mass temperature for the nominal 40 min scenario.

In the nominal case, predictive control lowered peak temperature from 39.75 °C to 38.84 °C and cut time above 38 °C from 800 s to 575 s. Cooling energy increased from 2.1225 Wh to 2.3660 Wh. The [single-rack report](https://github.com/messlem99/datacenter-cooling/wiki/Single-rack-report) compares the full set of outcomes, and the [tuning analysis](https://github.com/messlem99/datacenter-cooling/wiki/Tuning) shows which settings exchange energy for thermal exposure.

Run the reference objective sweep with `python3 -m cooling.tuning --output results/tuning.csv`.

## Source and data

| Path | Contents |
| --- | --- |
| [cooling/](cooling/) | Thermal model, controller, case runner, and linear calibration |
| [results/](results/) | Paired traces, operating envelope, and nominal response figure |
| [GitHub Wiki](https://github.com/messlem99/datacenter-cooling/wiki) | Engineering documents |
| [Cooling-Control.ipynb](Cooling-Control.ipynb) | Cooling experiment and calibration walkthrough |

## References

1. [System architecture and model parameters](https://github.com/messlem99/datacenter-cooling/wiki/System-Architecture).
2. [Verification plan and metric definitions](https://github.com/messlem99/datacenter-cooling/wiki/Verification-and-Validation-Plan).
3. [Fault response and recovery](https://github.com/messlem99/datacenter-cooling/wiki/Fault-Recovery).
