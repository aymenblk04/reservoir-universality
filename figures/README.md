# Figures

1. [Animations](#animations)
2. [Figures explained](#figures-explained)
3. [Figures of the report and other checks](#figures-of-the-report-and-other-checks)

**Vocabulary**

- **Reservoir**: a recurrent network drawn at random and never trained. Its *state* is the vector of its N neurons.
- **SAS** (state-affine system): the reservoir studied here, x(t) = p(z(t)) x(t-1) + q(z(t)), with input z and polynomials p and q.
- **Linear reservoir**: the reference, x(t) = A x(t-1) + c z(t).
- **Target**: the series to reproduce from the input, for instance GARCH.
- **Test error**: mean squared error on a new series, divided by the variance of the target. 0 is perfect, 1 is no better than a constant. *Learned* means below 0.05.
- **u**: the autoregression u(t) = 0.8 u(t-1) + z(t).

## Animations

### A reservoir at work

![A reservoir at work](animations/reservoir_at_work.gif)

- **Top**: the input, a random number at each step.
- **Middle**: 24 of the 640 neurons, one per row. They react to the input and keep a trace of the past. They are never trained.
- **Bottom**: the output, a weighted sum of the neurons (blue), on the true value (grey). These weights are the only trained part.

### The initial state is forgotten

![Echo state property](animations/echo_state.gif)

- **Left**: the same neuron in 10 copies of one reservoir. The copies start from different states and receive the same input. After about 15 steps they cannot be told apart.
- **Right**: the largest distance between two copies. It decreases faster than the theory guarantees (dashed line).
- **Why it matters**: the output then depends on the input only. This is the echo state property (Proposition 5.2 of the report).

### More neurons

![More neurons](animations/more_neurons.gif)

- **Left**: predictions of a random SAS (blue) and true values (grey), as N goes from 5 to 640.
- **Right**: the test error for each N. The green zone means *learned*.
- **Result**: the predictions of GARCH and NARMA10 become accurate. That of sin(3u) stays flat.

### Faster and faster oscillations

![Frequency](animations/frequency.gif)

- **Left**: the target sin(ω u) against u (black), and the predictions of one SAS (blue).
- **Right**: the test error for each frequency ω.
- **Result**: at ω = 1 the points follow the curve. At ω = 3 the SAS answers almost 0 everywhere.

## Figures explained

### 1. Overview

![Overview](explained/01_overview.png)

- **How to read it**: one row per target. The further left, the better. Blue: SAS; orange: linear reservoir.
- **Result**: with 640 neurons, the SAS learns three targets out of five, and the linear reservoir none.

### 2. Error against the size of the reservoir

![Error against size](explained/02_error_against_size.png)

- **How to read it**: a curve that enters the green zone means that the target is learned from this N on.
- **GARCH**: the linear reservoir stays at 1. The target depends on the squared input, which is uncorrelated with the input (Proposition B.1).
- **NARMA10**: the linear reservoir is better for small N, then stops at 0.14, while the SAS keeps improving.
- **sin(3u)**: nothing works, whatever N. Figure 6 explains why.

### 3. Predictions

![Predictions](explained/03_predictions.png)

- **How to read it**: a good prediction covers the thick grey line.
- **GARCH**: the linear reservoir predicts a constant, the SAS follows the series.
- **NARMA10**: the linear reservoir gets the general shape, the SAS also gets the details.
- **sin(3u)**: both predict almost 0.

### 4. Threshold on the state or on the input

![Threshold](explained/04_threshold.png)

- **Left and middle**: the next output in the two models. With the threshold on the input, a tiny change of the input around 0 moves the output by 1.3.
- **Right**: the SAS learns the model without a jump (green), not the other one (blue).
- **Caution**: the jump forbids a *uniform* approximation, but it does not explain the whole error, which also comes from the low degree and from the random draw.

### 5. Echo state property

![Echo state](explained/05_echo_state.png)

- **How to read it**: distance between two states that received the same input, on a logarithmic scale.
- **Left**: the linear reservoir forgets when the gain is below 1, and diverges above.
- **Right**: the random SAS forgets even when the bound is 1.1. The condition of the theorem is sufficient, not necessary.

### 6. Which frequencies can be learned? (E9)

![Frequency](explained/06_frequency.png)

- **How to read it**: solid curves are measured on random reservoirs. Dashed curves are the smallest possible error for a model of the same degree in each input, computed exactly (`src/theory.py`, same argument as Appendix B.4).
- **Linear reservoir**: it reaches its theoretical limit. It cannot do better.
- **SAS**: it is far from its limit. At ω = 2, a SAS of degrees (1, 2) could reach 0.04; the random ones give 0.53. At ω = 3, the limit is 0.27, so the target cannot be learned with these degrees, and the random ones give 1.00.
- **Degrees (4, 5)**: the limit becomes negligible, but the random SAS does not improve. The obstacle is the random draw (and the finite N), not the degree.

### 7. How should the matrices be drawn? (E10)

![Random draw](explained/07_random_draw.png)

- **How to read it**: p(z) = A₀ + z A₁. A₀ carries the memory, A₁ the products between inputs. The sum of their sizes is fixed at 0.95; moving right gives more to A₁. The dotted line is the choice of the report.
- **Result**: the best split depends on the target. GARCH prefers a small A₁, NARMA10 the value 0.15, sin(u) a value around 0.3.
- **Extremes**: without A₁, NARMA10 is not learned. Without A₀, nothing is.
- **sin(3u)**: no split helps. The error is never below 0.90.

### 8. Is there enough data? (E11)

![Sample size](explained/08_sample_size.png)

- **How to read it**: a flat curve means that more data brings nothing: the error comes from the reservoir, not from the estimation of the output weights.
- **Result**: from 5,000 steps (value of the report) to 20,000, the error decreases by at most 11%.
- **Large reservoirs need more data**: for N = 640, the error on NARMA10 is divided by 2.7 between 500 and 5,000 steps.

### 9. Why a penalty is needed

![Least squares](explained/09_least_squares.png)

- **How to read it**: same reservoirs, with a penalty chosen on the validation series (blue) or almost none (orange).
- **Result**: without a penalty, the error rises from 0.06 to 0.5 when there are as many neurons as training steps. With it, the error keeps decreasing.

### 10. Several inputs

![Input dimension](explained/10_input_dimension.png)

- **How to read it**: the size of the reservoir is fixed, the number of inputs grows.
- **Result**: the error goes from 0.09 with one input to 0.74 with twenty.

## Figures of the report and other checks

All figures of the full run (20 random reservoirs per configuration, 10 for E5).
Each one is also available as a PDF with the same name. The thin dotted lines are
95% bootstrap intervals.

### Figures of the report

![fig_regimes](fig_regimes.png)

E2. Test error against N on GARCH, NARMA10 and sin(3u), for the SAS (filled) and the linear reservoir (open).

![fig_threshold](fig_threshold.png)

E3. Test error of the SAS against N, threshold on the input against threshold on the state.

### Universality and its limits

![e2_all_targets](extra/e2_all_targets.png)

E2. The six targets, SAS against linear reservoir. On AR(1), which is linear, the linear reservoir is far better.

![fig1_universality](fig1_universality.png)

E2 and E3. SAS against linear reservoir at N = 160.

![fig2_limits](fig2_limits.png)

E3. (a) Threshold on the input or on the state. (b) Long memory (ARFIMA, d = 0.4) against AR(1).

![e3_other_targets](extra/e3_other_targets.png)

E3. Sign of the previous input, and ARFIMA with d = 0.1 and d = 0.25.

### Role of the random draw and of the degree

![e2_degree_and_control](extra/e2_degree_and_control.png)

E2. Structured draw against a naive Gaussian draw, and SAS of degree 1, 2 and 3. The way the matrices are drawn matters: with the naive draw, NARMA10 is not learned.

![fig_degree](fig_degree.png)

E6. Threshold on the input: test error of the SAS at N = 640 against k, the largest degree of p and q, with the lower bound of Appendix B.4.

![fig_cond](fig_cond.png)

E6. Error restricted to the times where the input is close to the threshold (absolute value below 0.05).

### Input dimension and least squares

![fig3_dimension_and_cost](fig3_dimension_and_cost.png)

E4 and E5. (a) Error at N = 200 against the input dimension n. (b) Error against N / T, with the ridge penalty optimised or fixed at 1e-10. (c) Time to solve the least squares; it depends on the machine.

![e4_nstar_e5_train_test](extra/e4_nstar_e5_train_test.png)

E4 and E5. (a) Smallest N with an error of at most 0.1, against n; a triangle means that it is not reached. (b) Training and test errors.

### Exact properties

![e0_esp](extra/e0_esp.png)

E0. Distance between two trajectories with the same input and different initial states. The dashed lines are the reference rate rho^t, and the dotted lines the 95% range over the draws.

![e1_prod](extra/e1_prod.png)

E1. Product of two successive inputs: a SAS with N = 2 is exact, a linear reservoir never learns it.
