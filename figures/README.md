# Figures

All figures of the full run (20 random reservoirs per configuration, 10 for E5).
Each one is also available as a PDF with the same name. The thin dotted lines are
95% bootstrap intervals.

## Figures of the report

![fig_regimes](fig_regimes.png)

E2. Test error against N on GARCH, NARMA10 and sin(3u), for the SAS (filled) and the linear reservoir (open).

![fig_threshold](fig_threshold.png)

E3. Test error of the SAS against N, threshold on the input against threshold on the state.

## Universality and its limits

![e2_all_targets](extra/e2_all_targets.png)

E2. The six targets, SAS against linear reservoir. On AR(1), which is linear, the linear reservoir is far better.

![fig1_universality](fig1_universality.png)

E2 and E3. SAS against linear reservoir at N = 160.

![fig2_limits](fig2_limits.png)

E3. (a) Threshold on the input or on the state. (b) Long memory (ARFIMA, d = 0.4) against AR(1).

![e3_other_targets](extra/e3_other_targets.png)

E3. Sign of the previous input, and ARFIMA with d = 0.1 and d = 0.25.

## Role of the random draw and of the degree

![e2_degree_and_control](extra/e2_degree_and_control.png)

E2. Structured draw against a naive Gaussian draw, and SAS of degree 1, 2 and 3. The way the matrices are drawn matters: with the naive draw, NARMA10 is not learned.

![fig_degree](fig_degree.png)

E6. Threshold on the input: test error of the SAS at N = 640 against k, the largest degree of p and q, with the lower bound of Appendix B.4.

![fig_cond](fig_cond.png)

E6. Error restricted to the times where the input is close to the threshold (absolute value below 0.05).

## Input dimension and least squares

![fig3_dimension_and_cost](fig3_dimension_and_cost.png)

E4 and E5. (a) Error at N = 200 against the input dimension n. (b) Error against N / T, with the ridge penalty optimised or fixed at 1e-10. (c) Time to solve the least squares; it depends on the machine.

![e4_nstar_e5_train_test](extra/e4_nstar_e5_train_test.png)

E4 and E5. (a) Smallest N with an error of at most 0.1, against n; a triangle means that it is not reached. (b) Training and test errors.

## Exact properties

![e0_esp](extra/e0_esp.png)

E0. Distance between two trajectories with the same input and different initial states. The dashed lines are the reference rate rho^t, and the dotted lines the 95% range over the draws.

![e1_prod](extra/e1_prod.png)

E1. Product of two successive inputs: a SAS with N = 2 is exact, a linear reservoir never learns it.
