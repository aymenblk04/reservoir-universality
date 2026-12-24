# Universality of reservoir computers: theory and simulations

![tests](https://github.com/aymenblk04/reservoir-universality/actions/workflows/tests.yml/badge.svg)

Seminar project (2026–2027) on L. Grigoryeva and J.-P. Ortega,
*Universal discrete-time reservoir computers with stochastic inputs and linear
readouts using non-homogeneous state-affine systems*
([JMLR 19, 2018](https://jmlr.org/papers/v19/18-020.html)).

- **Report**: [`report/report.pdf`](report/report.pdf), notes on the paper with
  complete proofs.
- **Code**: the simulations of Appendix A.

## The question

A reservoir computer is a recurrent network whose recurrent part is drawn at
random and kept fixed. Only a linear readout is trained, by least squares.

The paper proves that one family of reservoirs, the state-affine systems (SAS),
is universal: it approximates every filter with fading memory, that is, every
function of the past that depends less and less on old inputs. This is an
existence result. The simulations ask a different question: **does a SAS drawn
at random, with only its readout trained, learn a given target?**

## Model

$$x_t = p(z_t)\ x_{t-1} + q(z_t), \qquad \hat y_t = W^\top x_t + b$$

- $z_t$: input at time $t$, i.i.d. uniform on $[-1, 1]$.
- $x_t \in \mathbb{R}^N$: state of the reservoir, with $N$ neurons.
- $p$, $q$: polynomials with matrix and vector coefficients, drawn at random
  so that $\max_z \sigma_{\max}(p(z)) \le 0.95$. The state then forgets its
  initial value.
- $W$, $b$: readout, fitted by ridge regression.

The reference is a random linear reservoir, $x_t = A x_{t-1} + c z_t$.

## Results

The error is the normalised mean squared error on a test series: 0 is a perfect
prediction, 1 is no better than a constant. A target is said to be learned when
the error is at most 0.05. Each value is a geometric mean over 20 random
reservoirs.

![Test error against N on GARCH, NARMA10 and sin(3u)](figures/fig_regimes.png)

*Test error against N, for the random SAS (filled circles) and the linear
reservoir (open circles). For sin(3u), the two curves coincide.*

| Target | Fading memory | Smallest N, SAS | Smallest N, linear | SAS error at N = 640 |
|---|---|---|---|---|
| GARCH | yes | 40 | not learned | 0.008 |
| NARMA10 | not covered by the theorem | 320 | not learned | 0.012 |
| Threshold on the state | yes | 80 | not learned | 0.032 |
| Threshold on the input | no | not learned | not learned | 0.21 |
| sin(3u) | yes | not learned | not learned | 1.00 |

- **A random SAS learns non-linear targets that a linear reservoir does not**
  (GARCH, NARMA10, threshold on the state).
- **Universality does not transfer to a random draw.** sin(3u) has fading
  memory, so some SAS approximates it, but the random ones do no better than a
  constant, even with polynomials of degree 4 and 5.
- **On GARCH, the gap comes from the squared input.** A linear reservoir that
  also receives $z_t^2$ reaches 0.007.

These observations hold for the reservoirs drawn here, with N ≤ 640 and 5000
training steps.

<img src="figures/fig_threshold.png" width="380" alt="Test error of the SAS, threshold on the input against threshold on the state">

*Test error of the random SAS, threshold on the input (filled) or on the state
(open).*

All the figures, including those that are not in the report, are described in
[`figures/`](figures/README.md).

## Usage

```bash
pip install -r requirements.txt

python -m pytest tests         # unit tests
python run_all.py --quick      # reduced version, less than 2 minutes
python run_all.py              # full version, about 20 minutes on 4 cores
python run_all.py --only e2    # one experiment
```

Tested with Python 3.10. Every draw has an explicit seed. The CSV files of the
full run are in `results/`; the figures are written to `figures/` and the tables
to `report/`.

## Experiments

| | Question |
|---|---|
| `e0` | Does the state forget its initial value? |
| `e1` | Are products of SAS, GARCH and a bilinear model exactly SAS? |
| `e2` | How does the error decrease with N, on targets with fading memory and NARMA10? |
| `e3` | What happens at the limits of the theorem: threshold on the input, long memory? |
| `e4` | What is the effect of the input dimension? |
| `e5` | What are the cost and stability of the least squares? |
| `e6` | What is the effect of the degrees of p and q? |
| `e7` | Does a linear reservoir with the squared input learn GARCH? |
| `e8` | Does a higher degree help on sin(3u)? |

## Protocol

- Training, validation and test series are generated independently. The ridge
  penalty is chosen on the validation series only.
- The first 200 states of each series are discarded.
- The stability condition is checked at every draw; a draw that violates it is
  an error.
- Intervals are 95% bootstrap intervals over the 20 reservoirs.
- A NARMA10 series that diverges is redrawn, and counted in
  `results/rejections_e2.csv`.

## Layout

```
src/            reservoirs, targets, ridge regression, statistics, figures
experiments/    one file per experiment, e0 to e8
tests/          unit tests
results/        CSV files of the full run
figures/        all figures, PDF and PNG
report/         seminar report and generated LaTeX tables
run_all.py      runs everything
```

## References

- L. Grigoryeva and J.-P. Ortega, 2018. *Universal discrete-time reservoir
  computers with stochastic inputs and linear readouts using non-homogeneous
  state-affine systems.* JMLR 19.
- L. Grigoryeva and J.-P. Ortega, 2018. *Echo state networks are universal.*
  Neural Networks 108.
