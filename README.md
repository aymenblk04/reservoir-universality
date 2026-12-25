# Universality of reservoir computers: theory and simulations

![tests](https://github.com/aymenblk04/reservoir-universality/actions/workflows/tests.yml/badge.svg)

Seminar project (2026–2027) on L. Grigoryeva and J.-P. Ortega,
*Universal discrete-time reservoir computers with stochastic inputs and linear
readouts using non-homogeneous state-affine systems*
([JMLR 19, 2018](https://jmlr.org/papers/v19/18-020.html)).

- **Play with it**: [aymenblk04.github.io/reservoir-universality](https://aymenblk04.github.io/reservoir-universality/),
  a reservoir that learns in the browser.
- **Understand it**: [the guide](https://aymenblk04.github.io/reservoir-universality/guide.html),
  seven steps with figures to play with, in English and in French.
- **Report**: [`report/report.pdf`](report/report.pdf), notes on the paper with
  complete proofs.
- **Code**: the simulations of Appendix A.

[![The interactive page](docs/preview.png)](https://aymenblk04.github.io/reservoir-universality/)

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

![A reservoir at work](figures/animations/reservoir_at_work.gif)

*A trained SAS on a test series: the input (top), some of the neurons (middle),
the prediction in orange on the true value in grey (bottom).*

## Results

The error is the normalised mean squared error on a test series: 0 is a perfect
prediction, 1 is no better than a constant. A target is said to be learned when
the error is at most 0.05. Each value is a geometric mean over 20 random
reservoirs.

![Overview of the results](figures/explained/01_overview.png)

![Error against the size of the reservoir](figures/explained/02_error_against_size.png)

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

## Going further

Three experiments extend the report. They are written up, with the proof of the
smallest possible error, in [`report/extension.pdf`](report/extension.pdf).

**Why is sin(3u) not learned?** (`e9`) For two reasons, the degrees of p and q
and the random draw. For each frequency ω, the smallest error of a SAS with given
degrees, for any N and any matrices, can be computed exactly. With degrees
(1, 2) it is 0.32 at ω = 2, where the random SAS gives 0.53, and 0.83 at ω = 3. With
degrees (4, 5) it is below 0.004, but the random SAS does not improve. The linear
reservoir reaches its own limit.

![Predictions of sin(ωu) as the frequency grows](figures/animations/frequency.gif)

**How should the matrices be drawn?** (`e10`) The best balance between memory and
products of inputs depends on the target. No balance makes sin(3u) learnable.

**Is there enough data?** (`e11`) Yes: with four times more training steps than
in the report, the error decreases by at most 11%. The limit is the reservoir,
not the estimation of the readout.

**Can a few settings replace full training?** (`e12`) In part. The random
directions are kept and only five numbers are tuned: the sizes of the two
matrices and of the three input vectors. With 160 neurons, the error decreases
on every target and for each of the 20 draws: 0.071 to 0.022 on NARMA10, 0.098 to
0.038 on sin(u). On sin(ωu), this closes half to four fifths of the gap to the
smallest possible error: 0.78 to 0.45 at ω = 2, where the limit is 0.32.

**[All the figures and animations, explained one by one](figures/README.md)**

## Usage

```bash
pip install -r requirements.txt

python -m pytest tests         # unit tests
python run_all.py --quick      # reduced version, less than 2 minutes
python run_all.py              # full version, about 35 minutes on 4 cores
python run_all.py --only e2    # one experiment
python run_all.py --gallery    # colour figures and animations only
python -m src.extension        # figures, table and numbers of the extension
python -m src.site             # data of the web page
python -m http.server -d docs  # the web page, on http://localhost:8000
node --test tests/test_site_core.js             # the web page against the Python results
```

Tested with Python 3.10. Every draw has an explicit seed. The CSV files of the
full run are in `results/`; the figures are written to `figures/` and the tables
to `report/`. The black and white figures of the printed report are written to
`figures/print/`, which is not versioned.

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
| `e9` | From which frequency does a random SAS stop learning sin(ωu)? |
| `e10` | What is the effect of the split between the two matrices of p? |
| `e11` | How does the error depend on the number of training steps? |
| `e12` | Is it enough to tune the scales of the random matrices? |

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
src/            reservoirs, targets, ridge regression, statistics, theory, figures
experiments/    one file per experiment, e0 to e12
tests/          unit tests
docs/           web page: the model (core.js), the 3D scene (scene.js), the interface (app.js),
                the colours (theme.js) and the guide (guide.html)
results/        CSV files of the full run
figures/        all figures and animations, with explanations
report/         seminar report, extension (PDF and LaTeX), generated tables
run_all.py      runs everything
```

## References

- L. Grigoryeva and J.-P. Ortega, 2018. *Universal discrete-time reservoir
  computers with stochastic inputs and linear readouts using non-homogeneous
  state-affine systems.* JMLR 19.
- L. Grigoryeva and J.-P. Ortega, 2018. *Echo state networks are universal.*
  Neural Networks 108.
