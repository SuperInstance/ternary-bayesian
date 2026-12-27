# ternary-bayesian

**Bayesian inference for ternary variables on $\{-1, 0, +1\}$.**

`ternary-bayesian` is a small library for reasoning under uncertainty when variables take three values. It implements prior/posterior distributions, exact inference in tree-shaped Bayesian networks, a simple mixture fitter, and a Naive Bayes classifier — all specialized for balanced ternary sample spaces.

## Why It Matters

Many real-world variables are naturally ternary: (negative, neutral, positive) sentiment, (decrease, stable, increase) trends, (reject, defer, accept) decisions. Standard binary Bayesian methods lose information by collapsing to two states; continuous methods add unnecessary complexity.

This crate provides the basics of Bayesian inference on the ternary domain $\{-1, 0, +1\}$:

- **Distributions:** Prior and posterior with normalization, entropy, KL divergence.
- **Evidence updates:** Bayesian updating with reliability-weighted observations.
- **Bayesian networks:** Forests (at most one parent per node) with exact belief propagation.
- **Mixture fitting:** Nudges a mixture towards a target distribution.
- **Naive Bayes:** Classification with Laplace smoothing.

## How It Works

### Ternary Distributions

A probability distribution over $\{-1, 0, +1\}$ is parameterized by three non-negative values that sum to 1:

$$P(X = x) = \begin{cases} p_{-} & \text{if } x = -1 \\ p_{0} & \text{if } x = 0 \\ p_{+} & \text{if } x = +1 \end{cases}, \qquad p_{-} + p_{0} + p_{+} = 1$$

**Shannon entropy:**

$$H(X) = -\sum_{x} p_x \log_2 p_x$$

Maximum entropy is $\log_2 3 \approx 1.585$ bits (uniform distribution), and minimum entropy is $0$ (deterministic).

**Mean and variance** (treating values as integers):

$$\mu = E[X] = (-1) \cdot p_{-} + 0 \cdot p_{0} + 1 \cdot p_{+} = p_{+} - p_{-}$$

$$\sigma^2 = E[X^2] - \mu^2 = (p_{-} + p_{+}) - (p_{+} - p_{-})^2$$

**MAP estimate:** $\hat{x}_{\text{MAP}} = \arg\max_x p_x$

### Bayesian Updating

Given a prior $P(X)$ and a likelihood $P(E \mid X)$, the posterior is:

$$P(X \mid E) = \frac{P(E \mid X) \cdot P(X)}{\sum_{x'} P(E \mid x') \cdot P(x')}$$

The normalizing constant (marginal likelihood) ensures the posterior sums to 1.

**Evidence with reliability:** When an observation has reliability $r \in [0, 1]$, the likelihood is modeled as a mixture:

$$P(E = e \mid X = x) = \begin{cases} r & \text{if } x = e \\ \frac{1-r}{2} & \text{if } x \neq e \end{cases}$$

At $r = 1$ (perfect reliability), this is a point mass; at $r = 1/3$, the posterior equals the prior (uninformative).

**Complexity:** $O(1)$ — the ternary domain has only three values, so all operations are constant-time.

### KL Divergence

The Kullback-Leibler divergence from $P$ to $Q$ measures information-theoretic distance:

$$D_{\text{KL}}(P \| Q) = \sum_{x} P(x) \log_2 \frac{P(x)}{Q(x)}$$

$D_{\text{KL}} \geq 0$ with equality iff $P = Q$ (Gibbs' inequality).

### Bayesian Networks

Here a Bayesian network is a forest: each node has at most one parent, and its **conditional probability table (CPT)** gives $P(X_i \mid \text{parent}(X_i))$. Networks with several parents per node, or with cycles, are refused with an error.

`propagate()` computes exact marginals in one upward and one downward pass (Pearl's message passing). `observe()` records evidence on a node, which then informs its ancestors and descendants alike, and fails if the evidence is impossible under the model.

**Complexity:** $O(n)$ for $n$ nodes.

### Mixture Fitting

`VariationalInference` holds a weighted mixture $q(X) = \sum_c w_c \, q_c(X)$ and moves each component by $\alpha (p(x) - q(x))$ towards a target $p$. This reduces the squared difference; despite the type's name it is not variational inference over a model. `fit()` reports whether the mixture reached the requested tolerance.

### Naive Bayes Classification

With Laplace (add-one) smoothing, the class posterior is:

$$\hat{y} = \arg\max_c \left[\ln P(c) + \sum_{i} \ln P(x_i \mid c)\right]$$

The smoothed feature likelihood is:

$$P(x_i = v \mid c) = \frac{\text{count}(x_i = v, c) + 1}{\text{count}(c) + 3}$$

The $+1$ prevents zero probabilities; the $+3$ reflects the three possible values in the ternary domain.

## Quick Start

```toml
[dependencies]
ternary-bayesian = "0.2"
```

```rust
use ternary_bayesian::{Ternary, TernaryDist, TernaryNaiveBayes};

// Prior: slightly positive
let prior = TernaryDist::new(0.2, 0.3, 0.5).unwrap();
// Likelihood: observed positive with 0.8 reliability
let posterior = prior.update_with_evidence(Ternary::Pos, 0.8).unwrap();
assert!(posterior.p_pos > prior.p_pos);

// KL divergence
let uniform = TernaryDist::uniform();
let kl = prior.kl_divergence(&uniform);

// Naive Bayes classifier
let mut nb = TernaryNaiveBayes::new(3, 2).unwrap(); // 3 features, 2 classes
let training_data = vec![
    (vec![Ternary::Pos, Ternary::Pos, Ternary::Zero], 0),
    (vec![Ternary::Neg, Ternary::Neg, Ternary::Zero], 1),
    (vec![Ternary::Pos, Ternary::Zero, Ternary::Pos], 0),
    (vec![Ternary::Neg, Ternary::Zero, Ternary::Neg], 1),
];
nb.train(&training_data, 2).unwrap();
let predicted = nb.predict(&[Ternary::Pos, Ternary::Pos, Ternary::Pos]);
assert_eq!(predicted, Some(0));
```

## API

| Type | Purpose | Key Methods |
|------|---------|-------------|
| `Ternary` | The $\{-1, 0, +1\}$ value type | `to_i8()`, `from_i8()`, `values()` |
| `TernaryDist` | Probability distribution over ternary values | `new()`, `entropy()`, `map()`, `mean()`, `posterior()`, `kl_divergence()` |
| `CPT` | Conditional probability table | `set()`, `get()`, `default_uniform()` |
| `BayesNode` | Node in a Bayesian network | (fields: name, parents, cpt, prior) |
| `BayesianNetwork` | Forest of ternary variables | `propagate()`, `observe()`, `marginal()` |
| `VariationalInference` | Mixture fitted to a target | `mixture()`, `update()`, `fit()` |
| `TernaryNaiveBayes` | Classifier with Laplace smoothing | `train()`, `predict()` |

## Architecture Notes

Bayesian inference is the probabilistic engine of the SuperInstance conservation law **γ + η = C**. The prior distribution represents the initial allocation of $\gamma$ (belief mass on each ternary value). Observations update the posterior, redistributing mass between $\gamma$ (high-confidence regions) and $\eta$ (uncertainty/entropy).

The entropy of the posterior distribution directly measures $\eta$: high entropy means the evidence was uninformative ($\eta \to C$, conserving uncertainty); low entropy means the evidence was decisive ($\gamma \to C$, concentrating belief). The KL divergence between prior and posterior quantifies the **information gain** — the amount of $\eta$ converted to $\gamma$ by the observation.

## References

- Pearl, J. *Probabilistic Reasoning in Intelligent Systems.* Morgan Kaufmann, 1988. — Bayesian networks and belief propagation.
- Bishop, C.M. *Pattern Recognition and Machine Learning.* Springer, 2006. Ch. 8-10 — Variational inference and graphical models.
- Shannon, C.E. *A Mathematical Theory of Communication.* Bell System Technical Journal 27, 1948. — Entropy and information theory.
- Kullback, S. & Leibler, R.A. *On Information and Sufficiency.* Annals of Mathematical Statistics 22(1), 1951. — KL divergence.
- Domingos, P. & Pazzani, M. *On the Optimality of the Simple Bayesian Classifier under Zero-One Loss.* Machine Learning 29, 1997. — Naive Bayes optimality.

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/ternary-bayesian
- crates.io: https://crates.io/crates/ternary-bayesian
- Sibling crate: [ternary-mud](https://crates.io/crates/ternary-mud)
- Sibling crate: [ternary-coordination](https://crates.io/crates/ternary-coordination)
- Sibling crate: [ternary-gauge-theory](https://crates.io/crates/ternary-gauge-theory)

## License

MIT
