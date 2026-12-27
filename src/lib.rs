#![forbid(unsafe_code)]
#![allow(clippy::neg_multiply, clippy::new_without_default)]

//! Bayesian inference for ternary variables on {-1, 0, +1}.
//!
//! Provides prior/posterior distributions, evidence updates, Bayesian networks,
//! conditional probability tables, belief propagation, and variational inference.

use std::collections::HashMap;

/// A ternary value: -1, 0, or +1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ternary {
    Neg,
    Zero,
    Pos,
}

impl Ternary {
    pub fn to_i8(self) -> i8 {
        match self {
            Ternary::Neg => -1,
            Ternary::Zero => 0,
            Ternary::Pos => 1,
        }
    }

    pub fn from_i8(v: i8) -> Option<Self> {
        match v {
            -1 => Some(Ternary::Neg),
            0 => Some(Ternary::Zero),
            1 => Some(Ternary::Pos),
            _ => None,
        }
    }

    pub fn values() -> [Ternary; 3] {
        [Ternary::Neg, Ternary::Zero, Ternary::Pos]
    }
}

/// Probability distribution over ternary values.
#[derive(Debug, Clone)]
pub struct TernaryDist {
    pub p_neg: f64,
    pub p_zero: f64,
    pub p_pos: f64,
}

impl TernaryDist {
    /// Normalised weights; `None` if one is negative or not finite, or all are zero.
    pub fn new(p_neg: f64, p_zero: f64, p_pos: f64) -> Option<Self> {
        let sum = p_neg + p_zero + p_pos;
        let ok = |p: f64| p.is_finite() && p >= 0.0;
        if !(ok(p_neg) && ok(p_zero) && ok(p_pos) && sum.is_finite() && sum > 0.0) {
            return None;
        }
        Some(TernaryDist {
            p_neg: p_neg / sum,
            p_zero: p_zero / sum,
            p_pos: p_pos / sum,
        })
    }

    pub fn uniform() -> Self {
        TernaryDist {
            p_neg: 1.0 / 3.0,
            p_zero: 1.0 / 3.0,
            p_pos: 1.0 / 3.0,
        }
    }

    pub fn probability(&self, val: Ternary) -> f64 {
        match val {
            Ternary::Neg => self.p_neg,
            Ternary::Zero => self.p_zero,
            Ternary::Pos => self.p_pos,
        }
    }

    pub fn entropy(&self) -> f64 {
        let mut h = 0.0;
        for p in &[self.p_neg, self.p_zero, self.p_pos] {
            if *p > 0.0 {
                h -= p * p.log2();
            }
        }
        h
    }

    pub fn map(&self) -> Ternary {
        if self.p_neg >= self.p_zero && self.p_neg >= self.p_pos {
            Ternary::Neg
        } else if self.p_zero >= self.p_pos {
            Ternary::Zero
        } else {
            Ternary::Pos
        }
    }

    pub fn mean(&self) -> f64 {
        -1.0 * self.p_neg + 0.0 * self.p_zero + 1.0 * self.p_pos
    }

    pub fn variance(&self) -> f64 {
        let m = self.mean();
        let e2 = 1.0 * self.p_neg + 0.0 * self.p_zero + 1.0 * self.p_pos;
        e2 - m * m
    }

    /// Posterior after multiplying by a likelihood. `None` if the evidence has
    /// probability zero here, or either argument is invalid.
    pub fn posterior(&self, likelihood: &TernaryDist) -> Option<TernaryDist> {
        TernaryDist::new(
            self.p_neg * likelihood.p_neg,
            self.p_zero * likelihood.p_zero,
            self.p_pos * likelihood.p_pos,
        )
    }

    /// Update on an observation that is right with probability `reliability`.
    /// `None` if that is outside [0, 1] or the observation is impossible here.
    pub fn update_with_evidence(&self, evidence: Ternary, reliability: f64) -> Option<TernaryDist> {
        self.posterior(&observation(evidence, reliability)?)
    }

    /// KL divergence in bits; infinite where `other` rules out what `self` allows.
    pub fn kl_divergence(&self, other: &TernaryDist) -> f64 {
        let mut kl = 0.0;
        for (p, q) in &[
            (self.p_neg, other.p_neg),
            (self.p_zero, other.p_zero),
            (self.p_pos, other.p_pos),
        ] {
            if *p > 0.0 {
                kl += p * (p / q).log2();
            }
        }
        kl
    }
}

/// The likelihood of an observation that is right with probability `reliability`.
fn observation(evidence: Ternary, reliability: f64) -> Option<TernaryDist> {
    if !(0.0..=1.0).contains(&reliability) {
        return None;
    }
    let p = |v| {
        if v == evidence {
            reliability
        } else {
            (1.0 - reliability) / 2.0
        }
    };
    TernaryDist::new(p(Ternary::Neg), p(Ternary::Zero), p(Ternary::Pos))
}

/// Why inference, training or fitting could not be done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayesError {
    /// No node has this index.
    UnknownNode(usize),
    /// A node names more than one parent; a `CPT` can condition on only one.
    MultipleParents(usize),
    /// The parent links contain a cycle.
    Cycle,
    /// A node lacks a CPT row for some parent value.
    MissingRow(usize),
    /// A probability, reliability, rate or size is out of range.
    InvalidInput,
    /// The evidence has probability zero under the model.
    ImpossibleEvidence,
}

impl std::fmt::Display for BayesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BayesError::UnknownNode(i) => write!(f, "no node {i}"),
            BayesError::MultipleParents(i) => {
                write!(f, "node {i}: more than one parent is not supported")
            }
            BayesError::Cycle => write!(f, "parent links contain a cycle"),
            BayesError::MissingRow(i) => write!(f, "node {i}: CPT row missing"),
            BayesError::InvalidInput => write!(f, "invalid input"),
            BayesError::ImpossibleEvidence => write!(f, "evidence has probability zero"),
        }
    }
}

impl std::error::Error for BayesError {}

type Vector = [f64; 3];

fn vector(d: &TernaryDist) -> Result<Vector, BayesError> {
    let d = TernaryDist::new(d.p_neg, d.p_zero, d.p_pos).ok_or(BayesError::InvalidInput)?;
    Ok([d.p_neg, d.p_zero, d.p_pos])
}

fn product(a: Vector, b: Vector) -> Vector {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

/// Scale to sum 1; all zeros means the evidence cannot happen.
fn unit(v: Vector) -> Result<Vector, BayesError> {
    let sum = v[0] + v[1] + v[2];
    if sum > 0.0 {
        Ok([v[0] / sum, v[1] / sum, v[2] / sum])
    } else {
        Err(BayesError::ImpossibleEvidence)
    }
}

/// Conditional probability table for a ternary variable given a parent.
#[derive(Debug, Clone)]
pub struct CPT {
    /// Maps parent value -> distribution for child.
    table: HashMap<Ternary, TernaryDist>,
}

impl CPT {
    pub fn new() -> Self {
        CPT {
            table: HashMap::new(),
        }
    }

    pub fn set(&mut self, parent: Ternary, dist: TernaryDist) {
        self.table.insert(parent, dist);
    }

    pub fn get(&self, parent: Ternary) -> Option<&TernaryDist> {
        self.table.get(&parent)
    }

    pub fn default_uniform() -> Self {
        let mut cpt = CPT::new();
        for v in Ternary::values() {
            cpt.set(v, TernaryDist::uniform());
        }
        cpt
    }
}

/// A node in a Bayesian network.
#[derive(Debug, Clone)]
pub struct BayesNode {
    pub name: String,
    pub parents: Vec<usize>,
    pub cpt: CPT,
    pub prior: TernaryDist,
}

/// A Bayesian network in which each node has at most one parent (a forest),
/// with exact inference by message passing.
#[derive(Debug, Clone)]
pub struct BayesianNetwork {
    pub nodes: Vec<BayesNode>,
    /// Marginals as of the last successful `propagate` or `observe`; before
    /// that, each node's `prior`.
    pub beliefs: Vec<TernaryDist>,
    evidence: Vec<(usize, TernaryDist)>,
}

impl BayesianNetwork {
    /// A node's `prior` is used only if it has no parent.
    pub fn new(nodes: Vec<BayesNode>) -> Self {
        let beliefs = nodes.iter().map(|n| n.prior.clone()).collect();
        BayesianNetwork {
            nodes,
            beliefs,
            evidence: Vec::new(),
        }
    }

    /// Recompute every node's marginal given all observations so far.
    pub fn propagate(&mut self) -> Result<(), BayesError> {
        self.beliefs = self.infer()?;
        Ok(())
    }

    /// Record an observation of a node and update all marginals. On error
    /// nothing changes.
    pub fn observe(
        &mut self,
        node_idx: usize,
        evidence: Ternary,
        reliability: f64,
    ) -> Result<(), BayesError> {
        if node_idx >= self.nodes.len() {
            return Err(BayesError::UnknownNode(node_idx));
        }
        let likelihood = observation(evidence, reliability).ok_or(BayesError::InvalidInput)?;
        self.evidence.push((node_idx, likelihood));
        let result = self.propagate();
        if result.is_err() {
            self.evidence.pop();
        }
        result
    }

    /// The marginal of a node, or `None` if there is no such node.
    pub fn marginal(&self, node_idx: usize) -> Option<&TernaryDist> {
        self.beliefs.get(node_idx)
    }

    fn infer(&self) -> Result<Vec<TernaryDist>, BayesError> {
        let n = self.nodes.len();
        let mut children = vec![Vec::new(); n];
        let mut order = Vec::with_capacity(n);
        let mut rows = vec![[[0.0; 3]; 3]; n];
        for (i, node) in self.nodes.iter().enumerate() {
            match node.parents[..] {
                [] => order.push(i),
                [p] => {
                    children
                        .get_mut(p)
                        .ok_or(BayesError::UnknownNode(p))?
                        .push(i);
                    for (row, value) in rows[i].iter_mut().zip(Ternary::values()) {
                        *row = vector(node.cpt.get(value).ok_or(BayesError::MissingRow(i))?)?;
                    }
                }
                _ => return Err(BayesError::MultipleParents(i)),
            }
        }
        let mut next = 0;
        while next < order.len() {
            order.extend_from_slice(&children[order[next]]);
            next += 1;
        }
        if order.len() != n {
            return Err(BayesError::Cycle);
        }

        let mut local = vec![[1.0; 3]; n];
        for (i, likelihood) in &self.evidence {
            let slot = local.get_mut(*i).ok_or(BayesError::UnknownNode(*i))?;
            *slot = unit(product(*slot, vector(likelihood)?))?;
        }

        // Upwards: what each subtree says about its root, and about the parent.
        let mut lambda = local.clone();
        let mut message = vec![[1.0; 3]; n];
        for &i in order.iter().rev() {
            for &c in &children[i] {
                lambda[i] = unit(product(lambda[i], message[c]))?;
            }
            if !self.nodes[i].parents.is_empty() {
                let m = rows[i].map(|r| r.iter().zip(lambda[i]).map(|(a, b)| a * b).sum());
                message[i] = unit(m)?;
            }
        }

        // Downwards: what everything outside a subtree says about its root.
        let mut pi = vec![[1.0; 3]; n];
        let mut beliefs = vec![TernaryDist::uniform(); n];
        for &i in &order {
            if self.nodes[i].parents.is_empty() {
                pi[i] = vector(&self.nodes[i].prior)?;
            }
            let b = unit(product(pi[i], lambda[i]))?;
            beliefs[i] = TernaryDist {
                p_neg: b[0],
                p_zero: b[1],
                p_pos: b[2],
            };
            // Products of the sibling messages after each child.
            let kids = &children[i];
            let mut after = vec![[1.0; 3]; kids.len() + 1];
            for (k, &c) in kids.iter().enumerate().rev() {
                after[k] = unit(product(after[k + 1], message[c]))?;
            }
            let mut before = unit(product(pi[i], local[i]))?;
            for (k, &c) in kids.iter().enumerate() {
                let from_parent = unit(product(before, after[k + 1]))?;
                let mut down = [0.0; 3];
                for (weight, row) in from_parent.iter().zip(rows[c]) {
                    for (d, p) in down.iter_mut().zip(row) {
                        *d += weight * p;
                    }
                }
                pi[c] = unit(down)?;
                before = unit(product(before, message[c]))?;
            }
        }
        Ok(beliefs)
    }
}

/// Largest number of mixture components.
pub const MAX_COMPONENTS: usize = 10_000;
/// Largest number of features times classes in a classifier.
pub const MAX_PARAMETERS: usize = 1_000_000;

/// A mixture of ternary distributions nudged towards a target. It reduces the
/// squared difference; it does not minimise a variational bound.
pub struct VariationalInference {
    pub distributions: Vec<TernaryDist>,
    pub weights: Vec<f64>,
}

impl VariationalInference {
    /// `None` unless `1 <= n_components <= MAX_COMPONENTS`.
    pub fn new(n_components: usize) -> Option<Self> {
        if n_components == 0 || n_components > MAX_COMPONENTS {
            return None;
        }
        Some(VariationalInference {
            distributions: vec![TernaryDist::uniform(); n_components],
            weights: vec![1.0 / n_components as f64; n_components],
        })
    }

    /// The weighted mixture; `None` if the parts or weights are invalid.
    pub fn mixture(&self) -> Option<TernaryDist> {
        if self.weights.len() != self.distributions.len()
            || self.weights.iter().any(|w| !(w.is_finite() && *w >= 0.0))
        {
            return None;
        }
        let mut total = [0.0; 3];
        for (dist, w) in self.distributions.iter().zip(&self.weights) {
            let v = vector(dist).ok()?;
            for (t, p) in total.iter_mut().zip(v) {
                *t += p * w;
            }
        }
        TernaryDist::new(total[0], total[1], total[2])
    }

    /// One step at rate `0 < lr <= 1`. Returns the total change.
    pub fn update(&mut self, target: &TernaryDist, lr: f64) -> Result<f64, BayesError> {
        if !(lr > 0.0 && lr <= 1.0) {
            return Err(BayesError::InvalidInput);
        }
        let target = vector(target)?;
        let mix = vector(&self.mixture().ok_or(BayesError::InvalidInput)?)?;
        let mut total_change = 0.0;
        for d in &mut self.distributions {
            let old = [d.p_neg, d.p_zero, d.p_pos];
            let mut new = [0.0; 3];
            for k in 0..3 {
                new[k] = (old[k] + lr * (target[k] - mix[k])).max(1e-8);
            }
            let new = unit(new)?;
            total_change += (0..3).map(|k| (new[k] - old[k]).abs()).sum::<f64>();
            (d.p_neg, d.p_zero, d.p_pos) = (new[0], new[1], new[2]);
        }
        Ok(total_change)
    }

    /// Update until the mixture is within `tolerance` (summed absolute
    /// difference) of the target. `Ok(None)` if that was not reached.
    pub fn fit(
        &mut self,
        target: &TernaryDist,
        lr: f64,
        max_iters: usize,
        tolerance: f64,
    ) -> Result<Option<usize>, BayesError> {
        let goal = vector(target)?;
        for i in 1..=max_iters.min(1_000_000) {
            self.update(target, lr)?;
            let mix = vector(&self.mixture().ok_or(BayesError::InvalidInput)?)?;
            if (0..3).map(|k| (mix[k] - goal[k]).abs()).sum::<f64>() <= tolerance {
                return Ok(Some(i));
            }
        }
        Ok(None)
    }
}

/// Naive Bayes classifier with ternary features.
pub struct TernaryNaiveBayes {
    /// P(class), one per class.
    pub class_priors: Vec<f64>,
    pub feature_likelihoods: Vec<Vec<TernaryDist>>, // feature_idx -> class -> likelihood
}

impl TernaryNaiveBayes {
    /// `None` for no classes or more than `MAX_PARAMETERS` parameters.
    pub fn new(n_features: usize, n_classes: usize) -> Option<Self> {
        if n_classes == 0
            || n_features > MAX_PARAMETERS
            || n_features.max(1).checked_mul(n_classes)? > MAX_PARAMETERS
        {
            return None;
        }
        Some(TernaryNaiveBayes {
            class_priors: vec![1.0 / n_classes as f64; n_classes],
            feature_likelihoods: vec![vec![TernaryDist::uniform(); n_classes]; n_features],
        })
    }

    /// Fit from labelled rows, with add-one smoothing of the features. Empty
    /// data, a wrong row length or a class out of range changes nothing.
    pub fn train(
        &mut self,
        data: &[(Vec<Ternary>, usize)],
        n_classes: usize,
    ) -> Result<(), BayesError> {
        let n_features = self.feature_likelihoods.len();
        if data.is_empty()
            || Self::new(n_features, n_classes).is_none()
            || data
                .iter()
                .any(|(f, c)| f.len() != n_features || *c >= n_classes)
        {
            return Err(BayesError::InvalidInput);
        }
        let mut class_counts = vec![0usize; n_classes];
        let mut feature_counts = vec![vec![[1usize; 3]; n_classes]; n_features];
        for (features, class) in data {
            class_counts[*class] += 1;
            for (counts, feat) in feature_counts.iter_mut().zip(features) {
                counts[*class][(feat.to_i8() + 1) as usize] += 1;
            }
        }
        self.class_priors = class_counts
            .iter()
            .map(|&c| c as f64 / data.len() as f64)
            .collect();
        self.feature_likelihoods = feature_counts
            .iter()
            .map(|classes| {
                classes
                    .iter()
                    .map(|c| {
                        let sum = (c[0] + c[1] + c[2]) as f64;
                        TernaryDist {
                            p_neg: c[0] as f64 / sum,
                            p_zero: c[1] as f64 / sum,
                            p_pos: c[2] as f64 / sum,
                        }
                    })
                    .collect()
            })
            .collect();
        Ok(())
    }

    /// The most probable class. `None` for a wrong number of features or if
    /// every class has probability zero.
    pub fn predict(&self, features: &[Ternary]) -> Option<usize> {
        if features.len() != self.feature_likelihoods.len() {
            return None;
        }
        let mut best = None;
        let mut best_score = f64::NEG_INFINITY;
        for (c, prior) in self.class_priors.iter().enumerate() {
            let mut score = prior.ln();
            for (classes, feat) in self.feature_likelihoods.iter().zip(features) {
                score += classes.get(c)?.probability(*feat).ln();
            }
            if score > best_score {
                best_score = score;
                best = Some(c);
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ternary_to_i8() {
        assert_eq!(Ternary::Neg.to_i8(), -1);
        assert_eq!(Ternary::Zero.to_i8(), 0);
        assert_eq!(Ternary::Pos.to_i8(), 1);
    }

    #[test]
    fn test_ternary_from_i8() {
        assert_eq!(Ternary::from_i8(-1), Some(Ternary::Neg));
        assert_eq!(Ternary::from_i8(0), Some(Ternary::Zero));
        assert_eq!(Ternary::from_i8(1), Some(Ternary::Pos));
        assert_eq!(Ternary::from_i8(2), None);
    }

    #[test]
    fn test_uniform_distribution() {
        let d = TernaryDist::uniform();
        assert!((d.p_neg - 1.0 / 3.0).abs() < 1e-10);
        assert!((d.p_zero - 1.0 / 3.0).abs() < 1e-10);
        assert!((d.p_pos - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_distribution_creation() {
        let d = TernaryDist::new(1.0, 2.0, 3.0).unwrap();
        assert!((d.p_neg - 1.0 / 6.0).abs() < 1e-10);
        assert!((d.p_zero - 2.0 / 6.0).abs() < 1e-10);
        assert!((d.p_pos - 3.0 / 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_distribution_invalid() {
        assert!(TernaryDist::new(-1.0, 1.0, 1.0).is_none());
        assert!(TernaryDist::new(0.0, 0.0, 0.0).is_none());
    }

    #[test]
    fn test_entropy_uniform() {
        let d = TernaryDist::uniform();
        assert!((d.entropy() - (3.0f64.log2())).abs() < 1e-10);
    }

    #[test]
    fn test_entropy_deterministic() {
        let d = TernaryDist::new(0.0, 1.0, 0.0).unwrap();
        assert!(d.entropy().abs() < 1e-10);
    }

    #[test]
    fn test_map() {
        let d = TernaryDist::new(0.1, 0.7, 0.2).unwrap();
        assert_eq!(d.map(), Ternary::Zero);
    }

    #[test]
    fn test_mean() {
        let d = TernaryDist::new(0.5, 0.0, 0.5).unwrap();
        assert!(d.mean().abs() < 1e-10);
    }

    #[test]
    fn test_variance() {
        let d = TernaryDist::new(0.5, 0.0, 0.5).unwrap();
        assert!((d.variance() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_posterior_update() {
        let prior = TernaryDist::uniform();
        let likelihood = TernaryDist::new(0.8, 0.1, 0.1).unwrap();
        let post = prior.posterior(&likelihood).unwrap();
        assert!(post.p_neg > 0.5);
    }

    #[test]
    fn test_evidence_update() {
        let prior = TernaryDist::uniform();
        let post = prior.update_with_evidence(Ternary::Pos, 0.9).unwrap();
        assert!(post.p_pos > 0.5);
        assert!(post.p_pos < 1.0);
    }

    #[test]
    fn test_kl_divergence_same() {
        let d = TernaryDist::uniform();
        assert!(d.kl_divergence(&d).abs() < 1e-10);
    }

    #[test]
    fn test_cpt() {
        let mut cpt = CPT::new();
        cpt.set(Ternary::Neg, TernaryDist::new(0.7, 0.2, 0.1).unwrap());
        assert!(cpt.get(Ternary::Neg).unwrap().p_neg > 0.5);
        assert!(cpt.get(Ternary::Pos).is_none());
    }

    #[test]
    fn test_bayesian_network_propagation() {
        let node_a = BayesNode {
            name: "A".into(),
            parents: vec![],
            cpt: CPT::new(),
            prior: TernaryDist::new(0.1, 0.3, 0.6).unwrap(),
        };
        let mut cpt_b = CPT::new();
        cpt_b.set(Ternary::Neg, TernaryDist::new(0.6, 0.3, 0.1).unwrap());
        cpt_b.set(Ternary::Zero, TernaryDist::new(0.2, 0.6, 0.2).unwrap());
        cpt_b.set(Ternary::Pos, TernaryDist::new(0.1, 0.2, 0.7).unwrap());
        let node_b = BayesNode {
            name: "B".into(),
            parents: vec![0],
            cpt: cpt_b,
            prior: TernaryDist::uniform(),
        };
        let mut net = BayesianNetwork::new(vec![node_a, node_b]);
        net.propagate().unwrap();
        // B should shift toward Pos since A is biased Pos
        assert!(net.beliefs[1].p_pos > net.beliefs[1].p_neg);
    }

    #[test]
    fn test_bayesian_network_observe() {
        let node_a = BayesNode {
            name: "A".into(),
            parents: vec![],
            cpt: CPT::new(),
            prior: TernaryDist::uniform(),
        };
        let mut net = BayesianNetwork::new(vec![node_a]);
        net.observe(0, Ternary::Pos, 0.95).unwrap();
        assert!(net.marginal(0).unwrap().p_pos > 0.9);
    }

    #[test]
    fn test_variational_inference() {
        let mut vi = VariationalInference::new(3).unwrap();
        let target = TernaryDist::new(0.1, 0.2, 0.7).unwrap();
        assert!(vi.fit(&target, 0.1, 1000, 1e-6).unwrap().is_some());
        let mix = vi.mixture().unwrap();
        assert!((mix.p_pos - 0.7).abs() < 0.1);
    }

    #[test]
    fn test_variational_mixture() {
        let vi = VariationalInference::new(2).unwrap();
        let mix = vi.mixture().unwrap();
        assert!((mix.p_neg - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_naive_bayes_train_predict() {
        let data = vec![
            (vec![Ternary::Neg, Ternary::Neg], 0),
            (vec![Ternary::Neg, Ternary::Zero], 0),
            (vec![Ternary::Pos, Ternary::Pos], 1),
            (vec![Ternary::Pos, Ternary::Zero], 1),
            (vec![Ternary::Zero, Ternary::Zero], 2),
        ];
        let mut nb = TernaryNaiveBayes::new(2, 3).unwrap();
        nb.train(&data, 3).unwrap();
        let pred = nb.predict(&[Ternary::Neg, Ternary::Neg]);
        assert_eq!(pred, Some(0));
    }

    #[test]
    fn test_probability_accessor() {
        let d = TernaryDist::new(0.2, 0.5, 0.3).unwrap();
        assert!((d.probability(Ternary::Neg) - 0.2).abs() < 1e-10);
        assert!((d.probability(Ternary::Zero) - 0.5).abs() < 1e-10);
        assert!((d.probability(Ternary::Pos) - 0.3).abs() < 1e-10);
    }

    #[test]
    fn test_multiple_evidence_updates() {
        let mut d = TernaryDist::uniform();
        d = d.update_with_evidence(Ternary::Pos, 0.8).unwrap();
        d = d.update_with_evidence(Ternary::Pos, 0.8).unwrap();
        d = d.update_with_evidence(Ternary::Pos, 0.8).unwrap();
        assert!(d.p_pos > 0.9);
    }
}
