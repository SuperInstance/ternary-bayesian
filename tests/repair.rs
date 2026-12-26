#![allow(clippy::needless_range_loop)]
use ternary_bayesian::*;

struct Rng(u64);
impl Rng {
    fn weight(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        1.0 + ((self.0 >> 40) % 100) as f64
    }
    fn dist(&mut self) -> TernaryDist {
        TernaryDist::new(self.weight(), self.weight(), self.weight()).unwrap()
    }
}

fn node(parents: Vec<usize>, rng: &mut Rng) -> BayesNode {
    let mut cpt = CPT::new();
    for v in Ternary::values() {
        cpt.set(v, rng.dist());
    }
    BayesNode {
        name: "n".into(),
        parents,
        cpt,
        prior: rng.dist(),
    }
}

/// Marginals by summing the joint over all 3^n assignments.
fn enumerate(nodes: &[BayesNode], seen: &[(usize, Ternary, f64)]) -> Vec<[f64; 3]> {
    let n = nodes.len();
    let mut out = vec![[0.0; 3]; n];
    for code in 0..3usize.pow(n as u32) {
        let x: Vec<Ternary> = (0..n)
            .map(|i| Ternary::values()[code / 3usize.pow(i as u32) % 3])
            .collect();
        let mut p = 1.0;
        for (i, node) in nodes.iter().enumerate() {
            p *= match node.parents.first() {
                Some(&j) => node.cpt.get(x[j]).unwrap().probability(x[i]),
                None => node.prior.probability(x[i]),
            };
        }
        for &(i, v, r) in seen {
            p *= if x[i] == v { r } else { (1.0 - r) / 2.0 };
        }
        for i in 0..n {
            out[i][(x[i].to_i8() + 1) as usize] += p;
        }
    }
    for row in &mut out {
        let sum: f64 = row.iter().sum();
        row.iter_mut().for_each(|p| *p /= sum);
    }
    out
}

#[test]
fn inference_matches_enumeration() {
    let mut rng = Rng(3);
    for case in 0..300 {
        let n = 2 + case % 5;
        // Node i hangs from an earlier node or is a root; order is reversed so
        // that children come before parents.
        let mut nodes: Vec<BayesNode> = (0..n)
            .map(|i| {
                let parent = (rng.weight() as usize) % (i + 1);
                node(
                    if parent < i {
                        vec![n - 1 - parent]
                    } else {
                        vec![]
                    },
                    &mut rng,
                )
            })
            .collect();
        nodes.reverse();
        let mut net = BayesianNetwork::new(nodes.clone());
        net.propagate().unwrap();
        let mut seen = Vec::new();
        for _ in 0..case % 4 {
            let i = rng.weight() as usize % n;
            let v = Ternary::values()[rng.weight() as usize % 3];
            let r = rng.weight() / 101.0;
            net.observe(i, v, r).unwrap();
            seen.push((i, v, r));
        }
        let want = enumerate(&nodes, &seen);
        for i in 0..n {
            for (k, v) in Ternary::values().into_iter().enumerate() {
                let got = net.marginal(i).unwrap().probability(v);
                assert!(
                    (got - want[i][k]).abs() < 1e-9,
                    "case {case} node {i}: {got} {}",
                    want[i][k]
                );
            }
        }
    }
}

#[test]
fn unsupported_and_broken_networks_are_errors() {
    let mut rng = Rng(5);
    let mut two = BayesianNetwork::new(vec![
        node(vec![], &mut rng),
        node(vec![], &mut rng),
        node(vec![0, 1], &mut rng),
    ]);
    assert_eq!(two.propagate(), Err(BayesError::MultipleParents(2)));
    let mut cycle = BayesianNetwork::new(vec![node(vec![1], &mut rng), node(vec![0], &mut rng)]);
    assert_eq!(cycle.propagate(), Err(BayesError::Cycle));
    let mut dangling = BayesianNetwork::new(vec![node(vec![7], &mut rng)]);
    assert_eq!(dangling.propagate(), Err(BayesError::UnknownNode(7)));
    assert!(dangling.marginal(3).is_none());
}

#[test]
fn impossible_evidence_changes_nothing() {
    let mut rng = Rng(9);
    let mut root = node(vec![], &mut rng);
    root.prior = TernaryDist::new(0.0, 0.0, 1.0).unwrap();
    let mut net = BayesianNetwork::new(vec![root]);
    assert_eq!(
        net.observe(0, Ternary::Neg, 1.0),
        Err(BayesError::ImpossibleEvidence)
    );
    assert_eq!(net.marginal(0).unwrap().p_pos, 1.0);
    assert_eq!(
        net.observe(0, Ternary::Neg, 2.0),
        Err(BayesError::InvalidInput)
    );
}

#[test]
fn invalid_numbers_are_refused() {
    assert!(TernaryDist::new(f64::NAN, 1.0, 1.0).is_none());
    assert!(TernaryDist::new(f64::INFINITY, 1.0, 1.0).is_none());
    let sure = TernaryDist::new(0.0, 0.0, 1.0).unwrap();
    let not = TernaryDist::new(1.0, 1.0, 0.0).unwrap();
    assert!(sure.posterior(&not).is_none());
    assert_eq!(sure.kl_divergence(&not), f64::INFINITY);
    assert!(TernaryDist::uniform()
        .update_with_evidence(Ternary::Pos, 1.5)
        .is_none());
}

#[test]
fn mixture_and_classifier_refuse_bad_input() {
    assert!(VariationalInference::new(0).is_none());
    let mut vi = VariationalInference::new(2).unwrap();
    let target = TernaryDist::new(0.1, 0.2, 0.7).unwrap();
    assert_eq!(vi.fit(&target, 0.001, 3, 1e-6), Ok(None));
    assert!(vi.update(&target, f64::NAN).is_err());
    let mut nb = TernaryNaiveBayes::new(1, 2).unwrap();
    assert!(nb.train(&[(vec![Ternary::Pos], 5)], 2).is_err());
    assert!(nb.train(&[], 2).is_err());
    assert_eq!(nb.predict(&[]), None);
}
