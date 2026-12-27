fn main() {
    use ternary_bayesian::{Ternary, TernaryDist, TernaryNaiveBayes};

    // Prior: slightly positive
    let prior = TernaryDist::new(0.2, 0.3, 0.5).unwrap();
    // Likelihood: observed positive with 0.8 reliability
    let posterior = prior.update_with_evidence(Ternary::Pos, 0.8).unwrap();
    assert!(posterior.p_pos > prior.p_pos);

    // KL divergence
    let uniform = TernaryDist::uniform();
    let kl = prior.kl_divergence(&uniform);
    println!("KL(prior || uniform) = {kl:.4}");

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
}
