"""Self-checks of partitions.py: the dynamic programme against full enumeration, constrained variants, counts.

    python -m lib.readout.checks        (from /home/user/tamas/models)
"""

from math import comb, factorial

import numpy as np

from . import partitions as pt


def run(seed=0, n_random=200):
    rng = np.random.default_rng(seed)
    n_checks = 0
    # 1. DP == enumeration on random additive costs, unconstrained and constrained
    for L, C, allowed in ((12, 4, None), (10, 3, None), (12, 4, range(1, 5)), (14, 5, {2, 3, 4}), (9, 9, None), (9, 1, None)):
        for _ in range(n_random):
            I, _, _ = pt.intervals(L)
            w = rng.random(I.size) * rng.integers(1, 4)       # random positive interval costs
            dp = pt.optimal_partitions(w, L, C, allowed)
            bf, bf_cuts = pt.brute_force(w, L, C, allowed)
            if bf_cuts is None:
                assert C not in dp
                continue
            assert np.isclose(dp[C][0], bf, rtol=0, atol=1e-12), (L, C, dp[C], bf)
            assert np.isclose(pt.partition_cost(w, dp[C][1], L), bf, rtol=0, atol=1e-12)
            n_checks += 1
    # 2. counts used in issue #3
    assert comb(59, 12) == 1_119_487_075_980
    seqs = pt.multiset_width_sequences({2: 4, 3: 4, 8: 5})
    assert len(seqs) == factorial(13) // (factorial(4) * factorial(4) * factorial(5)) == 90_090
    assert np.all(seqs.sum(1) == 60) and len(np.unique(seqs, axis=0)) == len(seqs)
    assert pt.width_compositions(60, 13, {2, 3, 8}) == [{2: 4, 3: 4, 8: 5}]
    # 3. baselines are valid partitions
    for cuts in (pt.near_uniform(60, 13), pt.geometric(60, 13, 1.2), pt.equal_quantiles(rng.random(60), 13)):
        pt.check_partition(cuts, 60, 13)
    return n_checks


if __name__ == "__main__":
    n = run()
    print(f"partitions: {n} random DP-vs-enumeration checks passed; counts 1 119 487 075 980 and 90 090 confirmed")
