from itertools import combinations

import numpy as np

from deadtime_graph import compatible_labels
from prepare_deadtime_overlay import replay


def test_shared_deadtime_case():
    removed, shared = replay([
        (1, 0., 1, 10, True), (2, 0., 2, 10, True), (2, 80., 6, 20, True),
        (2, 100., 7, 30, True), (3, 0., 3, 10, True), (4, 80., 4, 20, True),
        (5, 80., 5, 20, True),
    ], 100.)
    assert removed == [6] and shared == [(2, 20)]
    hits = np.array([1, 2, 3, 4, 5, 7])
    truth = np.array([10, 10, 10, 20, 20, 30])
    edges = np.array(list(combinations(range(len(hits)), 2))).T
    y, extra = compatible_labels(edges, truth, hits, shared)
    label = {tuple(hits[pair]): (bool(ok), bool(new)) for pair, ok, new in zip(edges.T, y, extra)}
    assert label[1, 2] == (True, False)
    assert label[2, 4] == label[2, 5] == (True, True)
    assert label[4, 5] == (True, False)
    assert label[1, 5] == label[2, 7] == (False, False)


if __name__ == '__main__':
    test_shared_deadtime_case()
    print('PASS: shared edges, skip edge, route isolation, and nonextending dead time')
