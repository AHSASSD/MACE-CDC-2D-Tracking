import numpy as np

from shared_triplets import labels, make_triplets, paths, top_incident, track_memberships


def main():
    # Observed 2 belongs to A, but dead-time truth credits it to B as well.
    pairs = np.array([[0,1,1,1,3],[1,2,3,4,4]])
    hits = np.arange(1,6)
    truth = np.array([10,10,10,20,20])
    members = track_memberships(hits,truth,[(2,20)])
    t = make_triplets(pairs,5)
    y, shared, switch = labels(dict(t=t),members,truth,np.ones(pairs.shape[1],bool))
    index = {tuple(hits[row[:3]]):i for i,row in enumerate(t)}
    assert y[index[1,2,3]]
    assert y[index[4,2,5]] and shared[index[4,2,5]]
    assert not y[index[1,2,5]] and switch[index[1,2,5]]
    expected = {(1,2,3),(4,2,5)}
    q = np.full(len(t), .05)
    for route in expected:
        q[index[route]] = .99
    output = paths(t,q,5,min_hits=3,max_hits=3)
    assert {tuple(hits[list(chain)]) for chain in output} == expected
    assert set(top_incident(pairs,np.arange(pairs.shape[1]),1)) == {0,1,3,4}
    print('PASS shared truth, false switch and two independent routes through hit 2',flush=True)


if __name__ == '__main__':
    main()
