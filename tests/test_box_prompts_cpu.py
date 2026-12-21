"""CPU test for the candidate clusters of script/sam_box_prompts.py.  Run: python tests/test_box_prompts_cpu.py"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "script"))

from sam_box_prompts import candidate_clusters  # noqa: E402


def blob(center, n, r, rng):
    return np.asarray(center) + rng.uniform(-r, r, (n, 3))


def test_touching_small_groups_cluster_floor_and_far_object_do_not():
    rng = np.random.default_rng(0)
    floor = np.c_[rng.uniform(-5, 5, (20000, 2)), np.zeros(20000)][:, [0, 2, 1]]   # big: never a candidate
    body = blob([0, 0.5, 0], 3000, 0.2, rng)
    wing = blob([0.38, 0.5, 0], 1500, 0.2, rng)                                       # overlaps the body
    other = blob([3, 0.5, 3], 3000, 0.2, rng)                                         # separate object
    xyz = np.concatenate([floor, body, wing, other]).astype(np.float32)
    ids = np.repeat([0, 1, 2, 3], [len(floor), len(body), len(wing), len(other)])
    clusters = candidate_clusters(xyz, ids, np.ones(len(xyz)))
    assert [c.tolist() for c in clusters] == [[1, 2]], clusters


if __name__ == "__main__":
    test_touching_small_groups_cluster_floor_and_far_object_do_not()
    print("ok")
