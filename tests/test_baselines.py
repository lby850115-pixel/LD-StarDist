import numpy as np

from ld_stardist.baselines import _remove_small_labeled_objects


def test_labeled_area_filter_preserves_adjacent_instances() -> None:
    labels = np.zeros((6, 8), dtype=np.uint32)
    labels[1:5, 1:3] = 1
    labels[1:5, 3:5] = 2
    labels[1:3, 6:8] = 3

    filtered = _remove_small_labeled_objects(labels, min_area=5)

    assert set(np.unique(filtered)) == {0, 1, 2}
    assert filtered[2, 2] != filtered[2, 3]
    assert np.all(filtered[1:3, 6:8] == 0)
