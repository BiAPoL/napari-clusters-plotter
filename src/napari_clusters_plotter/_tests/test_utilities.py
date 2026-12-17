from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest

from napari_clusters_plotter._utilities import _get_unique_values


class ArrayLike:
    def __init__(self, data):
        self.data = np.asarray(data)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.data, dtype=dtype)


@pytest.mark.parametrize("array_type", [np.asarray, da.from_array, ArrayLike])
@pytest.mark.parametrize("multiscale", [False, True])
def test_get_unique_values(array_type, multiscale):
    data = array_type([[2, 0], [1, 2]])
    if multiscale:
        data = [data, array_type([[3]])]
    layer = SimpleNamespace(data=data, multiscale=multiscale)

    np.testing.assert_array_equal(_get_unique_values(layer), [0, 1, 2])
