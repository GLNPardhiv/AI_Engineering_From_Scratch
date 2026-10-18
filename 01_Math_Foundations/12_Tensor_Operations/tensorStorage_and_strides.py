from functools import reduce

import numpy as np


class Tensor:
    def __init__(self, data, shape=None):
        if isinstance(data, (list, tuple)):
            self._data, self._shape = self._flatten_nested(data) # type: ignore
        elif isinstance(data, np.ndarray):
            self._data = data.flatten().tolist()
            self._shape = tuple(data.shape)
        else:
            self._data = [data]
            self._shape = ()

        if shape is not None:
            total = reduce(lambda a, b: a * b, shape, 1)
            if total != len(self._data):
                raise ValueError(f"Cannot reshape {len(self._data)} elements into shape {shape}")

            self._shape = tuple(shape)

        self._strides = self._compute_strides(self._shape)

    @staticmethod
    def _compute_strides(shape):
        if len(shape) == 0:
            return ()

        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]

        return tuple(strides)

# Reshape, squeeze, unsqueeze
t = Tensor(list(range(12)), shape=(2, 6))
r = t.reshape((3, 4)) # type: ignore
r = t.reshape((-1, 3)) # type: ignore

t = Tensor(list(range(6)), shape=(1, 3, 1, 2))
s = t.squeeze() # type: ignore
v = Tensor([1, 2, 3])
u = v.unsqueeze(0) # type: ignore

# Transpose and permute
mat = Tensor(list(range(6)), shape=(2, 3))
tr = mat.transpose(0, 1) # type: ignore

t4d = Tensor(list(range(24)), shape=(1, 2, 3, 4))
perm = t4d.permute((0, 2, 3, 1)) # type: ignore

# Element-wise operations and reductions
a = Tensor([[1, 2], [3, 4]])
b = Tensor([[10, 20], [30, 40]])
c = a + b # type: ignore
d = a * 2 # type: ignore
s = a.sum(axis=0) # type: ignore
