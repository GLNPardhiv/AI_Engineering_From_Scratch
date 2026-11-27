import numpy as np


def condition_number(A):
    U, S, Vt = np.linalg.svd(A)  # noqa: RUF059
    return S[0] / S[-1]
