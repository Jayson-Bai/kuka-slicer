import numpy as np


def uniform_spaced(n):
    """
    Calculate parameters using the uniform spaced method.

    :param n: the number of the data points
    :return: parameters
    """
    parameters = np.linspace(0, 1, n)
    return parameters


def chord_length(n, P):
    """
    Calculate parameters using the chord length method.

    :param n: the number of the data points
    :param P: data points
    :return: parameters
    """
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    arr = np.asarray(P, dtype=np.float64)
    diffs = np.diff(arr[:, :n], axis=1)
    seg = np.sqrt(np.sum(diffs * diffs, axis=0))
    parameters = np.empty(n, dtype=np.float64)
    parameters[0] = 0.0
    np.cumsum(seg, out=parameters[1:])
    parameters[1:] /= parameters[-1]
    return parameters


def centripetal(n, P):
    """
    Calculate parameters using the centripetal method.

    :param n: the number of the data points
    :param P: data points
    :return: parameters
    """
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    arr = np.asarray(P, dtype=np.float64)
    diffs = np.diff(arr[:, :n], axis=1)
    seg = np.power(np.sqrt(np.sum(diffs * diffs, axis=0)), 0.5)
    parameters = np.empty(n, dtype=np.float64)
    parameters[0] = 0.0
    np.cumsum(seg, out=parameters[1:])
    parameters[1:] /= parameters[-1]
    return parameters


def knot_vector(param, k, N):
    """
    Generate knot vector.

    :param param: parameters
    :param k: degree
    :param N: the number of data points
    :return: knot vector
    """
    m = N + k
    knot = np.zeros((1, m + 1))
    for i in range(k + 1):
        knot[0][i] = 0
    for i in range(m - k, m + 1):
        knot[0][i] = 1
    for i in range(k + 1, m - k):
        for j in range(i - k, i):
            knot[0][i] = knot[0][i] + param[j]
        knot[0][i] = knot[0][i] / k
    return knot[0]
