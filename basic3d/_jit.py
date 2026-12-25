"""numba when installed, plain Python otherwise (same results, about 100x slower)."""
try:
    from numba import njit as _njit

    def njit(f):
        return _njit(cache=False, fastmath=False)(f)
except ImportError:
    def njit(f):
        return f
