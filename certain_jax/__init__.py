"""JAX port of CERTAIN (FOCAL + CERTAIN) on top of gentle_jax.

gentle_jax supplies the flax networks, the offline dataset loader, the
functional Point-Robot env and the SAC data generator; this package adds the
CERTAIN-specific pieces (FOCAL + heteroscedastic representation loss,
uncertainty-weighted task inference, the z0 context-collecting policy with the
uncertainty-penalized Q target, and the one-shot evaluation protocols).

gentle_jax is imported from a sibling checkout: $GENTLE_DIR when set,
otherwise the first of a few usual locations that actually holds the package.
It is appended to sys.path so this repo's own rlkit stays first on the path.
"""
import os
import sys

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CANDIDATES = [os.environ.get('GENTLE_DIR'),
               os.path.join(os.path.dirname(_HERE), 'gentle-meta-rl'),
               os.path.expanduser('~/gentle-meta-rl'),
               os.path.expanduser('~/projects/gentle')]


def _find_gentle():
    for path in _CANDIDATES:
        if path and os.path.isfile(os.path.join(path, 'gentle_jax', '__init__.py')):
            return path
    raise ImportError(
        'gentle_jax not found; set GENTLE_DIR to a gentle-meta-rl checkout '
        f'(tried {[p for p in _CANDIDATES if p]})')


GENTLE_DIR = _find_gentle()
if GENTLE_DIR not in sys.path:
    sys.path.append(GENTLE_DIR)

import gentle_jax  # noqa: E402,F401  sets matmul precision and the torch-first CUDA workaround
