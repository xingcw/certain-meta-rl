"""JAX port of CERTAIN (FOCAL + CERTAIN) on top of gentle_jax.

gentle_jax supplies the flax networks, the offline dataset loader, the
functional Point-Robot env and the SAC data generator; this package adds the
CERTAIN-specific pieces (FOCAL + heteroscedastic representation loss,
uncertainty-weighted task inference, the z0 context-collecting policy with the
uncertainty-penalized Q target, and the one-shot evaluation protocols).

gentle_jax is imported from a sibling checkout (GENTLE_DIR, default
~/projects/gentle); it is appended to sys.path so this repo's own rlkit stays
first on the path.
"""
import os
import sys

GENTLE_DIR = os.environ.get('GENTLE_DIR', os.path.expanduser('~/projects/gentle'))
if GENTLE_DIR not in sys.path:
    sys.path.append(GENTLE_DIR)

import gentle_jax  # noqa: E402,F401  sets matmul precision and the torch-first CUDA workaround
