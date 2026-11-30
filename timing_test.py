import time

import jax
import equinox as eqx

from hyrex.hyrex import recomb_model
from hyrex.cosmology import recomb_args

recomb = recomb_model()
args = recomb_args(recomb, h=0.67, omega_b=0.02236, omega_cdm=0.12, Neff=3.045, YHe=0.245)
args = jax.device_put(args, jax.devices('cpu')[0])
run = eqx.filter_jit(recomb)

for i in range(5):
    start = time.time()
    res = run(args)
    jax.block_until_ready(res)
    print("HyRex passed in {0} seconds".format(time.time()-start))
