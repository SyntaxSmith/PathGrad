"""Check the archived A–BO score against a fixed-path Gaussian likelihood."""
import jax
import jax.numpy as jnp
import numpy as np

from langevin_reweight import langevin
from paths import RESULTS
from records import require_finite, write_json


def run():
    # No equilibrium assumption: this checks the conditional dynamical score.
    energy = lambda p, x: p * jnp.sum(x*x) / 2
    p, dt, gamma, temperature, mass = 0.7, 0.02, 0.4, 1.2, 1.0
    x = jnp.ones((4, 2, 3)) * 0.3
    v = jnp.zeros_like(x)
    key = jax.random.key(73)
    xn, vn, scores, xs = langevin(energy, p, x, v, key, dt, gamma, temperature, mass, 12)
    # x(t+1)=x(t)+dt*v(t); the last velocity is returned separately.
    before = jnp.concatenate([v[None], jnp.diff(xs, axis=0)/dt], axis=0)
    after = jnp.concatenate([before[1:], vn[None]], axis=0)
    c0 = jnp.exp(-gamma*dt)
    c2 = (1-c0)/(gamma*mass)
    variance = (1-c0*c0)*temperature/mass

    def log_density(theta):
        mean = c0*before - c2*theta*xs
        return -jnp.sum((after-mean)**2/(2*variance), axis=(0, 2, 3))

    expected = jax.jacfwd(log_density)(p)
    np.testing.assert_allclose(scores, expected, rtol=3e-5, atol=3e-5)
    require_finite(xn, vn, xs, scores)
    result = dict(status="pass", replicas=4, steps=12,
                  max_score_error=float(jnp.max(jnp.abs(scores-expected))),
                  check="dynamical score equals fixed-path log-transition derivative")
    write_json(RESULTS / "kernel_check.json", result)
    print("A–BO conditional path-score check passed", flush=True)


if __name__ == "__main__":
    run()
