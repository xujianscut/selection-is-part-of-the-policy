"""Revision: per-step inference latency of DV* vs N (planner sampling + critic + selection + inverse dynamics).
usage: python latency_dv.py <dv_script> --env_name E --seed 0 --mode eval  (other flags as the DV script)
Replaces evaluation.evaluate by a timing routine on one fixed observation; no environment rollouts."""
import os, sys, json, time, runpy
import numpy as np
import jax, jax.numpy as jnp
import evaluation

OUT = os.path.join(os.environ['WORKDIR'], 'PG', 'latency_dv.jsonl')


def timed(planner, policy, critic, planner_model, policy_model, rng, config, env, normalizer):
    obs = normalizer.normalize(env.reset())
    dev = str(jax.devices()[0])
    for N in [1, 5, 10, 50, 200, 500]:
        for rule in ['argmax', 'soft']:
            def step(rng):
                k1, k2, k3, rng = jax.random.split(rng, 4)
                o = jnp.repeat(jnp.expand_dims(obs, 0), N, 0)
                traj = planner.sample(o, model=planner_model, solver=config.planner_solver, planner_horizon=config.planner_horizon,
                                      n_samples=N, sample_steps=config.planner_sampling_steps, temperature=config.planner_temperature, rng=k1)
                v = critic.eval_forward(traj).reshape(-1)
                if rule == 'argmax':
                    idx = jnp.argmax(v)
                else:
                    z = (v - v.mean()) / (v.std() + 1e-6)
                    idx = jax.random.categorical(k3, z / 0.5)
                tr = jnp.expand_dims(traj[idx], 0)
                op = jnp.expand_dims(obs, 0); nx = tr[:, 1, :]
                if config.rebase_policy:
                    nx = jnp.concatenate((nx[:, :2] - op[:, :2], nx[:, 2:]), axis=1)
                    op = jnp.concatenate((jnp.zeros((1, 2)), op[:, 2:]), axis=1)
                a = policy.sample(jnp.zeros((1, config.action_dim)), model=policy_model, rng=k2, solver=config.policy_solver, n_samples=1,
                                  sample_steps=config.policy_sampling_steps, condition_cfg=jnp.concatenate([op, nx], -1), temperature=config.policy_temperature)
                return jax.block_until_ready(a), rng
            for _ in range(5):
                _, rng = step(rng)
            ts = []
            for _ in range(30):
                t0 = time.perf_counter(); _, rng = step(rng); ts.append(time.perf_counter() - t0)
            row = dict(model='DV$^\\star$ planner (' + config.env_name.rsplit('-v', 1)[0] + ')', env=config.env_name, N=N, rule=rule, ms_median=1e3 * float(np.median(ts)), ms_p90=1e3 * float(np.percentile(ts, 90)), device=dev)
            print(json.dumps(row), flush=True)
            open(OUT, 'a').write(json.dumps(row) + '\n')
    return {"return": 0.0, "return_std": 0.0}, rng


evaluation.evaluate = timed
script = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
sys.argv = [script] + sys.argv[2:] + ['--num_episodes', '1']
runpy.run_path(script, run_name='__main__')
