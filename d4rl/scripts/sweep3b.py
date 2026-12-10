"""Revision T sweep driver v2: at most CAP concurrent sweep3 evals (counting in-flight ones), skip configs done or running."""
import getpass, json, os, subprocess, itertools, time, re
CAP = 8
gpus = [6, 7, 8]
SCRIPTS = {"antmaze-medium-play-v2": "DV/dv_d4rl_antmaze.py", "kitchen-partial-v0": "DV/dv_d4rl_kitchen.py"}


def running():
    out = subprocess.run(["ps", "-u", getpass.getuser(), "-o", "args"], capture_output=True, text=True).stdout
    rs = set()
    for l in out.splitlines():
        if "out_json sweep3_" in l and l.startswith("python"):
            m = re.search(r"--env_name (\S+) --seed (\d+).*--soft_temp ([\d.]+)", l)
            rs.add((m.group(1), int(m.group(2)), float(m.group(3))))
    return rs


def done():
    have = set()
    for env in SCRIPTS:
        for f in [f"sweep_{env}.jsonl", f"sweep2_{env}.jsonl", f"sweep3_{env}.jsonl"]:
            if os.path.exists(f):
                for l in open(f):
                    r = json.loads(l)
                    if r["N"] == 500 and r["rule"] == "soft":
                        have.add((r["env"], r["seed"], float(r["T"])))
    return have


todo = [(e, sd, T) for T in [1.0, 0.25, 2.0] for e in SCRIPTS for sd in [0, 1, 2, 3, 4]]  # T=1 first (R2.3)
i = 0
while True:
    d, r = done(), running()
    rest = [c for c in todo if c not in d and c not in r]
    if not rest and not r:
        break
    if rest and len(r) < CAP:
        e, sd, T = rest[0]
        g = gpus[i % len(gpus)]; i += 1
        cmd = (f"source $WORKDIR/env.sh && CUDA_VISIBLE_DEVICES={g} python {SCRIPTS[e]} --env_name {e} --seed {sd} --mode eval "
               f"--planner_num_candidates 500 --select_rule soft --soft_temp {T} --eval_seed 10000 --out_json sweep3_{e}.jsonl "
               f"> sweep_logs/rev_{e}_s{sd}_N500_soft_{T}.log 2>&1")
        subprocess.Popen(["bash", "-c", cmd]); print("launch", e, sd, T, g, flush=True)
        time.sleep(30)
    else:
        time.sleep(120)
print("done", flush=True)
