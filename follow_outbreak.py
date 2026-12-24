"""Follow a real outbreak with copies of a running model (a particle filter), on Mesa's virus example.

The "real" outbreak is one run with a hidden spread chance. Every day we only hear how many
people are infected. 100 runs start with a random spread chance. Every 5 days, runs that fit the
reports badly are replaced by copies of runs that fit well, and each copy gets new random numbers.
"""
import copy
import json
import random
import sys
import time

import numpy as np

import mesa
from mesa.examples.basic.virus_on_network.agents import State
from mesa.examples.basic.virus_on_network.model import VirusOnNetwork

RUNS, TODAY, END, EVERY = 100, 20, 40, 5
ERROR = 5.0  # a report is about this far off


def outbreak(chance, seed):
    model = VirusOnNetwork(
        num_nodes=300, avg_node_degree=4, initial_outbreak_size=5, virus_spread_chance=chance,
        virus_check_frequency=0.4, recovery_chance=0.3, gain_resistance_chance=0.5, rng=seed,
    )
    return model


def infected(model):
    return sum(agent.state is State.INFECTED for agent in model.agents)


def branch(model, seed):
    """A copy that goes on from here, with random numbers of its own and a slightly other virus."""
    new = copy.deepcopy(model)
    new.random.seed(seed)
    change = random.Random(seed).lognormvariate(0, 0.1)
    for agent in new.agents:
        agent.virus_spread_chance = min(1, agent.virus_spread_chance * change)
    return new


def run(chance, seed, days=END):
    model, path = outbreak(chance, seed), []
    for _ in range(days):
        model.run_for(1)
        path.append(infected(model))
    return path


def weights(errors):
    logs = -0.5 * (np.asarray(errors) / ERROR) ** 2
    logs = logs.sum(axis=1) if logs.ndim > 1 else logs
    w = np.exp(logs - logs.max())
    return w / w.sum()


def experiment(world):
    rnd = random.Random(1000 + world)
    rng = np.random.default_rng(1000 + world)
    hidden = rnd.uniform(0.05, 0.25)
    truth = np.array(run(hidden, 5000 + world))
    if truth[:TODAY].max() < 20:
        return None  # it died out right away, so there's nothing to follow
    reports = truth[:TODAY] + rng.normal(0, ERROR, TODAY)

    chances = [rnd.uniform(0.02, 0.4) for _ in range(RUNS)]
    seeds = [rnd.randrange(10**9) for _ in range(RUNS)]

    # 1. Without the reports, and 2. only keep the runs that happen to fit
    free = np.array([run(c, s) for c, s in zip(chances, seeds)])
    # (five times as many runs, because copying takes time too)
    more = np.array([run(rnd.uniform(0.02, 0.4), rnd.randrange(10**9)) for _ in range(5 * RUNS)])
    fit = weights(more[:, :TODAY] - reports)
    best = more[rng.choice(len(more), RUNS, p=fit)]

    # 3. Copy the runs that fit, every few days
    copies, copying = 0, 0.0
    models = [outbreak(c, s) for c, s in zip(chances, seeds)]
    paths = [[] for _ in models]
    for day in range(END):
        for model, path in zip(models, paths):
            model.run_for(1)
            path.append(infected(model))
        if day < TODAY and (day + 1) % EVERY == 0:
            recent = np.array([p[-EVERY:] for p in paths]) - reports[day + 1 - EVERY : day + 1]
            w = weights(recent)
            # systematic resampling, as in the paper
            chosen = np.searchsorted(np.cumsum(w), (np.arange(RUNS) + rng.random()) / RUNS).clip(max=RUNS - 1)
            start = time.perf_counter()
            models = [branch(models[i], rnd.randrange(10**9)) for i in chosen]
            copying += time.perf_counter() - start
            copies += RUNS
            paths = [list(paths[i]) for i in chosen]
    followed = np.array(paths)

    future = truth[TODAY:]
    result = {"world": world, "hidden": hidden, "truth": truth.tolist(), "reports": reports.tolist(), "copies": copies, "copying": copying,
              "effective": float(1 / (fit**2).sum()), "distinct": int(len(np.unique(best, axis=0)))}
    for name, sample in (("free", free), ("best", best), ("followed", followed)):
        later = sample[:, TODAY:]
        low, high = np.percentile(later, [5, 95], axis=0)
        result[name] = {
            "error": float(np.abs(np.median(later, axis=0) - future).mean()),
            "inside": float(((low <= future) & (future <= high)).mean()),
            "width": float((high - low).mean()),
            "paths": sample.tolist() if world in KEEP else None,
        }
    return result


KEEP = {int(x) for x in sys.argv[3].split(",")} if len(sys.argv) > 3 else set()

if __name__ == "__main__":
    from multiprocessing import Pool
    print(mesa.__file__, file=sys.stderr)
    start = time.time()
    with Pool(6) as pool:
        results = [r for r in pool.imap_unordered(experiment, range(int(sys.argv[1]))) if r]
    results.sort(key=lambda r: r["world"])
    json.dump(results, open(sys.argv[2], "w"))
    print(len(results), "outbreaks,", round(time.time() - start), "s;", "one copy takes", round(1000 * sum(r["copying"] for r in results) / sum(r["copies"] for r in results), 1), "ms")
    for name in ("free", "best", "followed"):
        print(f"{name:9} error {np.mean([r[name]['error'] for r in results]):5.1f} people   inside the 90% band {100 * np.mean([r[name]['inside'] for r in results]):3.0f}%   width of the band {np.mean([r[name]['width'] for r in results]):5.0f}")
    print("effective number of runs that fit from the start:", np.round(np.median([r["effective"] for r in results]), 1))
