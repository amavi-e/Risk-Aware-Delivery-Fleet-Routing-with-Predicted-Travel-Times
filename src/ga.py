"""Module 6 - Genetic algorithm optimiser (DEAP framework).

Input : the Evaluator (fitness under sampled scenarios), GA parameters
Output: best delivery plan found, convergence log

Chromosome: a permutation of n customers and K-1 route separators
            (length n + K - 1). Reading left to right, a separator closes the
            current van's route. Example (n=6, K=3):
                [3 1 S1 5 0 4 S2 2]  ->  van1: 4,2  van2: 6,1,5  van3: 3
            Every permutation decodes to a plan in which each customer is
            visited exactly once, so this constraint can never be broken.
Operators : tournament selection, ordered crossover (OX), and a mutation
            that picks swap, inversion (2-opt) or relocation at random.
            Elitism keeps the best individuals unchanged.
"""
import random

import numpy as np
from deap import base, creator, tools

from . import config as C

if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)


def mut_swap(ind):
    i, j = random.sample(range(len(ind)), 2)
    ind[i], ind[j] = ind[j], ind[i]
    return ind


def mut_inversion(ind):
    i, j = sorted(random.sample(range(len(ind)), 2))
    ind[i:j + 1] = ind[i:j + 1][::-1]
    return ind


def mut_relocate(ind):
    i, j = random.sample(range(len(ind)), 2)
    g = ind.pop(i)
    ind.insert(j, g)
    return ind


def mutate(ind, max_moves=1):
    for _ in range(random.randint(1, max_moves)):
        random.choice((mut_swap, mut_inversion, mut_relocate))(ind)
    return (ind,)


def run_ga(evaluator, params=None, seed=0, seeds_init=(), verbose=False, log_every=1):
    p = dict(C.GA_PARAMS)
    p.update(params or {})
    random.seed(seed)
    np.random.seed(seed)
    size = evaluator.n + evaluator.k - 1

    tb = base.Toolbox()
    tb.register("indices", random.sample, range(size), size)
    tb.register("individual", tools.initIterate, creator.Individual, tb.indices)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", evaluator.fitness)
    tb.register("mate", tools.cxOrdered)
    tb.register("mutate", mutate, max_moves=p.get("max_moves", 1))
    tb.register("select", tools.selTournament, tournsize=p["tournament"])

    pop = tb.population(n=p["pop_size"])
    for i, s in enumerate(seeds_init):          # optional heuristic seeding
        pop[i] = creator.Individual(s)
    for ind in pop:
        ind.fitness.values = tb.evaluate(ind)

    hof = tools.HallOfFame(1)
    hof.update(pop)
    history = []
    last_improve, best_so_far = 0, hof[0].fitness.values[0]
    for gen in range(p["generations"] + 1):
        fits = np.array([ind.fitness.values[0] for ind in pop])
        if gen % log_every == 0:
            history.append(dict(gen=gen, evals=evaluator.n_evals, best=float(fits.min()),
                                mean=float(np.median(fits)), std=float(fits.std())))
        if verbose and gen % 50 == 0:
            print(f"  gen {gen:4d}  best {fits.min():10.1f}  median {np.median(fits):10.1f}")
        if gen == p["generations"]:
            break
        elite = [tb.clone(x) for x in tools.selBest(pop, p["elite"])]
        off = [tb.clone(x) for x in tb.select(pop, len(pop) - p["elite"])]
        for a, b in zip(off[::2], off[1::2]):
            if random.random() < p["cx_prob"]:
                tb.mate(a, b)
                del a.fitness.values, b.fitness.values
        for m in off:
            if random.random() < p["mut_prob"]:
                tb.mutate(m)
                del m.fitness.values
        for ind in off:
            if not ind.fitness.valid:
                ind.fitness.values = tb.evaluate(ind)
        pop = elite + off
        hof.update(pop)
        if hof[0].fitness.values[0] < best_so_far - 1e-9:
            best_so_far, last_improve = hof[0].fitness.values[0], gen
        elif p.get("restart_after") and gen - last_improve >= p["restart_after"]:
            # stagnation: keep the elite, rebuild the rest as heavy perturbations
            # of the elite (diversity injection, similar to a cataclysmic restart)
            for i in range(p["elite"], len(pop)):
                x = tb.clone(random.choice(elite))
                mutate(x, max_moves=8)
                x.fitness.values = tb.evaluate(x)
                pop[i] = x
            last_improve = gen
    return list(hof[0]), hof[0].fitness.values[0], history
