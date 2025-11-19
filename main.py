from deap import base, creator, tools
import random

def initialize_belief_space():
    belief_space = {
        "normative_min": 2,
        "normative_max": 10,
        "situational": []
    }
    return belief_space


def evaluate(individual):
    fitness_score = sum(individual)
    return fitness_score,


def influence(population):
    return [sum(elements)/len(elements) for elements in zip(*population)]

def random_value():
    return int(random.random() * 100)

creator.create("FitnessMin", base.Fitness, weights=(0.1,))
creator.create("Individual", list, fitness=creator.FitnessMin)

IND_SIZE = 8
POP_SIZE = 100
toolbox = base.Toolbox()
toolbox.register("attribute", random_value)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attribute, n=IND_SIZE)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)


toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.1)
toolbox.register("select", tools.selTournament,tournsize=3)
toolbox.register("selectBest", tools.selBest)
toolbox.register("evaluate", evaluate)
toolbox.register("influence", influence)


def main():
    # Initialize Population
    pop = toolbox.population(n=POP_SIZE)
    CXPB, MUTPB, NGEN = 0.5, 0.5, 40
    WEIGHTNORM, WEIGHTSIT,WEIGHTNOISE = 0.5, 0.3, 0.2
    INFLUENCE_RATE = 0.15


    # Initialize Belief Space
    belief_space = initialize_belief_space()
    fitnesses = map(toolbox.evaluate, pop)

    # Evaluate Fitness for each Individual
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = fit


    for g in range(NGEN):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))

    # Crossover Function
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CXPB:
                toolbox.mate(child1,child2)
                del child1.fitness.values
                del child2.fitness.values

    # Mutation Function
            for mutant in offspring:
                if random.random() < MUTPB:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

    # Evaluate Fitness of Offsprings
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = map(toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit

    # Update Population
            pop[:] = offspring
    # Update Belief Space using Acceptance Function
            current_best_population = toolbox.selectBest(pop, k=int(POP_SIZE*0.2))
            belief_space["situational"] = current_best_population

    # Influence Population using Belief Space
            for index,ind in enumerate(pop):
                if len(belief_space["situational"]) != 0:
                    average_situational = toolbox.influence(pop)
                    for idx, i in enumerate(ind):
                        formula_norm = WEIGHTNORM * (max(belief_space["normative_min"], min(belief_space["normative_max"], i)))
                        formula_situational = WEIGHTSIT * (i + (INFLUENCE_RATE * (average_situational[idx] - i)))
                        formula_noise = WEIGHTNOISE * int(random.random() * 10)
                        pop[index][idx] = int(formula_norm + formula_situational + formula_noise)
    return pop, belief_space


pop, belief_space = main()
print(belief_space)
best = toolbox.selectBest(pop, k=1)
print(best)
for i in best:
    print(i.fitness.values)


