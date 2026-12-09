import numpy as np
import matplotlib.pyplot as plt
import random

# 1. Generate a synthetic non-linear time-series
np.random.seed(42)
t = np.linspace(0, 50, 500)
series = np.sin(t) + 0.5 * np.cos(2 * t) + np.random.normal(0, 0.05, len(t))

# Prepare sliding window dataset for prediction (lag of 3 time steps)
def create_dataset(data, lag=3):
    X, y = [], []
    for i in range(len(data) - lag):
        X.append(data[i:i+lag])
        y.append(data[i+lag])
    return np.array(X), np.array(y)

lag = 3
X, y = create_dataset(series, lag)
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 2. Simple GEP Implementation
FUNCTIONS = ['+', '-', '*', '/']
TERMINALS = ['x0', 'x1', 'x2'] # Lags corresponding to t-3, t-2, t-1

def safe_div(a, b):
    # np.divide with 'where' ensures we only divide where b is not zero, preventing ZeroDivisionError
    return np.divide(a, b, out=np.ones_like(a, dtype=float), where=b!=0)

# Evaluate expression tree generated from a flat chromosome array
def evaluate_tree(chromosome, x0, x1, x2):
    # We implement a basic prefix/polish notation parser for evaluation
    stack = []
    # Traverse chromosome in reverse order
    for gene in reversed(chromosome):
        if gene in TERMINALS:
            if gene == 'x0': stack.append(x0)
            elif gene == 'x1': stack.append(x1)
            elif gene == 'x2': stack.append(x2)
        elif gene in FUNCTIONS:
            if len(stack) < 2:
                stack.append(np.ones_like(x0) if isinstance(x0, np.ndarray) else 1.0) # Fallback
                continue
            a = stack.pop()
            b = stack.pop()
            if gene == '+': stack.append(a + b)
            elif gene == '-': stack.append(a - b)
            elif gene == '*': stack.append(a * b)
            elif gene == '/': stack.append(safe_div(a, b))
    return stack[-1] if stack else np.zeros_like(x0)

# 3. Evolutionary Loop
population_size = 100
chromosome_length = 7
generations = 50
mutation_rate = 0.2

# Initialize population randomly
all_symbols = FUNCTIONS + TERMINALS
population = [[random.choice(all_symbols) for _ in range(chromosome_length)] for _ in range(population_size)]

def get_fitness(chromosome, X_data, y_true):
    predictions = evaluate_tree(chromosome, X_data[:, 0], X_data[:, 1], X_data[:, 2])
    mse = np.mean((predictions - y_true) ** 2)
    return 1.0 / (1.0 + mse) # Maximize fitness

# Evolution run
best_chrom = None
best_fit = -1

for gen in range(generations):
    fitnesses = [get_fitness(chrom, X_train, y_train) for chrom in population]

    # Save best
    max_idx = np.argmax(fitnesses)
    if fitnesses[max_idx] > best_fit:
        best_fit = fitnesses[max_idx]
        best_chrom = population[max_idx][:]

    # Selection (Roulette wheel selection)
    fits = np.array(fitnesses)
    probs = fits / np.sum(fits)
    selected_indices = np.random.choice(len(population), size=population_size, p=probs)
    population = [population[i][:] for i in selected_indices]

    # Mutation
    for chrom in population:
        if random.random() < mutation_rate:
            mutate_idx = random.randint(0, chromosome_length - 1)
            chrom[mutate_idx] = random.choice(all_symbols)

print(f"Best Chromosome evolved: {best_chrom}")
print(f"Best Fitness: {best_fit:.5f}")

# 4. Test predictions and visualization
test_predictions = evaluate_tree(best_chrom, X_test[:, 0], X_test[:, 1], X_test[:, 2])

plt.figure(figsize=(12, 5))
plt.plot(y_test, label='Actual Data', color='blue', alpha=0.8)
plt.plot(test_predictions, label='GEP Evolved Model Prediction', color='orange', linestyle='--')
plt.title('Time-Series Prediction via Evolved GEP Program')
plt.legend()
plt.grid(True)
plt.show()
