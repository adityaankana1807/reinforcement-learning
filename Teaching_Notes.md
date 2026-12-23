# Reinforcement Learning | Instructor reference

For execution and discussion, open the corresponding independent Colab notebook.


## Experiment 01: Random Action Selection

A bandit has actions but no changing state. Each arm produces a reward with an unknown mean. Uniform selection gives each arm probability 1/k. Expected reward is the average of the true arm means; observed mean = sum of rewards / T. Cumulative reward = sum of rewards. Example: means .1,.3,.5,.7,.9 give expected mean .5.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
means = np.array([.1, .3, .5, .7, .9])  # Hidden success probabilities for five arms.
k = len(means)  # Number of alternative actions.
def pull(a, generator):  # Simulate the reward after selecting arm a.
    return int(generator.random() < means[a])  # Bernoulli reward: 1 for success, else 0.
def softmax(q, tau):  # Convert value estimates into a probability distribution.
    logits = (q - np.max(q)) / tau  # Shift by maximum to avoid exponential overflow.
    weights = np.exp(logits)  # Larger estimates receive more weight.
    return weights / weights.sum()  # Normalize probabilities to sum to one.
def greedy(q, generator):  # Randomly break ties among maximum estimates.
    return int(generator.choice(np.flatnonzero(q == q.max())))  # Return an action index.
def train(method, seed, steps=1000, eps=.1, tau=.1, c=1.0):
    generator = np.random.default_rng(seed)  # Independent run of the same environment.
    q = np.zeros(k)  # Initial estimated mean rewards.
    n = np.zeros(k, dtype=int)  # Counter of pulls for every arm.
    successes = np.ones(k)  # Beta prior alpha=1 on each Bernoulli arm.
    failures = np.ones(k)  # Beta prior beta=1 on each Bernoulli arm.
    rewards = np.zeros(steps)  # Store each observed reward.
    for t in range(steps):  # Repeat the interaction for the chosen horizon.
        if method == 'random':  # Pure exploration baseline.
            a = int(generator.integers(k))  # Equal chance for every arm.
        elif method == 'epsilon':  # Choose between exploring and exploiting.
            a = int(generator.integers(k)) if generator.random() < eps else greedy(q, generator)
        elif method == 'softmax':  # Sample from value-dependent probabilities.
            a = int(generator.choice(k, p=softmax(q, tau)))
        elif method == 'ucb':  # Try every arm before computing its confidence bonus.
            a = t if t < k else greedy(q + c*np.sqrt(np.log(t+1)/n), generator)
        elif method == 'thompson':  # Sample one plausible success rate per arm.
            a = greedy(generator.beta(successes, failures), generator)
        else:  # Avoid silently accepting a misspelled algorithm.
            raise ValueError(method)
        r = pull(a, generator)  # Obtain binary reward from the selected arm.
        n[a] += 1  # Increase count before calculating the incremental average.
        q[a] += (r-q[a])/n[a]  # Equivalent to averaging all rewards from this arm.
        successes[a] += r  # A success increases alpha in the Beta posterior.
        failures[a] += 1-r  # A failure increases beta.
        rewards[t] = r  # Preserve the time series for comparison.
    return q, n, rewards  # Estimates, action counts and rewards.
def compare(specs):  # Average each method over independent random seeds.
    for label, method, args in specs:  # Run each algorithm with its specified parameters.
        runs = np.array([train(method, seed, **args)[2] for seed in range(20)])
        mean = runs.mean(axis=0)  # Expected reward at each time across runs.
        print(f'{label}: {runs.mean():.3f} average; {runs.sum(axis=1).mean():.1f} cumulative')
        plt.plot(np.cumsum(mean)/(np.arange(len(mean))+1), label=label)  # Running mean reward.
    plt.xlabel('Trial'); plt.ylabel('Mean reward so far'); plt.legend(); plt.show()  # Label graph.


```

### Program 1: Identify the arms

```python

print('Arm indices:', np.arange(k))  # List arm labels.
print('True means (simulator only):', means)  # Agent must not use these to choose.
print('Uniform probabilities:', np.ones(k)/k)  # Every arm has equal probability.

```

Observed output:

```text

Arm indices: [0 1 2 3 4]
True means (simulator only): [0.1 0.3 0.5 0.7 0.9]
Uniform probabilities: [0.2 0.2 0.2 0.2 0.2]


```

### Program 2: Select actions randomly

```python

q,n,r = train('random',42)  # Run 1000 uniform choices; estimates are not used.
print('Pull counts:',n)  # Inspect empirical frequency per arm.
print('First 20 rewards:',r[:20])  # Show sample observations.

```

Observed output:

```text

Pull counts: [194 189 200 195 222]
First 20 rewards: [0. 0. 1. 0. 0. 1. 1. 0. 0. 1. 0. 1. 1. 1. 0. 0. 1. 1. 1. 0.]


```

### Program 3: Compute mean reward

```python

print('Trials:',len(r),'Mean:',r.mean(),'Total:',r.sum())  # Report workbook metrics.
print('Theoretical expectation:',means.mean())  # Reference, not a learned estimate.
plt.plot(np.cumsum(r)/np.arange(1,len(r)+1))  # Running mean converges statistically.
plt.axhline(means.mean(),color='red',ls='--'); plt.xlabel('Trial'); plt.ylabel('Mean reward'); plt.show()

```

Observed output:

```text

Trials: 1000 Mean: 0.526 Total: 526.0
Theoretical expectation: 0.5


```

### Analysis

Counts vary but should be near T/k. The running mean is noisy and tends toward .5; do not infer a guaranteed exact reward.

### Extension

Repeat with 100, 1000 and 10000 trials; compare deviation from .5.

### Questions and answers

1. **What is RL?** — Learning decisions from interaction to maximize expected return; agent, environment, action, reward and policy are core concepts.

2. **What is an action here?** — An integer identifying an arm.

3. **What is random selection?** — A uniformly sampled arm independent of estimated reward.

4. **Exploration vs exploitation?** — Gather information vs choose a currently promising action.

5. **How measure performance?** — Mean and cumulative reward and, optionally, regret and optimal-arm rate.

6. **Why a bandit?** — It isolates action selection without state transitions.

7. **Why does random not find a best action?** — It does not use feedback to modify selection, even after estimating means.

8. **What changes average reward?** — True means, allocation, variance and number of trials.

9. **Define cumulative reward.** — Sum of observed rewards.

10. **What improves on random?** — Epsilon-greedy, UCB and Thompson sampling can exploit information.


## Experiment 02: Epsilon-Greedy Action Selection

With probability epsilon explore uniformly; otherwise choose a greedy arm. Q(a) <- Q(a)+(R-Q(a))/N(a) is an incremental sample mean. If one arm is greedy, its selection probability is 1-epsilon+epsilon/k. Example: epsilon .1 and k=5 produce .92 for that arm and .02 for the others.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
means = np.array([.1, .3, .5, .7, .9])  # Hidden success probabilities for five arms.
k = len(means)  # Number of alternative actions.
def pull(a, generator):  # Simulate the reward after selecting arm a.
    return int(generator.random() < means[a])  # Bernoulli reward: 1 for success, else 0.
def softmax(q, tau):  # Convert value estimates into a probability distribution.
    logits = (q - np.max(q)) / tau  # Shift by maximum to avoid exponential overflow.
    weights = np.exp(logits)  # Larger estimates receive more weight.
    return weights / weights.sum()  # Normalize probabilities to sum to one.
def greedy(q, generator):  # Randomly break ties among maximum estimates.
    return int(generator.choice(np.flatnonzero(q == q.max())))  # Return an action index.
def train(method, seed, steps=1000, eps=.1, tau=.1, c=1.0):
    generator = np.random.default_rng(seed)  # Independent run of the same environment.
    q = np.zeros(k)  # Initial estimated mean rewards.
    n = np.zeros(k, dtype=int)  # Counter of pulls for every arm.
    successes = np.ones(k)  # Beta prior alpha=1 on each Bernoulli arm.
    failures = np.ones(k)  # Beta prior beta=1 on each Bernoulli arm.
    rewards = np.zeros(steps)  # Store each observed reward.
    for t in range(steps):  # Repeat the interaction for the chosen horizon.
        if method == 'random':  # Pure exploration baseline.
            a = int(generator.integers(k))  # Equal chance for every arm.
        elif method == 'epsilon':  # Choose between exploring and exploiting.
            a = int(generator.integers(k)) if generator.random() < eps else greedy(q, generator)
        elif method == 'softmax':  # Sample from value-dependent probabilities.
            a = int(generator.choice(k, p=softmax(q, tau)))
        elif method == 'ucb':  # Try every arm before computing its confidence bonus.
            a = t if t < k else greedy(q + c*np.sqrt(np.log(t+1)/n), generator)
        elif method == 'thompson':  # Sample one plausible success rate per arm.
            a = greedy(generator.beta(successes, failures), generator)
        else:  # Avoid silently accepting a misspelled algorithm.
            raise ValueError(method)
        r = pull(a, generator)  # Obtain binary reward from the selected arm.
        n[a] += 1  # Increase count before calculating the incremental average.
        q[a] += (r-q[a])/n[a]  # Equivalent to averaging all rewards from this arm.
        successes[a] += r  # A success increases alpha in the Beta posterior.
        failures[a] += 1-r  # A failure increases beta.
        rewards[t] = r  # Preserve the time series for comparison.
    return q, n, rewards  # Estimates, action counts and rewards.
def compare(specs):  # Average each method over independent random seeds.
    for label, method, args in specs:  # Run each algorithm with its specified parameters.
        runs = np.array([train(method, seed, **args)[2] for seed in range(20)])
        mean = runs.mean(axis=0)  # Expected reward at each time across runs.
        print(f'{label}: {runs.mean():.3f} average; {runs.sum(axis=1).mean():.1f} cumulative')
        plt.plot(np.cumsum(mean)/(np.arange(len(mean))+1), label=label)  # Running mean reward.
    plt.xlabel('Trial'); plt.ylabel('Mean reward so far'); plt.legend(); plt.show()  # Label graph.


```

### Program 1: Initialize action values

```python

q = np.zeros(k); n = np.zeros(k,dtype=int)  # Start without reward observations.
print('Q estimates:',q,'Counts:',n)  # Confirm all entries initialized.

```

Observed output:

```text

Q estimates: [0. 0. 0. 0. 0.] Counts: [0 0 0 0 0]


```

### Program 2: Run epsilon-greedy

```python

q,n,r = train('epsilon',42,eps=.1)  # Explore 10 percent of the time.
print('Q estimates:',q.round(3),'Counts:',n,'Average:',r.mean())  # Inspect learned values.

```

Observed output:

```text

Q estimates: [0.083 0.333 0.735 0.667 0.898] Counts: [ 12  21  34  15 918] Average: 0.867


```

### Program 3: Compare epsilon values

```python

compare([(f'epsilon={e}','epsilon',{'eps':e}) for e in [0,.01,.1,.3,1]])  # Same trials and seeds.

```

Observed output:

```text

epsilon=0: 0.721 average; 720.9 cumulative
epsilon=0.01: 0.807 average; 807.4 cumulative
epsilon=0.1: 0.858 average; 857.9 cumulative
epsilon=0.3: 0.779 average; 779.0 cumulative
epsilon=1: 0.497 average; 496.6 cumulative


```

### Analysis

Compare across 20 seeds, not just one run; reward maxima depend on the horizon and seed.

### Extension

Compare trials of 50 and 1000. Explain why an epsilon of zero can lock into a poor arm.

### Questions and answers

1. **What is epsilon-greedy?** — Random exploration with probability epsilon, greedy choice otherwise.

2. **What is exploitation?** — Choosing an action with maximum estimated reward.

3. **What does epsilon mean?** — Probability of random exploration, not probability of a non-greedy action.

4. **Why explore?** — Initial estimates can be wrong; exploration gathers new evidence.

5. **How does epsilon affect learning?** — More exploration improves coverage but can sacrifice reward.

6. **Why can it beat random?** — It directs most choices toward high estimated rewards.

7. **What differs at 0 and 1?** — 0 is purely greedy; 1 uniformly random.

8. **Which epsilon wins?** — Use measured averages; no universal best value.

9. **How update Q?** — Increment by the observed prediction error divided by the action count.

10. **What if Q values tie?** — Randomly break ties to avoid an arbitrary arm preference.


## Experiment 03: Softmax Action Selection

Softmax allocates probabilities proportional to exp(Q(a)/tau), tau>0. For stability subtract max Q before exponentiating. Low tau favors larger values; high tau approaches uniform. Example Q=[0,1], tau=1 gives probabilities approximately [.269,.731].

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
means = np.array([.1, .3, .5, .7, .9])  # Hidden success probabilities for five arms.
k = len(means)  # Number of alternative actions.
def pull(a, generator):  # Simulate the reward after selecting arm a.
    return int(generator.random() < means[a])  # Bernoulli reward: 1 for success, else 0.
def softmax(q, tau):  # Convert value estimates into a probability distribution.
    logits = (q - np.max(q)) / tau  # Shift by maximum to avoid exponential overflow.
    weights = np.exp(logits)  # Larger estimates receive more weight.
    return weights / weights.sum()  # Normalize probabilities to sum to one.
def greedy(q, generator):  # Randomly break ties among maximum estimates.
    return int(generator.choice(np.flatnonzero(q == q.max())))  # Return an action index.
def train(method, seed, steps=1000, eps=.1, tau=.1, c=1.0):
    generator = np.random.default_rng(seed)  # Independent run of the same environment.
    q = np.zeros(k)  # Initial estimated mean rewards.
    n = np.zeros(k, dtype=int)  # Counter of pulls for every arm.
    successes = np.ones(k)  # Beta prior alpha=1 on each Bernoulli arm.
    failures = np.ones(k)  # Beta prior beta=1 on each Bernoulli arm.
    rewards = np.zeros(steps)  # Store each observed reward.
    for t in range(steps):  # Repeat the interaction for the chosen horizon.
        if method == 'random':  # Pure exploration baseline.
            a = int(generator.integers(k))  # Equal chance for every arm.
        elif method == 'epsilon':  # Choose between exploring and exploiting.
            a = int(generator.integers(k)) if generator.random() < eps else greedy(q, generator)
        elif method == 'softmax':  # Sample from value-dependent probabilities.
            a = int(generator.choice(k, p=softmax(q, tau)))
        elif method == 'ucb':  # Try every arm before computing its confidence bonus.
            a = t if t < k else greedy(q + c*np.sqrt(np.log(t+1)/n), generator)
        elif method == 'thompson':  # Sample one plausible success rate per arm.
            a = greedy(generator.beta(successes, failures), generator)
        else:  # Avoid silently accepting a misspelled algorithm.
            raise ValueError(method)
        r = pull(a, generator)  # Obtain binary reward from the selected arm.
        n[a] += 1  # Increase count before calculating the incremental average.
        q[a] += (r-q[a])/n[a]  # Equivalent to averaging all rewards from this arm.
        successes[a] += r  # A success increases alpha in the Beta posterior.
        failures[a] += 1-r  # A failure increases beta.
        rewards[t] = r  # Preserve the time series for comparison.
    return q, n, rewards  # Estimates, action counts and rewards.
def compare(specs):  # Average each method over independent random seeds.
    for label, method, args in specs:  # Run each algorithm with its specified parameters.
        runs = np.array([train(method, seed, **args)[2] for seed in range(20)])
        mean = runs.mean(axis=0)  # Expected reward at each time across runs.
        print(f'{label}: {runs.mean():.3f} average; {runs.sum(axis=1).mean():.1f} cumulative')
        plt.plot(np.cumsum(mean)/(np.arange(len(mean))+1), label=label)  # Running mean reward.
    plt.xlabel('Trial'); plt.ylabel('Mean reward so far'); plt.legend(); plt.show()  # Label graph.


```

### Program 1: Compute softmax probabilities

```python

estimates = np.array([.1,.3,.5,.7,.9])  # Example estimates for five arms.
for temperature in [.05,.2,1.]:  # Test low, medium and high temperatures.
    p = softmax(estimates,temperature)  # Normalize exponentials.
    print(temperature,p.round(3),p.sum())  # Verify probability sums.
    assert np.isclose(p.sum(),1.)  # Check numerical correctness.

```

Observed output:

```text

0.05 [0.    0.    0.    0.018 0.982] 1.0
0.2 [0.012 0.032 0.086 0.234 0.636] 1.0
1.0 [0.129 0.157 0.192 0.235 0.287] 1.0


```

### Program 2: Sample actions and update estimates

```python

q,n,r = train('softmax',42,tau=.1)  # Use softmax probabilities at each decision.
print('Estimated means:',q.round(3),'Counts:',n,'Average:',r.mean())  # Observe outcome.

```

Observed output:

```text

Estimated means: [0.    0.333 0.533 0.71  0.89 ] Counts: [  0  15  15 589 381] Average: 0.77


```

### Program 3: Compare with epsilon-greedy

```python

compare([('softmax .05','softmax',{'tau':.05}),('softmax .2','softmax',{'tau':.2}),('epsilon .1','epsilon',{'eps':.1})])  # Compare on same problem.

```

Observed output:

```text

softmax .05: 0.775 average; 775.1 cumulative
softmax .2: 0.806 average; 806.2 cumulative
epsilon .1: 0.858 average; 857.9 cumulative


```

### Analysis

Temperature changes relative probabilities; compare curves and report observed rankings, not categorical superiority.

### Extension

Change reward scale to 0-10 and explain why temperature needs retuning.

### Questions and answers

1. **What is softmax selection?** — Sampling from exponentiated, normalized action values.

2. **How differs from epsilon-greedy?** — Softmax uses value-dependent weights for every action; epsilon exploration is uniform.

3. **What is temperature?** — A probability sharpness parameter.

4. **Why use probabilities?** — They allow stochastic choice and exploration among plausible alternatives.

5. **How can softmax improve choices?** — Promising alternatives receive more probability.

6. **Why compute shifted logits?** — To prevent numerical overflow without changing probabilities.

7. **What happens at large tau?** — Probabilities approach uniform.

8. **What happens at very small tau?** — Most mass is assigned to maximal values.

9. **When does it beat epsilon-greedy?** — Depends on reward scaling, tuned temperature and horizon.

10. **Can tau equal zero?** — No; use greedy selection or a positive limiting temperature.


## Experiment 04: UCB and Thompson Sampling

UCB1-style index = Q(a)+c sqrt(log(t)/N(a)); try each arm once first. Larger bonus means more uncertainty. Thompson sampling for Bernoulli rewards draws theta(a) from Beta(alpha,beta) and selects the maximum draw; success increments alpha, failure increments beta. Example Beta(1,1) after 3 successes and 1 failure becomes Beta(4,2) with mean 2/3.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
means = np.array([.1, .3, .5, .7, .9])  # Hidden success probabilities for five arms.
k = len(means)  # Number of alternative actions.
def pull(a, generator):  # Simulate the reward after selecting arm a.
    return int(generator.random() < means[a])  # Bernoulli reward: 1 for success, else 0.
def softmax(q, tau):  # Convert value estimates into a probability distribution.
    logits = (q - np.max(q)) / tau  # Shift by maximum to avoid exponential overflow.
    weights = np.exp(logits)  # Larger estimates receive more weight.
    return weights / weights.sum()  # Normalize probabilities to sum to one.
def greedy(q, generator):  # Randomly break ties among maximum estimates.
    return int(generator.choice(np.flatnonzero(q == q.max())))  # Return an action index.
def train(method, seed, steps=1000, eps=.1, tau=.1, c=1.0):
    generator = np.random.default_rng(seed)  # Independent run of the same environment.
    q = np.zeros(k)  # Initial estimated mean rewards.
    n = np.zeros(k, dtype=int)  # Counter of pulls for every arm.
    successes = np.ones(k)  # Beta prior alpha=1 on each Bernoulli arm.
    failures = np.ones(k)  # Beta prior beta=1 on each Bernoulli arm.
    rewards = np.zeros(steps)  # Store each observed reward.
    for t in range(steps):  # Repeat the interaction for the chosen horizon.
        if method == 'random':  # Pure exploration baseline.
            a = int(generator.integers(k))  # Equal chance for every arm.
        elif method == 'epsilon':  # Choose between exploring and exploiting.
            a = int(generator.integers(k)) if generator.random() < eps else greedy(q, generator)
        elif method == 'softmax':  # Sample from value-dependent probabilities.
            a = int(generator.choice(k, p=softmax(q, tau)))
        elif method == 'ucb':  # Try every arm before computing its confidence bonus.
            a = t if t < k else greedy(q + c*np.sqrt(np.log(t+1)/n), generator)
        elif method == 'thompson':  # Sample one plausible success rate per arm.
            a = greedy(generator.beta(successes, failures), generator)
        else:  # Avoid silently accepting a misspelled algorithm.
            raise ValueError(method)
        r = pull(a, generator)  # Obtain binary reward from the selected arm.
        n[a] += 1  # Increase count before calculating the incremental average.
        q[a] += (r-q[a])/n[a]  # Equivalent to averaging all rewards from this arm.
        successes[a] += r  # A success increases alpha in the Beta posterior.
        failures[a] += 1-r  # A failure increases beta.
        rewards[t] = r  # Preserve the time series for comparison.
    return q, n, rewards  # Estimates, action counts and rewards.
def compare(specs):  # Average each method over independent random seeds.
    for label, method, args in specs:  # Run each algorithm with its specified parameters.
        runs = np.array([train(method, seed, **args)[2] for seed in range(20)])
        mean = runs.mean(axis=0)  # Expected reward at each time across runs.
        print(f'{label}: {runs.mean():.3f} average; {runs.sum(axis=1).mean():.1f} cumulative')
        plt.plot(np.cumsum(mean)/(np.arange(len(mean))+1), label=label)  # Running mean reward.
    plt.xlabel('Trial'); plt.ylabel('Mean reward so far'); plt.legend(); plt.show()  # Label graph.


```

### Program 1: Implement UCB

```python

q,n,r = train('ucb',42,c=1.0)  # Use confidence bonus and forced initial trials.
print('UCB estimates:',q.round(3),'Counts:',n,'Total:',r.sum())  # Check coverage.
assert np.all(n>0)  # Every arm must be tried.

```

Observed output:

```text

UCB estimates: [0.313 0.435 0.571 0.645 0.896] Counts: [ 16  23  42  62 857] Total: 847.0


```

### Program 2: Implement Thompson sampling

```python

q,n,r = train('thompson',42)  # Update Beta posteriors after each reward.
print('TS estimates:',q.round(3),'Counts:',n,'Total:',r.sum())  # Show results.

```

Observed output:

```text

TS estimates: [0.   0.   0.5  0.5  0.89] Counts: [  3   2   6   8 981] Total: 880.0


```

### Program 3: Compare four methods

```python

compare([('UCB','ucb',{}),('Thompson','thompson',{}),('epsilon','epsilon',{'eps':.1}),('softmax','softmax',{'tau':.1})])  # Compare 20 independent runs.

```

Observed output:

```text

UCB: 0.858 average; 858.5 cumulative
Thompson: 0.890 average; 890.1 cumulative
epsilon: 0.858 average; 857.9 cumulative
softmax: 0.834 average; 834.0 cumulative


```

### Analysis

All methods see the same true arm means; compare aggregate reward over identical horizons and independent repetitions.

### Extension

Try c=.2,1,2 and explain the reward/exploration trade-off.

### Questions and answers

1. **What is UCB?** — Select the arm with maximum estimated reward plus exploration bonus.

2. **Optimism under uncertainty?** — Treat poorly sampled options as possibly better than their estimate.

3. **What is Thompson sampling?** — Sample plausible arm values from posterior distributions and act greedily on the sample.

4. **UCB vs epsilon-greedy?** — UCB directs exploration at uncertain arms; epsilon explores uniformly.

5. **Why cumulative reward?** — Measures total benefit over the full decision horizon.

6. **What is a confidence bonus?** — A quantity increasing with uncertainty, typically larger for less-sampled arms.

7. **How does Bayes enter TS?** — Bernoulli likelihood and Beta prior yield a Beta posterior.

8. **How handle untried arms?** — Force one sample per arm before dividing by counts.

9. **Compare TS, UCB and epsilon.** — Bayesian randomized, optimism-based and uniform-random exploration, respectively.

10. **Which wins?** — Read the observed cumulative rewards; no universally superior method.


## Experiment 05: Grid World Markov Decision Process

An MDP is (S,A,P,R,gamma). A state describes the current cell; an action is a direction. The transition distribution is deterministic in this implementation: one successor has probability 1. Terminal value is zero; goal entry earns +10, other moves cost -1. Example state 0 moving right goes to state 1 and receives -1.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
rows = cols = 4  # Grid dimensions.
N = rows*cols  # Number of states, numbered 0 through 15.
goal = N-1  # Bottom-right is absorbing terminal state.
moves = [(-1,0), (0,1), (1,0), (0,-1)]  # Up, right, down, left.
arrows = np.array(['U','R','D','L'])  # Printable action labels.
gamma = .95  # Discount future rewards.
def step(s, a):  # Known deterministic model of the Grid World.
    if s == goal:  # Terminal state has no remaining rewards.
        return goal, 0., True
    row, col = divmod(s, cols)  # Convert state number to two coordinates.
    dr, dc = moves[a]  # Extract movement for the chosen action.
    nr = int(np.clip(row+dr, 0, rows-1))  # Wall keeps agent inside grid.
    nc = int(np.clip(col+dc, 0, cols-1))  # Same boundary rule for columns.
    next_s = nr*cols+nc  # Convert new coordinates back to state number.
    done = next_s == goal  # Detect goal entry.
    return next_s, 10. if done else -1., done  # Goal bonus or step penalty.
def show_values(v, title):  # Display estimated values as a labeled heatmap.
    array = np.asarray(v).reshape(rows, cols)  # Reshape flat vector into grid.
    plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')
    for r in range(rows):  # Visit each row.
        for c in range(cols):  # Visit each column.
            plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')
    plt.title(title); plt.show()  # Render figure.
def action_values(v, s):  # Calculate one-step Bellman returns for all actions.
    result = []  # Collect candidate action values.
    for a in range(4):  # Enumerate actions using the known model.
        ns, r, done = step(s,a)  # Read model transition and reward.
        result.append(r + gamma*(0. if done else v[ns]))  # No bootstrap after terminal.
    return np.array(result)
def evaluate(policy, tol=1e-8):  # Iterative synchronous Bellman expectation backup.
    v = np.zeros(N)  # Initial value estimate for every state.
    history = []  # Keep maximum residual per sweep.
    for i in range(10000):  # Safety limit for numerical convergence.
        new = np.zeros(N)  # Separate array means updates use old values.
        for s in range(goal):  # Exclude terminal state.
            new[s] = policy[s] @ action_values(v,s)  # Probability-weighted action returns.
        delta = np.max(np.abs(new-v))  # Largest change anywhere in grid.
        history.append(delta); v = new  # Commit the sweep.
        if delta < tol: break  # Stop after convergence.
    return v, history
def greedy_policy(v):  # Construct deterministic policy from state values.
    p = np.zeros((N,4))  # One row of action probabilities per state.
    for s in range(N):  # Include a harmless row for terminal state.
        p[s,np.argmax(action_values(v,s))] = 1.  # Choose the maximum one-step return.
    return p
def display_policy(p):  # Print action map for the learned policy.
    labels = arrows[np.argmax(p,axis=1)].astype('<U4')  # Action name per state.
    labels[goal] = 'GOAL'  # Mark terminal rather than an action.
    print(labels.reshape(rows,cols))  # Print grid.


```

### Program 1: Construct environment

```python

print(np.arange(N).reshape(rows,cols))  # Display state space.
print('Actions:',arrows,'Goal:',goal)  # Display action space and terminal.
print('From corner, moving UP:',step(0,0))  # Demonstrate blocked wall.

```

Observed output:

```text

[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]
 [12 13 14 15]]
Actions: ['U' 'R' 'D' 'L'] Goal: 15
From corner, moving UP: (0, -1.0, False)


```

### Program 2: Simulate agent movement

```python

s=0; path=[s]; rewards=[]  # Start in upper-left corner.
for a in [1,1,1,2,2,2]:  # Follow known six-step route to goal.
    s,r,done = step(s,a)  # Apply transition.
    path.append(s); rewards.append(r)  # Save movement history.
    if done: break  # Stop upon reaching goal.
print('Path:',path)  # Inspect state trajectory.

```

Observed output:

```text

Path: [0, 1, 2, 3, 7, 11, 15]


```

### Program 3: Observe rewards

```python

print('Rewards:',rewards,'Total:',sum(rewards))  # Undiscounted return.
g=sum(gamma**t*r for t,r in enumerate(rewards))  # Discount later rewards.
print('Discounted return:',round(g,3))  # Report return from start.
assert path[-1]==goal  # Confirm goal was reached.

```

Observed output:

```text

Rewards: [-1.0, -1.0, -1.0, -1.0, -1.0, 10.0] Total: 5.0
Discounted return: 3.213


```

### Analysis

The route ends after six steps. Check the distinction between immediate rewards, their total and discounted return.

### Extension

Add an obstacle or change step cost, then discuss resulting optimal routes.

### Questions and answers

1. **Define MDP.** — States, actions, transition probabilities, rewards and discount factor.

2. **What is the Markov property?** — Current state and action suffice for the next-state/reward distribution.

3. **State vs action space?** — Possible situations vs possible choices.

4. **Transition model?** — Distribution of successor state and reward conditioned on state and action.

5. **Reward role?** — Numerical feedback specifying the objective.

6. **Why Grid World?** — A compact inspectable MDP for planning and learning.

7. **Why navigation rewards?** — They encourage goal-reaching and penalize wasted steps.

8. **What happens at a wall?** — State stays unchanged in this model.

9. **Why terminal state?** — Ends an episode and eliminates future return.

10. **Is reward same as value?** — Reward is immediate; value is expected discounted future return.


## Experiment 06: Policy Evaluation

A policy maps states to probabilities over actions. The Bellman expectation equation is V_pi(s)=sum_a pi(a|s) E[R+gamma V_pi(S')]. Synchronous iterations use the previous sweep; the max change tests convergence. Example: if a transition gives -1 and next value is 4, one-action target is -1+.95*4=2.8.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
rows = cols = 4  # Grid dimensions.
N = rows*cols  # Number of states, numbered 0 through 15.
goal = N-1  # Bottom-right is absorbing terminal state.
moves = [(-1,0), (0,1), (1,0), (0,-1)]  # Up, right, down, left.
arrows = np.array(['U','R','D','L'])  # Printable action labels.
gamma = .95  # Discount future rewards.
def step(s, a):  # Known deterministic model of the Grid World.
    if s == goal:  # Terminal state has no remaining rewards.
        return goal, 0., True
    row, col = divmod(s, cols)  # Convert state number to two coordinates.
    dr, dc = moves[a]  # Extract movement for the chosen action.
    nr = int(np.clip(row+dr, 0, rows-1))  # Wall keeps agent inside grid.
    nc = int(np.clip(col+dc, 0, cols-1))  # Same boundary rule for columns.
    next_s = nr*cols+nc  # Convert new coordinates back to state number.
    done = next_s == goal  # Detect goal entry.
    return next_s, 10. if done else -1., done  # Goal bonus or step penalty.
def show_values(v, title):  # Display estimated values as a labeled heatmap.
    array = np.asarray(v).reshape(rows, cols)  # Reshape flat vector into grid.
    plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')
    for r in range(rows):  # Visit each row.
        for c in range(cols):  # Visit each column.
            plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')
    plt.title(title); plt.show()  # Render figure.
def action_values(v, s):  # Calculate one-step Bellman returns for all actions.
    result = []  # Collect candidate action values.
    for a in range(4):  # Enumerate actions using the known model.
        ns, r, done = step(s,a)  # Read model transition and reward.
        result.append(r + gamma*(0. if done else v[ns]))  # No bootstrap after terminal.
    return np.array(result)
def evaluate(policy, tol=1e-8):  # Iterative synchronous Bellman expectation backup.
    v = np.zeros(N)  # Initial value estimate for every state.
    history = []  # Keep maximum residual per sweep.
    for i in range(10000):  # Safety limit for numerical convergence.
        new = np.zeros(N)  # Separate array means updates use old values.
        for s in range(goal):  # Exclude terminal state.
            new[s] = policy[s] @ action_values(v,s)  # Probability-weighted action returns.
        delta = np.max(np.abs(new-v))  # Largest change anywhere in grid.
        history.append(delta); v = new  # Commit the sweep.
        if delta < tol: break  # Stop after convergence.
    return v, history
def greedy_policy(v):  # Construct deterministic policy from state values.
    p = np.zeros((N,4))  # One row of action probabilities per state.
    for s in range(N):  # Include a harmless row for terminal state.
        p[s,np.argmax(action_values(v,s))] = 1.  # Choose the maximum one-step return.
    return p
def display_policy(p):  # Print action map for the learned policy.
    labels = arrows[np.argmax(p,axis=1)].astype('<U4')  # Action name per state.
    labels[goal] = 'GOAL'  # Mark terminal rather than an action.
    print(labels.reshape(rows,cols))  # Print grid.


```

### Program 1: Initialize state values

```python

policy=np.full((N,4),.25)  # Uniform random policy at every state.
v0=np.zeros(N)  # Initialize state values.
print(v0.reshape(rows,cols))  # Display zeros.

```

Observed output:

```text

[[0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]]


```

### Program 2: Iterative evaluation

```python

v,history=evaluate(policy)  # Repeated Bellman expectation backups.
print('Sweeps:',len(history),'Final max change:',history[-1])  # Check convergence.
assert v[goal]==0 and history[-1]<1e-8  # Confirm terminal and tolerance.

```

Observed output:

```text

Sweeps: 259 Final max change: 9.625985342154308e-09


```

### Program 3: Visualize evaluation

```python

show_values(v,'Value of uniform policy')  # Values are larger near goal in this model.
plt.semilogy(history); plt.xlabel('Sweep'); plt.ylabel('Maximum change'); plt.show()  # Residual decreases.

```

### Analysis

Examine heatmap and residual. Higher values indicate better expected return under this policy, not necessarily optimal return.

### Extension

Compare uniform policy to a right/down-biased policy using evaluate().

### Questions and answers

1. **What is policy?** — Action probability distribution conditioned on state.

2. **What does evaluation do?** — Finds expected future return under a specified policy.

3. **What is state value?** — Expected discounted return starting at that state.

4. **What does Bellman express?** — Immediate reward plus discounted successor value averaged under policy.

5. **How iterate?** — Repeatedly apply the expectation backup.

6. **Does evaluation optimize?** — No, policy remains fixed.

7. **What is a sweep?** — One pass updating all nonterminal states.

8. **How know convergence?** — Maximum absolute value change falls below tolerance.

9. **What does gamma control?** — Weight assigned to future rewards.

10. **What is terminal value?** — Zero remaining return after the episode ends.


## Experiment 07: Policy Iteration and Value Iteration

Policy iteration alternates evaluation with greedy improvement. Value iteration uses V(s)<-max_a E[R+gamma V(S')] without full policy evaluation each sweep. With finite discounted MDPs these approaches target an optimal value/policy. Example: candidate returns 2.8 and 4.1 mean choose the second action.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
rows = cols = 4  # Grid dimensions.
N = rows*cols  # Number of states, numbered 0 through 15.
goal = N-1  # Bottom-right is absorbing terminal state.
moves = [(-1,0), (0,1), (1,0), (0,-1)]  # Up, right, down, left.
arrows = np.array(['U','R','D','L'])  # Printable action labels.
gamma = .95  # Discount future rewards.
def step(s, a):  # Known deterministic model of the Grid World.
    if s == goal:  # Terminal state has no remaining rewards.
        return goal, 0., True
    row, col = divmod(s, cols)  # Convert state number to two coordinates.
    dr, dc = moves[a]  # Extract movement for the chosen action.
    nr = int(np.clip(row+dr, 0, rows-1))  # Wall keeps agent inside grid.
    nc = int(np.clip(col+dc, 0, cols-1))  # Same boundary rule for columns.
    next_s = nr*cols+nc  # Convert new coordinates back to state number.
    done = next_s == goal  # Detect goal entry.
    return next_s, 10. if done else -1., done  # Goal bonus or step penalty.
def show_values(v, title):  # Display estimated values as a labeled heatmap.
    array = np.asarray(v).reshape(rows, cols)  # Reshape flat vector into grid.
    plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')
    for r in range(rows):  # Visit each row.
        for c in range(cols):  # Visit each column.
            plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')
    plt.title(title); plt.show()  # Render figure.
def action_values(v, s):  # Calculate one-step Bellman returns for all actions.
    result = []  # Collect candidate action values.
    for a in range(4):  # Enumerate actions using the known model.
        ns, r, done = step(s,a)  # Read model transition and reward.
        result.append(r + gamma*(0. if done else v[ns]))  # No bootstrap after terminal.
    return np.array(result)
def evaluate(policy, tol=1e-8):  # Iterative synchronous Bellman expectation backup.
    v = np.zeros(N)  # Initial value estimate for every state.
    history = []  # Keep maximum residual per sweep.
    for i in range(10000):  # Safety limit for numerical convergence.
        new = np.zeros(N)  # Separate array means updates use old values.
        for s in range(goal):  # Exclude terminal state.
            new[s] = policy[s] @ action_values(v,s)  # Probability-weighted action returns.
        delta = np.max(np.abs(new-v))  # Largest change anywhere in grid.
        history.append(delta); v = new  # Commit the sweep.
        if delta < tol: break  # Stop after convergence.
    return v, history
def greedy_policy(v):  # Construct deterministic policy from state values.
    p = np.zeros((N,4))  # One row of action probabilities per state.
    for s in range(N):  # Include a harmless row for terminal state.
        p[s,np.argmax(action_values(v,s))] = 1.  # Choose the maximum one-step return.
    return p
def display_policy(p):  # Print action map for the learned policy.
    labels = arrows[np.argmax(p,axis=1)].astype('<U4')  # Action name per state.
    labels[goal] = 'GOAL'  # Mark terminal rather than an action.
    print(labels.reshape(rows,cols))  # Print grid.


```

### Program 1: Evaluate initial policy

```python

p=np.full((N,4),.25)  # Start from uniform random decisions.
v,h=evaluate(p)  # Calculate value of initial strategy.
show_values(v,'Initial policy value')  # Visual baseline.

```

### Program 2: Policy iteration

```python

for iteration in range(100):  # Repeat evaluation and greedy improvement.
    v,h=evaluate(p)  # Evaluate current policy to tolerance.
    improved=greedy_policy(v)  # Choose best action according to current values.
    if np.array_equal(improved,p): break  # Policy no longer changes.
    p=improved  # Adopt greedy policy for next iteration.
print('Policy iterations:',iteration+1)  # Report count.
display_policy(p)  # Visualize learned action map.
v_pi=v.copy()  # Save values for comparison.

```

Observed output:

```text

Policy iterations: 3
[['R' 'R' 'R' 'D']
 ['R' 'R' 'R' 'D']
 ['R' 'R' 'R' 'D']
 ['R' 'R' 'R' 'GOAL']]


```

### Program 3: Value iteration

```python

v=np.zeros(N)  # Start with zero estimates.
for sweep in range(1000):  # Repeat optimality backups.
    new=np.zeros(N)  # Keep terminal at zero and maintain synchronous updates.
    for s in range(goal): new[s]=action_values(v,s).max()  # Maximum over actions.
    delta=np.max(np.abs(new-v)); v=new  # Commit sweep.
    if delta<1e-8: break  # Stop at numerical tolerance.
print('Value sweeps:',sweep+1,'Max PI/VI difference:',np.max(np.abs(v-v_pi)))  # Compare.
display_policy(greedy_policy(v)); show_values(v,'Optimal state values')  # Plot solution.
assert np.allclose(v,v_pi,atol=1e-6)  # Both optimal value estimates should agree.

```

Observed output:

```text

Value sweeps: 7 Max PI/VI difference: 0.0
[['R' 'R' 'R' 'D']
 ['R' 'R' 'R' 'D']
 ['R' 'R' 'R' 'D']
 ['R' 'R' 'R' 'GOAL']]


```

### Analysis

PI and VI should agree numerically on optimal values here; different tie-breaking may produce different but equally good actions.

### Extension

Change gamma and compare sweep count and policy.

### Questions and answers

1. **What is policy iteration?** — Alternating evaluation and greedy improvement.

2. **What is value iteration?** — Repeated optimality backups until value convergence.

3. **Bellman optimality?** — Maximum expected immediate plus discounted successor return.

4. **Difference?** — PI fully evaluates policies; VI directly improves state values.

5. **How obtain optimal policy?** — Take greedy actions with respect to optimal values.

6. **Two PI stages?** — Policy evaluation and improvement.

7. **How is VI different from evaluation?** — VI maximizes rather than averaging by policy.

8. **Purpose of optimality equation?** — Characterize best attainable expected return.

9. **What affects speed?** — Discount factor, transition structure, initialization and tolerance.

10. **Can different policies be optimal?** — Yes, ties can produce multiple optimal policies.


## Experiment 08: Monte Carlo Prediction and Epsilon-Soft Control

Monte Carlo estimates values from whole episodes without transition probabilities. Return G_t = R_(t+1)+gamma G_(t+1). First-visit MC updates each state or state-action pair once per episode, using its earliest occurrence. Epsilon-soft control maintains positive exploration probabilities. Example rewards [-1,10], gamma=.95 give return 8.5 at first transition.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
rows = cols = 4  # Grid dimensions.
N = rows*cols  # Number of states, numbered 0 through 15.
goal = N-1  # Bottom-right is absorbing terminal state.
moves = [(-1,0), (0,1), (1,0), (0,-1)]  # Up, right, down, left.
arrows = np.array(['U','R','D','L'])  # Printable action labels.
gamma = .95  # Discount future rewards.
def step(s, a):  # Known deterministic model of the Grid World.
    if s == goal:  # Terminal state has no remaining rewards.
        return goal, 0., True
    row, col = divmod(s, cols)  # Convert state number to two coordinates.
    dr, dc = moves[a]  # Extract movement for the chosen action.
    nr = int(np.clip(row+dr, 0, rows-1))  # Wall keeps agent inside grid.
    nc = int(np.clip(col+dc, 0, cols-1))  # Same boundary rule for columns.
    next_s = nr*cols+nc  # Convert new coordinates back to state number.
    done = next_s == goal  # Detect goal entry.
    return next_s, 10. if done else -1., done  # Goal bonus or step penalty.
def show_values(v, title):  # Display estimated values as a labeled heatmap.
    array = np.asarray(v).reshape(rows, cols)  # Reshape flat vector into grid.
    plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')
    for r in range(rows):  # Visit each row.
        for c in range(cols):  # Visit each column.
            plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')
    plt.title(title); plt.show()  # Render figure.
def action_values(v, s):  # Calculate one-step Bellman returns for all actions.
    result = []  # Collect candidate action values.
    for a in range(4):  # Enumerate actions using the known model.
        ns, r, done = step(s,a)  # Read model transition and reward.
        result.append(r + gamma*(0. if done else v[ns]))  # No bootstrap after terminal.
    return np.array(result)
def evaluate(policy, tol=1e-8):  # Iterative synchronous Bellman expectation backup.
    v = np.zeros(N)  # Initial value estimate for every state.
    history = []  # Keep maximum residual per sweep.
    for i in range(10000):  # Safety limit for numerical convergence.
        new = np.zeros(N)  # Separate array means updates use old values.
        for s in range(goal):  # Exclude terminal state.
            new[s] = policy[s] @ action_values(v,s)  # Probability-weighted action returns.
        delta = np.max(np.abs(new-v))  # Largest change anywhere in grid.
        history.append(delta); v = new  # Commit the sweep.
        if delta < tol: break  # Stop after convergence.
    return v, history
def greedy_policy(v):  # Construct deterministic policy from state values.
    p = np.zeros((N,4))  # One row of action probabilities per state.
    for s in range(N):  # Include a harmless row for terminal state.
        p[s,np.argmax(action_values(v,s))] = 1.  # Choose the maximum one-step return.
    return p
def display_policy(p):  # Print action map for the learned policy.
    labels = arrows[np.argmax(p,axis=1)].astype('<U4')  # Action name per state.
    labels[goal] = 'GOAL'  # Mark terminal rather than an action.
    print(labels.reshape(rows,cols))  # Print grid.
def epsilon_policy(q, eps):  # Build epsilon-soft action probabilities.
    p = np.full(4,eps/4)  # Allocate exploration mass uniformly.
    best = np.flatnonzero(q == q.max())  # Find all equally good actions.
    p[best] += (1-eps)/len(best)  # Share exploitation mass across ties.
    return p
def episode(policy, generator, start=0, cap=1000):  # Sample a complete goal-reaching trajectory.
    trajectory = []  # Tuples contain state, action, reward and successor.
    s = start  # Begin at selected starting state.
    for _ in range(cap):  # Prevent infinite loops in a programming error.
        a = int(generator.choice(4,p=policy[s]))  # Follow current stochastic policy.
        ns, r, done = step(s,a)  # Interact with environment.
        trajectory.append((s,a,r,ns,done))  # Store transition.
        s = ns  # Advance to next state.
        if done: return trajectory  # Only complete episodes are returned.
    raise RuntimeError('Episode exceeded cap; increase cap or exploration.')
def returns(trajectory):  # Calculate discounted returns from the end backward.
    g = 0.  # No rewards after terminal.
    values = []  # One return per transition.
    for s,a,r,ns,done in reversed(trajectory):  # Process last transition first.
        g = r + gamma*g  # Recursive definition of return.
        values.append(g)  # Store return at this time.
    return values[::-1]  # Restore chronological order.


```

### Program 1: Generate sample episodes

```python

p=np.full((N,4),.25)  # Uniform policy to collect episodes.
trajectory=episode(p,rng)  # Run until goal, recording transitions.
print('Episode length:',len(trajectory),'First transitions:',trajectory[:5])  # Inspect experience.
print('First return:',returns(trajectory)[0])  # Discounted return from start.

```

Observed output:

```text

Episode length: 49 First transitions: [(0, 3, -1.0, 0, False), (0, 1, -1.0, 1, False), (1, 3, -1.0, 0, False), (0, 2, -1.0, 4, False), (4, 0, -1.0, 0, False)]
First return: -17.442272289970738


```

### Program 2: First-visit MC prediction

```python

v=np.zeros(N); counts=np.zeros(N)  # Initialize sample means and visit counts.
for i in range(1000):  # Gather independent episodes under fixed policy.
    traj=episode(p,rng,start=int(rng.integers(goal)))  # Random nonterminal starts.
    seen=set()  # Record states already updated in this episode.
    for (s,a,r,ns,done),g in zip(traj,returns(traj)):  # Pair each state with future return.
        if s in seen: continue  # Skip repeated occurrences of the state.
        seen.add(s); counts[s]+=1  # Count first visit.
        v[s]+=(g-v[s])/counts[s]  # Incremental MC sample average.
exact,_=evaluate(p)  # Reference value from known model, not used by MC updates.
print('RMSE:',np.sqrt(np.mean((v-exact)**2)))  # Compare to DP ground truth.
show_values(v,'MC prediction')  # Visualize estimates.

```

Observed output:

```text

RMSE: 0.3813809218553676


```

### Program 3: Epsilon-soft MC control

```python

q=np.zeros((N,4)); counts=np.zeros((N,4))  # Store action values and sample counts.
p=np.full((N,4),.25)  # Initialize exploratory policy.
scores=[]  # Record episode returns.
for i in range(1500):  # Collect episodes and improve policy.
    traj=episode(p,rng,start=int(rng.integers(goal)))  # Sample using current policy.
    seen=set()  # Track first occurrences of state-action pairs.
    for (s,a,r,ns,done),g in zip(traj,returns(traj)):  # Visit first occurrences chronologically.
        if (s,a) in seen: continue  # Only first visit of each pair.
        seen.add((s,a)); counts[s,a]+=1  # Increase pair count.
        q[s,a]+=(g-q[s,a])/counts[s,a]  # Estimate expected return from the pair.
    for s in range(goal): p[s]=epsilon_policy(q[s],.1)  # Improve with nonzero exploration.
    scores.append(sum(t[2] for t in traj))  # Save total reward.
display_policy(p); show_values(q.max(axis=1),'MC control action-value maximum')  # Inspect solution.
print('Last 100 mean return:',np.mean(scores[-100:]))  # Report training metric.

```

Observed output:

```text

[['R' 'R' 'D' 'D']
 ['D' 'R' 'D' 'D']
 ['R' 'R' 'D' 'D']
 ['U' 'R' 'R' 'GOAL']]
Last 100 mean return: 7.13


```

### Analysis

Prediction should approximate the fixed policy, not optimal values. Control changes the policy and its samples accordingly.

### Extension

Increase MC episodes and measure RMSE against evaluate().

### Questions and answers

1. **Purpose of MC?** — Estimate returns directly from sampled episodes.

2. **Prediction vs control?** — Estimate a fixed policy vs improve decisions.

3. **Stages of episode?** — Reset, choose actions, receive rewards/transitions, terminate.

4. **What is epsilon-soft?** — Every action has probability at least epsilon/|A|.

5. **How does exploration help?** — It collects samples for alternatives.

6. **Why wait until completion?** — MC uses realized return after the visit.

7. **First-visit MC?** — Use only the earliest occurrence per episode.

8. **Every-visit MC?** — Use return from every occurrence.

9. **How does epsilon-soft ensure exploration?** — Uniform exploration places a nonzero probability on all actions.

10. **MC vs DP?** — MC samples episodes; DP computes expected backups from a model.


## Experiment 09: TD(0) and TD(lambda) Prediction

TD(0) updates V(s) using delta = r+gamma V(s_next)-V(s). TD(lambda) uses accumulating traces e(s) increased for the visited state and decayed by gamma*lambda; V <- V+alpha*delta*e. With lambda=0 the trace method reduces to TD(0). Example V(s)=2, r=-1, next value=4, gamma=.95 gives delta=.8, alpha=.1 gives new V=2.08.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
rows = cols = 4  # Grid dimensions.
N = rows*cols  # Number of states, numbered 0 through 15.
goal = N-1  # Bottom-right is absorbing terminal state.
moves = [(-1,0), (0,1), (1,0), (0,-1)]  # Up, right, down, left.
arrows = np.array(['U','R','D','L'])  # Printable action labels.
gamma = .95  # Discount future rewards.
def step(s, a):  # Known deterministic model of the Grid World.
    if s == goal:  # Terminal state has no remaining rewards.
        return goal, 0., True
    row, col = divmod(s, cols)  # Convert state number to two coordinates.
    dr, dc = moves[a]  # Extract movement for the chosen action.
    nr = int(np.clip(row+dr, 0, rows-1))  # Wall keeps agent inside grid.
    nc = int(np.clip(col+dc, 0, cols-1))  # Same boundary rule for columns.
    next_s = nr*cols+nc  # Convert new coordinates back to state number.
    done = next_s == goal  # Detect goal entry.
    return next_s, 10. if done else -1., done  # Goal bonus or step penalty.
def show_values(v, title):  # Display estimated values as a labeled heatmap.
    array = np.asarray(v).reshape(rows, cols)  # Reshape flat vector into grid.
    plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')
    for r in range(rows):  # Visit each row.
        for c in range(cols):  # Visit each column.
            plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')
    plt.title(title); plt.show()  # Render figure.
def action_values(v, s):  # Calculate one-step Bellman returns for all actions.
    result = []  # Collect candidate action values.
    for a in range(4):  # Enumerate actions using the known model.
        ns, r, done = step(s,a)  # Read model transition and reward.
        result.append(r + gamma*(0. if done else v[ns]))  # No bootstrap after terminal.
    return np.array(result)
def evaluate(policy, tol=1e-8):  # Iterative synchronous Bellman expectation backup.
    v = np.zeros(N)  # Initial value estimate for every state.
    history = []  # Keep maximum residual per sweep.
    for i in range(10000):  # Safety limit for numerical convergence.
        new = np.zeros(N)  # Separate array means updates use old values.
        for s in range(goal):  # Exclude terminal state.
            new[s] = policy[s] @ action_values(v,s)  # Probability-weighted action returns.
        delta = np.max(np.abs(new-v))  # Largest change anywhere in grid.
        history.append(delta); v = new  # Commit the sweep.
        if delta < tol: break  # Stop after convergence.
    return v, history
def greedy_policy(v):  # Construct deterministic policy from state values.
    p = np.zeros((N,4))  # One row of action probabilities per state.
    for s in range(N):  # Include a harmless row for terminal state.
        p[s,np.argmax(action_values(v,s))] = 1.  # Choose the maximum one-step return.
    return p
def display_policy(p):  # Print action map for the learned policy.
    labels = arrows[np.argmax(p,axis=1)].astype('<U4')  # Action name per state.
    labels[goal] = 'GOAL'  # Mark terminal rather than an action.
    print(labels.reshape(rows,cols))  # Print grid.
def td_predict(lam, seed, episodes=500, alpha=.05):
    generator=np.random.default_rng(seed)  # Independent random sequence.
    v=np.zeros(N)  # Initialize estimated state values.
    p=np.full((N,4),.25)  # Fixed random behavior policy.
    exact,_=evaluate(p)  # Obtain reference for measuring error only.
    errors=[]  # Per-episode RMSE.
    for i in range(episodes):  # Repeat prediction episodes.
        traces=np.zeros(N)  # Reset accumulating traces on every episode.
        s=int(generator.integers(goal))  # Choose nonterminal start.
        while s!=goal:  # Learn after each transition until terminal.
            a=int(generator.choice(4,p=p[s]))  # Sample fixed policy.
            ns,r,done=step(s,a)  # Observe reward and successor.
            delta=r+gamma*(0 if done else v[ns])-v[s]  # One-step TD prediction error.
            traces[s]+=1  # Increase eligibility of current state.
            v+=alpha*delta*traces  # Update all eligible states.
            traces*=gamma*lam  # Decay eligibility for next transition.
            s=ns  # Move forward.
        errors.append(np.sqrt(np.mean((v-exact)**2)))  # Compare with reference.
    return v,np.array(errors)


```

### Program 1: TD(0) prediction

```python

v0,err0=td_predict(0,42)  # No previous state eligibility.
print('Final RMSE:',err0[-1]); show_values(v0,'TD(0)')  # Plot estimate.

```

Observed output:

```text

Final RMSE: 0.6448948326037747


```

### Program 2: TD(lambda) eligibility traces

```python

vl,errl=td_predict(.8,42)  # Propagate errors to recently visited states.
print('Final RMSE:',errl[-1]); show_values(vl,'TD(lambda=.8)')  # Compare values.

```

Observed output:

```text

Final RMSE: 1.013422817958095


```

### Program 3: Compare prediction methods

```python

for lam in [0,.8]:  # Compare each choice over multiple runs.
    rmse=np.array([td_predict(lam,seed)[1] for seed in range(5)])  # Same seeds and settings.
    plt.plot(rmse.mean(axis=0),label=f'lambda={lam}')  # Mean error per episode.
    print(lam,'Final mean RMSE:',rmse[:,-1].mean())  # Report aggregate endpoint.
plt.xlabel('Episode'); plt.ylabel('RMSE vs exact value'); plt.legend(); plt.show()

```

Observed output:

```text

0 Final mean RMSE: 0.9651769489001666
0.8 Final mean RMSE: 1.3802613319440022


```

### Analysis

The workbook pre-lab section for experiment 9 is empty; these five preparatory questions plus five viva questions are newly authored. Fixed-policy prediction is evaluated against the DP reference.

### Extension

Try lambda=.2,.5,.9; compare averaged learning curves for several alpha values.

### Questions and answers

1. **What is TD learning?** — Learning from immediate rewards and successor estimates.

2. **What is bootstrapping?** — Using a learned estimate as part of the learning target.

3. **What is eligibility trace?** — A decaying memory of recently visited states/actions.

4. **What is lambda?** — Parameter controlling temporal reach of traces.

5. **Why reset traces?** — An episode should not inherit credit from unrelated previous episodes.

6. **Why update each step?** — TD targets are available immediately from the reward and next estimate.

7. **How does lambda=0 behave?** — Only the current state receives the update.

8. **Does larger lambda always converge faster?** — No; bias, variance, learning rate and task matter.

9. **How obtain an optimal policy from prediction alone?** — Cannot generally do so model-free using state values alone; use control or a model for greedy improvement.

10. **Why report RMSE?** — Quantifies numerical error relative to known reference values.


## Experiment 10: SARSA

SARSA updates Q(S,A) toward R+gamma Q(S_next,A_next), where A_next is actually sampled from the behavior policy. Terminal target is R. Example Q=2, reward=-1, next Q=4, gamma=.95, alpha=.1 yields Q=2.08. This is on-policy TD control.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
rows = cols = 4  # Grid dimensions.
N = rows*cols  # Number of states, numbered 0 through 15.
goal = N-1  # Bottom-right is absorbing terminal state.
moves = [(-1,0), (0,1), (1,0), (0,-1)]  # Up, right, down, left.
arrows = np.array(['U','R','D','L'])  # Printable action labels.
gamma = .95  # Discount future rewards.
def step(s, a):  # Known deterministic model of the Grid World.
    if s == goal:  # Terminal state has no remaining rewards.
        return goal, 0., True
    row, col = divmod(s, cols)  # Convert state number to two coordinates.
    dr, dc = moves[a]  # Extract movement for the chosen action.
    nr = int(np.clip(row+dr, 0, rows-1))  # Wall keeps agent inside grid.
    nc = int(np.clip(col+dc, 0, cols-1))  # Same boundary rule for columns.
    next_s = nr*cols+nc  # Convert new coordinates back to state number.
    done = next_s == goal  # Detect goal entry.
    return next_s, 10. if done else -1., done  # Goal bonus or step penalty.
def show_values(v, title):  # Display estimated values as a labeled heatmap.
    array = np.asarray(v).reshape(rows, cols)  # Reshape flat vector into grid.
    plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')
    for r in range(rows):  # Visit each row.
        for c in range(cols):  # Visit each column.
            plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')
    plt.title(title); plt.show()  # Render figure.
def action_values(v, s):  # Calculate one-step Bellman returns for all actions.
    result = []  # Collect candidate action values.
    for a in range(4):  # Enumerate actions using the known model.
        ns, r, done = step(s,a)  # Read model transition and reward.
        result.append(r + gamma*(0. if done else v[ns]))  # No bootstrap after terminal.
    return np.array(result)
def evaluate(policy, tol=1e-8):  # Iterative synchronous Bellman expectation backup.
    v = np.zeros(N)  # Initial value estimate for every state.
    history = []  # Keep maximum residual per sweep.
    for i in range(10000):  # Safety limit for numerical convergence.
        new = np.zeros(N)  # Separate array means updates use old values.
        for s in range(goal):  # Exclude terminal state.
            new[s] = policy[s] @ action_values(v,s)  # Probability-weighted action returns.
        delta = np.max(np.abs(new-v))  # Largest change anywhere in grid.
        history.append(delta); v = new  # Commit the sweep.
        if delta < tol: break  # Stop after convergence.
    return v, history
def greedy_policy(v):  # Construct deterministic policy from state values.
    p = np.zeros((N,4))  # One row of action probabilities per state.
    for s in range(N):  # Include a harmless row for terminal state.
        p[s,np.argmax(action_values(v,s))] = 1.  # Choose the maximum one-step return.
    return p
def display_policy(p):  # Print action map for the learned policy.
    labels = arrows[np.argmax(p,axis=1)].astype('<U4')  # Action name per state.
    labels[goal] = 'GOAL'  # Mark terminal rather than an action.
    print(labels.reshape(rows,cols))  # Print grid.
def epsilon_policy(q, eps):  # Build epsilon-soft action probabilities.
    p = np.full(4,eps/4)  # Allocate exploration mass uniformly.
    best = np.flatnonzero(q == q.max())  # Find all equally good actions.
    p[best] += (1-eps)/len(best)  # Share exploitation mass across ties.
    return p
def episode(policy, generator, start=0, cap=1000):  # Sample a complete goal-reaching trajectory.
    trajectory = []  # Tuples contain state, action, reward and successor.
    s = start  # Begin at selected starting state.
    for _ in range(cap):  # Prevent infinite loops in a programming error.
        a = int(generator.choice(4,p=policy[s]))  # Follow current stochastic policy.
        ns, r, done = step(s,a)  # Interact with environment.
        trajectory.append((s,a,r,ns,done))  # Store transition.
        s = ns  # Advance to next state.
        if done: return trajectory  # Only complete episodes are returned.
    raise RuntimeError('Episode exceeded cap; increase cap or exploration.')
def returns(trajectory):  # Calculate discounted returns from the end backward.
    g = 0.  # No rewards after terminal.
    values = []  # One return per transition.
    for s,a,r,ns,done in reversed(trajectory):  # Process last transition first.
        g = r + gamma*g  # Recursive definition of return.
        values.append(g)  # Store return at this time.
    return values[::-1]  # Restore chronological order.
def train_control(method, seed, episodes=700, alpha=.15, eps=.1):
    generator=np.random.default_rng(seed)  # Reproducible exploration.
    q=np.zeros((N,4))  # Q-table for state-action values.
    scores=[]  # Episode return tracking.
    for i in range(episodes):  # Training loop.
        s=0  # Begin in top-left corner.
        a=int(generator.choice(4,p=epsilon_policy(q[s],eps)))  # Initial behavior action.
        total=0.  # Undiscounted episode reward.
        for t in range(500):  # Safety cap (not a physical terminal state).
            ns,r,done=step(s,a)  # Execute current action.
            na=int(generator.choice(4,p=epsilon_policy(q[ns],eps)))  # Next behavior action.
            if done: target=r  # Terminal has no continuation.
            elif method=='sarsa': target=r+gamma*q[ns,na]  # Actual chosen next action.
            elif method=='q': target=r+gamma*q[ns].max()  # Greedy next-state target.
            else: raise ValueError(method)  # Catch invalid method names.
            q[s,a]+=alpha*(target-q[s,a])  # Update chosen state-action pair.
            total+=r  # Record reward.
            s,a=ns,na  # Advance to next state and action.
            if done: break  # End complete episode.
        scores.append(total)  # Store one return per episode.
    return q,np.array(scores)
def rollout(q):  # Evaluate greedy policy from start without training.
    s=0; path=[s]; total=0  # Reset evaluation.
    for _ in range(100):  # Cap loops to reveal bad policies.
        a=int(q[s].argmax())  # Select greedy action.
        s,r,done=step(s,a)  # Apply action.
        path.append(s); total+=r  # Store trajectory and reward.
        if done: break  # Stop at goal.
    print('Path:',path,'Return:',total,'Goal reached:',s==goal)
    return s==goal


```

### Program 1: Initialize environment and Q-table

```python

q=np.zeros((N,4))  # One value for each state-action pair.
print('Q shape:',q.shape,'Initial row:',q[0])  # Check 16 states and 4 actions.

```

Observed output:

```text

Q shape: (16, 4) Initial row: [0. 0. 0. 0.]


```

### Program 2: Train SARSA agent

```python

q,scores=train_control('sarsa',42)  # Select SARSA target.
print('Last 100 training return:',scores[-100:].mean())  # Estimate performance.
plt.plot(scores); plt.xlabel('Episode'); plt.ylabel('Return'); plt.show()  # Inspect learning.

```

Observed output:

```text

Last 100 training return: 4.47


```

### Program 3: Evaluate policy

```python

p=np.array([epsilon_policy(row,0) for row in q])  # Greedy probabilities, ties shared.
display_policy(p); show_values(q.max(axis=1),'SARSA maximum action value')  # Inspect decisions.
assert rollout(q)  # Verify greedy evaluation reaches goal.

```

Observed output:

```text

[['R' 'D' 'D' 'D']
 ['R' 'R' 'D' 'D']
 ['R' 'D' 'R' 'D']
 ['R' 'R' 'R' 'GOAL']]
Path: [0, 1, 5, 6, 10, 11, 15] Return: 5.0 Goal reached: True


```

### Analysis

Training rewards include exploration; evaluated greedy path can differ. SARSA estimates behavior-policy action values.

### Extension

Compare epsilon=.05 and .3; discuss how behavior affects learned values.

### Questions and answers

1. **What is SARSA?** — State-Action-Reward-State-Action TD control.

2. **Why on-policy?** — It uses next action drawn from the same behavior policy.

3. **Update equation?** — Q += alpha times [r+gamma Q(next,next action)-Q].

4. **Learning rate role?** — Controls update step size.

5. **Discount factor role?** — Weights continuation return.

6. **How follow current policy?** — Sample actions, including next action, using epsilon-greedy.

7. **How update Q-table?** — Modify only the experienced state-action pair.

8. **Why epsilon-greedy?** — Encourages exploration while exploiting estimates.

9. **SARSA vs MC control?** — SARSA bootstraps per step; MC uses full returns.

10. **Applications?** — Discrete navigation and other finite sequential decision tasks.


## Experiment 11: Q-Learning

Q-learning updates Q(S,A) toward R+gamma max_a Q(S_next,a), regardless of the behavior action selected next. Terminal target is R. Example Q=2, r=-1, successor max=5, gamma=.95, alpha=.1 gives delta=1.75 and new Q=2.175.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
rows = cols = 4  # Grid dimensions.
N = rows*cols  # Number of states, numbered 0 through 15.
goal = N-1  # Bottom-right is absorbing terminal state.
moves = [(-1,0), (0,1), (1,0), (0,-1)]  # Up, right, down, left.
arrows = np.array(['U','R','D','L'])  # Printable action labels.
gamma = .95  # Discount future rewards.
def step(s, a):  # Known deterministic model of the Grid World.
    if s == goal:  # Terminal state has no remaining rewards.
        return goal, 0., True
    row, col = divmod(s, cols)  # Convert state number to two coordinates.
    dr, dc = moves[a]  # Extract movement for the chosen action.
    nr = int(np.clip(row+dr, 0, rows-1))  # Wall keeps agent inside grid.
    nc = int(np.clip(col+dc, 0, cols-1))  # Same boundary rule for columns.
    next_s = nr*cols+nc  # Convert new coordinates back to state number.
    done = next_s == goal  # Detect goal entry.
    return next_s, 10. if done else -1., done  # Goal bonus or step penalty.
def show_values(v, title):  # Display estimated values as a labeled heatmap.
    array = np.asarray(v).reshape(rows, cols)  # Reshape flat vector into grid.
    plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')
    for r in range(rows):  # Visit each row.
        for c in range(cols):  # Visit each column.
            plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')
    plt.title(title); plt.show()  # Render figure.
def action_values(v, s):  # Calculate one-step Bellman returns for all actions.
    result = []  # Collect candidate action values.
    for a in range(4):  # Enumerate actions using the known model.
        ns, r, done = step(s,a)  # Read model transition and reward.
        result.append(r + gamma*(0. if done else v[ns]))  # No bootstrap after terminal.
    return np.array(result)
def evaluate(policy, tol=1e-8):  # Iterative synchronous Bellman expectation backup.
    v = np.zeros(N)  # Initial value estimate for every state.
    history = []  # Keep maximum residual per sweep.
    for i in range(10000):  # Safety limit for numerical convergence.
        new = np.zeros(N)  # Separate array means updates use old values.
        for s in range(goal):  # Exclude terminal state.
            new[s] = policy[s] @ action_values(v,s)  # Probability-weighted action returns.
        delta = np.max(np.abs(new-v))  # Largest change anywhere in grid.
        history.append(delta); v = new  # Commit the sweep.
        if delta < tol: break  # Stop after convergence.
    return v, history
def greedy_policy(v):  # Construct deterministic policy from state values.
    p = np.zeros((N,4))  # One row of action probabilities per state.
    for s in range(N):  # Include a harmless row for terminal state.
        p[s,np.argmax(action_values(v,s))] = 1.  # Choose the maximum one-step return.
    return p
def display_policy(p):  # Print action map for the learned policy.
    labels = arrows[np.argmax(p,axis=1)].astype('<U4')  # Action name per state.
    labels[goal] = 'GOAL'  # Mark terminal rather than an action.
    print(labels.reshape(rows,cols))  # Print grid.
def epsilon_policy(q, eps):  # Build epsilon-soft action probabilities.
    p = np.full(4,eps/4)  # Allocate exploration mass uniformly.
    best = np.flatnonzero(q == q.max())  # Find all equally good actions.
    p[best] += (1-eps)/len(best)  # Share exploitation mass across ties.
    return p
def episode(policy, generator, start=0, cap=1000):  # Sample a complete goal-reaching trajectory.
    trajectory = []  # Tuples contain state, action, reward and successor.
    s = start  # Begin at selected starting state.
    for _ in range(cap):  # Prevent infinite loops in a programming error.
        a = int(generator.choice(4,p=policy[s]))  # Follow current stochastic policy.
        ns, r, done = step(s,a)  # Interact with environment.
        trajectory.append((s,a,r,ns,done))  # Store transition.
        s = ns  # Advance to next state.
        if done: return trajectory  # Only complete episodes are returned.
    raise RuntimeError('Episode exceeded cap; increase cap or exploration.')
def returns(trajectory):  # Calculate discounted returns from the end backward.
    g = 0.  # No rewards after terminal.
    values = []  # One return per transition.
    for s,a,r,ns,done in reversed(trajectory):  # Process last transition first.
        g = r + gamma*g  # Recursive definition of return.
        values.append(g)  # Store return at this time.
    return values[::-1]  # Restore chronological order.
def train_control(method, seed, episodes=700, alpha=.15, eps=.1):
    generator=np.random.default_rng(seed)  # Reproducible exploration.
    q=np.zeros((N,4))  # Q-table for state-action values.
    scores=[]  # Episode return tracking.
    for i in range(episodes):  # Training loop.
        s=0  # Begin in top-left corner.
        a=int(generator.choice(4,p=epsilon_policy(q[s],eps)))  # Initial behavior action.
        total=0.  # Undiscounted episode reward.
        for t in range(500):  # Safety cap (not a physical terminal state).
            ns,r,done=step(s,a)  # Execute current action.
            na=int(generator.choice(4,p=epsilon_policy(q[ns],eps)))  # Next behavior action.
            if done: target=r  # Terminal has no continuation.
            elif method=='sarsa': target=r+gamma*q[ns,na]  # Actual chosen next action.
            elif method=='q': target=r+gamma*q[ns].max()  # Greedy next-state target.
            else: raise ValueError(method)  # Catch invalid method names.
            q[s,a]+=alpha*(target-q[s,a])  # Update chosen state-action pair.
            total+=r  # Record reward.
            s,a=ns,na  # Advance to next state and action.
            if done: break  # End complete episode.
        scores.append(total)  # Store one return per episode.
    return q,np.array(scores)
def rollout(q):  # Evaluate greedy policy from start without training.
    s=0; path=[s]; total=0  # Reset evaluation.
    for _ in range(100):  # Cap loops to reveal bad policies.
        a=int(q[s].argmax())  # Select greedy action.
        s,r,done=step(s,a)  # Apply action.
        path.append(s); total+=r  # Store trajectory and reward.
        if done: break  # Stop at goal.
    print('Path:',path,'Return:',total,'Goal reached:',s==goal)
    return s==goal


```

### Program 1: Initialize Q-table

```python

q=np.zeros((N,4))  # Value of each state-action pair starts at zero.
print(q.shape,q[0])  # Inspect initialization.

```

Observed output:

```text

(16, 4) [0. 0. 0. 0.]


```

### Program 2: Train Q-learning

```python

q,scores=train_control('q',42)  # Use greedy bootstrap target.
print('Last 100 training return:',scores[-100:].mean())  # Summarize training.
plt.plot(scores); plt.xlabel('Episode'); plt.ylabel('Return'); plt.show()  # Plot training return.

```

Observed output:

```text

Last 100 training return: 4.46


```

### Program 3: Extract greedy optimal-policy estimate

```python

display_policy(np.array([epsilon_policy(row,0) for row in q]))  # Display greedy strategy.
assert rollout(q)  # Verify goal-reaching behavior.
show_values(q.max(axis=1),'Q-learning maximum action value')  # Display learned estimates.
qs,ss=train_control('sarsa',42)  # Same environment and settings, different target.
print('SARSA vs Q last 100:',ss[-100:].mean(),scores[-100:].mean())  # Compare observed results.

```

Observed output:

```text

[['D' 'D' 'D' 'D']
 ['R' 'D' 'D' 'D']
 ['R' 'R' 'D' 'D']
 ['R' 'R' 'R' 'GOAL']]
Path: [0, 4, 5, 9, 10, 14, 15] Return: 5.0 Goal reached: True
SARSA vs Q last 100: 4.47 4.46


```

### Analysis

A successful route is evidence of a useful policy, not proof that every Q estimate has converged to its true optimum.

### Extension

Use different learning rates and evaluate greedy success from each starting cell.

### Questions and answers

1. **What is Q-learning?** — Off-policy tabular TD control estimating greedy action values.

2. **How use maximum Q?** — Bootstrap with maximum successor action value.

3. **Bellman optimality role?** — The sample target approximates the optimality backup.

4. **How update Q?** — Q += alpha*(r+gamma max Q(next)-Q).

5. **SARSA difference?** — SARSA uses actual next action, Q-learning uses max.

6. **Why off-policy?** — Exploratory behavior differs from greedy target.

7. **What is maximum future reward?** — Maximum estimated future return, not immediate reward.

8. **What happens at terminal?** — Do not bootstrap beyond terminal.

9. **Can Q-learning solve continuous state problems directly?** — Tabular Q needs discrete finite states; approximators can extend it.

10. **Where applicable?** — Finite MDPs such as grid navigation and routing.


## Experiment 12: Actor-Critic for CartPole

CartPole balances a pole through left/right forces from four continuous observations. Actor pi(a|s) is a single-layer softmax neural policy; critic V(s)=v^T phi(s) estimates scaled value using linear, squared and interaction features. Training uses r/10, a positive scaling that preserves the objective ordering. delta=r/10+gamma V(s_next)-V(s); critic learns V, actor ascends delta times grad log pi. Example delta=+2 promotes the sampled action; delta=-2 discourages it. This lightweight simulator uses CartPole-style dynamics and finite 500-step episodes, not the official Gymnasium API.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
class CartPole:  # Small NumPy physics simulator; no external Gymnasium dependency.
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)  # Independent reset generator.
    def reset(self):
        self.state = self.rng.uniform(-.05,.05,4)  # x, x velocity, angle, angular velocity.
        self.t = 0  # Reset elapsed steps.
        return self.state.copy()  # Return a copy so callers cannot change simulator state.
    def step(self, action):
        x, xd, theta, td = self.state  # Unpack current physical state.
        force = 10. if action == 1 else -10.  # Fixed left/right force.
        m, M, l, g, dt = .1, 1., .5, 9.8, .02  # Pole/cart mass, half-length, gravity, integration step.
        st, ct = np.sin(theta), np.cos(theta)  # Trigonometric projections.
        temp = (force+m*l*td**2*st)/(M+m)  # Intermediate horizontal acceleration term.
        ta = (g*st-ct*temp)/(l*(4/3-m*ct**2/(M+m)))  # Angular acceleration.
        xa = temp-m*l*ta*ct/(M+m)  # Cart acceleration coupled to pole.
        self.state = np.array([x+dt*xd,xd+dt*xa,theta+dt*td,td+dt*ta])  # Euler integration.
        self.t += 1  # Advance elapsed time.
        terminated = bool(abs(self.state[0])>2.4 or abs(self.state[2])>np.deg2rad(12))  # Failure.
        truncated = self.t >= 500  # Time limit, not physical failure.
        return self.state.copy(), 1., terminated, truncated  # Reward of one per step.
def features(s):  # Scale state coordinates to balance gradient magnitudes.
    return np.r_[s/np.array([2.4,2.,.20944,2.]),1.]  # Append bias feature.
def probs(w, x):  # Single dense softmax policy network with bias.
    logits = x @ w  # Two action logits.
    e = np.exp(logits-logits.max())  # Stabilized exponential.
    return e/e.sum()  # Action probabilities.
def grad_log(p,a,x):  # Analytic gradient of log pi(a|s) w.r.t. weights.
    onehot = np.eye(2)[a]  # Indicator of sampled action.
    return np.outer(x,onehot-p)  # Derivative of log-softmax.
def test(w, seed=2000, n=30):  # Independent evaluation, no parameter updates.
    env = CartPole(seed)  # Separate simulator seeds from training.
    random = np.random.default_rng(seed+1)  # Sample actions reproducibly.
    scores = []  # Record episode lengths.
    for _ in range(n):
        s = env.reset(); score = 0  # Initialize episode and undiscounted return.
        while True:
            p = probs(w,features(s))  # Use the same stochastic policy as training.
            a = int(random.choice(2,p=p))  # Sample action.
            s,r,term,trunc = env.step(a)  # Advance simulator.
            score += r  # Accumulate reward.
            if term or trunc: break  # End on failure or time limit.
        scores.append(score)  # Store complete evaluation score.
    return np.array(scores)
def plot_scores(scores):
    window=25  # Moving average window length.
    plt.plot(scores,alpha=.25,label='Training return')
    plt.plot(np.arange(window-1,len(scores)),np.convolve(scores,np.ones(window)/window,'valid'),label='25-episode mean')
    plt.xlabel('Episode'); plt.ylabel('Return (steps)'); plt.legend(); plt.show()
def critic_features(s):  # Quadratic features model symmetric failure risks.
    x=features(s)[:4]  # Drop the actor's bias; use scaled observations.
    return np.r_[x,x*x,x[2]*x[3],x[0]*x[1],1.]  # Linear, squared, interaction and bias features.
def actor_critic(seed=42, episodes=600):
    generator=np.random.default_rng(seed)  # Random action sequence.
    env=CartPole(seed+1)  # Training reset seed.
    w=np.zeros((5,2))  # Actor weight matrix; initial policy is uniform.
    critic=np.zeros(11)  # Value approximator over nonlinear feature vector.
    scores=[]  # Store per-episode total rewards.
    gamma=.99; actor_lr=.03; critic_lr=.03  # Discount and separate step sizes.
    for ep in range(episodes):
        s=env.reset(); total=0.; importance=1.  # Reset initial state and discount weighting.
        while True:
            x=features(s); p=probs(w,x)  # Encode state and compute policy.
            a=int(generator.choice(2,p=p))  # Sample the actor's action.
            ns,r,term,trunc=env.step(a)  # Observe next state and reward.
            y=critic_features(s); ny=critic_features(ns)  # Current and successor critic features.
            target=r/10+gamma*(0. if (term or trunc) else ny@critic)  # Scaled reward; terminal target has no bootstrap.
            delta=target-y@critic  # TD error estimates scaled advantage.
            critic+=critic_lr*delta*y  # Semi-gradient critic update.
            w+=actor_lr*importance*delta*grad_log(p,a,x)  # Policy-gradient actor step.
            importance*=gamma  # Discount weight for episodic objective.
            total+=r; s=ns  # Advance interaction and return.
            if term or trunc: break  # End episode.
        scores.append(total)  # Record training curve.
    return w,critic,np.array(scores)


```

### Program 1: Initialize environment

```python

env=CartPole(41); s=env.reset()  # Initialize four observations.
w0=np.zeros((5,2))  # Four scaled observations plus bias, two output actions.
print('Observation:',s.round(3),'Action probabilities:',probs(w0,features(s)))  # Inspect.
baseline=test(w0)  # Evaluate untrained uniform actor.
print('Untrained mean:',baseline.mean())  # Baseline performance.

```

Observed output:

```text

Observation: [ 0.045  0.027 -0.037  0.033] Action probabilities: [0.5 0.5]
Untrained mean: 19.933333333333334


```

### Program 2: Train actor and critic

```python

w,critic,scores=actor_critic()  # Learn from one-step TD advantage.
print('Actor shape:',w.shape,'Critic shape:',critic.shape)  # Confirm two models.
plot_scores(scores)  # Visualize training trajectory.

```

Observed output:

```text

Actor shape: (5, 2) Critic shape: (11,)


```

### Program 3: Evaluate actor

```python

result=test(w)  # New reset stream; no updates.
print('Trained mean:',result.mean(),'Std:',result.std(),'Max:',result.max())  # Report measured performance.
print('Change from untrained:',result.mean()-baseline.mean())  # Compare on same test seed.
plt.boxplot([baseline,result],labels=['Untrained','Trained']); plt.ylabel('Episode return'); plt.show()

```

Observed output:

```text

Trained mean: 343.03333333333336 Std: 80.33284232215088 Max: 500.0
Change from untrained: 323.1


```

### Analysis

The initial linear critic underperformed the random baseline. The revised quadratic critic and scaled reward were selected using a pilot run; evaluation is illustrative, not an unbiased benchmark comparison. Learning is stochastic; repeat across new seeds. No claim of benchmark solution or convergence.

### Extension

Try multiple training seeds, tune learning rates, and report mean and variability over evaluation episodes.

### Questions and answers

1. **What is Actor-Critic?** — An actor parameterizes the policy; critic estimates value/advantage.

2. **How critic evaluates actions?** — TD error compares observed target to predicted value.

3. **Policy optimization?** — Adjust policy parameters toward higher expected return.

4. **Why CartPole?** — Simple benchmark requiring continuous observation and sequential control.

5. **Advantage over tabular Q?** — Policy/value approximators can generalize across continuous observations.

6. **Why two models?** — Separate action choice from evaluation.

7. **How does critic improve actor?** — Its TD error weights the actor gradient.

8. **Advantage of policy methods?** — Can optimize stochastic parameterized policies directly.

9. **What ends an episode?** — Angle/cart failure or time cap.

10. **Actor-Critic vs Q-learning?** — Actor uses policy gradient and critic; Q-learning uses max action-value targets.


## Experiment 13: REINFORCE Policy Optimization

REINFORCE is a Monte Carlo policy gradient algorithm. Collect a complete episode, calculate reward-to-go G_t, then ascend sum_t gamma^t G_t grad log pi(A_t|S_t). It has no critic and can have high-variance gradients. For rewards [1,1,1], gamma=.99 yields returns [2.9701,1.99,1]. The softmax affine layer is the policy network; gradients are calculated analytically in NumPy.

### Setup

```python

import numpy as np  # Arrays, numerical computation and random numbers.
import matplotlib.pyplot as plt  # Visualize rewards and learned values.
rng = np.random.default_rng(42)  # Fixed seed permits reproducible trials.
class CartPole:  # Small NumPy physics simulator; no external Gymnasium dependency.
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)  # Independent reset generator.
    def reset(self):
        self.state = self.rng.uniform(-.05,.05,4)  # x, x velocity, angle, angular velocity.
        self.t = 0  # Reset elapsed steps.
        return self.state.copy()  # Return a copy so callers cannot change simulator state.
    def step(self, action):
        x, xd, theta, td = self.state  # Unpack current physical state.
        force = 10. if action == 1 else -10.  # Fixed left/right force.
        m, M, l, g, dt = .1, 1., .5, 9.8, .02  # Pole/cart mass, half-length, gravity, integration step.
        st, ct = np.sin(theta), np.cos(theta)  # Trigonometric projections.
        temp = (force+m*l*td**2*st)/(M+m)  # Intermediate horizontal acceleration term.
        ta = (g*st-ct*temp)/(l*(4/3-m*ct**2/(M+m)))  # Angular acceleration.
        xa = temp-m*l*ta*ct/(M+m)  # Cart acceleration coupled to pole.
        self.state = np.array([x+dt*xd,xd+dt*xa,theta+dt*td,td+dt*ta])  # Euler integration.
        self.t += 1  # Advance elapsed time.
        terminated = bool(abs(self.state[0])>2.4 or abs(self.state[2])>np.deg2rad(12))  # Failure.
        truncated = self.t >= 500  # Time limit, not physical failure.
        return self.state.copy(), 1., terminated, truncated  # Reward of one per step.
def features(s):  # Scale state coordinates to balance gradient magnitudes.
    return np.r_[s/np.array([2.4,2.,.20944,2.]),1.]  # Append bias feature.
def probs(w, x):  # Single dense softmax policy network with bias.
    logits = x @ w  # Two action logits.
    e = np.exp(logits-logits.max())  # Stabilized exponential.
    return e/e.sum()  # Action probabilities.
def grad_log(p,a,x):  # Analytic gradient of log pi(a|s) w.r.t. weights.
    onehot = np.eye(2)[a]  # Indicator of sampled action.
    return np.outer(x,onehot-p)  # Derivative of log-softmax.
def test(w, seed=2000, n=30):  # Independent evaluation, no parameter updates.
    env = CartPole(seed)  # Separate simulator seeds from training.
    random = np.random.default_rng(seed+1)  # Sample actions reproducibly.
    scores = []  # Record episode lengths.
    for _ in range(n):
        s = env.reset(); score = 0  # Initialize episode and undiscounted return.
        while True:
            p = probs(w,features(s))  # Use the same stochastic policy as training.
            a = int(random.choice(2,p=p))  # Sample action.
            s,r,term,trunc = env.step(a)  # Advance simulator.
            score += r  # Accumulate reward.
            if term or trunc: break  # End on failure or time limit.
        scores.append(score)  # Store complete evaluation score.
    return np.array(scores)
def plot_scores(scores):
    window=25  # Moving average window length.
    plt.plot(scores,alpha=.25,label='Training return')
    plt.plot(np.arange(window-1,len(scores)),np.convolve(scores,np.ones(window)/window,'valid'),label='25-episode mean')
    plt.xlabel('Episode'); plt.ylabel('Return (steps)'); plt.legend(); plt.show()
def reinforce(seed=42, episodes=500):
    generator=np.random.default_rng(seed)  # Random choice stream.
    env=CartPole(seed+1)  # Independent reset generator.
    w=np.zeros((5,2))  # Dense softmax policy network.
    gamma=.99; lr=.002  # Discount factor and learning rate.
    scores=[]  # Track total reward.
    for ep in range(episodes):  # Update only after collecting an episode.
        s=env.reset(); history=[]  # Reset simulator and save gradients/rewards.
        while True:
            x=features(s); p=probs(w,x)  # State features and action probabilities.
            a=int(generator.choice(2,p=p))  # Sample action from current policy.
            ns,r,term,trunc=env.step(a)  # Execute action.
            history.append((grad_log(p,a,x),r))  # Save score-function gradient and reward.
            s=ns  # Advance state.
            if term or trunc: break  # Wait for episode completion.
        g=0.; ret=[]  # Compute returns backward.
        for grad,r in reversed(history):
            g=r+gamma*g  # Discounted reward-to-go.
            ret.append(g)  # Collect returns in reverse order.
        ret=ret[::-1]  # Restore chronological order.
        gradient=np.zeros_like(w)  # Accumulate episodic REINFORCE gradient.
        for t,((grad,r),g) in enumerate(zip(history,ret)):
            gradient+=gamma**t*g*grad  # Discounted score-function estimator.
        w+=lr*gradient  # Gradient ascent on estimated episodic objective.
        scores.append(sum(r for grad,r in history))  # Record total reward.
    return w,np.array(scores)


```

### Program 1: Initialize environment and policy

```python

env=CartPole(41); s=env.reset()  # Obtain initial continuous observation.
w0=np.zeros((5,2))  # Initialize dense network including bias.
print('Policy probabilities:',probs(w0,features(s)))  # Initially uniform.
baseline=test(w0); print('Untrained mean:',baseline.mean())  # Baseline evaluation.

```

Observed output:

```text

Policy probabilities: [0.5 0.5]
Untrained mean: 19.933333333333334


```

### Program 2: Train REINFORCE

```python

w,scores=reinforce()  # Generate complete episodes and update policy.
print('Last 50 training average:',scores[-50:].mean())  # Summarize observed result.
plot_scores(scores)  # Display training curve.

```

Observed output:

```text

Last 50 training average: 81.46


```

### Program 3: Evaluate REINFORCE

```python

result=test(w)  # Evaluate stochastic policy on independent resets.
print('Trained mean:',result.mean(),'Std:',result.std(),'Max:',result.max())  # Report.
print('Change from untrained:',result.mean()-baseline.mean())  # Baseline contrast.
plt.boxplot([baseline,result],labels=['Untrained','Trained']); plt.ylabel('Episode return'); plt.show()

```

Observed output:

```text

Trained mean: 41.96666666666667 Std: 21.05783042533637 Max: 79.0
Change from untrained: 22.033333333333335


```

### Analysis

Use evaluation returns, not one lucky training episode, to assess improvement. This is basic REINFORCE without a learned baseline.

### Extension

Change learning rate and compare three independent training seeds; discuss why the gradient can be noisy.

### Questions and answers

1. **What is REINFORCE?** — Monte Carlo policy gradient using sampled episode returns.

2. **What is policy optimization?** — Changing policy parameters to improve expected return.

3. **What is policy gradient?** — Derivative of expected return with respect to policy parameters.

4. **What is CartPole?** — Cart and hinged pole balancing task with two force directions.

5. **What does gamma do?** — Discounts later rewards.

6. **Objective of REINFORCE?** — Maximize expected discounted episodic return.

7. **Why Monte Carlo?** — Reward-to-go comes from complete sampled episodes.

8. **Why use discounted returns?** — Weight future outcomes and assign credit to each action.

9. **REINFORCE vs Q-learning?** — Direct stochastic policy gradient versus max-bootstrap action-value learning.

10. **Applications?** — Sequential control with parameterized policies; variance reduction is often needed.
