# Detailed line-by-line code walkthrough

This appendix follows the exact executable code in the 13 notebooks. Each code cell has independent 1-based line numbering. All nonblank source lines are explained, including imports, helpers, branch conditions, loops, updates, and plotted/printed output. Code and measured outputs are unchanged.

**Study method:** run each setup and three programs in order. For random experiments, compare actual output across seeds. Mathematical dry runs are illustrative, not measured output.

## Experiment 01: Random Action Selection

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 47. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `means = np.array([.1, .3, .5, .7, .9])`

Constructs a one-dimensional array of five Bernoulli success probabilities. Arm 0 has probability 0.1 and arm 4 has probability 0.9. These are the simulator's true parameters, not information that a learning agent may observe directly.

**Line 5:** `k = len(means)`

len counts entries of means and returns 5. Using k instead of hard-coding five lets the bandit algorithm adapt if more arms are supplied.

**Line 6:** `def pull(a, generator):`

Defines a callable environment function. a is the selected arm index and generator is an explicit random number generator; the indented body will execute only when pull is called.

**Line 7:** `return int(generator.random() < means[a])`

random() produces a uniform draw u in [0,1); means[a] retrieves the selected arm's success probability. The comparison yields True with that probability and int converts True/False to 1/0 (e.g., u=.4 and mean=.7 gives reward 1).

**Line 8:** `def softmax(q, tau):`

Defines the softmax helper. q is the vector of estimated rewards and tau is temperature; the latter must be positive to avoid division by zero.

**Line 9:** `logits = (q - np.max(q)) / tau`

Subtracts the largest q-value from every estimate, then divides by tau. Subtracting a common constant leaves normalized softmax unchanged while making the largest exponent equal to exp(0)=1; smaller tau sharpens the distribution.

**Line 10:** `weights = np.exp(logits)`

Applies the exponential elementwise. Since exp is monotone, actions with larger logits obtain larger positive weights, but these weights are not yet probabilities.

**Line 11:** `return weights / weights.sum()`

Divides each weight by the scalar sum of all weights; the returned k-element vector sums to 1 (up to rounding), as required by probability sampling.

**Line 12:** `def greedy(q, generator):`

Defines a greedy action selector that still handles ties fairly. A fixed argmax would favor the first arm when all Q-values start equal.

**Line 13:** `return int(generator.choice(np.flatnonzero(q == q.max())))`

q.max() finds the highest estimate, q==q.max() produces a Boolean mask, and flatnonzero converts True entries to indices. choice samples uniformly among those indices; int converts NumPy's scalar to an ordinary integer.

**Line 14:** `def train(method, seed, steps=1000, eps=.1, tau=.1, c=1.0):`

Defines the common training routine. method selects an exploration algorithm; seed controls randomness; steps defaults to 1000; eps, tau and c are the exploration probability, softmax temperature and UCB confidence scale.

**Line 15:** `generator = np.random.default_rng(seed)`

Constructs a fresh generator each time train runs, isolating each repetition from previous calls. Matching seeds helps compare settings, although different algorithms consume random draws differently.

**Line 16:** `q = np.zeros(k)`

Allocates k floating-point zeros for Q estimates, one per arm. No observed reward has been used yet, so this is an initialization rather than a claim that all true means are zero.

**Line 17:** `n = np.zeros(k, dtype=int)`

Allocates k integer zeros for counts, preventing fractional numbers of pulls. The entry n[a] is the number of times arm a has been chosen.

**Line 18:** `successes = np.ones(k)`

Creates the Beta posterior's alpha vector with one pseudo-success per arm. Together with the corresponding failure vector, Beta(1,1) expresses a uniform prior over a Bernoulli success probability.

**Line 19:** `failures = np.ones(k)`

Creates the Beta posterior's beta vector with one pseudo-failure per arm. These ones are prior parameters, not actual failures recorded by the simulation.

**Line 20:** `rewards = np.zeros(steps)`

Reserves a floating-point array of length steps. At time t, rewards[t] will hold the observed binary reward; the sequence supports cumulative and average metrics.

**Line 21:** `for t in range(steps):`

range(steps) yields 0 through steps-1. Each indented iteration represents choosing an arm, observing a reward and updating its statistics once.

**Line 22:** `if method == 'random':`

Checks the method string for the uniform-random baseline. If True, the following branch is used and other elif branches are skipped.

**Line 23:** `a = int(generator.integers(k))`

integers(k) samples one integer from 0 to k-1 uniformly; conversion to int makes it safe as an ordinary arm index. Each choice is independent of the Q estimates.

**Line 24:** `elif method == 'epsilon':`

Selects the epsilon-greedy branch only if method equals the specified string and the earlier condition was false.

**Line 25:** `a = int(generator.integers(k)) if generator.random() < eps else greedy(q, generator)`

Uses a conditional expression: with probability eps, draw a uniform arm, otherwise call greedy on q. At eps=.1, 90% of decisions exploit (though exploration can also choose the greedy arm).

**Line 26:** `elif method == 'softmax':`

Checks whether the requested selection strategy is softmax rather than random or epsilon-greedy.

**Line 27:** `a = int(generator.choice(k, p=softmax(q, tau)))`

Computes the probability vector softmax(q,tau), then passes it as p to choice over k arm indices. Unlike greedy selection, lower-valued arms usually retain nonzero probability.

**Line 28:** `elif method == 'ucb':`

Selects the upper-confidence-bound branch. This method values both the estimated reward and uncertainty caused by limited observations.

**Line 29:** `a = t if t < k else greedy(q + c*np.sqrt(np.log(t+1)/n), generator)`

For t<k, choose a=t to pull each arm once; otherwise use index Q[a]+c*sqrt(log(t+1)/n[a]) and randomly break ties. The forced pulls avoid division by zero; larger counts shrink the exploration bonus.

**Line 30:** `elif method == 'thompson':`

Selects Bayesian Thompson sampling. This branch uses sampled plausible reward probabilities, not fixed confidence intervals.

**Line 31:** `a = greedy(generator.beta(successes, failures), generator)`

Draws one Beta(alpha,beta) sample for each arm with its own posterior parameters and chooses the largest sample. An uncertain arm can still win a draw even if its posterior mean is lower.

**Line 32:** `else:`

Fallback branch is executed only when none of the supported method names matched. It makes an unsupported algorithm an explicit error.

**Line 33:** `raise ValueError(method)`

Raises Python ValueError containing the supplied method, stopping that call rather than returning misleading untrained results.

**Line 34:** `r = pull(a, generator)`

Calls the simulated environment using the chosen arm and current generator. r is a single realized 0/1 outcome, not the true mean.

**Line 35:** `n[a] += 1`

Increments the count of only the selected arm. For example, if arm 3 had already been selected twice, n[3] becomes 3 before calculating the sample mean.

**Line 36:** `q[a] += (r-q[a])/n[a]`

Computes the prediction error r-Q[a], divides by the new visit count, and adds it to that arm's estimate. Example: old Q=.5, third pull r=1 -> .5+(.5/3)=.6667; other Q-values stay unchanged.

**Line 37:** `successes[a] += r`

Adds r to the selected arm's Beta alpha parameter. If r=1 this registers one success; if r=0 it stays unchanged.

**Line 38:** `failures[a] += 1-r`

Adds 1-r to the selected arm's Beta beta parameter. A reward of zero contributes a failure; exactly one posterior parameter increases for each binary outcome.

**Line 39:** `rewards[t] = r`

Writes the observed reward into the array at time index t (zero-based). This preserves order and enables the learning curve.

**Line 40:** `return q, n, rewards`

Returns a three-item tuple: final Q estimates (k,), pull counts (k,), and rewards (steps,). Callers can unpack them into separate variables without rerunning training.

**Line 41:** `def compare(specs):`

Defines a helper to compare algorithms. specs is a collection of triples: displayed label, method identifier, and a dictionary of optional training settings.

**Line 42:** `for label, method, args in specs:`

Unpacks each triple and processes the settings sequentially. Each label identifies the plotted curve and printed result.

**Line 43:** `runs = np.array([train(method, seed, **args)[2] for seed in range(20)])`

A list comprehension runs train twenty times with seeds 0..19; **args expands the dictionary as keyword arguments. Index [2] selects only rewards, forming a 20-by-steps array.

**Line 44:** `mean = runs.mean(axis=0)`

Computes means down axis 0 (across seeds), retaining one number per trial. This averages the observed reward at each trial, not the total of each whole run.

**Line 45:** `print(f'{label}: {runs.mean():.3f} average; {runs.sum(axis=1).mean():.1f} cumulative')`

Prints the label, mean of all 20*steps observations to three decimal places, and mean cumulative reward to one decimal. sum(axis=1) first totals rewards within each run.

**Line 46:** `plt.plot(np.cumsum(mean)/(np.arange(len(mean))+1), label=label)`

cumsum produces partial sums of mean rewards; arange(len(mean))+1 forms denominators 1..T, avoiding division by zero. The plotted average up to each time is labeled with the algorithm.

**Line 47:** `plt.xlabel('Trial'); plt.ylabel('Mean reward so far'); plt.legend(); plt.show()`

Four statements separated by semicolons label the trial axis, label mean reward on the vertical axis, display curve names, then render the figure. These statements are presentation-only.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `print('Arm indices:', np.arange(k))`

Prints np.arange(k), the ordered indices [0,1,2,3,4]. They are action identifiers, not the success probabilities.

**Line 2:** `print('True means (simulator only):', means)`

Prints the simulator's true Bernoulli means for teaching and reference. Training reads them only inside pull; selection uses random choices, Q estimates or posterior samples.

**Line 3:** `print('Uniform probabilities:', np.ones(k)/k)`

ones(k) creates five ones; division by k gives [.2,.2,.2,.2,.2]. This verifies the uniform baseline probability distribution.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `q,n,r = train('random',42)`

Calls train with method random and seed 42, using default 1000 trials. Tuple unpacking assigns estimated means to q, visit counts to n and reward history to r.

**Line 2:** `print('Pull counts:',n)`

Prints the five counters. Their sum should equal 1000, while their individual values fluctuate around 200 under uniform choice.

**Line 3:** `print('First 20 rewards:',r[:20])`

The slice [:20] takes indices 0 through 19 of the reward sequence. The printed binary samples illustrate randomness without dumping all 1000 outcomes.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 4. All nonblank lines are covered.

**Line 1:** `print('Trials:',len(r),'Mean:',r.mean(),'Total:',r.sum())`

len(r) gives number of trials; r.mean() divides total success count by trials; r.sum() gives cumulative reward. Together they show both normalized and absolute performance.

**Line 2:** `print('Theoretical expectation:',means.mean())`

Calculates the arithmetic mean of the true probabilities: (.1+.3+.5+.7+.9)/5=.5. This is the expected random-policy reward, not necessarily the exact finite-run mean.

**Line 3:** `plt.plot(np.cumsum(r)/np.arange(1,len(r)+1))`

Plots the cumulative rewards divided by trial counts 1..T. Each ordinate estimates the random policy's average reward using data observed so far.

**Line 4:** `plt.axhline(means.mean(),color='red',ls='--'); plt.xlabel('Trial'); plt.ylabel('Mean reward'); plt.show()`

Adds a red dashed horizontal line at theoretical mean .5, labels axes and renders the plot. A difference between empirical running mean and reference is ordinary finite-sample variation.

### Numerical dry run and interpretation

Uniform bandit: k=5; probabilities all equal 1/5=.2. Expected reward = .2(.1+.3+.5+.7+.9)=.5. For an illustrative reward sequence [1,0,1,1,0], total=3 and running means are [1,.5,.667,.75,.6].

The mean should approach roughly .5 over many uniform trials; individual seeds and short runs can differ. Counts must sum to steps.

## Experiment 02: Epsilon-Greedy Action Selection

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 47. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `means = np.array([.1, .3, .5, .7, .9])`

Constructs a one-dimensional array of five Bernoulli success probabilities. Arm 0 has probability 0.1 and arm 4 has probability 0.9. These are the simulator's true parameters, not information that a learning agent may observe directly.

**Line 5:** `k = len(means)`

len counts entries of means and returns 5. Using k instead of hard-coding five lets the bandit algorithm adapt if more arms are supplied.

**Line 6:** `def pull(a, generator):`

Defines a callable environment function. a is the selected arm index and generator is an explicit random number generator; the indented body will execute only when pull is called.

**Line 7:** `return int(generator.random() < means[a])`

random() produces a uniform draw u in [0,1); means[a] retrieves the selected arm's success probability. The comparison yields True with that probability and int converts True/False to 1/0 (e.g., u=.4 and mean=.7 gives reward 1).

**Line 8:** `def softmax(q, tau):`

Defines the softmax helper. q is the vector of estimated rewards and tau is temperature; the latter must be positive to avoid division by zero.

**Line 9:** `logits = (q - np.max(q)) / tau`

Subtracts the largest q-value from every estimate, then divides by tau. Subtracting a common constant leaves normalized softmax unchanged while making the largest exponent equal to exp(0)=1; smaller tau sharpens the distribution.

**Line 10:** `weights = np.exp(logits)`

Applies the exponential elementwise. Since exp is monotone, actions with larger logits obtain larger positive weights, but these weights are not yet probabilities.

**Line 11:** `return weights / weights.sum()`

Divides each weight by the scalar sum of all weights; the returned k-element vector sums to 1 (up to rounding), as required by probability sampling.

**Line 12:** `def greedy(q, generator):`

Defines a greedy action selector that still handles ties fairly. A fixed argmax would favor the first arm when all Q-values start equal.

**Line 13:** `return int(generator.choice(np.flatnonzero(q == q.max())))`

q.max() finds the highest estimate, q==q.max() produces a Boolean mask, and flatnonzero converts True entries to indices. choice samples uniformly among those indices; int converts NumPy's scalar to an ordinary integer.

**Line 14:** `def train(method, seed, steps=1000, eps=.1, tau=.1, c=1.0):`

Defines the common training routine. method selects an exploration algorithm; seed controls randomness; steps defaults to 1000; eps, tau and c are the exploration probability, softmax temperature and UCB confidence scale.

**Line 15:** `generator = np.random.default_rng(seed)`

Constructs a fresh generator each time train runs, isolating each repetition from previous calls. Matching seeds helps compare settings, although different algorithms consume random draws differently.

**Line 16:** `q = np.zeros(k)`

Allocates k floating-point zeros for Q estimates, one per arm. No observed reward has been used yet, so this is an initialization rather than a claim that all true means are zero.

**Line 17:** `n = np.zeros(k, dtype=int)`

Allocates k integer zeros for counts, preventing fractional numbers of pulls. The entry n[a] is the number of times arm a has been chosen.

**Line 18:** `successes = np.ones(k)`

Creates the Beta posterior's alpha vector with one pseudo-success per arm. Together with the corresponding failure vector, Beta(1,1) expresses a uniform prior over a Bernoulli success probability.

**Line 19:** `failures = np.ones(k)`

Creates the Beta posterior's beta vector with one pseudo-failure per arm. These ones are prior parameters, not actual failures recorded by the simulation.

**Line 20:** `rewards = np.zeros(steps)`

Reserves a floating-point array of length steps. At time t, rewards[t] will hold the observed binary reward; the sequence supports cumulative and average metrics.

**Line 21:** `for t in range(steps):`

range(steps) yields 0 through steps-1. Each indented iteration represents choosing an arm, observing a reward and updating its statistics once.

**Line 22:** `if method == 'random':`

Checks the method string for the uniform-random baseline. If True, the following branch is used and other elif branches are skipped.

**Line 23:** `a = int(generator.integers(k))`

integers(k) samples one integer from 0 to k-1 uniformly; conversion to int makes it safe as an ordinary arm index. Each choice is independent of the Q estimates.

**Line 24:** `elif method == 'epsilon':`

Selects the epsilon-greedy branch only if method equals the specified string and the earlier condition was false.

**Line 25:** `a = int(generator.integers(k)) if generator.random() < eps else greedy(q, generator)`

Uses a conditional expression: with probability eps, draw a uniform arm, otherwise call greedy on q. At eps=.1, 90% of decisions exploit (though exploration can also choose the greedy arm).

**Line 26:** `elif method == 'softmax':`

Checks whether the requested selection strategy is softmax rather than random or epsilon-greedy.

**Line 27:** `a = int(generator.choice(k, p=softmax(q, tau)))`

Computes the probability vector softmax(q,tau), then passes it as p to choice over k arm indices. Unlike greedy selection, lower-valued arms usually retain nonzero probability.

**Line 28:** `elif method == 'ucb':`

Selects the upper-confidence-bound branch. This method values both the estimated reward and uncertainty caused by limited observations.

**Line 29:** `a = t if t < k else greedy(q + c*np.sqrt(np.log(t+1)/n), generator)`

For t<k, choose a=t to pull each arm once; otherwise use index Q[a]+c*sqrt(log(t+1)/n[a]) and randomly break ties. The forced pulls avoid division by zero; larger counts shrink the exploration bonus.

**Line 30:** `elif method == 'thompson':`

Selects Bayesian Thompson sampling. This branch uses sampled plausible reward probabilities, not fixed confidence intervals.

**Line 31:** `a = greedy(generator.beta(successes, failures), generator)`

Draws one Beta(alpha,beta) sample for each arm with its own posterior parameters and chooses the largest sample. An uncertain arm can still win a draw even if its posterior mean is lower.

**Line 32:** `else:`

Fallback branch is executed only when none of the supported method names matched. It makes an unsupported algorithm an explicit error.

**Line 33:** `raise ValueError(method)`

Raises Python ValueError containing the supplied method, stopping that call rather than returning misleading untrained results.

**Line 34:** `r = pull(a, generator)`

Calls the simulated environment using the chosen arm and current generator. r is a single realized 0/1 outcome, not the true mean.

**Line 35:** `n[a] += 1`

Increments the count of only the selected arm. For example, if arm 3 had already been selected twice, n[3] becomes 3 before calculating the sample mean.

**Line 36:** `q[a] += (r-q[a])/n[a]`

Computes the prediction error r-Q[a], divides by the new visit count, and adds it to that arm's estimate. Example: old Q=.5, third pull r=1 -> .5+(.5/3)=.6667; other Q-values stay unchanged.

**Line 37:** `successes[a] += r`

Adds r to the selected arm's Beta alpha parameter. If r=1 this registers one success; if r=0 it stays unchanged.

**Line 38:** `failures[a] += 1-r`

Adds 1-r to the selected arm's Beta beta parameter. A reward of zero contributes a failure; exactly one posterior parameter increases for each binary outcome.

**Line 39:** `rewards[t] = r`

Writes the observed reward into the array at time index t (zero-based). This preserves order and enables the learning curve.

**Line 40:** `return q, n, rewards`

Returns a three-item tuple: final Q estimates (k,), pull counts (k,), and rewards (steps,). Callers can unpack them into separate variables without rerunning training.

**Line 41:** `def compare(specs):`

Defines a helper to compare algorithms. specs is a collection of triples: displayed label, method identifier, and a dictionary of optional training settings.

**Line 42:** `for label, method, args in specs:`

Unpacks each triple and processes the settings sequentially. Each label identifies the plotted curve and printed result.

**Line 43:** `runs = np.array([train(method, seed, **args)[2] for seed in range(20)])`

A list comprehension runs train twenty times with seeds 0..19; **args expands the dictionary as keyword arguments. Index [2] selects only rewards, forming a 20-by-steps array.

**Line 44:** `mean = runs.mean(axis=0)`

Computes means down axis 0 (across seeds), retaining one number per trial. This averages the observed reward at each trial, not the total of each whole run.

**Line 45:** `print(f'{label}: {runs.mean():.3f} average; {runs.sum(axis=1).mean():.1f} cumulative')`

Prints the label, mean of all 20*steps observations to three decimal places, and mean cumulative reward to one decimal. sum(axis=1) first totals rewards within each run.

**Line 46:** `plt.plot(np.cumsum(mean)/(np.arange(len(mean))+1), label=label)`

cumsum produces partial sums of mean rewards; arange(len(mean))+1 forms denominators 1..T, avoiding division by zero. The plotted average up to each time is labeled with the algorithm.

**Line 47:** `plt.xlabel('Trial'); plt.ylabel('Mean reward so far'); plt.legend(); plt.show()`

Four statements separated by semicolons label the trial axis, label mean reward on the vertical axis, display curve names, then render the figure. These statements are presentation-only.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `q = np.zeros(k); n = np.zeros(k,dtype=int)`

Initializes the Q estimates and counts together with semicolon-separated assignments. Both are length k; q has floating entries and n integer counts so they serve different roles.

**Line 2:** `print('Q estimates:',q,'Counts:',n)`

Prints the initial Q and count arrays to confirm that both begin at zero before any samples have been collected.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `q,n,r = train('epsilon',42,eps=.1)`

Trains using epsilon=.1 with seed 42. The shared helper uses the incremental sample-average estimator and maintains the separate exploration probability.

**Line 2:** `print('Q estimates:',q.round(3),'Counts:',n,'Average:',r.mean())`

Prints Q estimates rounded for readability, counts to assess exploration and r.mean() for achieved reward. round(3) affects displayed values only.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 1. All nonblank lines are covered.

**Line 1:** `compare([(f'epsilon={e}','epsilon',{'eps':e}) for e in [0,.01,.1,.3,1]])`

Constructs five comparison specifications with eps values 0, .01, .1, .3 and 1. The same train defaults and twenty seeds are used; eps=0 never deliberately explores while eps=1 is uniform random.

### Numerical dry run and interpretation

Suppose the best current action is arm 3 and epsilon=.1. It gets .9+.1/5=.92 probability; each other arm gets .02. If old Q[3]=.5 after two pulls and next reward=1, new Q=.5+(1-.5)/3=.6667.

For epsilon=0, tied estimates can be broken randomly, but there is no dedicated exploration; epsilon=1 reduces to uniform selection. The high-performing epsilon is task-dependent.

## Experiment 03: Softmax Action Selection

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 47. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `means = np.array([.1, .3, .5, .7, .9])`

Constructs a one-dimensional array of five Bernoulli success probabilities. Arm 0 has probability 0.1 and arm 4 has probability 0.9. These are the simulator's true parameters, not information that a learning agent may observe directly.

**Line 5:** `k = len(means)`

len counts entries of means and returns 5. Using k instead of hard-coding five lets the bandit algorithm adapt if more arms are supplied.

**Line 6:** `def pull(a, generator):`

Defines a callable environment function. a is the selected arm index and generator is an explicit random number generator; the indented body will execute only when pull is called.

**Line 7:** `return int(generator.random() < means[a])`

random() produces a uniform draw u in [0,1); means[a] retrieves the selected arm's success probability. The comparison yields True with that probability and int converts True/False to 1/0 (e.g., u=.4 and mean=.7 gives reward 1).

**Line 8:** `def softmax(q, tau):`

Defines the softmax helper. q is the vector of estimated rewards and tau is temperature; the latter must be positive to avoid division by zero.

**Line 9:** `logits = (q - np.max(q)) / tau`

Subtracts the largest q-value from every estimate, then divides by tau. Subtracting a common constant leaves normalized softmax unchanged while making the largest exponent equal to exp(0)=1; smaller tau sharpens the distribution.

**Line 10:** `weights = np.exp(logits)`

Applies the exponential elementwise. Since exp is monotone, actions with larger logits obtain larger positive weights, but these weights are not yet probabilities.

**Line 11:** `return weights / weights.sum()`

Divides each weight by the scalar sum of all weights; the returned k-element vector sums to 1 (up to rounding), as required by probability sampling.

**Line 12:** `def greedy(q, generator):`

Defines a greedy action selector that still handles ties fairly. A fixed argmax would favor the first arm when all Q-values start equal.

**Line 13:** `return int(generator.choice(np.flatnonzero(q == q.max())))`

q.max() finds the highest estimate, q==q.max() produces a Boolean mask, and flatnonzero converts True entries to indices. choice samples uniformly among those indices; int converts NumPy's scalar to an ordinary integer.

**Line 14:** `def train(method, seed, steps=1000, eps=.1, tau=.1, c=1.0):`

Defines the common training routine. method selects an exploration algorithm; seed controls randomness; steps defaults to 1000; eps, tau and c are the exploration probability, softmax temperature and UCB confidence scale.

**Line 15:** `generator = np.random.default_rng(seed)`

Constructs a fresh generator each time train runs, isolating each repetition from previous calls. Matching seeds helps compare settings, although different algorithms consume random draws differently.

**Line 16:** `q = np.zeros(k)`

Allocates k floating-point zeros for Q estimates, one per arm. No observed reward has been used yet, so this is an initialization rather than a claim that all true means are zero.

**Line 17:** `n = np.zeros(k, dtype=int)`

Allocates k integer zeros for counts, preventing fractional numbers of pulls. The entry n[a] is the number of times arm a has been chosen.

**Line 18:** `successes = np.ones(k)`

Creates the Beta posterior's alpha vector with one pseudo-success per arm. Together with the corresponding failure vector, Beta(1,1) expresses a uniform prior over a Bernoulli success probability.

**Line 19:** `failures = np.ones(k)`

Creates the Beta posterior's beta vector with one pseudo-failure per arm. These ones are prior parameters, not actual failures recorded by the simulation.

**Line 20:** `rewards = np.zeros(steps)`

Reserves a floating-point array of length steps. At time t, rewards[t] will hold the observed binary reward; the sequence supports cumulative and average metrics.

**Line 21:** `for t in range(steps):`

range(steps) yields 0 through steps-1. Each indented iteration represents choosing an arm, observing a reward and updating its statistics once.

**Line 22:** `if method == 'random':`

Checks the method string for the uniform-random baseline. If True, the following branch is used and other elif branches are skipped.

**Line 23:** `a = int(generator.integers(k))`

integers(k) samples one integer from 0 to k-1 uniformly; conversion to int makes it safe as an ordinary arm index. Each choice is independent of the Q estimates.

**Line 24:** `elif method == 'epsilon':`

Selects the epsilon-greedy branch only if method equals the specified string and the earlier condition was false.

**Line 25:** `a = int(generator.integers(k)) if generator.random() < eps else greedy(q, generator)`

Uses a conditional expression: with probability eps, draw a uniform arm, otherwise call greedy on q. At eps=.1, 90% of decisions exploit (though exploration can also choose the greedy arm).

**Line 26:** `elif method == 'softmax':`

Checks whether the requested selection strategy is softmax rather than random or epsilon-greedy.

**Line 27:** `a = int(generator.choice(k, p=softmax(q, tau)))`

Computes the probability vector softmax(q,tau), then passes it as p to choice over k arm indices. Unlike greedy selection, lower-valued arms usually retain nonzero probability.

**Line 28:** `elif method == 'ucb':`

Selects the upper-confidence-bound branch. This method values both the estimated reward and uncertainty caused by limited observations.

**Line 29:** `a = t if t < k else greedy(q + c*np.sqrt(np.log(t+1)/n), generator)`

For t<k, choose a=t to pull each arm once; otherwise use index Q[a]+c*sqrt(log(t+1)/n[a]) and randomly break ties. The forced pulls avoid division by zero; larger counts shrink the exploration bonus.

**Line 30:** `elif method == 'thompson':`

Selects Bayesian Thompson sampling. This branch uses sampled plausible reward probabilities, not fixed confidence intervals.

**Line 31:** `a = greedy(generator.beta(successes, failures), generator)`

Draws one Beta(alpha,beta) sample for each arm with its own posterior parameters and chooses the largest sample. An uncertain arm can still win a draw even if its posterior mean is lower.

**Line 32:** `else:`

Fallback branch is executed only when none of the supported method names matched. It makes an unsupported algorithm an explicit error.

**Line 33:** `raise ValueError(method)`

Raises Python ValueError containing the supplied method, stopping that call rather than returning misleading untrained results.

**Line 34:** `r = pull(a, generator)`

Calls the simulated environment using the chosen arm and current generator. r is a single realized 0/1 outcome, not the true mean.

**Line 35:** `n[a] += 1`

Increments the count of only the selected arm. For example, if arm 3 had already been selected twice, n[3] becomes 3 before calculating the sample mean.

**Line 36:** `q[a] += (r-q[a])/n[a]`

Computes the prediction error r-Q[a], divides by the new visit count, and adds it to that arm's estimate. Example: old Q=.5, third pull r=1 -> .5+(.5/3)=.6667; other Q-values stay unchanged.

**Line 37:** `successes[a] += r`

Adds r to the selected arm's Beta alpha parameter. If r=1 this registers one success; if r=0 it stays unchanged.

**Line 38:** `failures[a] += 1-r`

Adds 1-r to the selected arm's Beta beta parameter. A reward of zero contributes a failure; exactly one posterior parameter increases for each binary outcome.

**Line 39:** `rewards[t] = r`

Writes the observed reward into the array at time index t (zero-based). This preserves order and enables the learning curve.

**Line 40:** `return q, n, rewards`

Returns a three-item tuple: final Q estimates (k,), pull counts (k,), and rewards (steps,). Callers can unpack them into separate variables without rerunning training.

**Line 41:** `def compare(specs):`

Defines a helper to compare algorithms. specs is a collection of triples: displayed label, method identifier, and a dictionary of optional training settings.

**Line 42:** `for label, method, args in specs:`

Unpacks each triple and processes the settings sequentially. Each label identifies the plotted curve and printed result.

**Line 43:** `runs = np.array([train(method, seed, **args)[2] for seed in range(20)])`

A list comprehension runs train twenty times with seeds 0..19; **args expands the dictionary as keyword arguments. Index [2] selects only rewards, forming a 20-by-steps array.

**Line 44:** `mean = runs.mean(axis=0)`

Computes means down axis 0 (across seeds), retaining one number per trial. This averages the observed reward at each trial, not the total of each whole run.

**Line 45:** `print(f'{label}: {runs.mean():.3f} average; {runs.sum(axis=1).mean():.1f} cumulative')`

Prints the label, mean of all 20*steps observations to three decimal places, and mean cumulative reward to one decimal. sum(axis=1) first totals rewards within each run.

**Line 46:** `plt.plot(np.cumsum(mean)/(np.arange(len(mean))+1), label=label)`

cumsum produces partial sums of mean rewards; arange(len(mean))+1 forms denominators 1..T, avoiding division by zero. The plotted average up to each time is labeled with the algorithm.

**Line 47:** `plt.xlabel('Trial'); plt.ylabel('Mean reward so far'); plt.legend(); plt.show()`

Four statements separated by semicolons label the trial axis, label mean reward on the vertical axis, display curve names, then render the figure. These statements are presentation-only.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 5. All nonblank lines are covered.

**Line 1:** `estimates = np.array([.1,.3,.5,.7,.9])`

Builds a five-element vector of illustrative estimates. It is manually supplied for demonstrating temperature, not obtained from training in this line.

**Line 2:** `for temperature in [.05,.2,1.]:`

Repeats the subsequent probability calculation at three positive temperatures: .05, .2 and 1. Comparing the vectors isolates the temperature effect.

**Line 3:** `p = softmax(estimates,temperature)`

Calls the stable softmax helper with estimates and the loop's current temperature; p is a normalized probability vector with one entry for each of the five arms.

**Line 4:** `print(temperature,p.round(3),p.sum())`

Displays temperature, probabilities rounded to three digits, and the unrounded sum. Rounded values may not add to exactly one; p.sum() checks the underlying array.

**Line 5:** `assert np.isclose(p.sum(),1.)`

assert evaluates whether the sum is numerically close to 1; np.isclose accepts small floating-point differences. It raises AssertionError if normalization is incorrect.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `q,n,r = train('softmax',42,tau=.1)`

Runs 1000 softmax choices at tau=.1 and seed 42, updating Q estimates after each reward. Unpacks the three returned statistics.

**Line 2:** `print('Estimated means:',q.round(3),'Counts:',n,'Average:',r.mean())`

Prints the rounded estimates, number of pulls per arm, and empirical mean reward, allowing comparison between estimated arm quality and actual choice frequency.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 1. All nonblank lines are covered.

**Line 1:** `compare([('softmax .05','softmax',{'tau':.05}),('softmax .2','softmax',{'tau':.2}),('epsilon .1','epsilon',{'eps':.1})])`

Passes three explicitly named configurations to compare: two temperatures (.05 and .2) and epsilon-greedy at .1. The comparison shares the simulated bandit, trial horizon and seed list.

### Numerical dry run and interpretation

For Q=[.1,.3,.5,.7,.9] and tau=.2, subtract .9 then divide by .2 -> [-4,-3,-2,-1,0]. Exponentials are approximately [.0183,.0498,.1353,.3679,1]; sum=1.5713. Probabilities approximately [.0117,.0317,.0861,.2341,.6364].

Use the unrounded sum to check normalization. Lower temperature makes choices peakier; it does not guarantee better reward if estimates are inaccurate.

## Experiment 04: UCB and Thompson Sampling

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 47. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `means = np.array([.1, .3, .5, .7, .9])`

Constructs a one-dimensional array of five Bernoulli success probabilities. Arm 0 has probability 0.1 and arm 4 has probability 0.9. These are the simulator's true parameters, not information that a learning agent may observe directly.

**Line 5:** `k = len(means)`

len counts entries of means and returns 5. Using k instead of hard-coding five lets the bandit algorithm adapt if more arms are supplied.

**Line 6:** `def pull(a, generator):`

Defines a callable environment function. a is the selected arm index and generator is an explicit random number generator; the indented body will execute only when pull is called.

**Line 7:** `return int(generator.random() < means[a])`

random() produces a uniform draw u in [0,1); means[a] retrieves the selected arm's success probability. The comparison yields True with that probability and int converts True/False to 1/0 (e.g., u=.4 and mean=.7 gives reward 1).

**Line 8:** `def softmax(q, tau):`

Defines the softmax helper. q is the vector of estimated rewards and tau is temperature; the latter must be positive to avoid division by zero.

**Line 9:** `logits = (q - np.max(q)) / tau`

Subtracts the largest q-value from every estimate, then divides by tau. Subtracting a common constant leaves normalized softmax unchanged while making the largest exponent equal to exp(0)=1; smaller tau sharpens the distribution.

**Line 10:** `weights = np.exp(logits)`

Applies the exponential elementwise. Since exp is monotone, actions with larger logits obtain larger positive weights, but these weights are not yet probabilities.

**Line 11:** `return weights / weights.sum()`

Divides each weight by the scalar sum of all weights; the returned k-element vector sums to 1 (up to rounding), as required by probability sampling.

**Line 12:** `def greedy(q, generator):`

Defines a greedy action selector that still handles ties fairly. A fixed argmax would favor the first arm when all Q-values start equal.

**Line 13:** `return int(generator.choice(np.flatnonzero(q == q.max())))`

q.max() finds the highest estimate, q==q.max() produces a Boolean mask, and flatnonzero converts True entries to indices. choice samples uniformly among those indices; int converts NumPy's scalar to an ordinary integer.

**Line 14:** `def train(method, seed, steps=1000, eps=.1, tau=.1, c=1.0):`

Defines the common training routine. method selects an exploration algorithm; seed controls randomness; steps defaults to 1000; eps, tau and c are the exploration probability, softmax temperature and UCB confidence scale.

**Line 15:** `generator = np.random.default_rng(seed)`

Constructs a fresh generator each time train runs, isolating each repetition from previous calls. Matching seeds helps compare settings, although different algorithms consume random draws differently.

**Line 16:** `q = np.zeros(k)`

Allocates k floating-point zeros for Q estimates, one per arm. No observed reward has been used yet, so this is an initialization rather than a claim that all true means are zero.

**Line 17:** `n = np.zeros(k, dtype=int)`

Allocates k integer zeros for counts, preventing fractional numbers of pulls. The entry n[a] is the number of times arm a has been chosen.

**Line 18:** `successes = np.ones(k)`

Creates the Beta posterior's alpha vector with one pseudo-success per arm. Together with the corresponding failure vector, Beta(1,1) expresses a uniform prior over a Bernoulli success probability.

**Line 19:** `failures = np.ones(k)`

Creates the Beta posterior's beta vector with one pseudo-failure per arm. These ones are prior parameters, not actual failures recorded by the simulation.

**Line 20:** `rewards = np.zeros(steps)`

Reserves a floating-point array of length steps. At time t, rewards[t] will hold the observed binary reward; the sequence supports cumulative and average metrics.

**Line 21:** `for t in range(steps):`

range(steps) yields 0 through steps-1. Each indented iteration represents choosing an arm, observing a reward and updating its statistics once.

**Line 22:** `if method == 'random':`

Checks the method string for the uniform-random baseline. If True, the following branch is used and other elif branches are skipped.

**Line 23:** `a = int(generator.integers(k))`

integers(k) samples one integer from 0 to k-1 uniformly; conversion to int makes it safe as an ordinary arm index. Each choice is independent of the Q estimates.

**Line 24:** `elif method == 'epsilon':`

Selects the epsilon-greedy branch only if method equals the specified string and the earlier condition was false.

**Line 25:** `a = int(generator.integers(k)) if generator.random() < eps else greedy(q, generator)`

Uses a conditional expression: with probability eps, draw a uniform arm, otherwise call greedy on q. At eps=.1, 90% of decisions exploit (though exploration can also choose the greedy arm).

**Line 26:** `elif method == 'softmax':`

Checks whether the requested selection strategy is softmax rather than random or epsilon-greedy.

**Line 27:** `a = int(generator.choice(k, p=softmax(q, tau)))`

Computes the probability vector softmax(q,tau), then passes it as p to choice over k arm indices. Unlike greedy selection, lower-valued arms usually retain nonzero probability.

**Line 28:** `elif method == 'ucb':`

Selects the upper-confidence-bound branch. This method values both the estimated reward and uncertainty caused by limited observations.

**Line 29:** `a = t if t < k else greedy(q + c*np.sqrt(np.log(t+1)/n), generator)`

For t<k, choose a=t to pull each arm once; otherwise use index Q[a]+c*sqrt(log(t+1)/n[a]) and randomly break ties. The forced pulls avoid division by zero; larger counts shrink the exploration bonus.

**Line 30:** `elif method == 'thompson':`

Selects Bayesian Thompson sampling. This branch uses sampled plausible reward probabilities, not fixed confidence intervals.

**Line 31:** `a = greedy(generator.beta(successes, failures), generator)`

Draws one Beta(alpha,beta) sample for each arm with its own posterior parameters and chooses the largest sample. An uncertain arm can still win a draw even if its posterior mean is lower.

**Line 32:** `else:`

Fallback branch is executed only when none of the supported method names matched. It makes an unsupported algorithm an explicit error.

**Line 33:** `raise ValueError(method)`

Raises Python ValueError containing the supplied method, stopping that call rather than returning misleading untrained results.

**Line 34:** `r = pull(a, generator)`

Calls the simulated environment using the chosen arm and current generator. r is a single realized 0/1 outcome, not the true mean.

**Line 35:** `n[a] += 1`

Increments the count of only the selected arm. For example, if arm 3 had already been selected twice, n[3] becomes 3 before calculating the sample mean.

**Line 36:** `q[a] += (r-q[a])/n[a]`

Computes the prediction error r-Q[a], divides by the new visit count, and adds it to that arm's estimate. Example: old Q=.5, third pull r=1 -> .5+(.5/3)=.6667; other Q-values stay unchanged.

**Line 37:** `successes[a] += r`

Adds r to the selected arm's Beta alpha parameter. If r=1 this registers one success; if r=0 it stays unchanged.

**Line 38:** `failures[a] += 1-r`

Adds 1-r to the selected arm's Beta beta parameter. A reward of zero contributes a failure; exactly one posterior parameter increases for each binary outcome.

**Line 39:** `rewards[t] = r`

Writes the observed reward into the array at time index t (zero-based). This preserves order and enables the learning curve.

**Line 40:** `return q, n, rewards`

Returns a three-item tuple: final Q estimates (k,), pull counts (k,), and rewards (steps,). Callers can unpack them into separate variables without rerunning training.

**Line 41:** `def compare(specs):`

Defines a helper to compare algorithms. specs is a collection of triples: displayed label, method identifier, and a dictionary of optional training settings.

**Line 42:** `for label, method, args in specs:`

Unpacks each triple and processes the settings sequentially. Each label identifies the plotted curve and printed result.

**Line 43:** `runs = np.array([train(method, seed, **args)[2] for seed in range(20)])`

A list comprehension runs train twenty times with seeds 0..19; **args expands the dictionary as keyword arguments. Index [2] selects only rewards, forming a 20-by-steps array.

**Line 44:** `mean = runs.mean(axis=0)`

Computes means down axis 0 (across seeds), retaining one number per trial. This averages the observed reward at each trial, not the total of each whole run.

**Line 45:** `print(f'{label}: {runs.mean():.3f} average; {runs.sum(axis=1).mean():.1f} cumulative')`

Prints the label, mean of all 20*steps observations to three decimal places, and mean cumulative reward to one decimal. sum(axis=1) first totals rewards within each run.

**Line 46:** `plt.plot(np.cumsum(mean)/(np.arange(len(mean))+1), label=label)`

cumsum produces partial sums of mean rewards; arange(len(mean))+1 forms denominators 1..T, avoiding division by zero. The plotted average up to each time is labeled with the algorithm.

**Line 47:** `plt.xlabel('Trial'); plt.ylabel('Mean reward so far'); plt.legend(); plt.show()`

Four statements separated by semicolons label the trial axis, label mean reward on the vertical axis, display curve names, then render the figure. These statements are presentation-only.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `q,n,r = train('ucb',42,c=1.0)`

Runs UCB with c=1, giving the index an uncertainty bonus of strength one. Initial forced choices ensure every arm has a positive visit count before the confidence formula is evaluated.

**Line 2:** `print('UCB estimates:',q.round(3),'Counts:',n,'Total:',r.sum())`

Prints final estimates, counts and cumulative reward. A positive count for each action demonstrates initial coverage; high cumulative reward alone does not prove optimality.

**Line 3:** `assert np.all(n>0)`

n>0 creates a Boolean mask; np.all requires every item to be True. The assertion therefore detects a missing forced initial pull.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `q,n,r = train('thompson',42)`

Trains the Thompson sampling branch using seed 42. During each trial, posterior parameters are updated by the observed Bernoulli result and used for future Beta samples.

**Line 2:** `print('TS estimates:',q.round(3),'Counts:',n,'Total:',r.sum())`

Prints final empirical means, action counts and sum of rewards for the Thompson run. The displayed Q estimates are sample averages, not the Beta posterior means.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 1. All nonblank lines are covered.

**Line 1:** `compare([('UCB','ucb',{}),('Thompson','thompson',{}),('epsilon','epsilon',{'eps':.1}),('softmax','softmax',{'tau':.1})])`

Builds a list of four algorithm specifications: UCB, Thompson sampling, epsilon-greedy and softmax. Empty dictionaries indicate defaults; compare reports and plots the same metrics over 20 repetitions.

### Numerical dry run and interpretation

UCB: at t=20 with c=1, two arms Q=.6,N=4 and Q=.7,N=10 have indices .6+sqrt(log(21)/4)=1.472 and .7+sqrt(log(21)/10)=1.252; UCB favors uncertainty in the first arm. Thompson: Beta(1,1) after 3 successes and 2 failures becomes Beta(4,3), with mean 4/7.

UCB tries each arm initially; TS updates posterior parameters based on observations. Compare cumulative reward using common horizons and several seeds.

## Experiment 05: Grid World Markov Decision Process

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 52. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `rows = cols = 4`

Assigns 4 to both rows and cols. A square grid therefore has four rows and four columns, with coordinates indexed from zero.

**Line 5:** `N = rows*cols`

Multiplies 4 by 4 to get N=16 states. State IDs are flattened row-major integers 0 through 15.

**Line 6:** `goal = N-1`

Chooses the last ID N-1=15 as the lower-right terminal goal. Once this state is reached, the step model returns no remaining reward.

**Line 7:** `moves = [(-1,0), (0,1), (1,0), (0,-1)]`

Stores four row/column offsets, indexed by action. Action 0 moves up (-1,0), action 1 right (0,1), action 2 down (1,0), action 3 left (0,-1).

**Line 8:** `arrows = np.array(['U','R','D','L'])`

Creates the matching array of short labels U,R,D,L. It converts numerical action indices to readable symbols for printing learned policies.

**Line 9:** `gamma = .95`

Sets discount gamma=.95. A reward one transition later has weight .95; two transitions later .9025. The discount encourages earlier positive reward and ensures the discounted Bellman operator is contractive here.

**Line 10:** `def step(s, a):`

Defines a deterministic GridWorld transition function with state s and action a. Its return tuple will describe next state, immediate reward and episode termination.

**Line 11:** `if s == goal:`

Checks whether the supplied state is already terminal. If so, no movement or future step reward is allowed by this model.

**Line 12:** `return goal, 0., True`

Returns the goal itself, reward 0.0 and True. This absorbing transition handles accidental calls after terminal; the reward +10 is paid only when first entering the goal.

**Line 13:** `row, col = divmod(s, cols)`

divmod returns quotient and remainder when s is divided by cols. State 6 -> row 1, column 2 in a width-four grid; coordinates enable physical movement.

**Line 14:** `dr, dc = moves[a]`

Indexes the moves list using the action a, and unpacks the selected two-element tuple into row displacement dr and column displacement dc.

**Line 15:** `nr = int(np.clip(row+dr, 0, rows-1))`

Adds dr to current row, clips the result between 0 and rows-1, then converts to integer. Moving up from row zero stays in row zero rather than leaving the grid.

**Line 16:** `nc = int(np.clip(col+dc, 0, cols-1))`

Applies the analogous clipping to the column coordinate. A move right from column 3 is held at column 3; a move left from column 0 is held at column 0.

**Line 17:** `next_s = nr*cols+nc`

Converts the new row/column pair back to a flattened ID using nr*cols+nc. For example (1,2) maps to 6.

**Line 18:** `done = next_s == goal`

Sets Boolean done True if next_s equals the goal. This flag instructs learning and evaluation functions not to bootstrap beyond terminal.

**Line 19:** `return next_s, 10. if done else -1., done`

Returns a tuple: next state, 10.0 when the goal is entered or -1.0 otherwise, and done. A nonterminal movement cost encourages short routes.

**Line 20:** `def show_values(v, title):`

Defines a reusable heatmap drawing function that receives a vector of state values and a descriptive title.

**Line 21:** `array = np.asarray(v).reshape(rows, cols)`

asarray ensures NumPy indexing is available; reshape(rows,cols) reorganizes 16 values into 4x4 without changing their row-major order. The visual cell now corresponds to its grid location.

**Line 22:** `plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')`

imshow maps numerical grid values to the viridis color scale, while colorbar adds a labeled key. Color represents estimated value, not visit frequency.

**Line 23:** `for r in range(rows):`

Loops over row indices 0,1,2,3 so every row of the heatmap can receive its numerical labels.

**Line 24:** `for c in range(cols):`

Within each row, loops over all four columns so all 16 grid cells are labeled exactly once.

**Line 25:** `plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')`

array[r,c] reads one cell; the f-string formats it to one decimal. text places it at x=c, y=r, aligned horizontally and vertically at the center using white lettering.

**Line 26:** `plt.title(title); plt.show()`

Sets the figure title and displays the completed heatmap. The computation of state values took place before this visualization function was called.

**Line 27:** `def action_values(v, s):`

Defines a helper to calculate all four one-step returns from a state given the candidate value vector v. Knowing step enables planning without sampling.

**Line 28:** `result = []`

Starts an empty Python list to collect one candidate return per action, in action-index order.

**Line 29:** `for a in range(4):`

Iterates over the four possible actions to examine each deterministic successor rather than choosing just one.

**Line 30:** `ns, r, done = step(s,a)`

Calls the known transition function and unpacks next state ns, reward r and terminal flag done for the chosen candidate action.

**Line 31:** `result.append(r + gamma*(0. if done else v[ns]))`

Appends r+gamma*V(ns) to result for nonterminal successors; a terminal successor contributes zero continuation. Example r=-1,V(ns)=6 -> 4.7 at gamma=.95.

**Line 32:** `return np.array(result)`

Converts the list to a length-four NumPy array for dot products, maxima and argmax in the planning algorithms.

**Line 33:** `def evaluate(policy, tol=1e-8):`

Defines iterative policy evaluation. policy is a 16x4 probability matrix; tol=1e-8 is a numerical stopping threshold for maximum value change between sweeps.

**Line 34:** `v = np.zeros(N)`

Allocates a length-N vector of zeros as an arbitrary starting estimate for policy evaluation. Repeated Bellman backups refine it.

**Line 35:** `history = []`

Creates a list to track the largest absolute change in values after each complete sweep, which is useful for checking numerical convergence.

**Line 36:** `for i in range(10000):`

range(10000) permits at most 10,000 complete sweeps, providing a safety bound if the requested convergence tolerance is not met sooner.

**Line 37:** `new = np.zeros(N)`

Creates a separate new vector on each sweep. All backups read the old vector v, making the updates synchronous and leaving terminal value zero.

**Line 38:** `for s in range(goal):`

Loops over states 0 through goal-1=14, deliberately excluding the goal state 15 because its continuation value is zero.

**Line 39:** `new[s] = policy[s] @ action_values(v,s)`

policy[s] and action_values(v,s) are two length-four vectors; @ forms their inner product sum_a pi(a|s)*(r+gamma*V(next)). This is the Bellman expectation backup and averages, rather than maximizes, returns.

**Line 40:** `delta = np.max(np.abs(new-v))`

Subtracts old values from new estimates elementwise, takes absolute magnitude and then the maximum. This infinity-norm difference measures the largest update, regardless of sign.

**Line 41:** `history.append(delta); v = new`

Appends the residual before replacing v with the entire new vector. The next sweep therefore reads a consistent value function.

**Line 42:** `if delta < tol: break`

When maximum change falls below tol, break exits the sweep loop. The value estimates are numerically stable to that tolerance, not exactly computed symbolic numbers.

**Line 43:** `return v, history`

Returns v (the estimated value vector) and history (the sequence of maximum changes) so callers can analyze both values and convergence.

**Line 44:** `def greedy_policy(v):`

Defines a policy-improvement function that turns state values into a greedy deterministic policy by evaluating one-step returns.

**Line 45:** `p = np.zeros((N,4))`

Allocates a 16x4 matrix of zeros, with rows for states and columns for actions. A single action in each row will receive probability one.

**Line 46:** `for s in range(N):`

Iterates over all 16 state IDs. The goal row is populated too for a uniform matrix shape, even though its chosen action is not executed after termination.

**Line 47:** `p[s,np.argmax(action_values(v,s))] = 1.`

Computes four one-step returns and selects their maximum index using argmax. Marks that action with probability 1; other entries remain 0. Ties choose the first highest index.

**Line 48:** `return p`

Returns the constructed policy probabilities to the caller. For greedy_policy, p is a 16x4 matrix with each row summing to one; for epsilon_policy, p is a length-four vector whose entries sum to one.

**Line 49:** `def display_policy(p):`

Defines a presentation helper to show the most-probable action of each state in a compact grid.

**Line 50:** `labels = arrows[np.argmax(p,axis=1)].astype('<U4')`

argmax(axis=1) returns one maximizing action column per state. Indexes arrows by that vector; astype('<U4') allocates up to four Unicode characters per label so GOAL is not truncated.

**Line 51:** `labels[goal] = 'GOAL'`

Overwrites the last state's display label with GOAL. This distinguishes absorbing terminal state from navigation actions.

**Line 52:** `print(labels.reshape(rows,cols))`

Reshapes the 16 action labels into 4x4 spatial layout and prints it; the plot is not a second training computation.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `print(np.arange(N).reshape(rows,cols))`

arange(N) yields IDs 0 through 15 and reshape organizes them into grid order, helping students map integer states to row/column positions.

**Line 2:** `print('Actions:',arrows,'Goal:',goal)`

Prints the available directional action names and the terminal state ID. This is the model's action and state-space specification.

**Line 3:** `print('From corner, moving UP:',step(0,0))`

Calls step from state 0 with action 0 (up). The boundary clipping keeps the state at 0, returns a step penalty of -1, and done=False.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 6. All nonblank lines are covered.

**Line 1:** `s=0; path=[s]; rewards=[]`

Initializes state s=0, a path list containing the starting state, and an empty rewards list. All three variables are updated during the predetermined route.

**Line 2:** `for a in [1,1,1,2,2,2]:`

Iterates through [1,1,1,2,2,2] (three rights then three downs). This is a fixed illustrative route, not the result of an RL algorithm.

**Line 3:** `s,r,done = step(s,a)`

Executes the current action in the model and unpacks the returned next state into s, reward into r and terminal status into done.

**Line 4:** `path.append(s); rewards.append(r)`

Appends the updated state to path and immediate reward to rewards. After every action, path has one more entry than the reward sequence because it includes the starting state.

**Line 5:** `if done: break`

If the latest move reached the goal, break stops the route loop before taking another action.

**Line 6:** `print('Path:',path)`

Prints the visited state IDs so the route can be checked against the 4x4 grid: 0,1,2,3,7,11,15 for the supplied moves.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 4. All nonblank lines are covered.

**Line 1:** `print('Rewards:',rewards,'Total:',sum(rewards))`

Prints individual rewards and their undiscounted sum. Five nonterminal penalties followed by +10 produce total +5.

**Line 2:** `g=sum(gamma**t*r for t,r in enumerate(rewards))`

enumerate pairs each reward with its zero-based time index; gamma**t applies the discount and sum adds all weighted terms. The expression computes G0, not the plain total.

**Line 3:** `print('Discounted return:',round(g,3))`

Prints the discounted return rounded to three decimal places for easier reading. The value differs from the undiscounted total because the final goal reward is delayed.

**Line 4:** `assert path[-1]==goal`

Checks the last route entry using Python's negative index -1. If it does not equal the goal, the assertion raises an error, revealing a route or environment bug.

### Numerical dry run and interpretation

State 0 and action right (1) -> (row 0,col 1), state 1,reward -1,done=False. From state 14 action right reaches 15, reward +10,done=True. Three rights and three downs yield reward [-1,-1,-1,-1,-1,10], undiscounted total 5; with gamma=.95, discounted return is approximately 3.213.

Wall clipping prevents leaving the grid. Goal reward is paid on entry and terminal continuation equals zero.

## Experiment 06: Policy Evaluation

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 52. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `rows = cols = 4`

Assigns 4 to both rows and cols. A square grid therefore has four rows and four columns, with coordinates indexed from zero.

**Line 5:** `N = rows*cols`

Multiplies 4 by 4 to get N=16 states. State IDs are flattened row-major integers 0 through 15.

**Line 6:** `goal = N-1`

Chooses the last ID N-1=15 as the lower-right terminal goal. Once this state is reached, the step model returns no remaining reward.

**Line 7:** `moves = [(-1,0), (0,1), (1,0), (0,-1)]`

Stores four row/column offsets, indexed by action. Action 0 moves up (-1,0), action 1 right (0,1), action 2 down (1,0), action 3 left (0,-1).

**Line 8:** `arrows = np.array(['U','R','D','L'])`

Creates the matching array of short labels U,R,D,L. It converts numerical action indices to readable symbols for printing learned policies.

**Line 9:** `gamma = .95`

Sets discount gamma=.95. A reward one transition later has weight .95; two transitions later .9025. The discount encourages earlier positive reward and ensures the discounted Bellman operator is contractive here.

**Line 10:** `def step(s, a):`

Defines a deterministic GridWorld transition function with state s and action a. Its return tuple will describe next state, immediate reward and episode termination.

**Line 11:** `if s == goal:`

Checks whether the supplied state is already terminal. If so, no movement or future step reward is allowed by this model.

**Line 12:** `return goal, 0., True`

Returns the goal itself, reward 0.0 and True. This absorbing transition handles accidental calls after terminal; the reward +10 is paid only when first entering the goal.

**Line 13:** `row, col = divmod(s, cols)`

divmod returns quotient and remainder when s is divided by cols. State 6 -> row 1, column 2 in a width-four grid; coordinates enable physical movement.

**Line 14:** `dr, dc = moves[a]`

Indexes the moves list using the action a, and unpacks the selected two-element tuple into row displacement dr and column displacement dc.

**Line 15:** `nr = int(np.clip(row+dr, 0, rows-1))`

Adds dr to current row, clips the result between 0 and rows-1, then converts to integer. Moving up from row zero stays in row zero rather than leaving the grid.

**Line 16:** `nc = int(np.clip(col+dc, 0, cols-1))`

Applies the analogous clipping to the column coordinate. A move right from column 3 is held at column 3; a move left from column 0 is held at column 0.

**Line 17:** `next_s = nr*cols+nc`

Converts the new row/column pair back to a flattened ID using nr*cols+nc. For example (1,2) maps to 6.

**Line 18:** `done = next_s == goal`

Sets Boolean done True if next_s equals the goal. This flag instructs learning and evaluation functions not to bootstrap beyond terminal.

**Line 19:** `return next_s, 10. if done else -1., done`

Returns a tuple: next state, 10.0 when the goal is entered or -1.0 otherwise, and done. A nonterminal movement cost encourages short routes.

**Line 20:** `def show_values(v, title):`

Defines a reusable heatmap drawing function that receives a vector of state values and a descriptive title.

**Line 21:** `array = np.asarray(v).reshape(rows, cols)`

asarray ensures NumPy indexing is available; reshape(rows,cols) reorganizes 16 values into 4x4 without changing their row-major order. The visual cell now corresponds to its grid location.

**Line 22:** `plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')`

imshow maps numerical grid values to the viridis color scale, while colorbar adds a labeled key. Color represents estimated value, not visit frequency.

**Line 23:** `for r in range(rows):`

Loops over row indices 0,1,2,3 so every row of the heatmap can receive its numerical labels.

**Line 24:** `for c in range(cols):`

Within each row, loops over all four columns so all 16 grid cells are labeled exactly once.

**Line 25:** `plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')`

array[r,c] reads one cell; the f-string formats it to one decimal. text places it at x=c, y=r, aligned horizontally and vertically at the center using white lettering.

**Line 26:** `plt.title(title); plt.show()`

Sets the figure title and displays the completed heatmap. The computation of state values took place before this visualization function was called.

**Line 27:** `def action_values(v, s):`

Defines a helper to calculate all four one-step returns from a state given the candidate value vector v. Knowing step enables planning without sampling.

**Line 28:** `result = []`

Starts an empty Python list to collect one candidate return per action, in action-index order.

**Line 29:** `for a in range(4):`

Iterates over the four possible actions to examine each deterministic successor rather than choosing just one.

**Line 30:** `ns, r, done = step(s,a)`

Calls the known transition function and unpacks next state ns, reward r and terminal flag done for the chosen candidate action.

**Line 31:** `result.append(r + gamma*(0. if done else v[ns]))`

Appends r+gamma*V(ns) to result for nonterminal successors; a terminal successor contributes zero continuation. Example r=-1,V(ns)=6 -> 4.7 at gamma=.95.

**Line 32:** `return np.array(result)`

Converts the list to a length-four NumPy array for dot products, maxima and argmax in the planning algorithms.

**Line 33:** `def evaluate(policy, tol=1e-8):`

Defines iterative policy evaluation. policy is a 16x4 probability matrix; tol=1e-8 is a numerical stopping threshold for maximum value change between sweeps.

**Line 34:** `v = np.zeros(N)`

Allocates a length-N vector of zeros as an arbitrary starting estimate for policy evaluation. Repeated Bellman backups refine it.

**Line 35:** `history = []`

Creates a list to track the largest absolute change in values after each complete sweep, which is useful for checking numerical convergence.

**Line 36:** `for i in range(10000):`

range(10000) permits at most 10,000 complete sweeps, providing a safety bound if the requested convergence tolerance is not met sooner.

**Line 37:** `new = np.zeros(N)`

Creates a separate new vector on each sweep. All backups read the old vector v, making the updates synchronous and leaving terminal value zero.

**Line 38:** `for s in range(goal):`

Loops over states 0 through goal-1=14, deliberately excluding the goal state 15 because its continuation value is zero.

**Line 39:** `new[s] = policy[s] @ action_values(v,s)`

policy[s] and action_values(v,s) are two length-four vectors; @ forms their inner product sum_a pi(a|s)*(r+gamma*V(next)). This is the Bellman expectation backup and averages, rather than maximizes, returns.

**Line 40:** `delta = np.max(np.abs(new-v))`

Subtracts old values from new estimates elementwise, takes absolute magnitude and then the maximum. This infinity-norm difference measures the largest update, regardless of sign.

**Line 41:** `history.append(delta); v = new`

Appends the residual before replacing v with the entire new vector. The next sweep therefore reads a consistent value function.

**Line 42:** `if delta < tol: break`

When maximum change falls below tol, break exits the sweep loop. The value estimates are numerically stable to that tolerance, not exactly computed symbolic numbers.

**Line 43:** `return v, history`

Returns v (the estimated value vector) and history (the sequence of maximum changes) so callers can analyze both values and convergence.

**Line 44:** `def greedy_policy(v):`

Defines a policy-improvement function that turns state values into a greedy deterministic policy by evaluating one-step returns.

**Line 45:** `p = np.zeros((N,4))`

Allocates a 16x4 matrix of zeros, with rows for states and columns for actions. A single action in each row will receive probability one.

**Line 46:** `for s in range(N):`

Iterates over all 16 state IDs. The goal row is populated too for a uniform matrix shape, even though its chosen action is not executed after termination.

**Line 47:** `p[s,np.argmax(action_values(v,s))] = 1.`

Computes four one-step returns and selects their maximum index using argmax. Marks that action with probability 1; other entries remain 0. Ties choose the first highest index.

**Line 48:** `return p`

Returns the constructed policy probabilities to the caller. For greedy_policy, p is a 16x4 matrix with each row summing to one; for epsilon_policy, p is a length-four vector whose entries sum to one.

**Line 49:** `def display_policy(p):`

Defines a presentation helper to show the most-probable action of each state in a compact grid.

**Line 50:** `labels = arrows[np.argmax(p,axis=1)].astype('<U4')`

argmax(axis=1) returns one maximizing action column per state. Indexes arrows by that vector; astype('<U4') allocates up to four Unicode characters per label so GOAL is not truncated.

**Line 51:** `labels[goal] = 'GOAL'`

Overwrites the last state's display label with GOAL. This distinguishes absorbing terminal state from navigation actions.

**Line 52:** `print(labels.reshape(rows,cols))`

Reshapes the 16 action labels into 4x4 spatial layout and prints it; the plot is not a second training computation.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `policy=np.full((N,4),.25)`

np.full creates a 16x4 policy in which every action has probability .25. This random behavior is fixed throughout policy evaluation.

**Line 2:** `v0=np.zeros(N)`

Creates 16 zero state estimates solely to demonstrate the initialization that the evaluation routine will use internally.

**Line 3:** `print(v0.reshape(rows,cols))`

Reshapes the flat zero vector into a 4x4 matrix and prints it. Each cell initially has value 0.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `v,history=evaluate(policy)`

Calls evaluate with the uniform policy and unpacks estimated values and sweep residuals. This is prediction for the given policy, not policy improvement.

**Line 2:** `print('Sweeps:',len(history),'Final max change:',history[-1])`

len(history) counts the completed sweeps; history[-1] reads the final maximum change. These quantities indicate how long and how closely the evaluation converged.

**Line 3:** `assert v[goal]==0 and history[-1]<1e-8`

Requires both terminal value exactly zero and last update smaller than 1e-8. The and operator means both conditions must hold; failure exposes an inconsistency.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `show_values(v,'Value of uniform policy')`

Visualizes the final state values of the uniform policy using show_values. Values describe discounted expected return under random action decisions, not optimal return.

**Line 2:** `plt.semilogy(history); plt.xlabel('Sweep'); plt.ylabel('Maximum change'); plt.show()`

semilogy plots residual against sweep index with logarithmic vertical scale, allowing small changes across many orders of magnitude to remain visible. Adds axis labels and displays the curve.

### Numerical dry run and interpretation

At state 14 with all V=0, action returns [-1,10,-1,-1] in U,R,D,L order; uniform-policy backup gives (-1+10-1-1)/4=1.75. A later backup includes gamma times learned values for nonterminal successors.

The maximum sweep difference should shrink below tolerance; V is the value of the fixed uniform policy, not the best possible policy.

## Experiment 07: Policy Iteration and Value Iteration

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 52. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `rows = cols = 4`

Assigns 4 to both rows and cols. A square grid therefore has four rows and four columns, with coordinates indexed from zero.

**Line 5:** `N = rows*cols`

Multiplies 4 by 4 to get N=16 states. State IDs are flattened row-major integers 0 through 15.

**Line 6:** `goal = N-1`

Chooses the last ID N-1=15 as the lower-right terminal goal. Once this state is reached, the step model returns no remaining reward.

**Line 7:** `moves = [(-1,0), (0,1), (1,0), (0,-1)]`

Stores four row/column offsets, indexed by action. Action 0 moves up (-1,0), action 1 right (0,1), action 2 down (1,0), action 3 left (0,-1).

**Line 8:** `arrows = np.array(['U','R','D','L'])`

Creates the matching array of short labels U,R,D,L. It converts numerical action indices to readable symbols for printing learned policies.

**Line 9:** `gamma = .95`

Sets discount gamma=.95. A reward one transition later has weight .95; two transitions later .9025. The discount encourages earlier positive reward and ensures the discounted Bellman operator is contractive here.

**Line 10:** `def step(s, a):`

Defines a deterministic GridWorld transition function with state s and action a. Its return tuple will describe next state, immediate reward and episode termination.

**Line 11:** `if s == goal:`

Checks whether the supplied state is already terminal. If so, no movement or future step reward is allowed by this model.

**Line 12:** `return goal, 0., True`

Returns the goal itself, reward 0.0 and True. This absorbing transition handles accidental calls after terminal; the reward +10 is paid only when first entering the goal.

**Line 13:** `row, col = divmod(s, cols)`

divmod returns quotient and remainder when s is divided by cols. State 6 -> row 1, column 2 in a width-four grid; coordinates enable physical movement.

**Line 14:** `dr, dc = moves[a]`

Indexes the moves list using the action a, and unpacks the selected two-element tuple into row displacement dr and column displacement dc.

**Line 15:** `nr = int(np.clip(row+dr, 0, rows-1))`

Adds dr to current row, clips the result between 0 and rows-1, then converts to integer. Moving up from row zero stays in row zero rather than leaving the grid.

**Line 16:** `nc = int(np.clip(col+dc, 0, cols-1))`

Applies the analogous clipping to the column coordinate. A move right from column 3 is held at column 3; a move left from column 0 is held at column 0.

**Line 17:** `next_s = nr*cols+nc`

Converts the new row/column pair back to a flattened ID using nr*cols+nc. For example (1,2) maps to 6.

**Line 18:** `done = next_s == goal`

Sets Boolean done True if next_s equals the goal. This flag instructs learning and evaluation functions not to bootstrap beyond terminal.

**Line 19:** `return next_s, 10. if done else -1., done`

Returns a tuple: next state, 10.0 when the goal is entered or -1.0 otherwise, and done. A nonterminal movement cost encourages short routes.

**Line 20:** `def show_values(v, title):`

Defines a reusable heatmap drawing function that receives a vector of state values and a descriptive title.

**Line 21:** `array = np.asarray(v).reshape(rows, cols)`

asarray ensures NumPy indexing is available; reshape(rows,cols) reorganizes 16 values into 4x4 without changing their row-major order. The visual cell now corresponds to its grid location.

**Line 22:** `plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')`

imshow maps numerical grid values to the viridis color scale, while colorbar adds a labeled key. Color represents estimated value, not visit frequency.

**Line 23:** `for r in range(rows):`

Loops over row indices 0,1,2,3 so every row of the heatmap can receive its numerical labels.

**Line 24:** `for c in range(cols):`

Within each row, loops over all four columns so all 16 grid cells are labeled exactly once.

**Line 25:** `plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')`

array[r,c] reads one cell; the f-string formats it to one decimal. text places it at x=c, y=r, aligned horizontally and vertically at the center using white lettering.

**Line 26:** `plt.title(title); plt.show()`

Sets the figure title and displays the completed heatmap. The computation of state values took place before this visualization function was called.

**Line 27:** `def action_values(v, s):`

Defines a helper to calculate all four one-step returns from a state given the candidate value vector v. Knowing step enables planning without sampling.

**Line 28:** `result = []`

Starts an empty Python list to collect one candidate return per action, in action-index order.

**Line 29:** `for a in range(4):`

Iterates over the four possible actions to examine each deterministic successor rather than choosing just one.

**Line 30:** `ns, r, done = step(s,a)`

Calls the known transition function and unpacks next state ns, reward r and terminal flag done for the chosen candidate action.

**Line 31:** `result.append(r + gamma*(0. if done else v[ns]))`

Appends r+gamma*V(ns) to result for nonterminal successors; a terminal successor contributes zero continuation. Example r=-1,V(ns)=6 -> 4.7 at gamma=.95.

**Line 32:** `return np.array(result)`

Converts the list to a length-four NumPy array for dot products, maxima and argmax in the planning algorithms.

**Line 33:** `def evaluate(policy, tol=1e-8):`

Defines iterative policy evaluation. policy is a 16x4 probability matrix; tol=1e-8 is a numerical stopping threshold for maximum value change between sweeps.

**Line 34:** `v = np.zeros(N)`

Allocates a length-N vector of zeros as an arbitrary starting estimate for policy evaluation. Repeated Bellman backups refine it.

**Line 35:** `history = []`

Creates a list to track the largest absolute change in values after each complete sweep, which is useful for checking numerical convergence.

**Line 36:** `for i in range(10000):`

range(10000) permits at most 10,000 complete sweeps, providing a safety bound if the requested convergence tolerance is not met sooner.

**Line 37:** `new = np.zeros(N)`

Creates a separate new vector on each sweep. All backups read the old vector v, making the updates synchronous and leaving terminal value zero.

**Line 38:** `for s in range(goal):`

Loops over states 0 through goal-1=14, deliberately excluding the goal state 15 because its continuation value is zero.

**Line 39:** `new[s] = policy[s] @ action_values(v,s)`

policy[s] and action_values(v,s) are two length-four vectors; @ forms their inner product sum_a pi(a|s)*(r+gamma*V(next)). This is the Bellman expectation backup and averages, rather than maximizes, returns.

**Line 40:** `delta = np.max(np.abs(new-v))`

Subtracts old values from new estimates elementwise, takes absolute magnitude and then the maximum. This infinity-norm difference measures the largest update, regardless of sign.

**Line 41:** `history.append(delta); v = new`

Appends the residual before replacing v with the entire new vector. The next sweep therefore reads a consistent value function.

**Line 42:** `if delta < tol: break`

When maximum change falls below tol, break exits the sweep loop. The value estimates are numerically stable to that tolerance, not exactly computed symbolic numbers.

**Line 43:** `return v, history`

Returns v (the estimated value vector) and history (the sequence of maximum changes) so callers can analyze both values and convergence.

**Line 44:** `def greedy_policy(v):`

Defines a policy-improvement function that turns state values into a greedy deterministic policy by evaluating one-step returns.

**Line 45:** `p = np.zeros((N,4))`

Allocates a 16x4 matrix of zeros, with rows for states and columns for actions. A single action in each row will receive probability one.

**Line 46:** `for s in range(N):`

Iterates over all 16 state IDs. The goal row is populated too for a uniform matrix shape, even though its chosen action is not executed after termination.

**Line 47:** `p[s,np.argmax(action_values(v,s))] = 1.`

Computes four one-step returns and selects their maximum index using argmax. Marks that action with probability 1; other entries remain 0. Ties choose the first highest index.

**Line 48:** `return p`

Returns the constructed policy probabilities to the caller. For greedy_policy, p is a 16x4 matrix with each row summing to one; for epsilon_policy, p is a length-four vector whose entries sum to one.

**Line 49:** `def display_policy(p):`

Defines a presentation helper to show the most-probable action of each state in a compact grid.

**Line 50:** `labels = arrows[np.argmax(p,axis=1)].astype('<U4')`

argmax(axis=1) returns one maximizing action column per state. Indexes arrows by that vector; astype('<U4') allocates up to four Unicode characters per label so GOAL is not truncated.

**Line 51:** `labels[goal] = 'GOAL'`

Overwrites the last state's display label with GOAL. This distinguishes absorbing terminal state from navigation actions.

**Line 52:** `print(labels.reshape(rows,cols))`

Reshapes the 16 action labels into 4x4 spatial layout and prints it; the plot is not a second training computation.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `p=np.full((N,4),.25)`

Initializes p to the uniform 16x4 policy as the starting point for policy iteration. Random action probabilities are equal before improvement.

**Line 2:** `v,h=evaluate(p)`

Calls evaluation on p, assigning final values to v and residual history to h. Subsequent steps use this value estimate to select better actions.

**Line 3:** `show_values(v,'Initial policy value')`

Draws the initial-policy value heatmap for comparison against the learned optimal or improved policy values.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 8. All nonblank lines are covered.

**Line 1:** `for iteration in range(100):`

Repeats policy evaluation and greedy improvement, up to 100 outer iterations. One outer iteration includes a full inner evaluation to tolerance.

**Line 2:** `v,h=evaluate(p)`

Evaluates the current p again and obtains its state values v. Improvement must compare actions using these updated estimates.

**Line 3:** `improved=greedy_policy(v)`

Calls greedy_policy(v) to construct an improved policy whose chosen action maximizes one-step expected return at each state.

**Line 4:** `if np.array_equal(improved,p): break`

np.array_equal compares both policy matrices entry by entry. When they match exactly, no deterministic choices changed; the outer loop exits.

**Line 5:** `p=improved`

Assigns improved to p so the next outer iteration evaluates the newly selected greedy policy rather than the old one.

**Line 6:** `print('Policy iterations:',iteration+1)`

Outputs iteration+1 because Python's iteration counter begins at zero. This is the number of outer evaluation/improvement cycles counted.

**Line 7:** `display_policy(p)`

Prints the resulting greedy action labels in a grid. For tied optimal actions a particular direction may differ between equivalent policies.

**Line 8:** `v_pi=v.copy()`

Copies v into v_pi; copy avoids sharing the data with later changes. This preserved value function will be a numerical reference for value iteration.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 9. All nonblank lines are covered.

**Line 1:** `v=np.zeros(N)`

Starts value iteration with an independent all-zero value vector. No policy matrix is needed for the optimality iterations.

**Line 2:** `for sweep in range(1000):`

Repeats the Bellman optimality sweep up to 1,000 times. The following tolerance check usually stops the loop earlier.

**Line 3:** `new=np.zeros(N)`

Allocates a fresh zero vector on every sweep so each state's new estimate is based on the previous v, and terminal value remains zero.

**Line 4:** `for s in range(goal): new[s]=action_values(v,s).max()`

For each nonterminal state, calculates all four candidates and stores their maximum. This is the Bellman optimality operator max_a[r+gamma*V(next)], unlike the weighted expectation in policy evaluation.

**Line 5:** `delta=np.max(np.abs(new-v)); v=new`

Calculates the maximum absolute difference between two value vectors, then assigns v=new. The measured difference refers to the just-completed synchronous sweep.

**Line 6:** `if delta<1e-8: break`

Stops value iteration when the largest update falls below 10^-8. This is a numerical criterion and avoids unnecessary sweeps.

**Line 7:** `print('Value sweeps:',sweep+1,'Max PI/VI difference:',np.max(np.abs(v-v_pi)))`

Reports number of sweeps and max absolute difference between value iteration and saved policy-iteration values. A small difference supports agreement on optimal state values for this model.

**Line 8:** `display_policy(greedy_policy(v)); show_values(v,'Optimal state values')`

Derives a greedy policy from final v and displays it, followed by a heatmap of optimal value estimates. Policy and value are distinct outputs.

**Line 9:** `assert np.allclose(v,v_pi,atol=1e-6)`

Checks numerical agreement of both value estimates using allclose with absolute tolerance 10^-6 (and its default relative tolerance). Unlike exact equality this accommodates floating-point rounding.

### Numerical dry run and interpretation

At state 14, the one-step candidate returns from V=0 are [-1,10,-1,-1], so value iteration chooses 10; policy evaluation under uniform probabilities gives 1.75. Greedy improvement gives probability 1 to right. Repeated sweeps account for future rewards.

Policy and value iteration should agree numerically on optimal values in this deterministic discounted grid; multiple equivalent greedy policies may exist.

## Experiment 08: Monte Carlo Prediction and Epsilon-Soft Control

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 74. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `rows = cols = 4`

Assigns 4 to both rows and cols. A square grid therefore has four rows and four columns, with coordinates indexed from zero.

**Line 5:** `N = rows*cols`

Multiplies 4 by 4 to get N=16 states. State IDs are flattened row-major integers 0 through 15.

**Line 6:** `goal = N-1`

Chooses the last ID N-1=15 as the lower-right terminal goal. Once this state is reached, the step model returns no remaining reward.

**Line 7:** `moves = [(-1,0), (0,1), (1,0), (0,-1)]`

Stores four row/column offsets, indexed by action. Action 0 moves up (-1,0), action 1 right (0,1), action 2 down (1,0), action 3 left (0,-1).

**Line 8:** `arrows = np.array(['U','R','D','L'])`

Creates the matching array of short labels U,R,D,L. It converts numerical action indices to readable symbols for printing learned policies.

**Line 9:** `gamma = .95`

Sets discount gamma=.95. A reward one transition later has weight .95; two transitions later .9025. The discount encourages earlier positive reward and ensures the discounted Bellman operator is contractive here.

**Line 10:** `def step(s, a):`

Defines a deterministic GridWorld transition function with state s and action a. Its return tuple will describe next state, immediate reward and episode termination.

**Line 11:** `if s == goal:`

Checks whether the supplied state is already terminal. If so, no movement or future step reward is allowed by this model.

**Line 12:** `return goal, 0., True`

Returns the goal itself, reward 0.0 and True. This absorbing transition handles accidental calls after terminal; the reward +10 is paid only when first entering the goal.

**Line 13:** `row, col = divmod(s, cols)`

divmod returns quotient and remainder when s is divided by cols. State 6 -> row 1, column 2 in a width-four grid; coordinates enable physical movement.

**Line 14:** `dr, dc = moves[a]`

Indexes the moves list using the action a, and unpacks the selected two-element tuple into row displacement dr and column displacement dc.

**Line 15:** `nr = int(np.clip(row+dr, 0, rows-1))`

Adds dr to current row, clips the result between 0 and rows-1, then converts to integer. Moving up from row zero stays in row zero rather than leaving the grid.

**Line 16:** `nc = int(np.clip(col+dc, 0, cols-1))`

Applies the analogous clipping to the column coordinate. A move right from column 3 is held at column 3; a move left from column 0 is held at column 0.

**Line 17:** `next_s = nr*cols+nc`

Converts the new row/column pair back to a flattened ID using nr*cols+nc. For example (1,2) maps to 6.

**Line 18:** `done = next_s == goal`

Sets Boolean done True if next_s equals the goal. This flag instructs learning and evaluation functions not to bootstrap beyond terminal.

**Line 19:** `return next_s, 10. if done else -1., done`

Returns a tuple: next state, 10.0 when the goal is entered or -1.0 otherwise, and done. A nonterminal movement cost encourages short routes.

**Line 20:** `def show_values(v, title):`

Defines a reusable heatmap drawing function that receives a vector of state values and a descriptive title.

**Line 21:** `array = np.asarray(v).reshape(rows, cols)`

asarray ensures NumPy indexing is available; reshape(rows,cols) reorganizes 16 values into 4x4 without changing their row-major order. The visual cell now corresponds to its grid location.

**Line 22:** `plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')`

imshow maps numerical grid values to the viridis color scale, while colorbar adds a labeled key. Color represents estimated value, not visit frequency.

**Line 23:** `for r in range(rows):`

Loops over row indices 0,1,2,3 so every row of the heatmap can receive its numerical labels.

**Line 24:** `for c in range(cols):`

Within each row, loops over all four columns so all 16 grid cells are labeled exactly once.

**Line 25:** `plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')`

array[r,c] reads one cell; the f-string formats it to one decimal. text places it at x=c, y=r, aligned horizontally and vertically at the center using white lettering.

**Line 26:** `plt.title(title); plt.show()`

Sets the figure title and displays the completed heatmap. The computation of state values took place before this visualization function was called.

**Line 27:** `def action_values(v, s):`

Defines a helper to calculate all four one-step returns from a state given the candidate value vector v. Knowing step enables planning without sampling.

**Line 28:** `result = []`

Starts an empty Python list to collect one candidate return per action, in action-index order.

**Line 29:** `for a in range(4):`

Iterates over the four possible actions to examine each deterministic successor rather than choosing just one.

**Line 30:** `ns, r, done = step(s,a)`

Calls the known transition function and unpacks next state ns, reward r and terminal flag done for the chosen candidate action.

**Line 31:** `result.append(r + gamma*(0. if done else v[ns]))`

Appends r+gamma*V(ns) to result for nonterminal successors; a terminal successor contributes zero continuation. Example r=-1,V(ns)=6 -> 4.7 at gamma=.95.

**Line 32:** `return np.array(result)`

Converts the list to a length-four NumPy array for dot products, maxima and argmax in the planning algorithms.

**Line 33:** `def evaluate(policy, tol=1e-8):`

Defines iterative policy evaluation. policy is a 16x4 probability matrix; tol=1e-8 is a numerical stopping threshold for maximum value change between sweeps.

**Line 34:** `v = np.zeros(N)`

Allocates a length-N vector of zeros as an arbitrary starting estimate for policy evaluation. Repeated Bellman backups refine it.

**Line 35:** `history = []`

Creates a list to track the largest absolute change in values after each complete sweep, which is useful for checking numerical convergence.

**Line 36:** `for i in range(10000):`

range(10000) permits at most 10,000 complete sweeps, providing a safety bound if the requested convergence tolerance is not met sooner.

**Line 37:** `new = np.zeros(N)`

Creates a separate new vector on each sweep. All backups read the old vector v, making the updates synchronous and leaving terminal value zero.

**Line 38:** `for s in range(goal):`

Loops over states 0 through goal-1=14, deliberately excluding the goal state 15 because its continuation value is zero.

**Line 39:** `new[s] = policy[s] @ action_values(v,s)`

policy[s] and action_values(v,s) are two length-four vectors; @ forms their inner product sum_a pi(a|s)*(r+gamma*V(next)). This is the Bellman expectation backup and averages, rather than maximizes, returns.

**Line 40:** `delta = np.max(np.abs(new-v))`

Subtracts old values from new estimates elementwise, takes absolute magnitude and then the maximum. This infinity-norm difference measures the largest update, regardless of sign.

**Line 41:** `history.append(delta); v = new`

Appends the residual before replacing v with the entire new vector. The next sweep therefore reads a consistent value function.

**Line 42:** `if delta < tol: break`

When maximum change falls below tol, break exits the sweep loop. The value estimates are numerically stable to that tolerance, not exactly computed symbolic numbers.

**Line 43:** `return v, history`

Returns v (the estimated value vector) and history (the sequence of maximum changes) so callers can analyze both values and convergence.

**Line 44:** `def greedy_policy(v):`

Defines a policy-improvement function that turns state values into a greedy deterministic policy by evaluating one-step returns.

**Line 45:** `p = np.zeros((N,4))`

Allocates a 16x4 matrix of zeros, with rows for states and columns for actions. A single action in each row will receive probability one.

**Line 46:** `for s in range(N):`

Iterates over all 16 state IDs. The goal row is populated too for a uniform matrix shape, even though its chosen action is not executed after termination.

**Line 47:** `p[s,np.argmax(action_values(v,s))] = 1.`

Computes four one-step returns and selects their maximum index using argmax. Marks that action with probability 1; other entries remain 0. Ties choose the first highest index.

**Line 48:** `return p`

Returns the 16x4 policy probability matrix, with one probability distribution per state.

**Line 49:** `def display_policy(p):`

Defines a presentation helper to show the most-probable action of each state in a compact grid.

**Line 50:** `labels = arrows[np.argmax(p,axis=1)].astype('<U4')`

argmax(axis=1) returns one maximizing action column per state. Indexes arrows by that vector; astype('<U4') allocates up to four Unicode characters per label so GOAL is not truncated.

**Line 51:** `labels[goal] = 'GOAL'`

Overwrites the last state's display label with GOAL. This distinguishes absorbing terminal state from navigation actions.

**Line 52:** `print(labels.reshape(rows,cols))`

Reshapes the 16 action labels into 4x4 spatial layout and prints it; the plot is not a second training computation.

**Line 53:** `def epsilon_policy(q, eps):`

Defines a function mapping four action-value estimates q and exploration probability eps to an epsilon-soft behavior policy. It distributes the exploitation mass equally if several actions tie.

**Line 54:** `p = np.full(4,eps/4)`

Creates a length-four vector in which each action receives eps/4 exploration probability. With eps=.1, every action begins with .025 probability even if it has a low Q estimate.

**Line 55:** `best = np.flatnonzero(q == q.max())`

Compares every entry of q with its maximum and uses flatnonzero to obtain indices of all maximizing actions. There is at least one greedy action when q has finite entries.

**Line 56:** `p[best] += (1-eps)/len(best)`

Adds the remaining probability 1-eps divided by the number of greedy actions to each maximizing action. For a unique best action and eps=.1, its final probability is .925 and the other three receive .025 each.

**Line 57:** `return p`

Returns the four-element epsilon-soft action probability vector. Exploration plus exploitation probabilities sum to one; this vector is passed directly as the p argument of choice.

**Line 58:** `def episode(policy, generator, start=0, cap=1000):`

Defines a trajectory-sampling function. policy supplies action probabilities, generator supplies randomness, start defaults to state zero, and cap is a defensive upper limit rather than a terminal reward condition.

**Line 59:** `trajectory = []`

Initializes an empty list; every stored element will be a five-field transition (state, action, reward, next state, done). A complete episode must end at the goal.

**Line 60:** `s = start`

Sets the first current state to the supplied start. Random starts are useful in prediction/control experiments because they improve coverage of nonterminal states.

**Line 61:** `for _ in range(cap):`

Loops at most cap times, using underscore because the step counter is not needed in the loop body. If goal is not reached within the cap, the function reports failure explicitly.

**Line 62:** `a = int(generator.choice(4,p=policy[s]))`

Selects one of four actions using the current state's row of the policy matrix as the probability vector p. int converts the selected NumPy scalar to a regular action index.

**Line 63:** `ns, r, done = step(s,a)`

Calls GridWorld step with the sampled action. The function returns next state, immediate reward and whether that next state is terminal.

**Line 64:** `trajectory.append((s,a,r,ns,done))`

Appends the complete transition to trajectory. Storing the old state and selected action is essential when later associating returns with state or state-action visits.

**Line 65:** `s = ns`

Reassigns the current state to the successor. The following iteration samples an action conditional on this new state.

**Line 66:** `if done: return trajectory`

If the transition entered the goal, immediately returns the recorded complete trajectory. The return exits both the loop and the function.

**Line 67:** `raise RuntimeError('Episode exceeded cap; increase cap or exploration.')`

Raises RuntimeError if the for loop ends without reaching the goal. The sampling implementation deliberately rejects the incomplete episode instead of treating the cap as a successful terminal.

**Line 68:** `def returns(trajectory):`

Defines a helper to compute reward-to-go for every transition in an already recorded episode. It works backward so each return uses the previously computed successor return.

**Line 69:** `g = 0.`

Initializes g=0 for time after the last reward. This encodes the convention that no continuation reward is available after terminal.

**Line 70:** `values = []`

Starts a list to record one discounted return for each transition, initially in reverse chronological order.

**Line 71:** `for s,a,r,ns,done in reversed(trajectory):`

reversed traverses trajectory starting with its last transition. Tuple unpacking obtains all five fields, although only the immediate reward r is needed for the return recurrence.

**Line 72:** `g = r + gamma*g`

Computes G_t = r + gamma*G_(t+1). Example with final two rewards -1 then +10: the final return is 10 and the preceding one is -1+.95*10=8.5.

**Line 73:** `values.append(g)`

Appends the newly calculated reward-to-go. Because iteration proceeds backward, the first appended number corresponds to the final transition.

**Line 74:** `return values[::-1]`

The slice [::-1] reverses the list so the returned values align with trajectory[0], trajectory[1], and so on. This alignment is crucial for the later zip operation.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 4. All nonblank lines are covered.

**Line 1:** `p=np.full((N,4),.25)`

Creates the uniform random policy for collecting experience. Each of the 16 state rows contains four action probabilities equal to 0.25.

**Line 2:** `trajectory=episode(p,rng)`

Samples a complete trajectory from default start state 0 under the fixed policy and random generator rng. The result stores the sequence of transitions through the goal.

**Line 3:** `print('Episode length:',len(trajectory),'First transitions:',trajectory[:5])`

len counts how many transitions occurred; [:5] prints the first five transition tuples (or fewer if the episode is shorter). This demonstrates the experience MC methods use.

**Line 4:** `print('First return:',returns(trajectory)[0])`

Calls returns on this trajectory and indexes the first result. The quantity is the discounted return following the starting state, dependent on the sampled episode.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 11. All nonblank lines are covered.

**Line 1:** `v=np.zeros(N); counts=np.zeros(N)`

Initializes two length-16 arrays: v holds current estimated state values and counts holds the number of first visits used to estimate each state. Counts are numeric and incremented once per first visit.

**Line 2:** `for i in range(1000):`

Repeats episode collection 1000 times under the same fixed policy. More episodes generally provide more observations, but stochastic errors need not decrease monotonically.

**Line 3:** `traj=episode(p,rng,start=int(rng.integers(goal)))`

rng.integers(goal) selects a start from states 0..14 (exclusive upper bound), then episode samples the trajectory. Randomized nonterminal starts increase opportunities to observe less frequently visited states.

**Line 4:** `seen=set()`

Creates a fresh empty set for the current episode. A set supports membership checks so first-visit Monte Carlo does not count multiple visits to the same state in one trajectory.

**Line 5:** `for (s,a,r,ns,done),g in zip(traj,returns(traj)):`

zip aligns each transition tuple with its corresponding chronological discounted return; unpacking gives s,a,r,ns,done and G_t=g. The loop proceeds forward, which makes the first appearance the first visit.

**Line 6:** `if s in seen: continue`

If state s is already in seen, continue immediately skips the rest of that iteration. This distinguishes first-visit MC from every-visit MC.

**Line 7:** `seen.add(s); counts[s]+=1`

Adds s to seen and increments counts[s]. The first observed return for this state in the episode is therefore counted exactly once.

**Line 8:** `v[s]+=(g-v[s])/counts[s]`

Updates V(s) using a running sample average: V <- V+(G-V)/N(s). For old V=2, count=4 and G=6, the new estimate is 3; other states remain unchanged.

**Line 9:** `exact,_=evaluate(p)`

Uses model-based policy evaluation to compute a reference value function for the same fixed policy. The underscore discards convergence history; exact is used only for assessing prediction quality, not learning from it.

**Line 10:** `print('RMSE:',np.sqrt(np.mean((v-exact)**2)))`

Subtracts the reference vector, squares each of the 16 errors, averages them, then takes the square root. RMSE measures typical error in value units and is nonnegative.

**Line 11:** `show_values(v,'MC prediction')`

Draws the learned Monte Carlo state-value grid. Comparing it with the corresponding dynamic-programming values illustrates estimation error from sampled experience.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 14. All nonblank lines are covered.

**Line 1:** `q=np.zeros((N,4)); counts=np.zeros((N,4))`

Allocates two 16x4 arrays of zeros: q for action-value estimates and counts for number of first-visit returns for each (state,action), rather than each state alone.

**Line 2:** `p=np.full((N,4),.25)`

Creates the initial uniform behavior policy before learning. Its rows will become epsilon-soft policies after MC control updates.

**Line 3:** `scores=[]`

Starts a list for total undiscounted reward in each collected control episode; this performance metric is separate from the discounted returns used to update Q.

**Line 4:** `for i in range(1500):`

Collects and improves the policy over 1500 episodes. The learner uses one complete trajectory before carrying out the following MC value updates.

**Line 5:** `traj=episode(p,rng,start=int(rng.integers(goal)))`

Samples a new episode under the current p from a randomly selected nonterminal state. The distribution of experience can change as the policy improves.

**Line 6:** `seen=set()`

Creates an empty set of state-action pairs for the current episode. The tuple (s,a) is hashable, so it can be checked and stored in the set efficiently.

**Line 7:** `for (s,a,r,ns,done),g in zip(traj,returns(traj)):`

Pairs each transition with its discounted return and traverses the pairs in chronological order. This ensures that updates correspond to the first visit to a pair, rather than its last occurrence.

**Line 8:** `if (s,a) in seen: continue`

Skips a transition if the same state-action pair already appeared earlier in this episode. First-visit MC control uses just one sampled return per unique pair per episode.

**Line 9:** `seen.add((s,a)); counts[s,a]+=1`

Stores the encountered pair in seen and increments its count. That entry in counts now gives the number of first-visit samples used across all episodes so far.

**Line 10:** `q[s,a]+=(g-q[s,a])/counts[s,a]`

Applies the incremental mean Q(s,a) <- Q+(G-Q)/N(s,a). Each updated cell estimates expected return conditioned on taking action a at state s and following the current behavior thereafter.

**Line 11:** `for s in range(goal): p[s]=epsilon_policy(q[s],.1)`

For every nonterminal state, replaces p[s] by an epsilon-soft distribution derived from q[s], using eps=.1. This implements policy improvement while continuing to explore; the goal row is not used.

**Line 12:** `scores.append(sum(t[2] for t in traj))`

Each transition's third field t[2] is its immediate reward. The generator expression sums these rewards and appends the undiscounted episode total to scores.

**Line 13:** `display_policy(p); show_values(q.max(axis=1),'MC control action-value maximum')`

display_policy prints the most-probable action per state. q.max(axis=1) takes one maximum action value in each state row; show_values plots those 16 maxima, not V under the exploratory policy.

**Line 14:** `print('Last 100 mean return:',np.mean(scores[-100:]))`

scores[-100:] selects the last 100 episode totals; np.mean averages them to summarize recent training performance without requiring a perfectly converged policy.

### Numerical dry run and interpretation

Trajectory rewards [-1,-1,10] at gamma=.95 give returns from the end: G2=10, G1=-1+.95*10=8.5, G0=-1+.95*8.5=7.075. If the first state appeared twice, first-visit prediction updates it only on its earliest appearance.

Prediction learns V under a fixed policy; control learns Q and repeatedly improves the epsilon-soft policy. The error reference is separate from learning.

## Experiment 09: TD(0) and TD(lambda) Prediction

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 71. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `rows = cols = 4`

Assigns 4 to both rows and cols. A square grid therefore has four rows and four columns, with coordinates indexed from zero.

**Line 5:** `N = rows*cols`

Multiplies 4 by 4 to get N=16 states. State IDs are flattened row-major integers 0 through 15.

**Line 6:** `goal = N-1`

Chooses the last ID N-1=15 as the lower-right terminal goal. Once this state is reached, the step model returns no remaining reward.

**Line 7:** `moves = [(-1,0), (0,1), (1,0), (0,-1)]`

Stores four row/column offsets, indexed by action. Action 0 moves up (-1,0), action 1 right (0,1), action 2 down (1,0), action 3 left (0,-1).

**Line 8:** `arrows = np.array(['U','R','D','L'])`

Creates the matching array of short labels U,R,D,L. It converts numerical action indices to readable symbols for printing learned policies.

**Line 9:** `gamma = .95`

Sets discount gamma=.95. A reward one transition later has weight .95; two transitions later .9025. The discount encourages earlier positive reward and ensures the discounted Bellman operator is contractive here.

**Line 10:** `def step(s, a):`

Defines a deterministic GridWorld transition function with state s and action a. Its return tuple will describe next state, immediate reward and episode termination.

**Line 11:** `if s == goal:`

Checks whether the supplied state is already terminal. If so, no movement or future step reward is allowed by this model.

**Line 12:** `return goal, 0., True`

Returns the goal itself, reward 0.0 and True. This absorbing transition handles accidental calls after terminal; the reward +10 is paid only when first entering the goal.

**Line 13:** `row, col = divmod(s, cols)`

divmod returns quotient and remainder when s is divided by cols. State 6 -> row 1, column 2 in a width-four grid; coordinates enable physical movement.

**Line 14:** `dr, dc = moves[a]`

Indexes the moves list using the action a, and unpacks the selected two-element tuple into row displacement dr and column displacement dc.

**Line 15:** `nr = int(np.clip(row+dr, 0, rows-1))`

Adds dr to current row, clips the result between 0 and rows-1, then converts to integer. Moving up from row zero stays in row zero rather than leaving the grid.

**Line 16:** `nc = int(np.clip(col+dc, 0, cols-1))`

Applies the analogous clipping to the column coordinate. A move right from column 3 is held at column 3; a move left from column 0 is held at column 0.

**Line 17:** `next_s = nr*cols+nc`

Converts the new row/column pair back to a flattened ID using nr*cols+nc. For example (1,2) maps to 6.

**Line 18:** `done = next_s == goal`

Sets Boolean done True if next_s equals the goal. This flag instructs learning and evaluation functions not to bootstrap beyond terminal.

**Line 19:** `return next_s, 10. if done else -1., done`

Returns a tuple: next state, 10.0 when the goal is entered or -1.0 otherwise, and done. A nonterminal movement cost encourages short routes.

**Line 20:** `def show_values(v, title):`

Defines a reusable heatmap drawing function that receives a vector of state values and a descriptive title.

**Line 21:** `array = np.asarray(v).reshape(rows, cols)`

asarray ensures NumPy indexing is available; reshape(rows,cols) reorganizes 16 values into 4x4 without changing their row-major order. The visual cell now corresponds to its grid location.

**Line 22:** `plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')`

imshow maps numerical grid values to the viridis color scale, while colorbar adds a labeled key. Color represents estimated value, not visit frequency.

**Line 23:** `for r in range(rows):`

Loops over row indices 0,1,2,3 so every row of the heatmap can receive its numerical labels.

**Line 24:** `for c in range(cols):`

Within each row, loops over all four columns so all 16 grid cells are labeled exactly once.

**Line 25:** `plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')`

array[r,c] reads one cell; the f-string formats it to one decimal. text places it at x=c, y=r, aligned horizontally and vertically at the center using white lettering.

**Line 26:** `plt.title(title); plt.show()`

Sets the figure title and displays the completed heatmap. The computation of state values took place before this visualization function was called.

**Line 27:** `def action_values(v, s):`

Defines a helper to calculate all four one-step returns from a state given the candidate value vector v. Knowing step enables planning without sampling.

**Line 28:** `result = []`

Starts an empty Python list to collect one candidate return per action, in action-index order.

**Line 29:** `for a in range(4):`

Iterates over the four possible actions to examine each deterministic successor rather than choosing just one.

**Line 30:** `ns, r, done = step(s,a)`

Calls the known transition function and unpacks next state ns, reward r and terminal flag done for the chosen candidate action.

**Line 31:** `result.append(r + gamma*(0. if done else v[ns]))`

Appends r+gamma*V(ns) to result for nonterminal successors; a terminal successor contributes zero continuation. Example r=-1,V(ns)=6 -> 4.7 at gamma=.95.

**Line 32:** `return np.array(result)`

Converts the list to a length-four NumPy array for dot products, maxima and argmax in the planning algorithms.

**Line 33:** `def evaluate(policy, tol=1e-8):`

Defines iterative policy evaluation. policy is a 16x4 probability matrix; tol=1e-8 is a numerical stopping threshold for maximum value change between sweeps.

**Line 34:** `v = np.zeros(N)`

Allocates a length-N vector of zeros as an arbitrary starting estimate for policy evaluation. Repeated Bellman backups refine it.

**Line 35:** `history = []`

Creates a list to track the largest absolute change in values after each complete sweep, which is useful for checking numerical convergence.

**Line 36:** `for i in range(10000):`

range(10000) permits at most 10,000 complete sweeps, providing a safety bound if the requested convergence tolerance is not met sooner.

**Line 37:** `new = np.zeros(N)`

Creates a separate new vector on each sweep. All backups read the old vector v, making the updates synchronous and leaving terminal value zero.

**Line 38:** `for s in range(goal):`

Loops over states 0 through goal-1=14, deliberately excluding the goal state 15 because its continuation value is zero.

**Line 39:** `new[s] = policy[s] @ action_values(v,s)`

policy[s] and action_values(v,s) are two length-four vectors; @ forms their inner product sum_a pi(a|s)*(r+gamma*V(next)). This is the Bellman expectation backup and averages, rather than maximizes, returns.

**Line 40:** `delta = np.max(np.abs(new-v))`

Subtracts old values from new estimates elementwise, takes absolute magnitude and then the maximum. This infinity-norm difference measures the largest update, regardless of sign.

**Line 41:** `history.append(delta); v = new`

Appends the residual before replacing v with the entire new vector. The next sweep therefore reads a consistent value function.

**Line 42:** `if delta < tol: break`

When maximum change falls below tol, break exits the sweep loop. The value estimates are numerically stable to that tolerance, not exactly computed symbolic numbers.

**Line 43:** `return v, history`

Returns v (the estimated value vector) and history (the sequence of maximum changes) so callers can analyze both values and convergence.

**Line 44:** `def greedy_policy(v):`

Defines a policy-improvement function that turns state values into a greedy deterministic policy by evaluating one-step returns.

**Line 45:** `p = np.zeros((N,4))`

Allocates a 16x4 matrix of zeros, with rows for states and columns for actions. A single action in each row will receive probability one.

**Line 46:** `for s in range(N):`

Iterates over all 16 state IDs. The goal row is populated too for a uniform matrix shape, even though its chosen action is not executed after termination.

**Line 47:** `p[s,np.argmax(action_values(v,s))] = 1.`

Computes four one-step returns and selects their maximum index using argmax. Marks that action with probability 1; other entries remain 0. Ties choose the first highest index.

**Line 48:** `return p`

Returns the constructed policy probabilities to the caller. For greedy_policy, p is a 16x4 matrix with each row summing to one; for epsilon_policy, p is a length-four vector whose entries sum to one.

**Line 49:** `def display_policy(p):`

Defines a presentation helper to show the most-probable action of each state in a compact grid.

**Line 50:** `labels = arrows[np.argmax(p,axis=1)].astype('<U4')`

argmax(axis=1) returns one maximizing action column per state. Indexes arrows by that vector; astype('<U4') allocates up to four Unicode characters per label so GOAL is not truncated.

**Line 51:** `labels[goal] = 'GOAL'`

Overwrites the last state's display label with GOAL. This distinguishes absorbing terminal state from navigation actions.

**Line 52:** `print(labels.reshape(rows,cols))`

Reshapes the 16 action labels into 4x4 spatial layout and prints it; the plot is not a second training computation.

**Line 53:** `def td_predict(lam, seed, episodes=500, alpha=.05):`

Defines TD prediction with lambda (trace-decay parameter), random seed, default 500 episodes and learning rate alpha=.05. Both TD(0) and accumulating-trace TD(lambda) use this same function.

**Line 54:** `generator=np.random.default_rng(seed)`

Constructs a fresh random generator seeded for this run. It controls random starts and random policy actions, making matched-seed comparisons repeatable.

**Line 55:** `v=np.zeros(N)`

Allocates a zero vector of length 16 for learned V estimates. It is updated after transitions rather than waiting for whole episodes.

**Line 56:** `p=np.full((N,4),.25)`

Sets the behavior policy to 25% probability per action for every state; policy stays fixed, so this is prediction rather than control.

**Line 57:** `exact,_=evaluate(p)`

Evaluates that same policy with the known model to form a numerical reference. Only the error-measurement line uses this reference; temporal-difference updates use observations and learned values.

**Line 58:** `errors=[]`

Starts a list for one root-mean-square error value after every prediction episode, creating the learning-error curve.

**Line 59:** `for i in range(episodes):`

Loops for the requested number of episodes (500 by default). At each episode start, eligibility traces and state are reset, but learned V persists.

**Line 60:** `traces=np.zeros(N)`

Resets all 16 accumulating eligibility traces to zero. They measure recent visitation within the current episode; carrying them across independent episode boundaries would assign unintended credit.

**Line 61:** `s=int(generator.integers(goal))`

Samples an integer from 0 through goal-1, converting to int. Starting at a nonterminal state ensures there is a transition to learn from.

**Line 62:** `while s!=goal:`

Repeats the following actions while the current state is not the goal. Each traversal may take different numbers of steps under the random policy.

**Line 63:** `a=int(generator.choice(4,p=p[s]))`

Draws an action from the fixed policy row p[s] using its four probabilities, not from the current V estimates.

**Line 64:** `ns,r,done=step(s,a)`

Applies GridWorld step and obtains the observed successor, reward and done flag. This is one sampled transition from the model.

**Line 65:** `delta=r+gamma*(0 if done else v[ns])-v[s]`

Computes TD error delta = r+gamma*V(ns)-V(s), substituting zero for terminal continuation. For V(s)=2, r=-1, V(ns)=4, gamma=.95, delta=.8; this error drives learning.

**Line 66:** `traces[s]+=1`

Adds one to the eligibility trace of the just-visited state. Accumulating traces can exceed one if the same state appears repeatedly before previous credit decays.

**Line 67:** `v+=alpha*delta*traces`

Vectorized update V <- V+alpha*delta*e applies the same TD error weighted by each state's trace. If alpha=.05, delta=.8 and e[s]=1, that state's increment is .04.

**Line 68:** `traces*=gamma*lam`

Multiplies every eligibility trace by gamma*lam. For lambda=0 all traces reset after the update; for lambda=.8 and gamma=.95, a trace of 1 becomes .76 for the next step.

**Line 69:** `s=ns`

Assigns the successor state as the new state so the next sampled action is selected from its policy row. If it is the goal, the while condition will end the episode.

**Line 70:** `errors.append(np.sqrt(np.mean((v-exact)**2)))`

After each complete episode, compares v and exact using RMSE and appends the scalar. This error is a diagnostic only and never feeds back into the TD update.

**Line 71:** `return v,np.array(errors)`

Returns learned V and converts the recorded errors list to an array. The error array has one value per completed episode; it supports averaging across independent runs.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `v0,err0=td_predict(0,42)`

Calls td_predict with lambda=0 and seed 42. Only the current state's nonzero trace matters at each step, producing ordinary TD(0) prediction.

**Line 2:** `print('Final RMSE:',err0[-1]); show_values(v0,'TD(0)')`

Prints the final RMSE using err0[-1], then draws the TD(0) value grid. It shows the last estimate after the specified 500 episodes.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `vl,errl=td_predict(.8,42)`

Calls td_predict at lambda=.8 with the same seed and defaults. Prior states retain decayed traces, so one error can update several recently visited state values.

**Line 2:** `print('Final RMSE:',errl[-1]); show_values(vl,'TD(lambda=.8)')`

Prints the final RMSE for the lambda=.8 run and visualizes its value function. One run is illustrative; the multi-seed comparison is more informative.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 5. All nonblank lines are covered.

**Line 1:** `for lam in [0,.8]:`

Loops over the two lambda choices, using each value in five independent runs. This compares methods without changing the other training settings.

**Line 2:** `rmse=np.array([td_predict(lam,seed)[1] for seed in range(5)])`

The list comprehension calls td_predict five times with seeds 0..4 and uses return item [1] for error histories. np.array gives a 5-by-500 matrix of RMSE values.

**Line 3:** `plt.plot(rmse.mean(axis=0),label=f'lambda={lam}')`

Mean(axis=0) averages errors across the five runs at each episode. The f-string labels that curve with its lambda value so the curves can be distinguished.

**Line 4:** `print(lam,'Final mean RMSE:',rmse[:,-1].mean())`

rmse[:,-1] selects the final-episode error from every run; mean averages these five endpoint errors. A lower observed mean on this test does not establish universal superiority.

**Line 5:** `plt.xlabel('Episode'); plt.ylabel('RMSE vs exact value'); plt.legend(); plt.show()`

Labels horizontal axis as episode number and vertical axis as RMSE relative to model reference, adds a legend for lambda values, then renders the comparison.

### Numerical dry run and interpretation

Suppose V(s)=2, r=-1, V(next)=4, gamma=.95. TD error=-1+.95*4-2=.8. With alpha=.05 and current trace=1, V(s) increases by .04. For lambda=.8, that trace decays to .95*.8=.76; lambda=0 removes past eligibility.

Use multiple seeds and the RMSE curves rather than a single endpoint; larger lambda is not guaranteed to improve prediction.

## Experiment 10: SARSA

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 104. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `rows = cols = 4`

Assigns 4 to both rows and cols. A square grid therefore has four rows and four columns, with coordinates indexed from zero.

**Line 5:** `N = rows*cols`

Multiplies 4 by 4 to get N=16 states. State IDs are flattened row-major integers 0 through 15.

**Line 6:** `goal = N-1`

Chooses the last ID N-1=15 as the lower-right terminal goal. Once this state is reached, the step model returns no remaining reward.

**Line 7:** `moves = [(-1,0), (0,1), (1,0), (0,-1)]`

Stores four row/column offsets, indexed by action. Action 0 moves up (-1,0), action 1 right (0,1), action 2 down (1,0), action 3 left (0,-1).

**Line 8:** `arrows = np.array(['U','R','D','L'])`

Creates the matching array of short labels U,R,D,L. It converts numerical action indices to readable symbols for printing learned policies.

**Line 9:** `gamma = .95`

Sets discount gamma=.95. A reward one transition later has weight .95; two transitions later .9025. The discount encourages earlier positive reward and ensures the discounted Bellman operator is contractive here.

**Line 10:** `def step(s, a):`

Defines a deterministic GridWorld transition function with state s and action a. Its return tuple will describe next state, immediate reward and episode termination.

**Line 11:** `if s == goal:`

Checks whether the supplied state is already terminal. If so, no movement or future step reward is allowed by this model.

**Line 12:** `return goal, 0., True`

Returns the goal itself, reward 0.0 and True. This absorbing transition handles accidental calls after terminal; the reward +10 is paid only when first entering the goal.

**Line 13:** `row, col = divmod(s, cols)`

divmod returns quotient and remainder when s is divided by cols. State 6 -> row 1, column 2 in a width-four grid; coordinates enable physical movement.

**Line 14:** `dr, dc = moves[a]`

Indexes the moves list using the action a, and unpacks the selected two-element tuple into row displacement dr and column displacement dc.

**Line 15:** `nr = int(np.clip(row+dr, 0, rows-1))`

Adds dr to current row, clips the result between 0 and rows-1, then converts to integer. Moving up from row zero stays in row zero rather than leaving the grid.

**Line 16:** `nc = int(np.clip(col+dc, 0, cols-1))`

Applies the analogous clipping to the column coordinate. A move right from column 3 is held at column 3; a move left from column 0 is held at column 0.

**Line 17:** `next_s = nr*cols+nc`

Converts the new row/column pair back to a flattened ID using nr*cols+nc. For example (1,2) maps to 6.

**Line 18:** `done = next_s == goal`

Sets Boolean done True if next_s equals the goal. This flag instructs learning and evaluation functions not to bootstrap beyond terminal.

**Line 19:** `return next_s, 10. if done else -1., done`

Returns a tuple: next state, 10.0 when the goal is entered or -1.0 otherwise, and done. A nonterminal movement cost encourages short routes.

**Line 20:** `def show_values(v, title):`

Defines a reusable heatmap drawing function that receives a vector of state values and a descriptive title.

**Line 21:** `array = np.asarray(v).reshape(rows, cols)`

asarray ensures NumPy indexing is available; reshape(rows,cols) reorganizes 16 values into 4x4 without changing their row-major order. The visual cell now corresponds to its grid location.

**Line 22:** `plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')`

imshow maps numerical grid values to the viridis color scale, while colorbar adds a labeled key. Color represents estimated value, not visit frequency.

**Line 23:** `for r in range(rows):`

Loops over row indices 0,1,2,3 so every row of the heatmap can receive its numerical labels.

**Line 24:** `for c in range(cols):`

Within each row, loops over all four columns so all 16 grid cells are labeled exactly once.

**Line 25:** `plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')`

array[r,c] reads one cell; the f-string formats it to one decimal. text places it at x=c, y=r, aligned horizontally and vertically at the center using white lettering.

**Line 26:** `plt.title(title); plt.show()`

Sets the figure title and displays the completed heatmap. The computation of state values took place before this visualization function was called.

**Line 27:** `def action_values(v, s):`

Defines a helper to calculate all four one-step returns from a state given the candidate value vector v. Knowing step enables planning without sampling.

**Line 28:** `result = []`

Starts an empty Python list to collect one candidate return per action, in action-index order.

**Line 29:** `for a in range(4):`

Iterates over the four possible actions to examine each deterministic successor rather than choosing just one.

**Line 30:** `ns, r, done = step(s,a)`

Calls the known transition function and unpacks next state ns, reward r and terminal flag done for the chosen candidate action.

**Line 31:** `result.append(r + gamma*(0. if done else v[ns]))`

Appends r+gamma*V(ns) to result for nonterminal successors; a terminal successor contributes zero continuation. Example r=-1,V(ns)=6 -> 4.7 at gamma=.95.

**Line 32:** `return np.array(result)`

Converts the list to a length-four NumPy array for dot products, maxima and argmax in the planning algorithms.

**Line 33:** `def evaluate(policy, tol=1e-8):`

Defines iterative policy evaluation. policy is a 16x4 probability matrix; tol=1e-8 is a numerical stopping threshold for maximum value change between sweeps.

**Line 34:** `v = np.zeros(N)`

Allocates a length-N vector of zeros as an arbitrary starting estimate for policy evaluation. Repeated Bellman backups refine it.

**Line 35:** `history = []`

Creates a list to track the largest absolute change in values after each complete sweep, which is useful for checking numerical convergence.

**Line 36:** `for i in range(10000):`

range(10000) permits at most 10,000 complete sweeps, providing a safety bound if the requested convergence tolerance is not met sooner.

**Line 37:** `new = np.zeros(N)`

Creates a separate new vector on each sweep. All backups read the old vector v, making the updates synchronous and leaving terminal value zero.

**Line 38:** `for s in range(goal):`

Loops over states 0 through goal-1=14, deliberately excluding the goal state 15 because its continuation value is zero.

**Line 39:** `new[s] = policy[s] @ action_values(v,s)`

policy[s] and action_values(v,s) are two length-four vectors; @ forms their inner product sum_a pi(a|s)*(r+gamma*V(next)). This is the Bellman expectation backup and averages, rather than maximizes, returns.

**Line 40:** `delta = np.max(np.abs(new-v))`

Subtracts old values from new estimates elementwise, takes absolute magnitude and then the maximum. This infinity-norm difference measures the largest update, regardless of sign.

**Line 41:** `history.append(delta); v = new`

Appends the residual before replacing v with the entire new vector. The next sweep therefore reads a consistent value function.

**Line 42:** `if delta < tol: break`

When maximum change falls below tol, break exits the sweep loop. The value estimates are numerically stable to that tolerance, not exactly computed symbolic numbers.

**Line 43:** `return v, history`

Returns v (the estimated value vector) and history (the sequence of maximum changes) so callers can analyze both values and convergence.

**Line 44:** `def greedy_policy(v):`

Defines a policy-improvement function that turns state values into a greedy deterministic policy by evaluating one-step returns.

**Line 45:** `p = np.zeros((N,4))`

Allocates a 16x4 matrix of zeros, with rows for states and columns for actions. A single action in each row will receive probability one.

**Line 46:** `for s in range(N):`

Iterates over all 16 state IDs. The goal row is populated too for a uniform matrix shape, even though its chosen action is not executed after termination.

**Line 47:** `p[s,np.argmax(action_values(v,s))] = 1.`

Computes four one-step returns and selects their maximum index using argmax. Marks that action with probability 1; other entries remain 0. Ties choose the first highest index.

**Line 48:** `return p`

Returns the 16x4 policy probability matrix, with one probability distribution per state.

**Line 49:** `def display_policy(p):`

Defines a presentation helper to show the most-probable action of each state in a compact grid.

**Line 50:** `labels = arrows[np.argmax(p,axis=1)].astype('<U4')`

argmax(axis=1) returns one maximizing action column per state. Indexes arrows by that vector; astype('<U4') allocates up to four Unicode characters per label so GOAL is not truncated.

**Line 51:** `labels[goal] = 'GOAL'`

Overwrites the last state's display label with GOAL. This distinguishes absorbing terminal state from navigation actions.

**Line 52:** `print(labels.reshape(rows,cols))`

Reshapes the 16 action labels into 4x4 spatial layout and prints it; the plot is not a second training computation.

**Line 53:** `def epsilon_policy(q, eps):`

Defines a function mapping four action-value estimates q and exploration probability eps to an epsilon-soft behavior policy. It distributes the exploitation mass equally if several actions tie.

**Line 54:** `p = np.full(4,eps/4)`

Creates a length-four vector in which each action receives eps/4 exploration probability. With eps=.1, every action begins with .025 probability even if it has a low Q estimate.

**Line 55:** `best = np.flatnonzero(q == q.max())`

Compares every entry of q with its maximum and uses flatnonzero to obtain indices of all maximizing actions. There is at least one greedy action when q has finite entries.

**Line 56:** `p[best] += (1-eps)/len(best)`

Adds the remaining probability 1-eps divided by the number of greedy actions to each maximizing action. For a unique best action and eps=.1, its final probability is .925 and the other three receive .025 each.

**Line 57:** `return p`

Returns the four-element epsilon-soft action probability vector. Exploration plus exploitation probabilities sum to one; this vector is passed directly as the p argument of choice.

**Line 58:** `def episode(policy, generator, start=0, cap=1000):`

Defines a trajectory-sampling function. policy supplies action probabilities, generator supplies randomness, start defaults to state zero, and cap is a defensive upper limit rather than a terminal reward condition.

**Line 59:** `trajectory = []`

Initializes an empty list; every stored element will be a five-field transition (state, action, reward, next state, done). A complete episode must end at the goal.

**Line 60:** `s = start`

Sets the first current state to the supplied start. Random starts are useful in prediction/control experiments because they improve coverage of nonterminal states.

**Line 61:** `for _ in range(cap):`

Loops at most cap times, using underscore because the step counter is not needed in the loop body. If goal is not reached within the cap, the function reports failure explicitly.

**Line 62:** `a = int(generator.choice(4,p=policy[s]))`

Selects one of four actions using the current state's row of the policy matrix as the probability vector p. int converts the selected NumPy scalar to a regular action index.

**Line 63:** `ns, r, done = step(s,a)`

Calls GridWorld step with the sampled action. The function returns next state, immediate reward and whether that next state is terminal.

**Line 64:** `trajectory.append((s,a,r,ns,done))`

Appends the complete transition to trajectory. Storing the old state and selected action is essential when later associating returns with state or state-action visits.

**Line 65:** `s = ns`

Reassigns the current state to the successor. The following iteration samples an action conditional on this new state.

**Line 66:** `if done: return trajectory`

If the transition entered the goal, immediately returns the recorded complete trajectory. The return exits both the loop and the function.

**Line 67:** `raise RuntimeError('Episode exceeded cap; increase cap or exploration.')`

Raises RuntimeError if the for loop ends without reaching the goal. The sampling implementation deliberately rejects the incomplete episode instead of treating the cap as a successful terminal.

**Line 68:** `def returns(trajectory):`

Defines a helper to compute reward-to-go for every transition in an already recorded episode. It works backward so each return uses the previously computed successor return.

**Line 69:** `g = 0.`

Initializes g=0 for time after the last reward. This encodes the convention that no continuation reward is available after terminal.

**Line 70:** `values = []`

Starts a list to record one discounted return for each transition, initially in reverse chronological order.

**Line 71:** `for s,a,r,ns,done in reversed(trajectory):`

reversed traverses trajectory starting with its last transition. Tuple unpacking obtains all five fields, although only the immediate reward r is needed for the return recurrence.

**Line 72:** `g = r + gamma*g`

Computes G_t = r + gamma*G_(t+1). Example with final two rewards -1 then +10: the final return is 10 and the preceding one is -1+.95*10=8.5.

**Line 73:** `values.append(g)`

Appends the newly calculated reward-to-go. Because iteration proceeds backward, the first appended number corresponds to the final transition.

**Line 74:** `return values[::-1]`

The slice [::-1] reverses the list so the returned values align with trajectory[0], trajectory[1], and so on. This alignment is crucial for the later zip operation.

**Line 75:** `def train_control(method, seed, episodes=700, alpha=.15, eps=.1):`

Defines one tabular control function for SARSA and Q-learning. method chooses the Bellman target, seed controls exploration, episodes defaults to 700, alpha=.15 is step size and eps=.1 is behavior-policy exploration.

**Line 76:** `generator=np.random.default_rng(seed)`

Creates an independent pseudorandom stream used to sample epsilon-soft actions throughout the training call.

**Line 77:** `q=np.zeros((N,4))`

Initializes a 16x4 Q table to zero. Q[s,a] will estimate the discounted return associated with action a from state s under the relevant control target.

**Line 78:** `scores=[]`

Starts a list for each episode's undiscounted total reward. Unlike Q, scores is only a training diagnostic and does not determine the target.

**Line 79:** `for i in range(episodes):`

Starts the episode loop. Each episode begins at the chosen start state; Q-values remain from earlier episodes.

**Line 80:** `s=0`

Assigns current state 0 at the start of each training episode. This fixes the start location at the top-left corner of the grid.

**Line 81:** `a=int(generator.choice(4,p=epsilon_policy(q[s],eps)))`

Generates the epsilon-soft probabilities from the current Q row and samples an action from the four choices. This is the behavior action, which may differ from a greedy action due to exploration.

**Line 82:** `total=0.`

Initializes total to floating-point zero before any rewards have occurred in this episode.

**Line 83:** `for t in range(500):`

Loops at most 500 transitions per episode. This is a defensive computational limit; it is not treated as a true goal by the Bellman target. A capped run's total is still recorded.

**Line 84:** `ns,r,done=step(s,a)`

Executes the current action and obtains the next state ns, observed reward r, and done flag. This experience is the basis of the update.

**Line 85:** `na=int(generator.choice(4,p=epsilon_policy(q[ns],eps)))`

Samples the next behavior action from the epsilon-soft distribution of the successor row q[ns]. SARSA will use this specific action in its target; Q-learning uses a maximum instead.

**Line 86:** `if done: target=r`

If done is True, target equals the immediate terminal-entry reward r. Neither algorithm should include values beyond a genuinely terminal state.

**Line 87:** `elif method=='sarsa': target=r+gamma*q[ns,na]`

For nonterminal SARSA transitions, target = r+gamma*Q(ns,na), using the actual behavior action sampled on the previous line. This is on-policy bootstrapping: the target follows the behavior distribution.

**Line 88:** `elif method=='q': target=r+gamma*q[ns].max()`

For a nonterminal Q-learning transition, target = r+gamma*max_a Q(ns,a). Behavior may explore, but the target assumes a greedy future choice, making tabular Q-learning off-policy.

**Line 89:** `else: raise ValueError(method)`

If the method string does not match either algorithm in a nonterminal transition, raises ValueError to avoid silent incorrect training.

**Line 90:** `q[s,a]+=alpha*(target-q[s,a])`

Updates only the chosen Q[s,a] by alpha times its TD error target-Q[s,a]. Example old Q=2,target=5,alpha=.15 -> increment .45 and new estimate 2.45.

**Line 91:** `total+=r`

Adds the immediate reward to total without gamma, recording the actual accumulated episode reward for comparing training curves.

**Line 92:** `s,a=ns,na`

Simultaneously reassigns current state and action to the previously sampled successor pair. Python tuple assignment evaluates the right-hand side before overwriting variables.

**Line 93:** `if done: break`

If the model reports a goal-reaching transition, exits the step loop. The terminal transition's reward has already been included in the Q update and episode total.

**Line 94:** `scores.append(total)`

Appends total once after the step loop ends. The array later contains one recorded return for each training episode, including capped episodes if any.

**Line 95:** `return q,np.array(scores)`

Returns the final 16x4 table and an array of episode rewards. The control algorithms can be compared using identical data structures.

**Line 96:** `def rollout(q):`

Defines a separate greedy evaluation helper. Unlike training, it selects maximizing actions and never modifies Q; the route probes learned behavior from the start.

**Line 97:** `s=0; path=[s]; total=0`

Sets initial state zero, records the initial path entry, and resets the undiscounted total. Evaluation history starts afresh for every call.

**Line 98:** `for _ in range(100):`

Allows up to 100 greedy steps. If the learned policy gets stuck in a loop rather than reaching the goal, this cap prevents endless evaluation.

**Line 99:** `a=int(q[s].argmax())`

argmax obtains the first maximum action index in q[s]. Converting to int makes it usable by the movement list; evaluation here uses deterministic tie-breaking.

**Line 100:** `s,r,done=step(s,a)`

Applies the greedy action and assigns the returned successor into s together with reward and terminal flag. The chosen action came from the learned table, not from a fixed path.

**Line 101:** `path.append(s); total+=r`

Appends the successor to the route and adds the immediate reward to the actual evaluation total. No discounting is applied to this displayed episode return.

**Line 102:** `if done: break`

Stops as soon as the greedy rollout achieves terminal goal, avoiding unnecessary absorbing transitions.

**Line 103:** `print('Path:',path,'Return:',total,'Goal reached:',s==goal)`

Prints the visited path, its total reward, and a Boolean comparison s==goal. The output shows whether the evaluation succeeded before the cap.

**Line 104:** `return s==goal`

Returns the Boolean goal-reaching condition, allowing callers to assert that the learned greedy strategy works in this particular grid.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `q=np.zeros((N,4))`

Allocates a zero Q table with 16 states and four action columns to demonstrate the starting condition before invoking the training helper (which creates its own table).

**Line 2:** `print('Q shape:',q.shape,'Initial row:',q[0])`

Prints q.shape, expected to be (16,4), and q[0], expected to contain four zeros. This checks the tabular representation of all permitted choices in the initial state.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `q,scores=train_control('sarsa',42)`

Calls the shared control function with the SARSA method and seed 42. Unpacks the updated Q-table and 700 default episode scores.

**Line 2:** `print('Last 100 training return:',scores[-100:].mean())`

The slice [-100:] selects the last hundred returns and .mean() computes their mean. This summarizes recent exploratory training behavior rather than independent greedy evaluation.

**Line 3:** `plt.plot(scores); plt.xlabel('Episode'); plt.ylabel('Return'); plt.show()`

Draws episode total reward versus episode index, labels the axes and displays it. Increasing values usually mean more efficient goal reaching, but exploratory actions cause variability.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `p=np.array([epsilon_policy(row,0) for row in q])`

Builds one greedy probability vector per state using epsilon_policy(row,0). Since eps=0, exploitation mass is shared among tied best actions and all inferior actions receive probability zero.

**Line 2:** `display_policy(p); show_values(q.max(axis=1),'SARSA maximum action value')`

Prints the greedy policy and displays max_a Q(s,a) as a value heatmap. Under SARSA these maxima come from values learned under the exploratory behavior, not a guarantee of globally optimal values.

**Line 3:** `assert rollout(q)`

Runs rollout(q) without updating the Q-table, then asserts the resulting Boolean is True. This tests goal-reaching greedy behavior for the given start and seed.

### Numerical dry run and interpretation

For (s,a) with Q=2, reward=-1, gamma=.95 and actually sampled next action value 4, SARSA target=-1+.95*4=2.8, error=.8, and alpha=.15 gives Q_new=2.12.

The sampled next action (including exploration) must be the one executed next. Terminal target contains no bootstrap.

## Experiment 11: Q-Learning

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 104. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `rows = cols = 4`

Assigns 4 to both rows and cols. A square grid therefore has four rows and four columns, with coordinates indexed from zero.

**Line 5:** `N = rows*cols`

Multiplies 4 by 4 to get N=16 states. State IDs are flattened row-major integers 0 through 15.

**Line 6:** `goal = N-1`

Chooses the last ID N-1=15 as the lower-right terminal goal. Once this state is reached, the step model returns no remaining reward.

**Line 7:** `moves = [(-1,0), (0,1), (1,0), (0,-1)]`

Stores four row/column offsets, indexed by action. Action 0 moves up (-1,0), action 1 right (0,1), action 2 down (1,0), action 3 left (0,-1).

**Line 8:** `arrows = np.array(['U','R','D','L'])`

Creates the matching array of short labels U,R,D,L. It converts numerical action indices to readable symbols for printing learned policies.

**Line 9:** `gamma = .95`

Sets discount gamma=.95. A reward one transition later has weight .95; two transitions later .9025. The discount encourages earlier positive reward and ensures the discounted Bellman operator is contractive here.

**Line 10:** `def step(s, a):`

Defines a deterministic GridWorld transition function with state s and action a. Its return tuple will describe next state, immediate reward and episode termination.

**Line 11:** `if s == goal:`

Checks whether the supplied state is already terminal. If so, no movement or future step reward is allowed by this model.

**Line 12:** `return goal, 0., True`

Returns the goal itself, reward 0.0 and True. This absorbing transition handles accidental calls after terminal; the reward +10 is paid only when first entering the goal.

**Line 13:** `row, col = divmod(s, cols)`

divmod returns quotient and remainder when s is divided by cols. State 6 -> row 1, column 2 in a width-four grid; coordinates enable physical movement.

**Line 14:** `dr, dc = moves[a]`

Indexes the moves list using the action a, and unpacks the selected two-element tuple into row displacement dr and column displacement dc.

**Line 15:** `nr = int(np.clip(row+dr, 0, rows-1))`

Adds dr to current row, clips the result between 0 and rows-1, then converts to integer. Moving up from row zero stays in row zero rather than leaving the grid.

**Line 16:** `nc = int(np.clip(col+dc, 0, cols-1))`

Applies the analogous clipping to the column coordinate. A move right from column 3 is held at column 3; a move left from column 0 is held at column 0.

**Line 17:** `next_s = nr*cols+nc`

Converts the new row/column pair back to a flattened ID using nr*cols+nc. For example (1,2) maps to 6.

**Line 18:** `done = next_s == goal`

Sets Boolean done True if next_s equals the goal. This flag instructs learning and evaluation functions not to bootstrap beyond terminal.

**Line 19:** `return next_s, 10. if done else -1., done`

Returns a tuple: next state, 10.0 when the goal is entered or -1.0 otherwise, and done. A nonterminal movement cost encourages short routes.

**Line 20:** `def show_values(v, title):`

Defines a reusable heatmap drawing function that receives a vector of state values and a descriptive title.

**Line 21:** `array = np.asarray(v).reshape(rows, cols)`

asarray ensures NumPy indexing is available; reshape(rows,cols) reorganizes 16 values into 4x4 without changing their row-major order. The visual cell now corresponds to its grid location.

**Line 22:** `plt.imshow(array, cmap='viridis'); plt.colorbar(label='Value')`

imshow maps numerical grid values to the viridis color scale, while colorbar adds a labeled key. Color represents estimated value, not visit frequency.

**Line 23:** `for r in range(rows):`

Loops over row indices 0,1,2,3 so every row of the heatmap can receive its numerical labels.

**Line 24:** `for c in range(cols):`

Within each row, loops over all four columns so all 16 grid cells are labeled exactly once.

**Line 25:** `plt.text(c,r,f'{array[r,c]:.1f}',ha='center',va='center',color='white')`

array[r,c] reads one cell; the f-string formats it to one decimal. text places it at x=c, y=r, aligned horizontally and vertically at the center using white lettering.

**Line 26:** `plt.title(title); plt.show()`

Sets the figure title and displays the completed heatmap. The computation of state values took place before this visualization function was called.

**Line 27:** `def action_values(v, s):`

Defines a helper to calculate all four one-step returns from a state given the candidate value vector v. Knowing step enables planning without sampling.

**Line 28:** `result = []`

Starts an empty Python list to collect one candidate return per action, in action-index order.

**Line 29:** `for a in range(4):`

Iterates over the four possible actions to examine each deterministic successor rather than choosing just one.

**Line 30:** `ns, r, done = step(s,a)`

Calls the known transition function and unpacks next state ns, reward r and terminal flag done for the chosen candidate action.

**Line 31:** `result.append(r + gamma*(0. if done else v[ns]))`

Appends r+gamma*V(ns) to result for nonterminal successors; a terminal successor contributes zero continuation. Example r=-1,V(ns)=6 -> 4.7 at gamma=.95.

**Line 32:** `return np.array(result)`

Converts the list to a length-four NumPy array for dot products, maxima and argmax in the planning algorithms.

**Line 33:** `def evaluate(policy, tol=1e-8):`

Defines iterative policy evaluation. policy is a 16x4 probability matrix; tol=1e-8 is a numerical stopping threshold for maximum value change between sweeps.

**Line 34:** `v = np.zeros(N)`

Allocates a length-N vector of zeros as an arbitrary starting estimate for policy evaluation. Repeated Bellman backups refine it.

**Line 35:** `history = []`

Creates a list to track the largest absolute change in values after each complete sweep, which is useful for checking numerical convergence.

**Line 36:** `for i in range(10000):`

range(10000) permits at most 10,000 complete sweeps, providing a safety bound if the requested convergence tolerance is not met sooner.

**Line 37:** `new = np.zeros(N)`

Creates a separate new vector on each sweep. All backups read the old vector v, making the updates synchronous and leaving terminal value zero.

**Line 38:** `for s in range(goal):`

Loops over states 0 through goal-1=14, deliberately excluding the goal state 15 because its continuation value is zero.

**Line 39:** `new[s] = policy[s] @ action_values(v,s)`

policy[s] and action_values(v,s) are two length-four vectors; @ forms their inner product sum_a pi(a|s)*(r+gamma*V(next)). This is the Bellman expectation backup and averages, rather than maximizes, returns.

**Line 40:** `delta = np.max(np.abs(new-v))`

Subtracts old values from new estimates elementwise, takes absolute magnitude and then the maximum. This infinity-norm difference measures the largest update, regardless of sign.

**Line 41:** `history.append(delta); v = new`

Appends the residual before replacing v with the entire new vector. The next sweep therefore reads a consistent value function.

**Line 42:** `if delta < tol: break`

When maximum change falls below tol, break exits the sweep loop. The value estimates are numerically stable to that tolerance, not exactly computed symbolic numbers.

**Line 43:** `return v, history`

Returns v (the estimated value vector) and history (the sequence of maximum changes) so callers can analyze both values and convergence.

**Line 44:** `def greedy_policy(v):`

Defines a policy-improvement function that turns state values into a greedy deterministic policy by evaluating one-step returns.

**Line 45:** `p = np.zeros((N,4))`

Allocates a 16x4 matrix of zeros, with rows for states and columns for actions. A single action in each row will receive probability one.

**Line 46:** `for s in range(N):`

Iterates over all 16 state IDs. The goal row is populated too for a uniform matrix shape, even though its chosen action is not executed after termination.

**Line 47:** `p[s,np.argmax(action_values(v,s))] = 1.`

Computes four one-step returns and selects their maximum index using argmax. Marks that action with probability 1; other entries remain 0. Ties choose the first highest index.

**Line 48:** `return p`

Returns the 16x4 policy probability matrix, with one probability distribution per state.

**Line 49:** `def display_policy(p):`

Defines a presentation helper to show the most-probable action of each state in a compact grid.

**Line 50:** `labels = arrows[np.argmax(p,axis=1)].astype('<U4')`

argmax(axis=1) returns one maximizing action column per state. Indexes arrows by that vector; astype('<U4') allocates up to four Unicode characters per label so GOAL is not truncated.

**Line 51:** `labels[goal] = 'GOAL'`

Overwrites the last state's display label with GOAL. This distinguishes absorbing terminal state from navigation actions.

**Line 52:** `print(labels.reshape(rows,cols))`

Reshapes the 16 action labels into 4x4 spatial layout and prints it; the plot is not a second training computation.

**Line 53:** `def epsilon_policy(q, eps):`

Defines a function mapping four action-value estimates q and exploration probability eps to an epsilon-soft behavior policy. It distributes the exploitation mass equally if several actions tie.

**Line 54:** `p = np.full(4,eps/4)`

Creates a length-four vector in which each action receives eps/4 exploration probability. With eps=.1, every action begins with .025 probability even if it has a low Q estimate.

**Line 55:** `best = np.flatnonzero(q == q.max())`

Compares every entry of q with its maximum and uses flatnonzero to obtain indices of all maximizing actions. There is at least one greedy action when q has finite entries.

**Line 56:** `p[best] += (1-eps)/len(best)`

Adds the remaining probability 1-eps divided by the number of greedy actions to each maximizing action. For a unique best action and eps=.1, its final probability is .925 and the other three receive .025 each.

**Line 57:** `return p`

Returns the four-element epsilon-soft action probability vector. Exploration plus exploitation probabilities sum to one; this vector is passed directly as the p argument of choice.

**Line 58:** `def episode(policy, generator, start=0, cap=1000):`

Defines a trajectory-sampling function. policy supplies action probabilities, generator supplies randomness, start defaults to state zero, and cap is a defensive upper limit rather than a terminal reward condition.

**Line 59:** `trajectory = []`

Initializes an empty list; every stored element will be a five-field transition (state, action, reward, next state, done). A complete episode must end at the goal.

**Line 60:** `s = start`

Sets the first current state to the supplied start. Random starts are useful in prediction/control experiments because they improve coverage of nonterminal states.

**Line 61:** `for _ in range(cap):`

Loops at most cap times, using underscore because the step counter is not needed in the loop body. If goal is not reached within the cap, the function reports failure explicitly.

**Line 62:** `a = int(generator.choice(4,p=policy[s]))`

Selects one of four actions using the current state's row of the policy matrix as the probability vector p. int converts the selected NumPy scalar to a regular action index.

**Line 63:** `ns, r, done = step(s,a)`

Calls GridWorld step with the sampled action. The function returns next state, immediate reward and whether that next state is terminal.

**Line 64:** `trajectory.append((s,a,r,ns,done))`

Appends the complete transition to trajectory. Storing the old state and selected action is essential when later associating returns with state or state-action visits.

**Line 65:** `s = ns`

Reassigns the current state to the successor. The following iteration samples an action conditional on this new state.

**Line 66:** `if done: return trajectory`

If the transition entered the goal, immediately returns the recorded complete trajectory. The return exits both the loop and the function.

**Line 67:** `raise RuntimeError('Episode exceeded cap; increase cap or exploration.')`

Raises RuntimeError if the for loop ends without reaching the goal. The sampling implementation deliberately rejects the incomplete episode instead of treating the cap as a successful terminal.

**Line 68:** `def returns(trajectory):`

Defines a helper to compute reward-to-go for every transition in an already recorded episode. It works backward so each return uses the previously computed successor return.

**Line 69:** `g = 0.`

Initializes g=0 for time after the last reward. This encodes the convention that no continuation reward is available after terminal.

**Line 70:** `values = []`

Starts a list to record one discounted return for each transition, initially in reverse chronological order.

**Line 71:** `for s,a,r,ns,done in reversed(trajectory):`

reversed traverses trajectory starting with its last transition. Tuple unpacking obtains all five fields, although only the immediate reward r is needed for the return recurrence.

**Line 72:** `g = r + gamma*g`

Computes G_t = r + gamma*G_(t+1). Example with final two rewards -1 then +10: the final return is 10 and the preceding one is -1+.95*10=8.5.

**Line 73:** `values.append(g)`

Appends the newly calculated reward-to-go. Because iteration proceeds backward, the first appended number corresponds to the final transition.

**Line 74:** `return values[::-1]`

The slice [::-1] reverses the list so the returned values align with trajectory[0], trajectory[1], and so on. This alignment is crucial for the later zip operation.

**Line 75:** `def train_control(method, seed, episodes=700, alpha=.15, eps=.1):`

Defines one tabular control function for SARSA and Q-learning. method chooses the Bellman target, seed controls exploration, episodes defaults to 700, alpha=.15 is step size and eps=.1 is behavior-policy exploration.

**Line 76:** `generator=np.random.default_rng(seed)`

Creates an independent pseudorandom stream used to sample epsilon-soft actions throughout the training call.

**Line 77:** `q=np.zeros((N,4))`

Initializes a 16x4 Q table to zero. Q[s,a] will estimate the discounted return associated with action a from state s under the relevant control target.

**Line 78:** `scores=[]`

Starts a list for each episode's undiscounted total reward. Unlike Q, scores is only a training diagnostic and does not determine the target.

**Line 79:** `for i in range(episodes):`

Starts the episode loop. Each episode begins at the chosen start state; Q-values remain from earlier episodes.

**Line 80:** `s=0`

Assigns current state 0 at the start of each training episode. This fixes the start location at the top-left corner of the grid.

**Line 81:** `a=int(generator.choice(4,p=epsilon_policy(q[s],eps)))`

Generates the epsilon-soft probabilities from the current Q row and samples an action from the four choices. This is the behavior action, which may differ from a greedy action due to exploration.

**Line 82:** `total=0.`

Initializes total to floating-point zero before any rewards have occurred in this episode.

**Line 83:** `for t in range(500):`

Loops at most 500 transitions per episode. This is a defensive computational limit; it is not treated as a true goal by the Bellman target. A capped run's total is still recorded.

**Line 84:** `ns,r,done=step(s,a)`

Executes the current action and obtains the next state ns, observed reward r, and done flag. This experience is the basis of the update.

**Line 85:** `na=int(generator.choice(4,p=epsilon_policy(q[ns],eps)))`

Samples the next behavior action from the epsilon-soft distribution of the successor row q[ns]. SARSA will use this specific action in its target; Q-learning uses a maximum instead.

**Line 86:** `if done: target=r`

If done is True, target equals the immediate terminal-entry reward r. Neither algorithm should include values beyond a genuinely terminal state.

**Line 87:** `elif method=='sarsa': target=r+gamma*q[ns,na]`

For nonterminal SARSA transitions, target = r+gamma*Q(ns,na), using the actual behavior action sampled on the previous line. This is on-policy bootstrapping: the target follows the behavior distribution.

**Line 88:** `elif method=='q': target=r+gamma*q[ns].max()`

For a nonterminal Q-learning transition, target = r+gamma*max_a Q(ns,a). Behavior may explore, but the target assumes a greedy future choice, making tabular Q-learning off-policy.

**Line 89:** `else: raise ValueError(method)`

If the method string does not match either algorithm in a nonterminal transition, raises ValueError to avoid silent incorrect training.

**Line 90:** `q[s,a]+=alpha*(target-q[s,a])`

Updates only the chosen Q[s,a] by alpha times its TD error target-Q[s,a]. Example old Q=2,target=5,alpha=.15 -> increment .45 and new estimate 2.45.

**Line 91:** `total+=r`

Adds the immediate reward to total without gamma, recording the actual accumulated episode reward for comparing training curves.

**Line 92:** `s,a=ns,na`

Simultaneously reassigns current state and action to the previously sampled successor pair. Python tuple assignment evaluates the right-hand side before overwriting variables.

**Line 93:** `if done: break`

If the model reports a goal-reaching transition, exits the step loop. The terminal transition's reward has already been included in the Q update and episode total.

**Line 94:** `scores.append(total)`

Appends total once after the step loop ends. The array later contains one recorded return for each training episode, including capped episodes if any.

**Line 95:** `return q,np.array(scores)`

Returns the final 16x4 table and an array of episode rewards. The control algorithms can be compared using identical data structures.

**Line 96:** `def rollout(q):`

Defines a separate greedy evaluation helper. Unlike training, it selects maximizing actions and never modifies Q; the route probes learned behavior from the start.

**Line 97:** `s=0; path=[s]; total=0`

Sets initial state zero, records the initial path entry, and resets the undiscounted total. Evaluation history starts afresh for every call.

**Line 98:** `for _ in range(100):`

Allows up to 100 greedy steps. If the learned policy gets stuck in a loop rather than reaching the goal, this cap prevents endless evaluation.

**Line 99:** `a=int(q[s].argmax())`

argmax obtains the first maximum action index in q[s]. Converting to int makes it usable by the movement list; evaluation here uses deterministic tie-breaking.

**Line 100:** `s,r,done=step(s,a)`

Applies the greedy action and assigns the returned successor into s together with reward and terminal flag. The chosen action came from the learned table, not from a fixed path.

**Line 101:** `path.append(s); total+=r`

Appends the successor to the route and adds the immediate reward to the actual evaluation total. No discounting is applied to this displayed episode return.

**Line 102:** `if done: break`

Stops as soon as the greedy rollout achieves terminal goal, avoiding unnecessary absorbing transitions.

**Line 103:** `print('Path:',path,'Return:',total,'Goal reached:',s==goal)`

Prints the visited path, its total reward, and a Boolean comparison s==goal. The output shows whether the evaluation succeeded before the cap.

**Line 104:** `return s==goal`

Returns the Boolean goal-reaching condition, allowing callers to assert that the learned greedy strategy works in this particular grid.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 2. All nonblank lines are covered.

**Line 1:** `q=np.zeros((N,4))`

Allocates Q(s,a)=0 for all 16x4 pairs as a visible starting table. The subsequent train_control call initializes its own learning table.

**Line 2:** `print(q.shape,q[0])`

Prints the array dimensions and its first row, confirming 16 possible states, four actions, and zero starting values.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `q,scores=train_control('q',42)`

Invokes tabular Q-learning using method 'q' and seed 42; training uses the maximum bootstrap target and the same epsilon-soft behavior machinery as SARSA.

**Line 2:** `print('Last 100 training return:',scores[-100:].mean())`

Computes the recent 100-episode mean of exploratory training scores. Comparison requires the same reward definition and episode horizon.

**Line 3:** `plt.plot(scores); plt.xlabel('Episode'); plt.ylabel('Return'); plt.show()`

Plots training returns over 700 default episodes and labels the axes. The variation reflects the behavior policy, not a deterministic test trajectory.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 5. All nonblank lines are covered.

**Line 1:** `display_policy(np.array([epsilon_policy(row,0) for row in q]))`

Constructs a greedy policy matrix with epsilon=0 from each Q row and prints its most-probable action per state. Ties can allow several equally valued actions.

**Line 2:** `assert rollout(q)`

Calls the greedy rollout and raises AssertionError if the agent fails to reach the goal in that test. This is a functional check, not a proof of optimality from every state.

**Line 3:** `show_values(q.max(axis=1),'Q-learning maximum action value')`

Reduces the Q-table across action axis 1 to obtain 16 maximal state-action estimates, then plots those values on the grid.

**Line 4:** `qs,ss=train_control('sarsa',42)`

Trains SARSA from an independent call with the same seed and default hyperparameters. Different learned policies consume experiences differently, so the comparison is matched-setting rather than identical trajectories.

**Line 5:** `print('SARSA vs Q last 100:',ss[-100:].mean(),scores[-100:].mean())`

Prints the recent 100-episode means for SARSA and Q-learning. It is an empirical comparison in this toy grid, not evidence that one method always outperforms the other.

### Numerical dry run and interpretation

If Q(s,a)=2, reward=-1 and successor row=[4,6,3,2], Q-learning uses max=6: target=-1+.95*6=4.7, error=2.7, alpha=.15 produces Q_new=2.405. If exploratory next action had value 4, SARSA's target would be 2.8.

Q-learning behavior explores but its target is greedy. A successful route from state zero does not alone prove optimality from all states.

## Experiment 12: Actor-Critic for CartPole

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 77. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `class CartPole:`

Declares a Python class that represents a small CartPole-style environment with internal state and methods. It uses NumPy and hand-coded Euler dynamics rather than installing official Gymnasium.

**Line 5:** `def __init__(self, seed):`

Defines the constructor, automatically invoked by CartPole(seed). self is the newly created object; seed supplies reproducible randomness for its resets.

**Line 6:** `self.rng = np.random.default_rng(seed)`

Stores a separate random generator on this instance using self.rng. Multiple environment objects can reset independently instead of sharing mutable global random state.

**Line 7:** `def reset(self):`

Defines reset as an instance method, which begins a new episode. Each call reinitializes the physical observations and elapsed-step counter.

**Line 8:** `self.state = self.rng.uniform(-.05,.05,4)`

uniform(-.05,.05,4) samples four initial values independently in the specified range: cart position x, cart velocity xd, pole angle theta (radians), and angular velocity td. Small perturbations create nonidentical starts.

**Line 9:** `self.t = 0`

Sets the step counter self.t to zero. Future calls to step will increment it so time-limit truncation can be detected.

**Line 10:** `return self.state.copy()`

Returns a copy of internal state. copy ensures external code can modify its observation array without mutating the simulator's stored state by reference.

**Line 11:** `def step(self, action):`

Defines step(self,action), taking a selected discrete action and advancing the simulator by one fixed integration interval.

**Line 12:** `x, xd, theta, td = self.state`

Unpacks the four-element current state array into x (m), xd (m/s), theta (rad), and td (rad/s). These values are used together to evaluate the physical equations.

**Line 13:** `force = 10. if action == 1 else -10.`

Uses a conditional expression to apply +10 N force for action 1, otherwise -10 N. For this environment the intended choices are exactly 0 (left) and 1 (right).

**Line 14:** `m, M, l, g, dt = .1, 1., .5, 9.8, .02`

Sets pole mass m=.1 kg, cart mass M=1 kg, pole half-length l=.5 m, gravity g=9.8 m/s^2, and time step dt=.02 s. These are fixed simulator parameters, not trainable neural-network values.

**Line 15:** `st, ct = np.sin(theta), np.cos(theta)`

Computes sin(theta) and cos(theta), then stores the results in st and ct. The trigonometric components project the pole's effects onto the cart's horizontal direction and gravity.

**Line 16:** `temp = (force+m*l*td**2*st)/(M+m)`

Computes an intermediate acceleration (force plus the pole's centrifugal contribution divided by total mass M+m). td**2 squares angular velocity; this quantity is used to solve coupled angular and horizontal dynamics.

**Line 17:** `ta = (g*st-ct*temp)/(l*(4/3-m*ct**2/(M+m)))`

Calculates pole angular acceleration ta using the gravity component, horizontal-force coupling and denominator containing pole length and inertia factor 4/3. It is a model equation, not an RL learning update.

**Line 18:** `xa = temp-m*l*ta*ct/(M+m)`

Computes horizontal cart acceleration xa by correcting temp for the pole's coupled angular acceleration term. Thus moving the cart and rotating the pole influence one another.

**Line 19:** `self.state = np.array([x+dt*xd,xd+dt*xa,theta+dt*td,td+dt*ta])`

Constructs the next observation using explicit Euler integration: position += dt*velocity, velocity += dt*acceleration, angle += dt*angular velocity, and angular velocity += dt*angular acceleration. All four expressions use the old state.

**Line 20:** `self.t += 1`

Increments the integer elapsed-step counter by one after applying the numerical transition.

**Line 21:** `terminated = bool(abs(self.state[0])>2.4 or abs(self.state[2])>np.deg2rad(12))`

Checks whether absolute cart position exceeds 2.4 m OR absolute pole angle exceeds 12 degrees (converted into radians by deg2rad). bool converts the result to an ordinary Boolean indicating physical failure.

**Line 22:** `truncated = self.t >= 500`

Sets truncated True once 500 steps have elapsed. Unlike physical termination, this is an externally imposed time limit; an episode can also fail before reaching it.

**Line 23:** `return self.state.copy(), 1., terminated, truncated`

Returns copy of next state, immediate reward +1.0, terminated flag and truncated flag. Episode return therefore equals the number of successful/interacted steps including the last transition.

**Line 24:** `def features(s):`

Defines a feature transformation for the policy. It takes a four-element raw observation and returns a scaled feature vector used in the affine action model.

**Line 25:** `return np.r_[s/np.array([2.4,2.,.20944,2.]),1.]`

Divides the four observations elementwise by scales [2.4,2,.20944,2], then concatenates 1 using np.r_. The fifth constant feature is the bias term, so the actor input shape is (5,).

**Line 26:** `def probs(w, x):`

Defines the softmax policy helper given weight matrix w and feature vector x. It outputs probabilities for two discrete actions from a single affine layer.

**Line 27:** `logits = x @ w`

Computes vector-matrix product x@w: shape (5,) times (5,2) produces two logits. Every column includes four state weights and one bias weight for one action.

**Line 28:** `e = np.exp(logits-logits.max())`

Subtracts the largest logit from both values before applying exp. The largest exponent becomes 1, reducing overflow risk without altering their normalized softmax ratio.

**Line 29:** `return e/e.sum()`

Divides the two exponentials by their scalar sum, returning a length-two probability vector. This makes the action choices stochastic even when one action has a larger logit.

**Line 30:** `def grad_log(p,a,x):`

Defines the exact derivative of log pi(a|s) with respect to the 5x2 actor weight matrix. p is the action distribution, a the chosen action, x the feature vector.

**Line 31:** `onehot = np.eye(2)[a]`

np.eye(2) creates a 2x2 identity; selecting row a produces [1,0] for action 0 or [0,1] for action 1. This indicates which probability's log is differentiated.

**Line 32:** `return np.outer(x,onehot-p)`

Forms an outer product x*(onehot-p), giving a 5x2 gradient. For p=[.5,.5], a=1 and x=[0,0,0,0,1], only the bias row is [-.5,.5], increasing action 1's relative logit under positive ascent.

**Line 33:** `def test(w, seed=2000, n=30):`

Defines an independent evaluation function taking policy weights. By default it uses separate seed 2000 and 30 episodes; it performs no gradient or critic updates.

**Line 34:** `env = CartPole(seed)`

Instantiates a new CartPole object with the specified evaluation seed, keeping evaluation resets separate from training resets.

**Line 35:** `random = np.random.default_rng(seed+1)`

Creates a reproducible action-sampling generator with seed+1. This is separate from the environment's own randomness and from the training action generator.

**Line 36:** `scores = []`

Creates a list of complete evaluation rewards, one per episode. Since reward is one per step, these scores are also observed episode lengths.

**Line 37:** `for _ in range(n):`

Repeats evaluation n times (30 by default), using underscore because the episode number is not required in the subsequent computations.

**Line 38:** `s = env.reset(); score = 0`

Calls env.reset to obtain a fresh observation, and sets score=0. The policy weights remain unchanged during all evaluation episodes.

**Line 39:** `while True:`

Starts a loop without a fixed iteration count. The simulator reports physical termination or the time cap, and the break statement below ends the current episode.

**Line 40:** `p = probs(w,features(s))`

Transforms the current observation into five features and applies softmax probabilities using the supplied actor weights. Evaluation uses the same stochastic policy form as training.

**Line 41:** `a = int(random.choice(2,p=p))`

Samples action 0 or 1 according to p using the evaluation random stream. This measures the learned stochastic policy rather than replacing it with deterministic argmax.

**Line 42:** `s,r,term,trunc = env.step(a)`

Advances simulator, overwriting s with the returned successor and unpacking reward and two stop flags. No parameter update is carried out in evaluation.

**Line 43:** `score += r`

Adds reward r to the episode score. Every step contributes one, so score measures how long the pole remains in play under the time limit.

**Line 44:** `if term or trunc: break`

Uses or to test either physical failure or time-limit truncation. A True condition exits the evaluation loop after including the latest reward.

**Line 45:** `scores.append(score)`

Appends the completed episode's score after the while loop, preserving one sample per reset.

**Line 46:** `return np.array(scores)`

Returns the list as a NumPy array so callers can calculate mean, standard deviation, maximum and boxplots.

**Line 47:** `def plot_scores(scores):`

Defines a convenience function for training curves. scores is the sequence of complete episode rewards from the learning routine.

**Line 48:** `window=25`

Chooses a moving-average window of 25 episodes. Smoothing reduces visual noise but can hide rapid changes; the raw scores are also plotted.

**Line 49:** `plt.plot(scores,alpha=.25,label='Training return')`

Plots every observed training return; alpha=.25 makes this raw curve semi-transparent so the smoothed trend remains visible. The label identifies it in the legend.

**Line 50:** `plt.plot(np.arange(window-1,len(scores)),np.convolve(scores,np.ones(window)/window,'valid'),label='25-episode mean')`

np.ones(window)/window creates 25 equal weights; convolve(...,'valid') computes only complete moving averages. arange(window-1,len(scores)) aligns each average with the index of the final episode in its window.

**Line 51:** `plt.xlabel('Episode'); plt.ylabel('Return (steps)'); plt.legend(); plt.show()`

Adds episode and return-in-steps axis labels, displays the line legend and renders the training figure.

**Line 52:** `def critic_features(s):`

Defines a separate nonlinear feature transformation for the critic, whose values may vary symmetrically with distance or pole deviation. It is not a deeper actor network.

**Line 53:** `x=features(s)[:4]`

features(s) first produces five actor features; [:4] retains only the four scaled observations, removing the actor's bias before building new critic features.

**Line 54:** `return np.r_[x,x*x,x[2]*x[3],x[0]*x[1],1.]`

Concatenates four linear features, four squared features, two interaction terms (angle*angular velocity and position*velocity), plus a constant one. Dimension is 4+4+2+1=11.

**Line 55:** `def actor_critic(seed=42, episodes=600):`

Defines the Actor-Critic training routine with default seed 42 and 600 episodes. It learns actor policy weights and critic value approximation together from one-step errors.

**Line 56:** `generator=np.random.default_rng(seed)`

Creates a generator used to sample actions from the actor, seeded independently of the environment reset generator.

**Line 57:** `env=CartPole(seed+1)`

Creates the training simulator with seed+1, separating initial state randomness from the actor's sampling randomness. Both are deterministic given the training seed.

**Line 58:** `w=np.zeros((5,2))`

Allocates a 5x2 zero actor weight matrix; each action logit starts at zero, so softmax yields [.5,.5] at every observation.

**Line 59:** `critic=np.zeros(11)`

Initializes an 11-element critic parameter vector to zero, matching the critic_features dimension. Its dot product with the feature vector approximates the scaled state value.

**Line 60:** `scores=[]`

Starts an empty list for episode totals; its values later show the actor's training performance rather than direct critic loss.

**Line 61:** `gamma=.99; actor_lr=.03; critic_lr=.03`

Sets discount factor .99, actor step size .03 and critic step size .03. These affect future-return weighting and update magnitudes; here they are illustrative selected settings, not generally optimal.

**Line 62:** `for ep in range(episodes):`

Repeats training for each of the 600 default episodes. The actor and critic weights persist from one episode to the next.

**Line 63:** `s=env.reset(); total=0.; importance=1.`

Resets environment and reward accumulator; importance=1 is the initial gamma^0 weighting for the episodic discounted policy-gradient objective. It is not an off-policy importance-sampling ratio.

**Line 64:** `while True:`

Starts a loop without a fixed iteration count. The simulator reports physical termination or the time cap, and the break statement below ends the current episode.

**Line 65:** `x=features(s); p=probs(w,x)`

Computes the 5-dimensional actor feature vector x and passes it with current weights w to obtain two probabilities p. These are the action-selection distribution at the present state.

**Line 66:** `a=int(generator.choice(2,p=p))`

Samples one of actions 0 and 1 according to the actor distribution rather than always selecting the larger probability, allowing exploration.

**Line 67:** `ns,r,term,trunc=env.step(a)`

Executes the sampled action in the simulator and records successor observation, observed reward, physical terminal flag and time-limit truncation flag.

**Line 68:** `y=critic_features(s); ny=critic_features(ns)`

Computes 11-dimensional critic features for both current and successor states. Dotting either with critic gives its predicted scaled value.

**Line 69:** `target=r/10+gamma*(0. if (term or trunc) else ny@critic)`

Computes target=r/10+gamma*V(next) when continuing, with no continuation if either terminal or truncated. Scaling r by 0.1 stabilizes step magnitudes; treating the time cap as the episodic endpoint is a modeling choice.

**Line 70:** `delta=target-y@critic`

Subtracts current scaled prediction y@critic from the one-step target. A positive delta means the transition delivered more than predicted; negative means less. This approximates an advantage under the learned critic.

**Line 71:** `critic+=critic_lr*delta*y`

Critic semi-gradient update: critic <- critic+critic_lr*delta*y. y has length 11; larger features receive proportionally larger changes, aiming to reduce the one-step prediction error.

**Line 72:** `w+=actor_lr*importance*delta*grad_log(p,a,x)`

Actor ascent update: add actor_lr * gamma^t * delta * grad_log(p,a,x) to w, a 5x2 matrix. Positive TD error reinforces the sampled action relative to alternatives; negative error discourages it.

**Line 73:** `importance*=gamma`

Multiplies the episodic discount-weight accumulator by gamma, producing gamma^(t+1) for the next actor update. This gives later actions lower weight in the start-state discounted objective.

**Line 74:** `total+=r; s=ns`

Adds the original unscaled immediate reward to the reported episode total and advances s to ns. Scaling was used in critic targets, not in the printed reward.

**Line 75:** `if term or trunc: break`

Stops this training episode when the environment terminates or the time cap is reached. The final transition has already been used for learning.

**Line 76:** `scores.append(total)`

Records the total once per training episode. These scores can be visualized with plot_scores.

**Line 77:** `return w,critic,np.array(scores)`

Returns actor weights (5,2), critic weights (11,), and training return history. The actor is sufficient for later policy evaluation; critic is included for teaching inspection.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 5. All nonblank lines are covered.

**Line 1:** `env=CartPole(41); s=env.reset()`

Creates an example training-style CartPole instance with seed 41 and obtains a four-element initial observation using reset. This illustrates setup separately from the training function.

**Line 2:** `w0=np.zeros((5,2))`

Allocates initial zero weights with five features and two action columns. This supplies a simple uniform-policy evaluation baseline.

**Line 3:** `print('Observation:',s.round(3),'Action probabilities:',probs(w0,features(s)))`

Prints the initial observation rounded to three decimals and computes its policy probabilities. With w0 all zeros, both logits equal zero and probabilities are [0.5,0.5].

**Line 4:** `baseline=test(w0)`

Calls independent evaluation on the untrained w0. baseline contains 30 episode returns under the uniform random action policy with test seeds.

**Line 5:** `print('Untrained mean:',baseline.mean())`

Prints the arithmetic mean of those baseline lengths, a reference for comparison against the learned policy.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `w,critic,scores=actor_critic()`

Calls actor_critic with its default training settings and unpacks actor weights, critic weights and complete learning-curve data. Both models were updated online on each transition.

**Line 2:** `print('Actor shape:',w.shape,'Critic shape:',critic.shape)`

Prints the shape of the actor matrix and critic vector. Expected shapes are (5,2) and (11,), verifying that both approximators exist and match their feature representations.

**Line 3:** `plot_scores(scores)`

Draws the raw and 25-episode moving-average training scores using plot_scores. Improvement may be noisy; smooth curves should not be mistaken for individual trial results.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 4. All nonblank lines are covered.

**Line 1:** `result=test(w)`

Calls test on the learned w using a fresh evaluation environment and the default evaluation seed. The trained actor is now frozen; no training rewards or updates carry into the test.

**Line 2:** `print('Trained mean:',result.mean(),'Std:',result.std(),'Max:',result.max())`

Calculates and prints the arithmetic mean of test returns, population standard deviation (NumPy default ddof=0), and maximum among the 30 measured episodes. These describe central performance and variability.

**Line 3:** `print('Change from untrained:',result.mean()-baseline.mean())`

Subtracts baseline.mean() from result.mean() using the same evaluation setup. A positive change is an observed improvement, not a guarantee across seeds or tasks.

**Line 4:** `plt.boxplot([baseline,result],labels=['Untrained','Trained']); plt.ylabel('Episode return'); plt.show()`

Draws comparative boxplots of baseline and learned test returns with category labels. The boxes summarize medians and quartiles; visual spread indicates variability, and the plot does not report confidence intervals.

### Numerical dry run and interpretation

Actor input x has 5 values; w has 5x2 weights, so logits shape is 2. At w=0 both probabilities=.5. If action 1 is sampled, gradient is outer(x,[-.5,.5]). For critic current estimate .05, reward=1, next estimate .2, gamma=.99, delta=.1+.99*.2-.05=.248.

The critic uses scaled reward and 11 features; actor uses a 5x2 matrix. The custom simulator is an educational implementation. Reported improvement is seed-dependent; selected settings were chosen from exploratory tuning.

## Experiment 13: REINFORCE Policy Optimization

### Common setup — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 77. All nonblank lines are covered.

**Line 1:** `import numpy as np`

Loads the NumPy library and binds the short name np to it. Arrays will represent Q-values, probabilities and counters; vector operations allow calculations across all actions at once.

**Line 2:** `import matplotlib.pyplot as plt`

Imports Matplotlib's plotting interface as plt. Later calls use this alias to draw reward curves, heatmaps and comparisons; no training behavior changes when a figure is drawn.

**Line 3:** `rng = np.random.default_rng(42)`

Creates a pseudorandom number generator using the integer seed 42. Reusing the same seed and library version makes a simulation repeatable; it does not mean that all generated numbers are identical.

**Line 4:** `class CartPole:`

Declares a Python class that represents a small CartPole-style environment with internal state and methods. It uses NumPy and hand-coded Euler dynamics rather than installing official Gymnasium.

**Line 5:** `def __init__(self, seed):`

Defines the constructor, automatically invoked by CartPole(seed). self is the newly created object; seed supplies reproducible randomness for its resets.

**Line 6:** `self.rng = np.random.default_rng(seed)`

Stores a separate random generator on this instance using self.rng. Multiple environment objects can reset independently instead of sharing mutable global random state.

**Line 7:** `def reset(self):`

Defines reset as an instance method, which begins a new episode. Each call reinitializes the physical observations and elapsed-step counter.

**Line 8:** `self.state = self.rng.uniform(-.05,.05,4)`

uniform(-.05,.05,4) samples four initial values independently in the specified range: cart position x, cart velocity xd, pole angle theta (radians), and angular velocity td. Small perturbations create nonidentical starts.

**Line 9:** `self.t = 0`

Sets the step counter self.t to zero. Future calls to step will increment it so time-limit truncation can be detected.

**Line 10:** `return self.state.copy()`

Returns a copy of internal state. copy ensures external code can modify its observation array without mutating the simulator's stored state by reference.

**Line 11:** `def step(self, action):`

Defines step(self,action), taking a selected discrete action and advancing the simulator by one fixed integration interval.

**Line 12:** `x, xd, theta, td = self.state`

Unpacks the four-element current state array into x (m), xd (m/s), theta (rad), and td (rad/s). These values are used together to evaluate the physical equations.

**Line 13:** `force = 10. if action == 1 else -10.`

Uses a conditional expression to apply +10 N force for action 1, otherwise -10 N. For this environment the intended choices are exactly 0 (left) and 1 (right).

**Line 14:** `m, M, l, g, dt = .1, 1., .5, 9.8, .02`

Sets pole mass m=.1 kg, cart mass M=1 kg, pole half-length l=.5 m, gravity g=9.8 m/s^2, and time step dt=.02 s. These are fixed simulator parameters, not trainable neural-network values.

**Line 15:** `st, ct = np.sin(theta), np.cos(theta)`

Computes sin(theta) and cos(theta), then stores the results in st and ct. The trigonometric components project the pole's effects onto the cart's horizontal direction and gravity.

**Line 16:** `temp = (force+m*l*td**2*st)/(M+m)`

Computes an intermediate acceleration (force plus the pole's centrifugal contribution divided by total mass M+m). td**2 squares angular velocity; this quantity is used to solve coupled angular and horizontal dynamics.

**Line 17:** `ta = (g*st-ct*temp)/(l*(4/3-m*ct**2/(M+m)))`

Calculates pole angular acceleration ta using the gravity component, horizontal-force coupling and denominator containing pole length and inertia factor 4/3. It is a model equation, not an RL learning update.

**Line 18:** `xa = temp-m*l*ta*ct/(M+m)`

Computes horizontal cart acceleration xa by correcting temp for the pole's coupled angular acceleration term. Thus moving the cart and rotating the pole influence one another.

**Line 19:** `self.state = np.array([x+dt*xd,xd+dt*xa,theta+dt*td,td+dt*ta])`

Constructs the next observation using explicit Euler integration: position += dt*velocity, velocity += dt*acceleration, angle += dt*angular velocity, and angular velocity += dt*angular acceleration. All four expressions use the old state.

**Line 20:** `self.t += 1`

Increments the integer elapsed-step counter by one after applying the numerical transition.

**Line 21:** `terminated = bool(abs(self.state[0])>2.4 or abs(self.state[2])>np.deg2rad(12))`

Checks whether absolute cart position exceeds 2.4 m OR absolute pole angle exceeds 12 degrees (converted into radians by deg2rad). bool converts the result to an ordinary Boolean indicating physical failure.

**Line 22:** `truncated = self.t >= 500`

Sets truncated True once 500 steps have elapsed. Unlike physical termination, this is an externally imposed time limit; an episode can also fail before reaching it.

**Line 23:** `return self.state.copy(), 1., terminated, truncated`

Returns copy of next state, immediate reward +1.0, terminated flag and truncated flag. Episode return therefore equals the number of successful/interacted steps including the last transition.

**Line 24:** `def features(s):`

Defines a feature transformation for the policy. It takes a four-element raw observation and returns a scaled feature vector used in the affine action model.

**Line 25:** `return np.r_[s/np.array([2.4,2.,.20944,2.]),1.]`

Divides the four observations elementwise by scales [2.4,2,.20944,2], then concatenates 1 using np.r_. The fifth constant feature is the bias term, so the actor input shape is (5,).

**Line 26:** `def probs(w, x):`

Defines the softmax policy helper given weight matrix w and feature vector x. It outputs probabilities for two discrete actions from a single affine layer.

**Line 27:** `logits = x @ w`

Computes vector-matrix product x@w: shape (5,) times (5,2) produces two logits. Every column includes four state weights and one bias weight for one action.

**Line 28:** `e = np.exp(logits-logits.max())`

Subtracts the largest logit from both values before applying exp. The largest exponent becomes 1, reducing overflow risk without altering their normalized softmax ratio.

**Line 29:** `return e/e.sum()`

Divides the two exponentials by their scalar sum, returning a length-two probability vector. This makes the action choices stochastic even when one action has a larger logit.

**Line 30:** `def grad_log(p,a,x):`

Defines the exact derivative of log pi(a|s) with respect to the 5x2 actor weight matrix. p is the action distribution, a the chosen action, x the feature vector.

**Line 31:** `onehot = np.eye(2)[a]`

np.eye(2) creates a 2x2 identity; selecting row a produces [1,0] for action 0 or [0,1] for action 1. This indicates which probability's log is differentiated.

**Line 32:** `return np.outer(x,onehot-p)`

Forms an outer product x*(onehot-p), giving a 5x2 gradient. For p=[.5,.5], a=1 and x=[0,0,0,0,1], only the bias row is [-.5,.5], increasing action 1's relative logit under positive ascent.

**Line 33:** `def test(w, seed=2000, n=30):`

Defines an independent evaluation function taking policy weights. By default it uses separate seed 2000 and 30 episodes; it performs no gradient or critic updates.

**Line 34:** `env = CartPole(seed)`

Instantiates a new CartPole object with the specified evaluation seed, keeping evaluation resets separate from training resets.

**Line 35:** `random = np.random.default_rng(seed+1)`

Creates a reproducible action-sampling generator with seed+1. This is separate from the environment's own randomness and from the training action generator.

**Line 36:** `scores = []`

Creates a list of complete evaluation rewards, one per episode. Since reward is one per step, these scores are also observed episode lengths.

**Line 37:** `for _ in range(n):`

Repeats evaluation n times (30 by default), using underscore because the episode number is not required in the subsequent computations.

**Line 38:** `s = env.reset(); score = 0`

Calls env.reset to obtain a fresh observation, and sets score=0. The policy weights remain unchanged during all evaluation episodes.

**Line 39:** `while True:`

Starts a loop without a fixed iteration count. The simulator reports physical termination or the time cap, and the break statement below ends the current episode.

**Line 40:** `p = probs(w,features(s))`

Transforms the current observation into five features and applies softmax probabilities using the supplied actor weights. Evaluation uses the same stochastic policy form as training.

**Line 41:** `a = int(random.choice(2,p=p))`

Samples action 0 or 1 according to p using the evaluation random stream. This measures the learned stochastic policy rather than replacing it with deterministic argmax.

**Line 42:** `s,r,term,trunc = env.step(a)`

Advances simulator, overwriting s with the returned successor and unpacking reward and two stop flags. No parameter update is carried out in evaluation.

**Line 43:** `score += r`

Adds reward r to the episode score. Every step contributes one, so score measures how long the pole remains in play under the time limit.

**Line 44:** `if term or trunc: break`

Uses or to test either physical failure or time-limit truncation. A True condition exits the evaluation loop after including the latest reward.

**Line 45:** `scores.append(score)`

Appends the completed episode's score after the while loop, preserving one sample per reset.

**Line 46:** `return np.array(scores)`

Returns the list as a NumPy array so callers can calculate mean, standard deviation, maximum and boxplots.

**Line 47:** `def plot_scores(scores):`

Defines a convenience function for training curves. scores is the sequence of complete episode rewards from the learning routine.

**Line 48:** `window=25`

Chooses a moving-average window of 25 episodes. Smoothing reduces visual noise but can hide rapid changes; the raw scores are also plotted.

**Line 49:** `plt.plot(scores,alpha=.25,label='Training return')`

Plots every observed training return; alpha=.25 makes this raw curve semi-transparent so the smoothed trend remains visible. The label identifies it in the legend.

**Line 50:** `plt.plot(np.arange(window-1,len(scores)),np.convolve(scores,np.ones(window)/window,'valid'),label='25-episode mean')`

np.ones(window)/window creates 25 equal weights; convolve(...,'valid') computes only complete moving averages. arange(window-1,len(scores)) aligns each average with the index of the final episode in its window.

**Line 51:** `plt.xlabel('Episode'); plt.ylabel('Return (steps)'); plt.legend(); plt.show()`

Adds episode and return-in-steps axis labels, displays the line legend and renders the training figure.

**Line 52:** `def reinforce(seed=42, episodes=500):`

Defines the REINFORCE training routine with default seed 42 and 500 episodes. Unlike Actor-Critic, it estimates a policy gradient using complete sampled returns and has no learned critic.

**Line 53:** `generator=np.random.default_rng(seed)`

Creates a pseudorandom generator for action choices under the policy. It remains independent of the environment-reset generator.

**Line 54:** `env=CartPole(seed+1)`

Instantiates the training simulator with seed+1, giving a separate deterministic sequence of initial observations.

**Line 55:** `w=np.zeros((5,2))`

Initializes a 5x2 actor weight matrix to zeros. The resulting logit vector is [0,0] and softmax initially selects each action with probability .5.

**Line 56:** `gamma=.99; lr=.002`

Sets gamma=.99 for discounting and lr=.002 for the policy-gradient step size. The smaller learning rate helps manage the magnitude of the sum of many transition gradients.

**Line 57:** `scores=[]`

Initializes a list of total undiscounted rewards, later used for training diagnostics and smoothing.

**Line 58:** `for ep in range(episodes):`

Repeats episode collection and one aggregate policy update for each of the 500 default episodes. This is episodic Monte Carlo policy-gradient training.

**Line 59:** `s=env.reset(); history=[]`

Resets simulator to obtain a new observation and clears history. The history will contain a pair of score-function gradient and observed reward for every transition.

**Line 60:** `while True:`

Starts a loop without a fixed iteration count. The simulator reports physical termination or the time cap, and the break statement below ends the current episode.

**Line 61:** `x=features(s); p=probs(w,x)`

Computes scaled actor features and action probabilities for the present observation using the current fixed-within-episode actor weights.

**Line 62:** `a=int(generator.choice(2,p=p))`

Selects action 0 or 1 stochastically from the two probabilities p. Sampling behavior matches the policy whose log probability is differentiated.

**Line 63:** `ns,r,term,trunc=env.step(a)`

Performs this action in the environment, obtaining next observation, reward, termination and truncation indicators.

**Line 64:** `history.append((grad_log(p,a,x),r))`

Calculates the 5x2 gradient of log probability assigned to the chosen action and stores it with r. Storing the gradient at action time is valid because w is not updated until after the episode.

**Line 65:** `s=ns`

Advances the state variable to the successor for the next transition, keeping previously stored gradient and reward pairs unchanged.

**Line 66:** `if term or trunc: break`

Breaks the interaction loop at physical failure or the 500-step cap. Only after episode completion will the stored rewards be used to calculate reward-to-go.

**Line 67:** `g=0.; ret=[]`

Initializes g=0.0 after terminal and an empty ret list for per-time-step discounted returns. The next loop will process history backward.

**Line 68:** `for grad,r in reversed(history):`

Iterates through stored (grad,r) pairs in reverse temporal order. The reward sequence is traversed from the final transition to the first to calculate return recursively.

**Line 69:** `g=r+gamma*g`

Updates reward-to-go using G_t=r+gamma*G_(t+1). For two final rewards of 1 and 1 at gamma=.99, the final G is 1 and the preceding G is 1.99.

**Line 70:** `ret.append(g)`

Appends the computed G to ret in reverse chronological order, one number per stored state-action gradient.

**Line 71:** `ret=ret[::-1]`

Reverses ret with the slice [::-1] so its order matches the original history. Without this reversal each gradient would be weighted by the wrong time-step return.

**Line 72:** `gradient=np.zeros_like(w)`

np.zeros_like(w) constructs a fresh 5x2 array of zeros with the actor's shape and numeric type. It accumulates the estimated policy gradient across the episode before updating weights.

**Line 73:** `for t,((grad,r),g) in enumerate(zip(history,ret)):`

zip pairs each (grad,r) with its corresponding return g; enumerate also produces time index t. Nested tuple unpacking retrieves each value in its matching order.

**Line 74:** `gradient+=gamma**t*g*grad`

Adds gamma**t * G_t * grad log pi(A_t|S_t) to the gradient accumulator. This is the discounted episodic score-function estimator; there is no learned baseline here, so sample variability can be substantial.

**Line 75:** `w+=lr*gradient`

Performs gradient ascent by adding lr times the accumulated 5x2 gradient to w after the entire episode. The positive sign seeks to increase expected discounted return rather than minimize a loss.

**Line 76:** `scores.append(sum(r for grad,r in history))`

Sums the immediate reward from every stored history pair and appends it to scores. This is the observed undiscounted episode length, not the discounted objective used for learning.

**Line 77:** `return w,np.array(scores)`

Returns the final actor matrix and NumPy array of training rewards. There is no critic object to return in this REINFORCE implementation.

### Program 1 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 4. All nonblank lines are covered.

**Line 1:** `env=CartPole(41); s=env.reset()`

Constructs a demonstration environment with seed 41 and resets it to a four-dimensional observation. This initializes the example outside the training helper.

**Line 2:** `w0=np.zeros((5,2))`

Allocates zero weights for the five features including bias and the two possible actions. They implement the initial uniform actor.

**Line 3:** `print('Policy probabilities:',probs(w0,features(s)))`

Applies features and probs to the example observation, printing the initial distribution. For zero weights both probabilities equal .5.

**Line 4:** `baseline=test(w0); print('Untrained mean:',baseline.mean())`

Evaluates the untrained actor using test(w0), then prints the mean of its 30 evaluation scores. This supplies the random-policy reference for the later learned model.

### Program 2 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 3. All nonblank lines are covered.

**Line 1:** `w,scores=reinforce()`

Calls reinforce with defaults and unpacks final policy weights and all training scores. The code computes one Monte Carlo policy-gradient step after every completed episode.

**Line 2:** `print('Last 50 training average:',scores[-50:].mean())`

Takes the last 50 training returns via [-50:] and prints their mean as a recent training-performance statistic. It is not the separate test mean.

**Line 3:** `plot_scores(scores)`

Plots the raw training return series and 25-episode moving average. Curves reveal changes in episode length, with stochastic variability expected.

### Program 3 — line-by-line explanation

Line numbers refer to this exact code cell, from 1 to 4. All nonblank lines are covered.

**Line 1:** `result=test(w)`

Evaluates the learned actor without further updates on independent resets using test(w). The result array contains 30 observed episode totals.

**Line 2:** `print('Trained mean:',result.mean(),'Std:',result.std(),'Max:',result.max())`

Prints the mean, NumPy population standard deviation and maximum of those evaluation returns. Their spread and central tendency quantify this specific run rather than all possible training seeds.

**Line 3:** `print('Change from untrained:',result.mean()-baseline.mean())`

Subtracts untrained mean score from trained mean score. This contrast describes measured improvement or degradation with the chosen simulation and evaluation settings only.

**Line 4:** `plt.boxplot([baseline,result],labels=['Untrained','Trained']); plt.ylabel('Episode return'); plt.show()`

Draws comparative boxplots of baseline and learned test returns with category labels. The boxes summarize medians and quartiles; visual spread indicates variability, and the plot does not report confidence intervals.

### Numerical dry run and interpretation

For rewards [1,1,1] at gamma=.99, returns are G2=1,G1=1.99,G0=2.9701. If only a bias feature were nonzero and action 1 selected with p=[.5,.5], that step's score-function gradient bias row is [-.5,.5]. Multiply each score gradient by gamma^t*G_t, sum, and take one ascent step.

REINFORCE waits until the episode ends, has no critic or learned baseline, and can have high-variance gradient estimates. Compare separately evaluated returns, not only training curves.

## References
- Sutton & Barto (2018), Reinforcement Learning: An Introduction, 2nd ed., Chapters 2-6, 12-13: http://incompleteideas.net/book/the-book-2nd.html
- NumPy random Generator documentation: https://numpy.org/doc/stable/reference/random/generator.html
- NumPy array and numeric API: https://numpy.org/doc/stable/reference/
- Matplotlib pyplot API: https://matplotlib.org/stable/api/pyplot_summary.html
- Gymnasium CartPole specification (comparison only, custom NumPy environment used here): https://gymnasium.farama.org/environments/classic_control/cart_pole/
