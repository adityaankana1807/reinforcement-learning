# Reinforcement Learning – 24GMI3303

Original, simulation-only Colab companion: 13 notebooks, 39 workbook-aligned programs and 130 preparatory/viva questions with answers.

## Detailed explanations (expanded edition)

All 13 notebooks now include a numbered explanation for every nonblank Python source line, covering 1000 line occurrences across the setup and 39 programs. Code and stored outputs are unchanged. Numerical dry runs follow each experiment. Read [the standalone code walkthrough](Line_by_Line_Explanations.md) or the complete [teaching notes](Teaching_Notes.md).

## How to run

1. Download a notebook from the table or clone this repository.
2. Open [Google Colab](https://colab.research.google.com), choose File > Upload notebook, and upload the .ipynb.
3. Connect to a CPU runtime; Runtime > Run all (or Shift+Enter cell by cell).
4. Inspect outputs and plots, then complete the extension task.

No hardware or datasets needed. NumPy and Matplotlib are required. The CartPole notebooks use an original educational simulator rather than the official Gymnasium package.

## Experiments
| # | Notebook | Run |
|---|---|---|
| 1 | [Random Action Selection](notebooks/01_random_action_selection.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/01_random_action_selection.ipynb) |
| 2 | [Epsilon-Greedy Action Selection](notebooks/02_epsilon_greedy_action_selection.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/02_epsilon_greedy_action_selection.ipynb) |
| 3 | [Softmax Action Selection](notebooks/03_softmax_action_selection.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/03_softmax_action_selection.ipynb) |
| 4 | [UCB and Thompson Sampling](notebooks/04_ucb_and_thompson_sampling.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/04_ucb_and_thompson_sampling.ipynb) |
| 5 | [Grid World Markov Decision Process](notebooks/05_grid_world_markov_decision_process.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/05_grid_world_markov_decision_process.ipynb) |
| 6 | [Policy Evaluation](notebooks/06_policy_evaluation.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/06_policy_evaluation.ipynb) |
| 7 | [Policy Iteration and Value Iteration](notebooks/07_policy_iteration_and_value_iteration.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/07_policy_iteration_and_value_iteration.ipynb) |
| 8 | [Monte Carlo Prediction and Epsilon-Soft Control](notebooks/08_monte_carlo_prediction_and_epsilon_soft_control.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/08_monte_carlo_prediction_and_epsilon_soft_control.ipynb) |
| 9 | [TD(0) and TD(lambda) Prediction](notebooks/09_td_0_and_td_lambda_prediction.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/09_td_0_and_td_lambda_prediction.ipynb) |
| 10 | [SARSA](notebooks/10_sarsa.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/10_sarsa.ipynb) |
| 11 | [Q-Learning](notebooks/11_q_learning.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/11_q_learning.ipynb) |
| 12 | [Actor-Critic for CartPole](notebooks/12_actor_critic_for_cartpole.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/12_actor_critic_for_cartpole.ipynb) |
| 13 | [REINFORCE Policy Optimization](notebooks/13_reinforce_policy_optimization.ipynb) | [Open in Colab](https://colab.research.google.com/github/adityaankana1807/reinforcement-learning/blob/main/notebooks/13_reinforce_policy_optimization.ipynb) |

## References

- Sutton & Barto (2018), Reinforcement Learning: An Introduction, 2nd ed. [Textbook](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf).

- [Gymnasium CartPole specification](https://gymnasium.farama.org/v1.2.3/environments/classic_control/cart_pole/).

## Validation

All notebook code cells executed locally, in order, using Python, NumPy and Matplotlib; retained original stdout and figures. Colab itself was not used for this execution. Stochastic outcomes can vary.
