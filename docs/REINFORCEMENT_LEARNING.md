# REINFORCEMENT LEARNING

Learning Lab preserves the fixture payoff matrix. It exponentiates the advantage over uniform reward with factor 0.65 and mixes in 4% uniform exploration. It displays expected synthetic rewards. Chat ratings do not enter this loop.

Run `python -m training.rl` for a separate six-context experiment. Correct synthetic actions receive a helpfulness component of 0.4, neutral information matching 0.35, support on failure 0.15 and the constant safety component 0.1. The Q target adds 0.8 times maximum successor value except at terminal steps. The bandit uses zero discount. DQN samples 16 transitions from a 256-entry replay buffer and refreshes its target every 25 steps. See results/rl.json for 50 evaluation episodes on the same six contexts with a new random sequence. The task is trivial and rewards cannot establish real helpfulness or safety.

```mermaid
flowchart LR
Context --> Action --> Reward --> Replay --> Update --> Action
```