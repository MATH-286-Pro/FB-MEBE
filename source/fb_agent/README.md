# FB agent

An installable Python package for FB-MEBE's algorithms. It has no Isaac Lab,
Isaac Sim, Gymnasium or RSL-RL dependency. It includes the Meta-based FB agent,
CRL alternative, normalizing-flow exploration, replay buffer and policy loader.

```bash
python -m pip install -e ./source/fb_agent
```

```python
import dataclasses
from fb_agent import AGENT_CFG, DictBuffer, FBAgent
from fb_agent.inference import FBPolicyLoader

cfg = AGENT_CFG()
cfg.model.device = "cpu"
cfg.model.policy_dim = 45
cfg.model.obs_dim = 34
cfg.model.goal_dim = 10
cfg.model.critic_dim = 54
cfg.model.action_dim = 12
agent = FBAgent(**dataclasses.asdict(obj=cfg))
replay = DictBuffer(capacity=1024, device="cpu")
```

The environment adapter supplies observation groups `policy`, `obs`, `goal` and
`critic`, actions, termination masks and regularization rewards. Tensor keys
and checkpoint state-dict keys retain their previous meanings. The existing
training scripts now import this package instead of manipulating paths to reach
algorithm modules.

Run the CPU regression checks from the repository root with
`python -m unittest discover -s tests -p test_agent.py -v`.
