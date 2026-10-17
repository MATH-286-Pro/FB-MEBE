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
cfg.model.actor_obs_dim = 45
cfg.model.critic_forward_obs_dim = 34
cfg.model.critic_backward_obs_dim = 10
cfg.model.critic_reg_obs_dim = 54
cfg.model.action_dim = 12
agent = FBAgent(**dataclasses.asdict(obj=cfg))
replay = DictBuffer(capacity=1024, device="cpu")
```

The environment adapter supplies observation groups `actor_obs`, `critic_F_obs`, `critic_B_obs`,
`critic_reg_obs` and `raw_obs`, actions, termination masks and regularization rewards.
Older replay buffers use `policy`, `obs`, `goal`, `critic` and `raw`; rename those
observation-group keys before loading them. The training scripts import this
package instead of manipulating paths to reach algorithm modules.

| Observation group | Environment dimension | Model dimension |
| --- | --- | --- |
| `actor_obs` | `actor_obs_space` | `actor_obs_dim` |
| `critic_F_obs` | `critic_forward_space` | `critic_forward_obs_dim` |
| `critic_B_obs` | `critic_backward_space` | `critic_backward_obs_dim` |
| `critic_reg_obs` | `critic_reg_space` | `critic_reg_obs_dim` |

The environment and model both use `action_dim` for the number of actions.
Public methods name their input role, for example `agent.act(actor_obs=..., z=...)`
and `model.backward_map(critic_backward_obs=...)`. Reusable network constructors
use `input_dim`; normalization methods and their state explicitly name the
observation role. The density estimator's `goal_feature_dim` counts only its
selected goal features, not the full backward observation.

New checkpoints store `actor_obs_normalizer`, `backward_map` and
`critic_backward_obs_normalizer`. `FBPolicyLoader` and `FBModel.load` translate
legacy dimension/normalizer fields on read, so existing checkpoints remain
loadable. Runtime configuration uses only the new names; update old Hydra
overrides to the model dimensions above. Gym's `observation_space` and
`action_space`, and RSL-RL's actor/critic role keys, retain their upstream names.

Run the CPU regression checks from the repository root with
`python -m unittest discover -s tests -p test_agent.py -v`.
