"""MDP terms used by the FB quadruped environments.

Isaac Lab's common terms are re-exported here so environment configurations can
depend on a single task-local MDP namespace.
"""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .commands import *  # noqa: F401, F403
from .events import *  # noqa: F401, F403
from .observations import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
