
from __future__ import annotations

import math
from dataclasses import dataclass, MISSING
from typing import TYPE_CHECKING

#TODO
from xxxx import configclass

@configclass
class MySceneCfg:
    pass

@configclass
class ObservationsCfg:
    pass

@configclass
class EventsCfg:
    pass

@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        use_default_offset=True,
    )

@configclass
class TerminationsCfg:
    pass

@configclass
class FbBasicEnvCfg(ManagerEnvCfg):

    scene: MySceneCfg = MySceneCfg()

    #MDP
    observations: ObservationsCfg() = ObservationsCfg()
    events:       EventsCfg()       = EventsCfg()
    actions:      ActionsCfg()      = ActionsCfg()
    terminations: TerminationsCfg() = TerminationsCfg()
