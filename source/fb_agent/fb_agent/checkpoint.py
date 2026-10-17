"""Translate pre-rename checkpoint fields only at the serialization boundary."""

from collections.abc import Mapping
from typing import Any


def _rename_fields(fields: Mapping[str, Any], names: Mapping[str, str]) -> dict[str, Any]:
    renamed = dict(fields)
    for old_name, new_name in names.items():
        if old_name in renamed:
            if new_name in renamed:
                raise ValueError(f"Checkpoint contains both {old_name!r} and {new_name!r}")
            renamed[new_name] = renamed.pop(old_name)
    return renamed


def migrate_model_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return _rename_fields(fields=config, names={
        "policy_dim": "actor_obs_dim",
        "obs_dim": "critic_forward_obs_dim",
        "goal_dim": "critic_backward_obs_dim",
        "critic_dim": "critic_reg_obs_dim",
    })


def migrate_policy_checkpoint(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    return _rename_fields(fields=checkpoint, names={
        "policy_normalizer": "actor_obs_normalizer",
        "B": "backward_map",
        "B_normalizer": "critic_backward_obs_normalizer",
    })


def migrate_model_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    normalizer_names = {
        "_policy_normalizer": "_actor_obs_normalizer",
        "_F_normalizer": "_critic_forward_obs_normalizer",
        "_B_normalizer": "_critic_backward_obs_normalizer",
        "_critic_normalizer": "_critic_reg_obs_normalizer",
    }
    names = {}
    for key in state_dict:
        module, separator, parameter = key.partition(".")
        if module in normalizer_names:
            names[key] = normalizer_names[module] + separator + parameter
    return _rename_fields(fields=state_dict, names=names)
