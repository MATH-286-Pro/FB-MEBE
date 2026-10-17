# FB-MEBE environment plugin

Independent `fb_mebe` namespace for Unitree Go1 and Go2 tasks. All task sources
live in this package. Isaac Lab, assets and RL infrastructure come from the
selected external checkout; the plugin never installs an `isaaclab_*` package.

`import fb_mebe.tasks` registers the Gymnasium task IDs. Import environment
configuration classes and instantiate environments only after launching Isaac
Sim with `AppLauncher`.

From the repository root:

```bash
bash bash/install_plugin.sh
bash bash/list_env.sh
bash bash/fb_pretrain.sh
ROBOT=go2 bash bash/fb_pretrain.sh
ALGORITHM=rsl_rl bash bash/fb_pretrain.sh
```

The FB observation contract is `actor_obs=45`, `critic_F_obs=34`, `critic_B_obs=10`, `critic_reg_obs=54`, with
12 joint actions. The RSL-RL variants expose only actor/critic tensor groups.
Go1 uses the upstream Go1 actuator model and `trunk` selectors; Go2 preserves
its original asset and `base` selectors. Hyperparameters and algorithm code
belong to the separate `fb_agent` package.

See the root README for external-runtime selection, dependency setup and tests.
