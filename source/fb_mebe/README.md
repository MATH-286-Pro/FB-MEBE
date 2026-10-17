# FB-MEBE Isaac Lab plugin

This package registers the FB-MEBE tasks under the independent `fb_mebe`
namespace.  Isaac Lab, Isaac Lab Assets, Isaac Lab Tasks and Isaac Lab RL are
provided by the selected Isaac Lab Python environment; this package does not
install or copy them.

The canonical task source remains in
`source/isaaclab_tasks/isaaclab_tasks/tasks/fb_quadruped`.  Packaging maps that
directory to `fb_mebe.tasks.fb_quadruped`, so there is only one task
implementation and no `isaaclab_tasks` package collision.

Install in the Isaac Lab environment:

```bash
bash bash/install_plugin.sh
```

List tasks and start either training backend:

```bash
bash bash/list_env.sh
bash bash/fb_pretrain.sh
ALGORITHM=rsl_rl bash bash/fb_pretrain.sh
```

`scripts/isaaclab_plugin_runner.py` loads the chosen script directly from
`../IsaacLab` and injects `fb_mebe.tasks` at Isaac Lab's external-extension
marker in memory.  The upstream checkout is not modified.
