# Clip the combined FB main gradient

Two optional positive thresholds control the combined gradient contribution of
`fb_offdiag + fb_diag`, before adding weighted orthogonality and auxiliary Q
gradients:

```yaml
agent:
  train:
    fb_main_forward_clip_grad_norm: null
    fb_main_backward_clip_grad_norm: null
```

`null` disables that network's main cap. Both default to `null`, preserving the
original single-backward update. Each cap uses the total L2 norm over all
parameters of that network, not a norm per layer, per sample or over B outputs.
Zero, negative and nonfinite thresholds are rejected.

For each selected network, the learner computes:

```text
main_gradient = gradient(fb_offdiag + fb_diag)
main_gradient *= min(1, main_cap / (norm(main_gradient) + 1e-6))
combined_gradient = main_gradient
                  + gradient(ortho_coef * orth_loss + q_loss_coef * q_loss)
combined_gradient = existing aggregate clip(combined_gradient)
optimizer.step()
```

Off-diagonal and diagonal gradients are added before clipping, so the cap scales
their sum uniformly and preserves its direction. It does not independently cap
the two terms or prevent them from cancelling. The other network retains its
uncapped main contribution if its threshold is null. Orthogonality and Q gradients
are added afterwards; Q contributes only to F in the current implementation.
Reported losses retain their original definitions; `fb_main_loss` records their
off-diagonal-plus-diagonal sum. Actor and regularization critic updates are unchanged.

The existing `agent.train.clip_grad_norm` still applies after all contributions
are added. This final clipping scales the combined gradient uniformly. A fixed
main cap does not guarantee a particular main/orthogonality ratio, nor does it
bound Adam's parameter-update norm.

## Controlled experiment

To retain the NoCriticReg configuration and cap only B's main contribution:

```bash
bash bash/train.sh \
  agent.model.archi.critic.enable=false \
  agent.train.fb_main_backward_clip_grad_norm=10000 \
  wandb.name=NoCriticReg_FBMainClipB10000 \
  wandb.group=NoCriticReg_FBMainClipB10000
```

The value 10000 is an experimental threshold in parameter-gradient units, before
the aggregate norm cap of 1.0 used by the training launcher. It is not a proven
solution to instability. Keep learning rates, seed and other settings unchanged
for a comparison with off-diagonal-only clipping.

An optional F cap can be enabled independently, for example
`agent.train.fb_main_forward_clip_grad_norm=10000`. Leave it null for a B-only
comparison. Remove the override or set it to null to disable a cap.

The former `fb_td_forward_clip_grad_norm` and `fb_td_backward_clip_grad_norm`
options capped only `fb_offdiag`. They are replaced by the `fb_main_*` options;
update command-line overrides explicitly. Non-null legacy fields passed directly
to the agent raise an error instead of silently disabling clipping or changing
their meaning. Historical runs and their `fb_td_*` metrics keep the old meaning.

## Metrics and cost

For every enabled network, W&B `pretrain/` metrics include:

- `fb_main_backward_grad_l2_before_clip` / `fb_main_forward_grad_l2_before_clip`
- `fb_main_backward_grad_l2_after_clip` / `fb_main_forward_grad_l2_after_clip`
- `fb_main_backward_clip_scale` / `fb_main_forward_clip_scale`

Existing `backward_grad_*` / `forward_grad_*` metrics describe the combined
gradient after main clipping and before aggregate clipping.

Judge stability using raw gradients, losses and F/target scale as well as applied
gradients. Smaller clipped gradients alone do not show that a loss spike is solved.

Enabling either cap requires two backward passes over a retained forward graph.
The implementation adds auxiliary gradients after clipping the main contribution,
avoiding subtraction of a huge main gradient from a combined gradient. This adds
compute and retained activation memory. With `compile=true`, the learner disables
AOTAutograd's process-wide donated-buffer optimization when that option exists,
because donated buffers cannot be reused by a second backward pass. The compiler
still compiles the forward and generated backward kernels; gradient-buffer
clipping/accumulation is orchestrated eagerly. Long-run throughput and stability
need to be measured in the actual experiment.

The CPU regression tests cover cancellation between off-diagonal and diagonal
gradients before clipping, preservation of auxiliary terms, real learner updates
with F-only/B-only/both caps, invalid thresholds, legacy fields and Hydra overrides.
An optional CUDA regression test exercises the retained graph with compilation:

```bash
FB_TEST_CUDA=1 bash bash/run_python.sh -m unittest discover -s tests -p test_fb_main_gradient_clipping.py -v
```
