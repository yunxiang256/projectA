"""Online DreamerV3 residual extraction without modifying the upstream snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from shift_dreamer.shift_sensitive_transition import physics_anchor_targets

RESIDUAL_KEYS = (
    "residual/dynamics",
    "residual/observation",
    "residual/reward",
)
PRIOR_RESIDUAL_KEYS = (
    "residual/prior_dynamics",
    "residual/prior_observation",
    "residual/prior_reward",
)
LATENT_OUTPUT_KEYS = (
    "latent/posterior",
    "latent/action",
    "latent/prior_next",
    "latent/posterior_next",
)
LATENT_SCALAR_OUTPUT_KEYS = (
    "latent/reward_error",
)
DISTRIBUTIONAL_LATENT_OUTPUT_KEYS = (
    "latent/posterior_deter",
    "latent/action",
    "latent/prior_deter_next",
    "latent/posterior_deter_next",
    "latent/prior_logits_next",
    "latent/posterior_logits_next",
)
DISTRIBUTIONAL_LATENT_SCALAR_OUTPUT_KEYS = ("latent/physics_error",)

DETECTOR_SPACE_SPECS = {
    "detector/step": elements.Space(np.int64),
    "detector/change_probability": elements.Space(np.float32),
    "detector/dominant_channel": elements.Space(np.uint8),
    "detector/boundary": elements.Space(bool),
    "detector/regime": elements.Space(np.int32),
    "detector/dynamics_z": elements.Space(np.float32),
    "detector/observation_z": elements.Space(np.float32),
    "detector/reward_z": elements.Space(np.float32),
    "detector/dynamics_cusum": elements.Space(np.float32),
    "detector/observation_cusum": elements.Space(np.float32),
    "detector/reward_cusum": elements.Space(np.float32),
    "detector/armed": elements.Space(bool),
    "detector/cooldown_remaining": elements.Space(np.float32),
}
ADAPTER_SPACE_SPECS = {
    "adapter/id_0": elements.Space(np.int32),
    "adapter/id_1": elements.Space(np.int32),
    "adapter/weight_0": elements.Space(np.float32),
    "adapter/weight_1": elements.Space(np.float32),
    "adapter/event": elements.Space(np.uint8),
    "adapter/route": elements.Space(np.float32, (8,)),
}


def feature_tensor(feat: Mapping[str, Any]) -> Any:
    """Flatten RSSM stochastic classes and concatenate them with deter features."""
    deter = jnp.asarray(feat["deter"])
    stoch = jnp.asarray(feat["stoch"])
    stoch = stoch.reshape((*stoch.shape[:-2], -1))
    return jnp.concatenate([deter, stoch], -1)


def physics_anchor_prediction_error(
    module: Any, posterior: Any, action: Any, target: Any
) -> Any:
    """Return a finite per-environment physics prediction MSE."""
    posterior = jnp.asarray(posterior)
    action = jnp.asarray(action)
    target = jnp.asarray(target)
    if target.ndim != 2 or posterior.ndim != 2 or action.ndim != 2:
        raise ValueError("physics anchor tensors must be batch-by-vector")
    if (
        posterior.shape[0] != target.shape[0]
        or action.shape[0] != target.shape[0]
    ):
        raise ValueError("physics anchor batch shapes must match")
    prediction = jnp.asarray(module(posterior, action, target.shape[-1]))
    if prediction.shape != target.shape:
        raise ValueError("physics anchor prediction shape mismatch")
    return jnp.mean(jnp.square(prediction - target), axis=-1)


def dynamics_residual(dyn: Any, feat: Mapping[str, Any]) -> Any:
    """Return unclipped posterior-to-prior KL per stochastic factor."""
    prior = dyn._prior(feat["deter"])
    posterior = feat["logit"]
    value = dyn._dist(jax.lax.stop_gradient(posterior)).kl(dyn._dist(prior))
    return jnp.asarray(value, dtype=jnp.float32) / float(dyn.stoch)


def _is_image_space(space: Any) -> bool:
    return np.dtype(space.dtype) == np.dtype(np.uint8) and len(space.shape) == 3


def observation_residual(
    recons: Mapping[str, Any],
    observations: Mapping[str, Any],
    obs_space: Mapping[str, Any],
) -> Any:
    """Return mean posterior-conditioned reconstruction NLL per element."""
    if not recons:
        raise ValueError("reconstruction outputs are empty")
    terms = []
    for key, recon in recons.items():
        space = obs_space[key]
        target = jnp.asarray(observations[key])
        if _is_image_space(space):
            target = target.astype(jnp.float32) / 255
        prediction = getattr(recon, "pred", None)
        if callable(prediction):
            predicted = jnp.asarray(prediction(), dtype=jnp.float32)
            error = jnp.square(predicted - target)
            axes = tuple(range(1, error.ndim))
            terms.append(jnp.mean(error, axis=axes) if axes else error)
        else:
            size = max(1, int(np.prod(space.shape)))
            terms.append(jnp.asarray(recon.loss(jax.lax.stop_gradient(target))) / size)
    return jnp.mean(jnp.stack(terms, -1), -1).astype(jnp.float32)


def reward_residual(reward_head: Any, features: Any, reward: Any) -> Any:
    """Return posterior-conditioned reward prediction NLL."""
    value = reward_head(features, 1).loss(jax.lax.stop_gradient(reward))
    return jnp.asarray(value, dtype=jnp.float32)


def prior_feature(dyn: Any, carry: Any, action: Any) -> Mapping[str, Any]:
    """Predict one transition from the previous RSSM carry and action."""
    result = dyn.imagine(carry, action, 1, False, single=True)
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError("RSSM imagine must return carry and feature/action pair")
    _, feature_action = result
    if not isinstance(feature_action, tuple) or len(feature_action) != 2:
        raise ValueError("RSSM imagine feature contract is invalid")
    feature, _ = feature_action
    if not isinstance(feature, Mapping):
        raise ValueError("RSSM imagine feature must be a mapping")
    return feature


def prior_dynamics_residual(
    dyn: Any, posterior_feat: Mapping[str, Any], prior_feat: Mapping[str, Any]
) -> Any:
    """Measure posterior-vs-predicted prior transition surprise."""
    del dyn
    posterior = jnp.asarray(posterior_feat["stoch"], dtype=jnp.float32)
    prior = jnp.asarray(prior_feat["stoch"], dtype=jnp.float32)
    axes = tuple(range(1, posterior.ndim))
    return jnp.mean(jnp.square(posterior - prior), axis=axes)


def prior_observation_residual(
    recons: Mapping[str, Any],
    observations: Mapping[str, Any],
    obs_space: Mapping[str, Any],
) -> Any:
    """Compute prior-feature observation NLL with the standard normalization."""
    return observation_residual(recons, observations, obs_space)


def prior_reward_residual(reward_head: Any, features: Any, reward: Any) -> Any:
    """Compute prior-feature reward prediction NLL."""
    return reward_residual(reward_head, features, reward)


def _sample(distribution: Any) -> Any:
    return jax.tree.map(lambda value: value.sample(nj.seed()), distribution)


def make_residual_agent_class(
    base_agent: type[Any],
    include_adapter_spaces: bool = False,
    adapter_capacity: int = 8,
    latent_enabled: bool = False,
    distributional_latent_enabled: bool = False,
) -> type[Any]:
    """Create a DreamerV3 Agent subclass that emits online residual extras."""

    class ResidualAgent(base_agent):
        @property
        def ext_space(self) -> dict[str, Any]:
            spaces = dict(super().ext_space)
            spaces.update(
                {
                    key: elements.Space(np.float32)
                    for key in (*RESIDUAL_KEYS, *PRIOR_RESIDUAL_KEYS)
                }
            )
            spaces.update(DETECTOR_SPACE_SPECS)
            if latent_enabled:
                dyn_config = self.config.dyn[self.config.dyn.typ]
                latent_dim = int(dyn_config["deter"]) + int(dyn_config["stoch"]) * int(
                    dyn_config["classes"]
                )
                action_dim = sum(
                    int(np.prod(space.shape))
                    for key, space in self.act_space.items()
                    if key != "reset"
                )
                spaces.update(
                    {
                        "latent/posterior": elements.Space(np.float32, latent_dim),
                        "latent/action": elements.Space(np.float32, action_dim),
                        "latent/prior_next": elements.Space(np.float32, latent_dim),
                        "latent/posterior_next": elements.Space(np.float32, latent_dim),
                        "latent/reward_error": elements.Space(np.float32),
                    }
                )
            if distributional_latent_enabled:
                dyn_config = self.config.dyn[self.config.dyn.typ]
                deter_dim = int(dyn_config["deter"])
                stoch_dim = int(dyn_config["stoch"])
                classes = int(dyn_config["classes"])
                action_dim = sum(
                    int(np.prod(space.shape))
                    for key, space in self.act_space.items()
                    if key != "reset"
                )
                spaces.update(
                    {
                        "latent/posterior_deter": elements.Space(
                            np.float32, (deter_dim,)
                        ),
                        "latent/action": elements.Space(np.float32, (action_dim,)),
                        "latent/prior_deter_next": elements.Space(
                            np.float32, (deter_dim,)
                        ),
                        "latent/posterior_deter_next": elements.Space(
                            np.float32, (deter_dim,)
                        ),
                        "latent/prior_logits_next": elements.Space(
                            np.float32, (stoch_dim, classes)
                        ),
                        "latent/posterior_logits_next": elements.Space(
                            np.float32, (stoch_dim, classes)
                        ),
                        "latent/physics_error": elements.Space(np.float32),
                    }
                )
            if include_adapter_spaces:
                spaces.update(ADAPTER_SPACE_SPECS)
                spaces["adapter/route"] = elements.Space(
                    np.float32, (adapter_capacity,)
                )
            return spaces

        @property
        def policy_keys(self) -> str:
            return r"^(enc|dyn|dec|rew|pol)/"

        def policy(self, carry: Any, obs: Mapping[str, Any], mode: str = "train"):
            del mode
            enc_carry, dyn_carry, dec_carry, prevact = carry
            reset = obs["is_first"]
            kw = dict(training=False, single=True)
            prior_dyn_carry = dyn_carry
            enc_carry, enc_entry, tokens = self.enc(enc_carry, obs, reset, **kw)
            route = obs.get("shift/adapter_route")
            if route is None:
                dyn_carry, dyn_entry, feat = self.dyn.observe(
                    dyn_carry, tokens, prevact, reset, **kw
                )
            else:
                dyn_carry, dyn_entry, feat = self.dyn.observe(
                    dyn_carry, tokens, prevact, reset, route=route, **kw
                )
            prior_feat = prior_feature(self.dyn, prior_dyn_carry, prevact)
            dec_carry, dec_entry, recons = self.dec(dec_carry, feat, reset, **kw)
            residuals = {
                "residual/dynamics": dynamics_residual(self.dyn, feat),
                "residual/observation": observation_residual(
                    recons, obs, self.obs_space
                ),
                "residual/reward": reward_residual(
                    self.rew, feature_tensor(feat), obs["reward"]
                ),
            }
            policy = self.pol(feature_tensor(feat), bdims=1)
            act = _sample(policy)
            _, _, prior_recons = self.dec(dec_carry, prior_feat, reset, **kw)
            residuals.update(
                {
                    "residual/prior_dynamics": prior_dynamics_residual(
                        self.dyn, feat, prior_feat
                    ),
                    "residual/prior_observation": prior_observation_residual(
                        prior_recons, obs, self.obs_space
                    ),
                    "residual/prior_reward": prior_reward_residual(
                        self.rew, feature_tensor(prior_feat), obs["reward"]
                    ),
                }
            )
            latent_outputs: dict[str, Any] = {}
            if latent_enabled:
                action_parts = [
                    jnp.asarray(prevact[key]).reshape(
                        (jnp.asarray(prevact[key]).shape[0], -1)
                    )
                    for key in sorted(prevact)
                    if key != "reset"
                ]
                latent_outputs = {
                    "latent/posterior": feature_tensor(prior_dyn_carry),
                    "latent/action": jnp.concatenate(action_parts, -1),
                    "latent/prior_next": feature_tensor(prior_feat),
                    "latent/posterior_next": feature_tensor(feat),
                    "latent/reward_error": residuals["residual/prior_reward"],
                }
            if distributional_latent_enabled:
                action_parts = [
                    jnp.asarray(prevact[key]).reshape(
                        (jnp.asarray(prevact[key]).shape[0], -1)
                    )
                    for key in sorted(prevact)
                    if key != "reset"
                ]
                prior_logits = jnp.asarray(prior_feat["logit"])
                posterior_logits = jnp.asarray(feat["logit"])
                latent_outputs.update(
                    {
                        "latent/posterior_deter": jnp.asarray(
                            prior_dyn_carry["deter"]
                        ),
                        "latent/action": jnp.concatenate(action_parts, -1),
                        "latent/prior_deter_next": jnp.asarray(prior_feat["deter"]),
                        "latent/posterior_deter_next": jnp.asarray(feat["deter"]),
                        "latent/prior_logits_next": prior_logits,
                        "latent/posterior_logits_next": posterior_logits,
                    }
                )
                anchor = getattr(self, "physics_anchor", None)
                if anchor is not None and "position" in obs and "velocity" in obs:
                    targets = physics_anchor_targets(obs)
                    latent_outputs["latent/physics_error"] = (
                        physics_anchor_prediction_error(
                            anchor,
                            feature_tensor(feat),
                            jnp.concatenate(action_parts, -1),
                            targets,
                        )
                    )
            finite = elements.tree.flatdict(
                jax.tree.map(
                    lambda value: jnp.isfinite(value).all(range(1, value.ndim)),
                    dict(
                        obs=obs,
                        carry=carry,
                        tokens=tokens,
                        feat=feat,
                        act=act,
                        residuals=residuals,
                    ),
                )
            )
            out = {"finite": finite, **residuals, **latent_outputs}
            carry = (enc_carry, dyn_carry, dec_carry, act)
            if self.config.replay_context:
                out.update(
                    elements.tree.flatdict(
                        dict(enc=enc_entry, dyn=dyn_entry, dec=dec_entry)
                    )
                )
            return carry, act, out

    ResidualAgent.__name__ = f"Residual{base_agent.__name__}"
    return ResidualAgent
