"""An rsl_rl actor that preserves the input scale used for pretraining."""

from rsl_rl.models.mlp_model import MLPModel
from tensordict import TensorDict


class FixedNormalizationActor(MLPModel):
    """Use the stock MLP and checkpoint format, including the fitted normalization buffers."""

    def update_normalization(self, obs: TensorDict) -> None:
        """Skip online updates, including after resume, while the critic adapts normally.

        Pretraining fits ``obs_normalizer`` directly. Its runtime ``until`` attribute
        is absent from state_dict, so it cannot keep the scale fixed after a reload.
        """
