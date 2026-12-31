"""Observation term that concatenates configured sensor readings."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable

import torch

from eden.managers import OBSERVATION_TERM_REGISTRY
from eden.managers.observation_manager import ObservationTerm
from eden.utils.string import resolve_matching_names

if TYPE_CHECKING:
    pass


def _iter_reading_tensors(data) -> tuple[torch.Tensor, ...]:
    """Extract all non-None tensors from a tensor, tuple/NamedTuple, or dataclass sensor reading."""
    if isinstance(data, torch.Tensor):
        return (data,)
    if isinstance(data, tuple):
        return tuple(v for v in data if isinstance(v, torch.Tensor))
    if dataclasses.is_dataclass(data) and not isinstance(data, type):
        return tuple(
            v for v in (getattr(data, f.name) for f in dataclasses.fields(data)) if isinstance(v, torch.Tensor)
        )
    raise TypeError(f"Unsupported sensor reading type {type(data).__name__}; expected Tensor, tuple, or dataclass.")


@OBSERVATION_TERM_REGISTRY.register()
class SensorRead(ObservationTerm):
    """Concatenate selected sensor readings into a single observation tensor.

    Sensors return a tensor, NamedTuple, or dataclass of tensors (such as Lux's ``LidarScan``,
    ``RadarScan``, or ``UltrasonicReading``); ``None`` fields are skipped, tensors with more than two
    dimensions are flattened to ``(num_envs, -1)``, and every tensor is cast to float before
    concatenation along the last dimension.

    Parameters
    ----------
    sensor_names : list[str], optional
        Sensor names, regexes or globs to include, in output order. If None, all sensors are included.
    read_ground_truth : bool, optional
        If True, read from the sensors' ground truth values instead of their noisy readings.
    post_process_func : Callable, optional
        An optional function to apply to each sensor reading before concatenation.
    """

    sensor_names: list[str] | None = None
    read_ground_truth: bool = False
    post_process_func: Callable | None = None

    def build(self) -> None:
        all_sensor_names = list(self._env.sensors.keys())
        if self.sensor_names is None:
            matched_sensor_names = all_sensor_names
        else:
            _, matched_sensor_names = resolve_matching_names(
                self.sensor_names,
                all_sensor_names,
                preserve_order=True,
            )
        self._sensors = [self._env.sensors[sensor_name] for sensor_name in matched_sensor_names]

    def compute(self, *args, **kwargs) -> torch.Tensor:
        sensor_readings = []
        for sensor in self._sensors:
            data = sensor.read_ground_truth() if self.read_ground_truth else sensor.read()
            if self.post_process_func is not None:
                data = self.post_process_func(data)
            for tensor in _iter_reading_tensors(data):
                if tensor.ndim == 1:
                    tensor = tensor.unsqueeze(-1)
                elif tensor.ndim > 2:
                    tensor = tensor.flatten(start_dim=1)
                sensor_readings.append(tensor.float())

        self._cached = torch.cat(sensor_readings, dim=-1)
        return self._cached
