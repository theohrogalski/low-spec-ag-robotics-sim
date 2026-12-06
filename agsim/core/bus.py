"""Message bus abstraction: in-process (fast) or ROS 2 (distributed).

Topic names follow ROS conventions, namespaced by robot id:
    /<robot_id>/camera/detections   /<robot_id>/imu   /<robot_id>/cmd
    /fleet/tasks   /fleet/fruit_map  /clock  /world/fruit_events

Messages are the dataclasses in ``agsim.sensors.msgs`` / ``agsim.control.base``.
``LocalBus`` passes the Python objects by reference (zero-copy).
``agsim.ros.bus.RosBus`` (registered as bus "ros") converts to real ROS 2
messages via ``agsim.ros.convert`` so rviz2, rosbag2 and external nodes
(including the C++ safety monitor) can see everything.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

from .registry import register


class Bus:
    """Interface. Subscribers receive (topic, msg)."""

    def publish(self, topic: str, msg: Any) -> None:
        raise NotImplementedError

    def subscribe(self, topic: str, cb: Callable[[str, Any], None]) -> None:
        raise NotImplementedError

    def latest(self, topic: str, default=None):
        raise NotImplementedError

    def spin_once(self) -> None:
        """Process pending traffic (no-op for LocalBus)."""

    def close(self) -> None:
        pass


@register("bus", "local")
class LocalBus(Bus):
    def __init__(self, cfg: dict | None = None):
        self._subs: dict[str, list[Callable]] = defaultdict(list)
        self._wild: list[tuple[str, Callable]] = []   # prefix subscriptions "foo/*"
        self._latest: dict[str, Any] = {}
        self.counts: dict[str, int] = defaultdict(int)

    def publish(self, topic: str, msg: Any) -> None:
        self._latest[topic] = msg
        self.counts[topic] += 1
        for cb in self._subs.get(topic, ()):
            cb(topic, msg)
        for prefix, cb in self._wild:
            if topic.startswith(prefix):
                cb(topic, msg)

    def subscribe(self, topic: str, cb: Callable[[str, Any], None]) -> None:
        if topic.endswith("*"):
            self._wild.append((topic[:-1], cb))
        else:
            self._subs[topic].append(cb)

    def latest(self, topic: str, default=None):
        return self._latest.get(topic, default)

    def topics(self) -> list[str]:
        return sorted(self._latest)
