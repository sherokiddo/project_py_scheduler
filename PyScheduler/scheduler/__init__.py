"""Интерфейс планировщика и общие типы для кода симулятора."""

from .contracts import AllocationResult, SchedulerState, SchedulingGrant
from .core import SchedulerInterface
from .registry import SCHEDULER_REGISTRY, SchedulerSpec

__all__ = [
    "SCHEDULER_REGISTRY",
    "AllocationResult",
    "SchedulerInterface",
    "SchedulerSpec",
    "SchedulerState",
    "SchedulingGrant",
]
