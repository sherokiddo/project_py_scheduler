"""Стратегии для SchedulerInterface.create в порядке регистрации."""

from dataclasses import dataclass
from typing import Optional

from .allocators import (
    BasicQosAwareAllocator,
    FDFairGreedyAllocator,
    FDPerRBGAllocator,
    FDProportionalFairAllocator,
    FDRoundRobinAllocator,
    QosAwareAllocator,
    RRCyclicAllocator,
    TDGreedyAllocator,
)
from .policies import QosMultiplexingPolicy
from .rankers import (
    BasicQosAwareRanker,
    BestCQIRanker,
    FDBestCQIRanker,
    FDFairGreedyRanker,
    FDProportionalFairRanker,
    FDRoundRobinRanker,
    ProportionalFairRanker,
    QosAwareRanker,
    RoundRobinRanker,
)


@dataclass(frozen=True, slots=True)
class SchedulerSpec:
    """Типизированное описание зарегистрированной стратегии планировщика."""

    mode: str
    ranker: Optional[type] = None
    allocator: Optional[type] = None
    multiplexing: Optional[type] = None
    custom_policy: Optional[type] = None
    scheduler_cls: Optional[type] = None

    def __post_init__(self) -> None:
        if self.mode == "pair":
            if self.ranker is None or self.allocator is None:
                raise ValueError("pair mode requires ranker and allocator")
        elif self.mode == "legacy":
            if self.scheduler_cls is None:
                raise ValueError("legacy mode requires scheduler_cls")
        elif self.mode == "custom":
            if self.custom_policy is None:
                raise ValueError("custom mode requires custom_policy")
        else:
            raise ValueError(f"Unknown scheduler mode: {self.mode!r}")


SCHEDULER_REGISTRY = {
    "BestCQI": SchedulerSpec(mode="pair", ranker=BestCQIRanker, allocator=TDGreedyAllocator),
    "ProportionalFair": SchedulerSpec(mode="pair", ranker=ProportionalFairRanker, allocator=TDGreedyAllocator),
    "RoundRobin": SchedulerSpec(mode="pair", ranker=RoundRobinRanker, allocator=RRCyclicAllocator),
    "FD_BCQI": SchedulerSpec(mode="pair", ranker=FDBestCQIRanker, allocator=FDPerRBGAllocator),
    "FD_FGS": SchedulerSpec(mode="pair", ranker=FDFairGreedyRanker, allocator=FDFairGreedyAllocator),
    "FD_PF": SchedulerSpec(mode="pair", ranker=FDProportionalFairRanker, allocator=FDProportionalFairAllocator),
    "BasicQosAware": SchedulerSpec(mode="pair", ranker=BasicQosAwareRanker, allocator=BasicQosAwareAllocator),
    "QosAware": SchedulerSpec(
        mode="pair",
        ranker=QosAwareRanker,
        allocator=QosAwareAllocator,
        multiplexing=QosMultiplexingPolicy,
    ),
    "FD_RR": SchedulerSpec(mode="pair", ranker=FDRoundRobinRanker, allocator=FDRoundRobinAllocator),
}
