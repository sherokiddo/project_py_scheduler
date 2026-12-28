"""Стратегии для SchedulerInterface.create в порядке регистрации."""

from dataclasses import dataclass
from typing import Literal, Optional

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
from .contracts import ResourceAllocator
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

    mode: Literal["pair", "legacy", "custom"]
    ranker: Optional[type] = None
    allocator: Optional[type] = None
    multiplexing: Optional[type] = None
    custom_policy: Optional[type] = None
    scheduler_cls: Optional[type] = None

    def __post_init__(self) -> None:
        if self.mode == "pair":
            if self.custom_policy is not None or self.scheduler_cls is not None:
                raise ValueError("pair mode cannot specify a custom policy or legacy scheduler")
            if self.allocator is None:
                raise ValueError("pair mode requires an allocator")
            if not isinstance(self.allocator, type) or not issubclass(self.allocator, ResourceAllocator):
                raise TypeError("pair mode requires a ResourceAllocator class")
            if self.allocator.requires_multiplexing and self.multiplexing is None:
                raise ValueError("This allocator requires a multiplexing policy")
            _require_method(self.ranker, "rank")
        elif self.mode == "legacy":
            if any(x is not None for x in (self.ranker, self.allocator, self.multiplexing, self.custom_policy)):
                raise ValueError("legacy mode only accepts scheduler_cls")
            _require_method(self.scheduler_cls, "schedule")
        elif self.mode == "custom":
            if self.ranker is not None or self.allocator is not None or self.scheduler_cls is not None:
                raise ValueError("custom mode cannot specify a pair or legacy scheduler")
            _require_method(self.custom_policy, "propose")
        else:
            raise ValueError(f"Unknown scheduler mode: {self.mode!r}")
        if self.multiplexing is not None:
            _require_method(self.multiplexing, "multiplex")


def _require_method(cls, method):
    if cls is None:
        raise ValueError(f"Missing class implementing {method}")
    if not isinstance(cls, type) or not callable(getattr(cls, method, None)):
        raise TypeError(f"Expected a class implementing {method}")


def scheduler_spec(algorithm: str) -> SchedulerSpec:
    """Принять прежний формат при регистрации внешних стратегий из dev."""
    if algorithm not in SCHEDULER_REGISTRY:
        valid = ", ".join(SCHEDULER_REGISTRY)
        raise ValueError(f"Unknown algorithm '{algorithm}'. Valid algorithms: {valid}")
    entry = SCHEDULER_REGISTRY[algorithm]
    if isinstance(entry, SchedulerSpec):
        return entry
    match entry:
        case ("legacy", cls):
            return SchedulerSpec(mode="legacy", scheduler_cls=cls)
        case ("custom", policy, *extra) if len(extra) <= 1:
            return SchedulerSpec(mode="custom", custom_policy=policy,
                                 multiplexing=extra[0] if extra else None)
        case ("pair", ranker, allocator, *extra) if len(extra) <= 1:
            return SchedulerSpec(mode="pair", ranker=ranker, allocator=allocator,
                                 multiplexing=extra[0] if extra else None)
        case _:
            raise ValueError(f"Invalid scheduler descriptor for '{algorithm}'")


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
