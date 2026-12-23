"""Стратегии для SchedulerInterface.create в порядке регистрации."""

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

SCHEDULER_REGISTRY = {
    "BestCQI": ("pair", BestCQIRanker, TDGreedyAllocator),
    "ProportionalFair": ("pair", ProportionalFairRanker, TDGreedyAllocator),
    "RoundRobin": ("pair", RoundRobinRanker, RRCyclicAllocator),
    "FD_BCQI": ("pair", FDBestCQIRanker, FDPerRBGAllocator),
    "FD_FGS": ("pair", FDFairGreedyRanker, FDFairGreedyAllocator),
    "FD_PF": ("pair", FDProportionalFairRanker, FDProportionalFairAllocator),
    "BasicQosAware": ("pair", BasicQosAwareRanker, BasicQosAwareAllocator),
    "QosAware": ("pair", QosAwareRanker, QosAwareAllocator, QosMultiplexingPolicy),
    "FD_RR": ("pair", FDRoundRobinRanker, FDRoundRobinAllocator),
}
