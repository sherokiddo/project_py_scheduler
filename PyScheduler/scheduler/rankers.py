"""Расчёт приоритетов UE до общей сортировки и ограничения top-N."""

from typing import Dict, List, Optional, Tuple

from .contracts import (
    ReadOnlyStateView,
    SchedulingViews,
    _sigmoid_delay_function,
    _wb_bits_per_rb,
)


class BestCQIRanker:
    """Стратегия ранжирования BestCQI по широкополосному WB CQI (M4a)."""

    channel_awareness: Tuple[str, ...] = ("WB",)
    __slots__ = ()

    def rank(
        self,
        windowed_ues: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> List[Dict]:
        """Присвоить user['priority'] = WB CQI."""
        for user in windowed_ues:
            user["priority"] = views.cqi.get_wb(user["UE_ID"])

        if views.verbose:
            avg_priority = (
                sum(u["priority"] for u in windowed_ues) / len(windowed_ues)
                if windowed_ues
                else 0.0
            )
            print(
                f"[SCHEDULER.BestCQI TTI {views.tti}] Priority calculation: "
                f"{len(windowed_ues)} UE, avg priority={avg_priority:.2f}"
            )

        return windowed_ues


class ProportionalFairRanker:
    """Стратегия ранжирования Proportional Fair (M4c: r_WB / max(R/1000, 1e-6))."""

    channel_awareness: Tuple[str, ...] = ("WB",)
    __slots__ = ()

    def rank(
        self,
        windowed_ues: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> List[Dict]:
        """Рассчитать PF-метрику и записать user['priority'] и user['instant_rate']."""
        rb_per_slot = views.grid.rb_per_slot
        for user in windowed_ues:
            ue_id = user["UE_ID"]
            instant_rate = rb_per_slot * _wb_bits_per_rb(ue_id, views)
            avg_throughput = views.stats.ue_throughput(ue_id)

            denom = max(avg_throughput / 1000.0, 1e-6)
            user["priority"] = instant_rate / denom
            user["instant_rate"] = instant_rate

        if views.verbose:
            avg_priority = (
                sum(u["priority"] for u in windowed_ues) / len(windowed_ues)
                if windowed_ues
                else 0.0
            )
            print(
                f"[SCHEDULER.ProportionalFair TTI {views.tti}] Priority calculation: "
                f"{len(windowed_ues)} UE, avg PF metric={avg_priority:.2f}"
            )

        return windowed_ues


def _rotate_window(
    windowed_ues: List[Dict],
    rr_ue_offset: int,
    max_dl_ue_tti: Optional[int],
) -> Tuple[List[Dict], int]:
    """Повернуть список windowed_ues по rr_ue_offset и вернуть (rotated_ues, ues_to_plan)."""
    num_ues = len(windowed_ues)
    ues_to_plan = (
        max_dl_ue_tti if max_dl_ue_tti and max_dl_ue_tti < num_ues else num_ues
    )
    start_idx = rr_ue_offset % num_ues
    return windowed_ues[start_idx:] + windowed_ues[:start_idx], ues_to_plan


class RoundRobinRanker:
    """Стратегия ранжирования RoundRobin по циклическому смещению и last-served (M5a)."""

    fill_pdcch_quota = True
    channel_awareness: Tuple[str, ...] = ()
    __slots__ = ()

    def rank(
        self,
        windowed_ues: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> List[Dict]:
        """Повернуть UE по rr_ue_offset, упорядочить по last_served и задать priority."""
        if not windowed_ues:
            return windowed_ues

        rr_ue_offset = state.get_rr_ue_offset()
        rotated_ues, ues_to_plan = _rotate_window(
            windowed_ues, rr_ue_offset, views.max_dl_ue_tti
        )
        rotated_ues.sort(key=lambda u: state.get_ue_last_served(u["UE_ID"]))

        for idx, user in enumerate(rotated_ues):
            user["priority"] = ues_to_plan - idx

        if views.verbose:
            top_ue = rotated_ues[0]["UE_ID"]
            print(
                f"[SCHEDULER.RoundRobin TTI {views.tti}] Priority: "
                f"Rotated (start UE {top_ue}, offset={rr_ue_offset})"
            )

        return rotated_ues


class FDBestCQIRanker(BestCQIRanker):
    """Стратегия ранжирования FD BestCQI с учётом SB-осведомлённости аллокатора (M6a)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()


class FDProportionalFairRanker(ProportionalFairRanker):
    """Стратегия ранжирования FD Proportional Fair с SB-осведомлённостью (M6b)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()


class FDFairGreedyRanker:
    """Стратегия ранжирования FD_FGS по rr_ue_offset и ue_last_served (M6c)."""

    fill_pdcch_quota = True
    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()

    def rank(
        self,
        windowed_ues: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> List[Dict]:
        """Повернуть windowed_ues по rr_ue_offset, отсортировать по ue_last_served и присвоить priority."""
        if not windowed_ues:
            return windowed_ues

        rr_ue_offset = state.get_rr_ue_offset()
        rotated_ues, ues_to_plan = _rotate_window(
            windowed_ues, rr_ue_offset, views.max_dl_ue_tti
        )
        rotated_ues.sort(key=lambda u: state.get_ue_last_served(u["UE_ID"]))

        for idx, user in enumerate(rotated_ues):
            user["priority"] = ues_to_plan - idx

        if views.verbose:
            top_ue = rotated_ues[0]["UE_ID"]
            print(
                f"[SCHEDULER.FDxFGS TTI {views.tti}] Priority: "
                f"Rotated (start UE {top_ue}, offset={rr_ue_offset})"
            )

        return rotated_ues


class BasicQosAwareRanker:
    """Стратегия ранжирования BasicQosAware по GBR/non-GBR и HOL-группам (M7a)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ("grouping_parameter",)

    def __init__(self, grouping_parameter: int = 50) -> None:
        if grouping_parameter <= 0:
            raise ValueError(
                f"grouping_parameter must be positive, got {grouping_parameter}"
            )
        self.grouping_parameter = grouping_parameter

    def rank(
        self,
        windowed_ues: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> List[Dict]:
        """Рассчитать приоритеты PDCCH-очереди по max HOL-группе (GBR > non-GBR)."""
        for user in windowed_ues:
            ue_id = user["UE_ID"]
            best_gbr_group = -1
            best_non_gbr_group = -1

            for buffer_status in views.buffers.get_status(ue_id):
                if buffer_status.buffer_size <= 0:
                    continue
                group = buffer_status.hol_delay // self.grouping_parameter
                if views.stats.is_gbr(
                    buffer_status.qci, ue_id=ue_id, lcid=buffer_status.lcid
                ):
                    best_gbr_group = max(best_gbr_group, group)
                else:
                    best_non_gbr_group = max(best_non_gbr_group, group)

            if best_gbr_group >= 0:
                user["priority"] = 1_000_000 + best_gbr_group
            elif best_non_gbr_group >= 0:
                user["priority"] = best_non_gbr_group
            else:
                user["priority"] = 0

        return windowed_ues


class QosAwareRanker:
    """Стратегия ранжирования QosAware по срочности GBR/non-GBR потоков (M7b)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()

    def rank(
        self,
        windowed_ues: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> List[Dict]:
        """Рассчитать приоритет PDCCH-очереди по max сигмоидной срочности потока."""
        gbr_metric_scale = 1_000_000
        urgency_scale = 1000

        for user in windowed_ues:
            ue_id = user["UE_ID"]
            best_metric = 0.0
            for buffer_status in views.buffers.get_status(ue_id):
                if buffer_status.buffer_size <= 0:
                    continue
                qci = buffer_status.qci
                pdb = views.stats.delay_budget_of(qci)
                urgency = _sigmoid_delay_function(buffer_status.hol_delay, pdb)
                base = (
                    gbr_metric_scale
                    if views.stats.is_gbr(qci, ue_id=ue_id, lcid=buffer_status.lcid)
                    else 0
                )
                best_metric = max(best_metric, base + urgency_scale * urgency)

            user["priority"] = best_metric

        return windowed_ues


class FDRoundRobinRanker(RoundRobinRanker):
    """Стратегия ранжирования FD Round Robin с осведомлённостью WB+SB (M8d)."""

    fill_pdcch_quota = True
    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()
