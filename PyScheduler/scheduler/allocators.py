"""Выдача RBG пользователям с PDCCH."""

from typing import Dict, List, Optional, Tuple

import GLOBALS
from AMC import is_valid_cqi as _is_valid_cqi

from .contracts import (
    AllocationResult,
    DefaultPrefilter,
    PassThroughPrefilter,
    ResourceAllocator,
    SchedulingViews,
    StateView,
    _resolve_rbg_cqi,
    _sigmoid_delay_function,
    _total_rbgs,
    _wb_bits_per_rb,
)


class TDGreedyAllocator(ResourceAllocator):
    """Жадный TD-аллокатор RBG с предфильтрацией по полной полосе (M4b/M4d: BestCQI, PF)."""

    channel_awareness: Tuple[str, ...] = ("WB",)

    def __init__(self) -> None:
        self.prefilter_strategy = DefaultPrefilter()

    def allocate(
        self,
        tti: int,
        ues_with_pdcch: List[Dict],
        eligible_ues: List[Dict],
        views: SchedulingViews,
        state: StateView,
    ) -> Dict[int, List[int]]:
        """Жадно распределить RBG по убыванию приоритета до исчерпания буферов."""
        allocation = {user["UE_ID"]: [] for user in eligible_ues}
        if not ues_with_pdcch:
            return allocation

        bits_by_ue: Dict[int, int] = {}
        remaining_buffer: Dict[int, int] = {}
        for user in ues_with_pdcch:
            uid = user["UE_ID"]
            rate = _wb_bits_per_rb(uid, views)
            bits_by_ue[uid] = rate
            remaining_buffer[uid] = (
                user.get("bs_buffer_size", 0) * 8 if rate > 0 else 0
            )
        total_rbg = _total_rbgs(views.grid)
        # После опустошения очереди возвращаться к ней в этом TTI не нужно.
        cursor = 0
        for rbg_idx in range(total_rbg):
            while cursor < len(ues_with_pdcch):
                ue_id = ues_with_pdcch[cursor]["UE_ID"]
                if remaining_buffer[ue_id] > 0:
                    break
                cursor += 1
            else:
                break

            if views.grid.allocate_rbg(tti, rbg_idx, ue_id):
                rb_indices = views.grid.rbg_indices(rbg_idx)
                allocation[ue_id].extend(rb_indices)

                rbg_capacity = len(rb_indices) * bits_by_ue[ue_id]
                remaining_buffer[ue_id] -= min(remaining_buffer[ue_id], rbg_capacity)

        if views.verbose:
            allocated_ues = sum(1 for rbs in allocation.values() if len(rbs) > 0)
            total_rb = sum(len(rbs) for rbs in allocation.values())
            print(
                f"[SCHEDULER.TDGreedy TTI {tti}] PDSCH: "
                f"{allocated_ues} UE, {total_rb} RB total"
            )

        return allocation


def _finalize_rr_state(
    ues_with_pdcch: List[Dict],
    eligible_ues: List[Dict],
    allocation: Dict[int, List[int]],
    ue_index: int,
    prioritized_count: int,
    state: StateView,
) -> None:
    """Обновить ue_last_served и смещения ротации RR после распределения RBG."""
    num_ues = len(ues_with_pdcch)
    for ue in ues_with_pdcch:
        uid = ue["UE_ID"]
        if allocation.get(uid):
            state.record_ue_served(uid)

    queue_size = prioritized_count or len(eligible_ues)
    if queue_size > 0 and num_ues < queue_size:
        state.set_rr_ue_offset((state.get_rr_ue_offset() + 1) % queue_size)
        state.set_rr_rbg_offset(0)
    elif any(not allocation.get(ue["UE_ID"]) for ue in ues_with_pdcch):
        state.set_rr_rbg_offset(0)
    else:
        state.set_rr_rbg_offset(ue_index % num_ues)


class RRCyclicAllocator(ResourceAllocator):
    """Циклический RBG-аллокатор RoundRobin с явным состоянием ротации (M5b)."""

    channel_awareness: Tuple[str, ...] = ("WB",)
    uses_rr_state: bool = True

    def __init__(self) -> None:
        self.prefilter_strategy = PassThroughPrefilter("Round Robin distributes evenly")

    def on_pdcch_blocked_all(
        self,
        eligible_count: int,
        state: StateView,
    ) -> None:
        """Сдвинуть очередь UE на 1 и сбросить rr_rbg_offset при полном отказе PDCCH."""
        _advance_rr_on_pdcch_block(eligible_count, state)

    def allocate(
        self,
        tti: int,
        ues_with_pdcch: List[Dict],
        eligible_ues: List[Dict],
        views: SchedulingViews,
        state: StateView,
    ) -> Dict[int, List[int]]:
        """Циклически распределить RBG по одному блоку на UE в рамках ues_with_pdcch."""
        allocation = {ue["UE_ID"]: [] for ue in [*eligible_ues, *ues_with_pdcch]}
        num_ues = len(ues_with_pdcch)
        if num_ues == 0:
            return allocation

        total_rbg = _total_rbgs(views.grid)
        remaining_buffer = {
            ue["UE_ID"]: ue.get("bs_buffer_size", 0) for ue in ues_with_pdcch
        }
        ue_index = state.get_rr_rbg_offset()
        # Оценка WB одинакова для всех RBG одного UE в пределах вызова.
        rates = {}
        for rbg_idx in range(total_rbg):
            ue_id = ues_with_pdcch[ue_index % num_ues]["UE_ID"]
            ue_index += 1
            if remaining_buffer[ue_id] <= 0:
                continue
            if ue_id not in rates:
                rates[ue_id] = _wb_bits_per_rb(ue_id, views)
            if rates[ue_id] <= 0 or not views.grid.allocate_rbg(tti, rbg_idx, ue_id):
                continue

            rb_indices = views.grid.rbg_indices(rbg_idx)
            allocation[ue_id].extend(rb_indices)
            transmitted_bytes = len(rb_indices) * rates[ue_id] // GLOBALS.BITS_PER_BYTE
            remaining_buffer[ue_id] = max(0, remaining_buffer[ue_id] - transmitted_bytes)

        _finalize_rr_state(
            ues_with_pdcch,
            eligible_ues,
            allocation,
            ue_index,
            views.prioritized_count,
            state,
        )

        if views.verbose:
            allocated_ues = sum(1 for rbs in allocation.values() if len(rbs) > 0)
            total_rb = sum(len(rbs) for rbs in allocation.values())
            print(
                f"[SCHEDULER.RoundRobin TTI {tti}] PDSCH: {allocated_ues} UE, "
                f"{total_rb} RB total (next_offset={state.get_rr_rbg_offset()})"
            )

        return allocation


class _ResultAllocateMixin:
    """Адаптер allocate() поверх allocate_result() без дублирования обёртки."""

    __slots__ = ()

    def allocate(
        self,
        tti: int,
        ues_with_pdcch: List[Dict],
        eligible_ues: List[Dict],
        views: SchedulingViews,
        state: StateView,
    ) -> Dict[int, List[int]]:
        """Вернуть карту выделенных RB (совместимость с контрактом ResourceAllocator)."""
        return self.allocate_result(
            tti, ues_with_pdcch, eligible_ues, views, state
        ).ue_prbs


class FDPerRBGAllocator(_ResultAllocateMixin, ResourceAllocator):
    """Частотно-селективный per-RBG аллокатор FD_BCQI и база FD-семейства (M6a)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    uses_rr_state: bool = False
    _prefilter_reason: str = "FD per-RBG selection"
    _log_tag: str = "FD_BestCQI"
    _balance_prbs_on_tie = False
    __slots__ = ()

    def __init__(self):
        self.prefilter_strategy = PassThroughPrefilter(self._prefilter_reason)

    def _score_candidate(
        self,
        user: Dict,
        cqi: int,
        rbg_width: int,
        views: SchedulingViews,
    ) -> Tuple[float, Optional[int]]:
        """Вернуть (метрику выбора, опционально рассчитанную ёмкость RBG в битах)."""
        return float(cqi), None

    def allocate_result(
        self,
        tti: int,
        ues_with_pdcch: List[Dict],
        eligible_ues: List[Dict],
        views: SchedulingViews,
        state: StateView,
    ) -> AllocationResult:
        """Распределить RBG по подполосной метрике и вернуть AllocationResult."""
        allocation = {user["UE_ID"]: [] for user in eligible_ues}
        capacity_bits: Dict[int, int] = {}
        if not ues_with_pdcch:
            return AllocationResult(ue_prbs=allocation, ue_capacity_bits=capacity_bits)

        remaining_buffer = {
            user["UE_ID"]: user.get("bs_buffer_size", 0) * 8
            for user in ues_with_pdcch
        }
        sb_by_ue = {u["UE_ID"]: views.cqi.get_sb(u["UE_ID"]) for u in ues_with_pdcch}
        wb_by_ue = {u["UE_ID"]: views.cqi.get_wb(u["UE_ID"]) for u in ues_with_pdcch}
        total_rbg = _total_rbgs(views.grid)

        for rbg_idx in range(total_rbg):
            if all(buf <= 0 for buf in remaining_buffer.values()):
                break

            rb_indices = views.grid.rbg_indices(rbg_idx)
            rbg_width = len(rb_indices)
            best_user = None
            best_metric = -1.0
            best_cqi = 0
            best_bits: Optional[int] = None

            for user in ues_with_pdcch:
                ue_id = user["UE_ID"]
                if remaining_buffer.get(ue_id, 0) <= 0:
                    continue

                cqi = _resolve_rbg_cqi(sb_by_ue[ue_id], rbg_idx, wb_by_ue[ue_id])
                if cqi <= 0:
                    continue

                metric, precomputed_bits = self._score_candidate(
                    user, cqi, rbg_width, views
                )
                # Учитываем только успешно выданные PRB текущего TTI.
                # При равной выдаче сохраняем исходный порядок PDCCH.
                if metric > best_metric or (
                    metric == best_metric
                    and self._balance_prbs_on_tie
                    and best_user is not None
                    and len(allocation[ue_id]) < len(allocation[best_user["UE_ID"]])
                ):
                    best_metric = metric
                    best_user = user
                    best_cqi = cqi
                    best_bits = precomputed_bits

            if best_user is None:
                continue

            ue_id = best_user["UE_ID"]
            if not views.grid.allocate_rbg(tti, rbg_idx, ue_id):
                continue

            allocation[ue_id].extend(rb_indices)
            rbg_capacity = (
                best_bits
                if best_bits is not None
                else rbg_width * views.amc.bits_per_rb(best_cqi)
            )
            remaining_buffer[ue_id] = max(0, remaining_buffer[ue_id] - rbg_capacity)
            capacity_bits[ue_id] = capacity_bits.get(ue_id, 0) + rbg_capacity

        if views.verbose:
            allocated_ues = sum(1 for rbs in allocation.values() if len(rbs) > 0)
            total_rb = sum(len(rbs) for rbs in allocation.values())
            print(
                f"SCHEDULER.{self._log_tag} [TTI {tti}] PDSCH: "
                f"{allocated_ues} UE, {total_rb} RB"
            )

        return AllocationResult(ue_prbs=allocation, ue_capacity_bits=capacity_bits)


class FDProportionalFairAllocator(FDPerRBGAllocator):
    """При равной PF-метрике отдавать RBG пользователю с меньшим числом PRB в TTI."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    uses_rr_state: bool = False
    _prefilter_reason: str = "FD-PF per-RBG selection"
    _log_tag: str = "FDxProportionalFair"
    _balance_prbs_on_tie = True
    __slots__ = ()

    def _score_candidate(
        self,
        user: Dict,
        cqi: int,
        rbg_width: int,
        views: SchedulingViews,
    ) -> Tuple[float, Optional[int]]:
        """Рассчитать per-RBG PF-метрику r_j_k / max(avg_tput / 1000, 1e-6)."""
        r_j_k = rbg_width * views.amc.bits_per_rb(cqi)
        avg_tput = views.stats.ue_throughput(user["UE_ID"])
        denom = max(avg_tput / 1000.0, 1e-6)
        return r_j_k / denom, r_j_k


def _advance_rr_on_pdcch_block(eligible_count: int, state: StateView) -> None:
    """Сдвинуть rr_ue_offset на 1 и обнулить rr_rbg_offset при полном отказе PDCCH."""
    if eligible_count > 0:
        state.set_rr_ue_offset((state.get_rr_ue_offset() + 1) % eligible_count)
        state.set_rr_rbg_offset(0)


class FDFairGreedyAllocator(FDPerRBGAllocator):
    """Per-round greedy частотно-селективный аллокатор FD_FGS (M6c)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    uses_rr_state: bool = True
    _prefilter_reason: str = "FD-FGS per-RBG selection"
    __slots__ = ()

    def on_pdcch_blocked_all(
        self,
        eligible_count: int,
        state: StateView,
    ) -> None:
        """Сдвинуть rr_ue_offset и сбросить rr_rbg_offset при полном отказе PDCCH."""
        _advance_rr_on_pdcch_block(eligible_count, state)

    @staticmethod
    def _pick_round_winner(
        rbg_idx: int,
        ues_with_pdcch: List[Dict],
        ue_index: int,
        remaining_buffer: Dict[int, int],
        served_in_round: set,
        sb_by_ue: Dict[int, List[int]],
        wb_by_ue: Dict[int, int],
    ) -> Tuple[Optional[Dict], int]:
        """Выбрать UE с максимальным SB CQI из ещё не обслуженных в текущем раунде."""
        num_ues = len(ues_with_pdcch)
        for _ in range(2):
            best_user = None
            best_cqi = -1
            for k in range(num_ues):
                ue = ues_with_pdcch[(ue_index + k) % num_ues]
                uid = ue["UE_ID"]
                if remaining_buffer[uid] <= 0 or uid in served_in_round:
                    continue
                cqi = _resolve_rbg_cqi(sb_by_ue[uid], rbg_idx, wb_by_ue[uid])
                if cqi <= 0:
                    continue
                if cqi > best_cqi:
                    best_cqi = cqi
                    best_user = ue
            if best_user is not None:
                return best_user, best_cqi
            if not served_in_round:
                return None, -1
            served_in_round.clear()
        return None, -1

    def allocate_result(
        self,
        tti: int,
        ues_with_pdcch: List[Dict],
        eligible_ues: List[Dict],
        views: SchedulingViews,
        state: StateView,
    ) -> AllocationResult:
        """Распределить RBG по раундам (один RBG за раунд на UE) и обновить RR-смещения."""
        allocation = {user["UE_ID"]: [] for user in eligible_ues}
        capacity_bits: Dict[int, int] = {}
        num_ues = len(ues_with_pdcch)
        if num_ues == 0:
            return AllocationResult(ue_prbs=allocation, ue_capacity_bits=capacity_bits)

        total_rbg = _total_rbgs(views.grid)
        eligible_id_map = {ue["UE_ID"]: idx for idx, ue in enumerate(eligible_ues)}
        ue_index = state.get_rr_rbg_offset()
        last_served_idx = -1
        remaining_buffer = {
            user["UE_ID"]: user.get("bs_buffer_size", 0) * 8
            for user in ues_with_pdcch
        }
        sb_by_ue = {u["UE_ID"]: views.cqi.get_sb(u["UE_ID"]) for u in ues_with_pdcch}
        wb_by_ue = {u["UE_ID"]: views.cqi.get_wb(u["UE_ID"]) for u in ues_with_pdcch}
        served_in_round: set = set()

        for rbg_idx in range(total_rbg):
            if all(buf <= 0 for buf in remaining_buffer.values()):
                break

            best_user, best_cqi = self._pick_round_winner(
                rbg_idx,
                ues_with_pdcch,
                ue_index,
                remaining_buffer,
                served_in_round,
                sb_by_ue,
                wb_by_ue,
            )
            if best_user is None or best_cqi <= 0:
                continue

            ue_id = best_user["UE_ID"]
            rb_indices = views.grid.rbg_indices(rbg_idx)
            if not views.grid.allocate_rbg(tti, rbg_idx, ue_id):
                continue

            allocation[ue_id].extend(rb_indices)
            rbg_capacity = len(rb_indices) * views.amc.bits_per_rb(best_cqi)
            remaining_buffer[ue_id] = max(0, remaining_buffer[ue_id] - rbg_capacity)
            capacity_bits[ue_id] = capacity_bits.get(ue_id, 0) + rbg_capacity
            served_in_round.add(ue_id)
            ue_index += 1
            last_served_idx = eligible_id_map.get(ue_id, -1)

        state.set_rr_rbg_offset(ue_index % num_ues)
        if last_served_idx >= 0 and len(eligible_ues) > 0:
            state.set_rr_ue_offset((last_served_idx + 1) % len(eligible_ues))

        if views.verbose:
            allocated_ues = sum(1 for rbs in allocation.values() if len(rbs) > 0)
            total_rb = sum(len(rbs) for rbs in allocation.values())
            print(
                f"[SCHEDULER.FDxFGS TTI {tti}] PDSCH: {allocated_ues} UE, "
                f"{total_rb} RB total (next_offset={state.get_rr_rbg_offset()})"
            )

        return AllocationResult(ue_prbs=allocation, ue_capacity_bits=capacity_bits)


class BasicQosAwareAllocator(_ResultAllocateMixin, ResourceAllocator):
    """Распределение RBG для BasicQosAwareScheduler с учётом очередей по QCI."""

    channel_awareness = ("WB", "SB")

    def __init__(self, grouping_parameter=50, metric_mode="coita"):
        if grouping_parameter <= 0:
            raise ValueError("grouping_parameter must be positive")
        if metric_mode not in ("coita", "pf"):
            raise ValueError("metric_mode must be coita or pf")
        self.grouping_parameter = grouping_parameter
        self.metric_mode = metric_mode
        self.prefilter_strategy = PassThroughPrefilter("BasicQoS per-RBG selection")

    def allocate_result(self, tti, ues_with_pdcch, eligible_ues, views, state) -> AllocationResult:
        allocation = {u['UE_ID']: [] for u in eligible_ues}
        capacity_bits = {}

        if not ues_with_pdcch:
            return AllocationResult(allocation, capacity_bits)

        remaining_buffer = {u['UE_ID']: u.get('bs_buffer_size', 0) * 8 for u in ues_with_pdcch}

        gbr_groups = {}
        non_gbr_groups = {}
        hol_delays = {}

        for user in ues_with_pdcch:
            ue_id = user['UE_ID']
            buffer_status_list = views.buffers.get_status(ue_id)

            for buffer_status in buffer_status_list:
                if buffer_status.buffer_size <= 0:
                    continue

                hol_delay = buffer_status.hol_delay
                group = hol_delay // self.grouping_parameter

                group_ue_qci = (ue_id, buffer_status.qci)
                target_group = (gbr_groups if views.stats.is_gbr(buffer_status.qci)
                                else non_gbr_groups)
                target_group.setdefault(group, []).append(group_ue_qci)
                hol_delays[group_ue_qci] = hol_delay

        for rbg_idx in range(_total_rbgs(views.grid)):
            if all(buf <= 0 for buf in remaining_buffer.values()):
                break

            rb_indices = views.grid.rbg_indices(rbg_idx)
            rbg_width = len(rb_indices)
            best_metric = -1.0
            best_flow_user = (None, 0)
            best_user_cqi = 0

            if gbr_groups:
                max_group = max(gbr_groups)
                selected_group_map = gbr_groups
                selected_group = gbr_groups[max_group]
            elif non_gbr_groups:
                max_group = max(non_gbr_groups)
                selected_group_map = non_gbr_groups
                selected_group = non_gbr_groups[max_group]
            else:
                break

            for ue_id, qci in selected_group:

                if views.stats.is_gbr(qci):
                    gbr_value = views.stats.gbr_of(qci)
                    avg_tput = views.stats.qci_throughput(ue_id, qci)
                    denom = 1.0 if avg_tput <= 0 else avg_tput
                    gbr_weight = gbr_value / denom
                else:
                    gbr_weight = 1

                sb_cqi_list = views.cqi.get_sb(ue_id)

                if self.metric_mode == "coita":
                    if (
                        isinstance(sb_cqi_list, list)
                        and rbg_idx < len(sb_cqi_list)
                        and _is_valid_cqi(sb_cqi_list[rbg_idx])
                    ):
                        cqi_sum = sum(v for v in sb_cqi_list if _is_valid_cqi(v))
                        cqi = sb_cqi_list[rbg_idx]
                        cqa_metric = cqi / cqi_sum
                    else:
                        cqi = views.cqi.get_wb(ue_id)
                        if not _is_valid_cqi(cqi):
                            continue
                        cqa_metric = cqi

                elif self.metric_mode == "pf":
                    cqi = _resolve_rbg_cqi(
                        sb_cqi_list, rbg_idx, views.cqi.get_wb(ue_id)
                    )
                    if cqi <= 0:
                        continue

                    bits_per_rb = views.amc.bits_per_rb(cqi)
                    r_j_k = rbg_width * bits_per_rb
                    avg_tput = views.stats.qci_throughput(ue_id, qci)
                    denom = 1.0 if avg_tput <= 0 else avg_tput / 1000.0
                    cqa_metric = r_j_k / denom

                hol_delay = hol_delays.get((ue_id, qci))
                if hol_delay == 0:
                    hol_delay = 1

                metric = hol_delay * gbr_weight * cqa_metric

                if metric > best_metric:
                    best_metric = metric
                    best_flow_user = (ue_id, qci)
                    best_user_cqi = cqi

            best_ue_id, qci = best_flow_user
            if best_ue_id is None:
                continue

            allocate_rbg = views.grid.allocate_rbg(tti, rbg_idx, best_ue_id)
            if not allocate_rbg:
                continue

            allocation[best_ue_id].extend(rb_indices)

            bits_per_rb = views.amc.bits_per_rb(best_user_cqi)
            allocated_rbs_size = rbg_width * bits_per_rb
            remaining_buffer[best_ue_id] = max(0, remaining_buffer[best_ue_id] - allocated_rbs_size)
            capacity_bits[best_ue_id] = (
                capacity_bits.get(best_ue_id, 0) + allocated_rbs_size
            )

            if remaining_buffer[best_ue_id] <= 0:
                if best_flow_user in selected_group:
                    selected_group.remove(best_flow_user)
                if not selected_group:
                    selected_group_map.pop(max_group, None)

        return AllocationResult(allocation, capacity_bits)


class QosAwareAllocator(_ResultAllocateMixin, ResourceAllocator):
    """Распределение RBG для QosAwareScheduler с учётом очередей по QCI."""

    channel_awareness = ("WB", "SB")

    requires_multiplexing = True

    def __init__(self):
        self.prefilter_strategy = PassThroughPrefilter("FD-QoS per-RBG selection")

    def allocate_result(self, tti, ues_with_pdcch, eligible_ues, views, state) -> AllocationResult:
        allocation = {u['UE_ID']: [] for u in eligible_ues}
        capacity_bits = {}

        if not ues_with_pdcch:
            return AllocationResult(allocation, capacity_bits)

        remaining_flow_buffer = {}

        hol_delays = {}
        flows_for_schedule = []

        for user in ues_with_pdcch:
            ue_id = user['UE_ID']
            buffer_status_list = views.buffers.get_status(ue_id)

            for buffer_status in buffer_status_list:
                if buffer_status.buffer_size <= 0:
                    continue

                flow_qci = buffer_status.qci
                hol_delay = buffer_status.hol_delay

                flow = (ue_id, flow_qci)
                flows_for_schedule.append(flow)

                hol_delays[flow] = hol_delay
                remaining_flow_buffer[flow] = GLOBALS.bytes_to_bits(buffer_status.buffer_size)

        flow_budget_bits = {f: 0 for f in flows_for_schedule}

        for rbg_idx in range(_total_rbgs(views.grid)):

            rb_indices = views.grid.rbg_indices(rbg_idx)
            rbg_width = len(rb_indices)
            best_metric = -1.0
            best_flow_user = (None, 0)
            best_rbg_bits = 0

            flows_for_schedule = [
                flow for flow in flows_for_schedule
                if remaining_flow_buffer.get(flow, 0) > 0
            ]

            if not flows_for_schedule:
                break

            for ue_id, qci in flows_for_schedule:
                cqi = _resolve_rbg_cqi(
                    views.cqi.get_sb(ue_id), rbg_idx, views.cqi.get_wb(ue_id)
                )
                if cqi <= 0:
                    continue

                bits_per_rb = views.amc.bits_per_rb(cqi)
                r_j_k = rbg_width * bits_per_rb
                avg_tput = views.stats.qci_throughput(ue_id, qci)
                denom = 1.0 if avg_tput <= 0 else avg_tput / 1000.0
                pf_metric = r_j_k / (denom ** 0.6)

                if views.stats.is_gbr(qci):
                    pdb = views.stats.delay_budget_of(qci)
                    hol_delay = hol_delays.get((ue_id, qci))
                    metric = _sigmoid_delay_function(hol_delay, pdb) * pf_metric
                else:
                    metric = pf_metric

                if metric > best_metric:
                    best_metric = metric
                    best_flow_user = (ue_id, qci)
                    best_rbg_bits = r_j_k

            best_ue_id, qci = best_flow_user
            if best_ue_id is None:
                continue

            allocate_rbg = views.grid.allocate_rbg(tti, rbg_idx, best_ue_id)
            if not allocate_rbg:
                continue

            allocation[best_ue_id].extend(rb_indices)
            flow_budget_bits[best_flow_user] += best_rbg_bits
            capacity_bits[best_ue_id] = (
                capacity_bits.get(best_ue_id, 0) + best_rbg_bits
            )

            remaining_flow_buffer[best_flow_user] = max(
                0, remaining_flow_buffer[best_flow_user] - best_rbg_bits
            )

        return AllocationResult(allocation, capacity_bits, flow_budget_bits)


class FDRoundRobinAllocator(_ResultAllocateMixin, RRCyclicAllocator):
    """Частотно-селективный циклический аллокатор FD_RR с выбором лучшего RBG (M8d)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    uses_rr_state: bool = True
    __slots__ = ()

    def __init__(self):
        self.prefilter_strategy = PassThroughPrefilter("FD-RR per-RBG selection")

    def allocate_result(
        self,
        tti: int,
        ues_with_pdcch: List[Dict],
        eligible_ues: List[Dict],
        views: SchedulingViews,
        state: StateView,
    ) -> AllocationResult:
        """Выделять каждому UE в циклическом порядке лучший свободный RBG по SB CQI."""
        allocation = {ue["UE_ID"]: [] for ue in [*eligible_ues, *ues_with_pdcch]}
        capacity_bits: Dict[int, int] = {}
        num_ues = len(ues_with_pdcch)
        if num_ues == 0:
            return AllocationResult(ue_prbs=allocation, ue_capacity_bits=capacity_bits)

        remaining_buffer = {ue["UE_ID"]: ue.get("bs_buffer_size", 0) * 8 for ue in ues_with_pdcch}
        sb_by_ue = {u["UE_ID"]: views.cqi.get_sb(u["UE_ID"]) for u in ues_with_pdcch}
        wb_by_ue = {u["UE_ID"]: views.cqi.get_wb(u["UE_ID"]) for u in ues_with_pdcch}
        available_rbgs = set(range(_total_rbgs(views.grid)))
        ue_index = state.get_rr_rbg_offset()

        while available_rbgs:
            made_progress = False
            for _ in range(num_ues):
                if not available_rbgs:
                    break
                ue = ues_with_pdcch[ue_index % num_ues]
                ue_id = ue["UE_ID"]
                ue_index += 1
                if remaining_buffer[ue_id] <= 0:
                    continue

                best_rbg = max(
                    available_rbgs,
                    key=lambda idx, s=sb_by_ue[ue_id], w=wb_by_ue[ue_id]: (
                        _resolve_rbg_cqi(s, idx, w),
                        -idx,
                    ),
                )
                best_cqi = _resolve_rbg_cqi(sb_by_ue[ue_id], best_rbg, wb_by_ue[ue_id])
                if best_cqi <= 0:
                    remaining_buffer[ue_id] = 0
                    continue
                bits_per_rb = views.amc.bits_per_rb(best_cqi)
                if bits_per_rb <= 0:
                    remaining_buffer[ue_id] = 0
                    continue

                available_rbgs.discard(best_rbg)
                if views.grid.allocate_rbg(tti, best_rbg, ue_id):
                    rb_indices = views.grid.rbg_indices(best_rbg)
                    allocation[ue_id].extend(rb_indices)
                    rbg_cap = len(rb_indices) * bits_per_rb
                    remaining_buffer[ue_id] = max(0, remaining_buffer[ue_id] - rbg_cap)
                    capacity_bits[ue_id] = capacity_bits.get(ue_id, 0) + rbg_cap
                made_progress = True
            if not made_progress:
                break

        _finalize_rr_state(
            ues_with_pdcch,
            eligible_ues,
            allocation,
            ue_index,
            views.prioritized_count,
            state,
        )
        if num_ues == len(eligible_ues) and all(allocation.values()):
            # При полном обходе оба смещения указывают на одного следующего UE.
            next_uid = ues_with_pdcch[state.get_rr_rbg_offset()]["UE_ID"]
            state.set_rr_ue_offset(
                next(i for i, u in enumerate(eligible_ues) if u["UE_ID"] == next_uid)
            )
        if views.verbose:
            allocated_ues = sum(1 for rbs in allocation.values() if len(rbs) > 0)
            total_rb = sum(len(rbs) for rbs in allocation.values())
            print(
                f"[SCHEDULER.FD_RR TTI {tti}] PDSCH: {allocated_ues} UE, "
                f"{total_rb} RB total (next_offset={state.get_rr_rbg_offset()})"
            )
        return AllocationResult(ue_prbs=allocation, ue_capacity_bits=capacity_bits)
