"""Политики мультиплексирования и формирования планов выдачи."""

import GLOBALS
from TRAFFIC_MODEL import QCI

from .contracts import (
    AllocationProposal,
    SchedulingGrant,
    _total_rbgs,
)


class QosMultiplexingPolicy:
    """Выдать гранты по приоритету QCI в пределах бюджета UE и потока."""

    def multiplex(self, tti, ue_id, tb_size, buffer_status_list, flow_budget_bits, views):
        grants = []
        remaining = {}
        active = (bs for bs in buffer_status_list if bs.qci is not None and bs.buffer_size > 0)
        for status in sorted(active, key=lambda bs: QCI(bs.qci).get_priority()):
            qci = status.qci
            if qci not in remaining:
                bits = flow_budget_bits.get((ue_id, qci), 0)
                remaining[qci] = GLOBALS.bits_to_bytes(bits) if bits > 0 else 0
            take = min(remaining[qci], status.buffer_size, tb_size)
            if take <= 0:
                continue
            remaining[qci] -= take
            grants.append(SchedulingGrant(ue_id=status.ue_id, num_bytes=take, lcid=status.lcid))
            tb_size -= take
            if tb_size <= 0:
                break
        return grants


class ProposalOnlyMockPolicy:
    """Демонстрация proposal-only. Предложить по одному свободному RBG на UE."""

    def propose(self, tti, eligible_ues, ues_with_pdcch, views, state):
        free = set(views.grid.snapshot_free(tti))
        groups = (tuple(views.grid.rbg_indices(i)) for i in range(_total_rbgs(views.grid)))
        available = (group for group in groups if free.issuperset(group))
        return AllocationProposal(
            {ue["UE_ID"]: group for ue, group in zip(ues_with_pdcch, available, strict=False)}
        )
