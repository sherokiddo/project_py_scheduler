"""Проверка фактических выдач и предложений до резервирования ресурсов."""

import logging
from dataclasses import replace
from numbers import Integral

import GLOBALS

from .contracts import (
    AllocationProposal,
    AllocationResult,
    LegacyAllocationAdapter,
    LegacyGridView,
    SchedulingGrant,
    _resolve_rbg_cqi,
    _total_rbgs,
    _wb_bits_per_rb,
)


def _is_index(value):
    if type(value) is int:
        return value >= 0
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


class _AllocationGridView(LegacyGridView):
    """Учитывать только успешные выдачи этого вызова, не трогать чужие RBG."""

    def __init__(self, grid, tti, granted):
        super().__init__(grid)
        self.tti = tti
        self.granted = granted
        self.acquired = {}
        self.free = set(super().snapshot_free(tti))
        self.total_groups = _total_rbgs(self)

    def snapshot_free(self, tti):
        if tti == self.tti:
            return tuple(sorted(self.free))
        return super().snapshot_free(tti)

    def allocate_rbg(self, tti, rbg_idx, ue_id):
        if (
            tti != self.tti
            or not _is_index(ue_id)
            or ue_id not in self.granted
            or not _is_index(rbg_idx)
            or rbg_idx >= self.total_groups
        ):
            logging.getLogger(__name__).warning(
                "Invalid reservation TTI=%s UE=%s RBG=%s", tti, ue_id, rbg_idx
            )
            return False
        group = self.rbg_indices(rbg_idx)
        if not group or not self.free.issuperset(group):
            return False
        if not super().allocate_rbg(tti, rbg_idx, ue_id):
            return False
        self.free.difference_update(group)
        self.acquired.setdefault(ue_id, set()).update(group)
        return True

    def release_user(self, uid):
        """Освободить все выданные UE RBG; при частичном сбое завершить очистку."""
        blocks = self.acquired.pop(uid, None)
        if not blocks:
            return True
        failed = []
        for i in sorted({rb // self.rbg_size() for rb in blocks}):
            if self._grid.RELEASE_RBG(self.tti, i):
                self.free.update(self.rbg_indices(i))
            else:
                failed.append(i)
        if failed:
            logging.getLogger(__name__).error(
                "TTI %s UE %s failed to release RBGs %s", self.tti, uid, failed
            )
            return False
        return True

    def commit(self, plan):
        """Применять проверенный план последовательно. При отказе снять свои выдачи."""
        for uid, indices in plan.items():
            for i in dict.fromkeys(rb // self.rbg_size() for rb in indices):
                if not self.allocate_rbg(self.tti, i, uid):
                    for owner in list(self.acquired):
                        self.release_user(owner)
                    return False
        return True


def _capacity_bits(uid, indices, grid, views, subband):
    """Проверить бюджет по AMC с учётом ширины последней группы."""
    if not subband:
        return len(indices) * _wb_bits_per_rb(uid, views)
    sb = views.cqi.get_sb(uid)
    wb = views.cqi.get_wb(uid)
    total = 0
    for i in {rb // grid.rbg_size() for rb in indices}:
        cqi = _resolve_rbg_cqi(sb, i, wb)
        if cqi:
            total += len(grid.rbg_indices(i)) * views.amc.bits_per_rb(cqi)
    return total


def _validated_grants(policy, uid, tb_size, statuses, flows, views):
    """Проверить всю выдачу UE до извлечения первого пакета."""
    channels = {bs.lcid: bs.qci for bs in statuses if bs.ue_id == uid and bs.buffer_size > 0}
    budgets = {key: bits for key, bits in (flows or {}).items() if key[0] == uid}
    try:
        grants = policy.multiplex(views.tti, uid, tb_size, statuses, budgets.copy(), views)
    except Exception:
        logging.getLogger(__name__).exception("TTI %s UE %s multiplexing failed", views.tti, uid)
        return []
    if not isinstance(grants, list) or not grants:
        return []
    if None in channels and len(grants) != 1:
        return []
    checked = []
    for grant in grants:
        if (
            not isinstance(grant, SchedulingGrant)
            or not _is_index(grant.ue_id)
            or grant.ue_id != uid
            or (grant.lcid is not None and not _is_index(grant.lcid))
            or grant.lcid not in channels
            or not _is_index(grant.num_bytes)
        ):
            return []
        size = int(grant.num_bytes)
        if not 0 < size <= tb_size:
            return []
        tb_size -= size
        if flows is not None:
            key = (uid, channels[grant.lcid])
            left = int(budgets.get(key, 0)) - GLOBALS.bytes_to_bits(size)
            if left < 0:
                return []
            budgets[key] = left
        checked.append(replace(grant, num_bytes=size))
    return checked


def _validate_allocation(raw, eligible, grid, views, *, proposal, multiplexing, subband=True):
    """Для пары сверить результат с выдачами, для плана — со свободными RBG."""

    def reject(reason):
        logging.getLogger(__name__).warning("TTI %s rejected allocation: %s", views.tti, reason)
        for owner in list(grid.acquired):
            grid.release_user(owner)
        return AllocationResult({uid: [] for uid in eligible})

    if proposal:
        if not isinstance(raw, AllocationProposal):
            return reject("invalid proposal")
    else:
        try:
            raw = LegacyAllocationAdapter.normalize(raw)
        except TypeError as exc:
            return reject(str(exc))
    if not isinstance(raw.ue_prbs, dict):
        return reject("invalid allocation structure")
    caps = {} if proposal else raw.ue_capacity_bits
    flows = raw.flow_budget_bits
    if caps is not None and not isinstance(caps, dict):
        return reject("invalid capacity map")
    if flows is not None and (multiplexing is None or not isinstance(flows, dict)):
        return reject("flow budgets require a multiplexing policy")

    invalid = set()
    taken = set()
    for uid, indices in raw.ue_prbs.items():
        if not _is_index(uid) or uid not in eligible:
            return reject("unknown UE")
        if not isinstance(indices, tuple if proposal else list) or any(
            not _is_index(rb) or rb >= grid.rb_per_slot for rb in indices
        ):
            invalid.add(uid)
            continue
        blocks = set(indices)
        if len(blocks) != len(indices) or (blocks and uid not in grid.granted):
            invalid.add(uid)
        if proposal:
            if not blocks <= grid.free or blocks & taken:
                return reject("occupied or overlapping PRBs")
            groups = {rb // grid.rbg_size() for rb in blocks}
            if any(not blocks.issuperset(grid.rbg_indices(i)) for i in groups):
                return reject("incomplete RBG")
            taken.update(blocks)
        elif blocks != grid.acquired.get(uid, set()):
            invalid.add(uid)
    invalid.update(grid.acquired.keys() - raw.ue_prbs.keys())
    if views.max_dl_ue_tti and len(grid.granted) > views.max_dl_ue_tti:
        return reject("UE quota exceeded")
    for uid, bits in (caps or {}).items():
        if not _is_index(uid) or uid not in eligible:
            return reject("invalid capacity owner")
        if not _is_index(bits) or bool(bits) != bool(raw.ue_prbs.get(uid)):
            invalid.add(uid)
    totals = {}
    for key, bits in (flows or {}).items():
        if not isinstance(key, tuple) or len(key) != 2 or not all(_is_index(k) for k in key):
            return reject("invalid flow key")
        uid, qci = key
        if uid not in grid.granted or not _is_index(bits):
            return reject("invalid flow owner or budget")
        if proposal and not any(b.qci == qci for b in views.buffers.get_status(uid)):
            return reject("unknown QCI")
        totals[uid] = totals.get(uid, 0) + bits
    if (subband or multiplexing is not None) and caps is None:
        caps = {}
        raw.ue_capacity_bits = caps
    prepared = {}
    if totals.keys() - raw.ue_prbs.keys():
        return reject("flow without UE allocation")
    for uid, indices in raw.ue_prbs.items():
        if uid in invalid:
            continue
        if not indices:
            if totals.get(uid, 0):
                invalid.add(uid)
            continue
        if caps is None:
            continue
        physical = _capacity_bits(uid, indices, grid, views, subband)
        limit = caps.setdefault(uid, physical)
        if not 0 < limit <= physical or totals.get(uid, 0) > limit:
            invalid.add(uid)
            continue
        if multiplexing is not None:
            grants = _validated_grants(
                multiplexing, uid, GLOBALS.bits_to_bytes(limit),
                views.buffers.get_status(uid), flows, views,
            )
            if not grants:
                invalid.add(uid)
                continue
            prepared[uid] = grants
    if proposal:
        if invalid or not taken:
            return reject("empty or inconsistent proposal")
        raw = AllocationResult(
            {uid: list(raw.ue_prbs.get(uid, ())) for uid in eligible}, caps, flows
        )
    raw.ue_grants = prepared
    if invalid:
        logging.getLogger(__name__).warning("TTI %s rejected UE %s", views.tti, invalid)
        for uid in invalid:
            grid.release_user(uid)
            raw.ue_prbs[uid] = []
            if caps is not None:
                caps.pop(uid, None)
        if flows is not None:
            raw.flow_budget_bits = {k: v for k, v in flows.items() if k[0] not in invalid}
    return raw
