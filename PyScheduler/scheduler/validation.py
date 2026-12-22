"""Проверка фактических выдач и предложений до резервирования ресурсов."""

import logging
from dataclasses import replace
from numbers import Integral

import GLOBALS
from AMC import get_tbs_bits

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


class _RollbackError(RuntimeError):
    def __init__(self, tti, acquired):
        self.acquired = {uid: set(blocks) for uid, blocks in acquired.items() if blocks}
        super().__init__(f"TTI {tti} incomplete rollback, reserved PRBs: {self.acquired}")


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
            not _is_index(tti)
            or tti != self.tti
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
        try:
            allocated = super().allocate_rbg(tti, rbg_idx, ue_id)
        except Exception:
            self._track_failed_reservation(ue_id, group)
            raise
        if not allocated:
            if self._track_failed_reservation(ue_id, group):
                raise RuntimeError("Grid rejected RBG but did not release all PRBs")
            return False
        self.free.difference_update(group)
        self.acquired.setdefault(ue_id, set()).update(group)
        return True

    def _track_failed_reservation(self, uid, group):
        """Запомнить частично занятую группу, которая была свободна до вызова."""
        remaining = set(group).difference(super().snapshot_free(self.tti))
        if remaining:
            self.free.difference_update(remaining)
            self.acquired.setdefault(uid, set()).update(remaining)
        return remaining

    def release_user(self, uid):
        """Освободить все выданные UE RBG; при частичном сбое завершить очистку."""
        blocks = self.acquired.get(uid)
        if not blocks:
            return True
        for i in sorted({rb // self.rbg_size() for rb in blocks}):
            try:
                released = self._grid.RELEASE_RBG(self.tti, i)
                if not released:
                    logging.getLogger(__name__).warning(
                        "TTI %s UE %s grid declined release of RBG %s", self.tti, uid, i
                    )
            except Exception:
                logging.getLogger(__name__).exception(
                    "TTI %s UE %s failed to release RBG %s", self.tti, uid, i
                )
            # Даже после исключения часть PRB могла освободиться.
            group = set(self.rbg_indices(i))
            freed = group.intersection(super().snapshot_free(self.tti))
            blocks.difference_update(freed)
            self.free.update(freed)
        if blocks:
            logging.getLogger(__name__).error(
                "TTI %s UE %s still holds PRBs %s", self.tti, uid, blocks
            )
            return False
        del self.acquired[uid]
        return True

    def rollback(self, owners):
        """Повторить только неудачные освобождения после обхода всех UE."""
        pending = tuple(owners)
        for _ in range(2):
            pending = [uid for uid in pending if not self.release_user(uid)]
            if not pending:
                return
        raise _RollbackError(self.tti, self.acquired)

    def commit(self, plan):
        """Применять проверенный план последовательно. При отказе снять свои выдачи."""
        for uid, indices in plan.items():
            for i in dict.fromkeys(rb // self.rbg_size() for rb in indices):
                if not self.allocate_rbg(self.tti, i, uid):
                    self.rollback(self.acquired)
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
    seen_lcids = set()
    for grant in grants:
        if (
            not isinstance(grant, SchedulingGrant)
            or not _is_index(grant.ue_id)
            or grant.ue_id != uid
            or (grant.lcid is not None and not _is_index(grant.lcid))
            or grant.lcid not in channels
            or grant.lcid in seen_lcids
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
        seen_lcids.add(grant.lcid)
        try:
            checked.append(replace(grant, ue_id=int(grant.ue_id), num_bytes=size,
                                   lcid=None if grant.lcid is None else int(grant.lcid)))
        except (TypeError, ValueError):
            return []
    return checked


class _InvalidAllocationError(ValueError):
    """Некорректная структура выдачи, требующая отклонения всего результата."""


def _check_owners(mapping, eligible):
    if not isinstance(mapping, dict):
        raise _InvalidAllocationError("invalid allocation structure")
    if any(not _is_index(uid) or uid not in eligible for uid in mapping):
        raise _InvalidAllocationError("unknown UE")


def _checked_blocks(uid, indices, grid):
    if indices and uid not in grid.granted:
        return None
    if any(not _is_index(rb) or rb >= grid.rb_per_slot for rb in indices):
        return None
    blocks = {int(rb) for rb in indices}
    return blocks if len(blocks) == len(indices) else None


def _validate_proposal(raw, eligible, grid):
    """Принять только целые, свободные и непересекающиеся RBG."""
    if not isinstance(raw, AllocationProposal):
        raise _InvalidAllocationError("invalid proposal")
    _check_owners(raw.ue_prbs, eligible)
    taken = set()
    for uid, indices in raw.ue_prbs.items():
        blocks = _checked_blocks(uid, indices, grid) if isinstance(indices, tuple) else None
        if blocks is None:
            raise _InvalidAllocationError("invalid proposal PRBs")
        if not blocks <= grid.free or blocks & taken:
            raise _InvalidAllocationError("occupied or overlapping PRBs")
        groups = {rb // grid.rbg_size() for rb in blocks}
        if any(not blocks.issuperset(grid.rbg_indices(i)) for i in groups):
            raise _InvalidAllocationError("incomplete RBG")
        taken.update(blocks)
    if not taken:
        raise _InvalidAllocationError("empty proposal")
    return AllocationResult(
        {uid: [int(rb) for rb in raw.ue_prbs.get(uid, ())] for uid in eligible}, {}, raw.flow_budget_bits
    )


def _validate_pair(raw, eligible, grid, invalid):
    """Сверить PRB каждого UE с его фактическими выдачами, включая пропущенные UE."""
    try:
        raw = LegacyAllocationAdapter.normalize(raw)
    except TypeError as exc:
        raise _InvalidAllocationError(str(exc)) from exc
    _check_owners(raw.ue_prbs, eligible)
    allocation = {}
    for uid in eligible:
        indices = raw.ue_prbs.get(uid, [])
        blocks = _checked_blocks(uid, indices, grid) if isinstance(indices, list) else None
        if blocks != grid.acquired.get(uid, set()):
            invalid.add(uid)
            allocation[uid] = []
        else:
            allocation[uid] = [int(rb) for rb in indices]
    caps = raw.ue_capacity_bits
    if caps is not None:
        _check_owners(caps, eligible)
        caps = caps.copy()
    return AllocationResult(allocation, caps, raw.flow_budget_bits)


def _flow_totals(raw, grid, views, multiplexing):
    flows = raw.flow_budget_bits
    if multiplexing is None or not isinstance(flows, dict):
        raise _InvalidAllocationError("flow budgets require a multiplexing policy")
    totals = {}
    for key, bits in flows.items():
        if not isinstance(key, tuple) or len(key) != 2 or not all(_is_index(k) for k in key):
            raise _InvalidAllocationError("invalid flow key")
        uid, qci = key
        if uid not in grid.granted or not _is_index(bits):
            raise _InvalidAllocationError("invalid flow owner or budget")
        if uid not in raw.ue_prbs:
            raise _InvalidAllocationError("flow without UE allocation")
        if not any(b.qci == qci for b in views.buffers.get_status(uid)):
            raise _InvalidAllocationError("unknown QCI")
        totals[uid] = totals.get(uid, 0) + int(bits)
    return totals


def _validate_budgets(result, totals, grid, views, multiplexing, subband, invalid, mcs_by_ue=None):
    caps = result.ue_capacity_bits
    if caps is None:
        if not subband and multiplexing is None:
            return
        caps = result.ue_capacity_bits = {}
    for uid, bits in caps.items():
        if not _is_index(bits) or bool(bits) != bool(result.ue_prbs[uid]):
            invalid.add(uid)
    for uid, indices in result.ue_prbs.items():
        if uid in invalid:
            continue
        if not indices:
            if totals.get(uid, 0):
                invalid.add(uid)
            continue
        physical = _capacity_bits(uid, indices, grid, views, subband)
        limit = caps.setdefault(uid, physical)
        if not 0 < limit <= physical or totals.get(uid, 0) > limit:
            invalid.add(uid)
            continue
        if multiplexing is not None:
            if mcs_by_ue is not None and uid not in mcs_by_ue:
                invalid.add(uid)
                continue
            tb_bits = (min(limit, get_tbs_bits(mcs_by_ue[uid], len(indices)))
                       if mcs_by_ue is not None else limit)
            grants = _validated_grants(
                multiplexing, uid, GLOBALS.bits_to_bytes(tb_bits),
                views.buffers.get_status(uid), result.flow_budget_bits, views,
            )
            if grants:
                result.ue_grants[uid] = grants
            else:
                invalid.add(uid)


def _validate_allocation(raw, eligible, grid, views, *, proposal, multiplexing,
                         subband=True, mcs_by_ue=None):
    """Вернуть проверенную копию, не изменяя исходный результат и сетку."""
    invalid = set()
    try:
        if views.max_dl_ue_tti and len(grid.granted) > views.max_dl_ue_tti:
            raise _InvalidAllocationError("UE quota exceeded")
        if proposal:
            result = _validate_proposal(raw, eligible, grid)
        else:
            result = _validate_pair(raw, eligible, grid, invalid)
        totals = _flow_totals(raw, grid, views, multiplexing) if result.flow_budget_bits is not None else {}
        _validate_budgets(result, totals, grid, views, multiplexing, subband, invalid, mcs_by_ue)
        if proposal and invalid:
            raise _InvalidAllocationError("inconsistent proposal")
    except _InvalidAllocationError as exc:
        logging.getLogger(__name__).warning("TTI %s rejected allocation: %s", views.tti, exc)
        return AllocationResult({uid: [] for uid in eligible})

    if invalid:
        logging.getLogger(__name__).warning("TTI %s rejected UE %s", views.tti, invalid)
        for uid in invalid:
            result.ue_prbs[uid] = []
            if result.ue_capacity_bits is not None:
                result.ue_capacity_bits.pop(uid, None)
    if result.flow_budget_bits is not None:
        result.flow_budget_bits = {
            k: v for k, v in result.flow_budget_bits.items() if k[0] not in invalid
        }
    return result
