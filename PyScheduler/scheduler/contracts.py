"""Контракты планировщика, состояние и адаптеры модулей симулятора."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple

import GLOBALS
from AMC import AdaptiveModulationAndCoding
from AMC import is_valid_cqi as _is_valid_cqi
from TRAFFIC_MODEL import QCI

if TYPE_CHECKING:
    from .core import SchedulerInterface


@dataclass(slots=True)
class SchedulingGrant:
    """
    Структура, описывающая результат планирования извлечения данных из
    буферов UE.

    Attributes:
        ue_id (int): Уникальный идентификатор UE.
        num_bytes (int): Размер данных, которые необходимо извечь из буфера (байты).
        lcid (Optional[int], optional): Идентификатор логического канала.
        ndi (bool): Флаг New Data Indicator.
        harq_process_id (int): Идентификатор HARQ-процесса.
        rv (int): Redundancy Version, определяет версию кодирования при
        HARQ-ретрансляции.

    """
    ue_id: int
    num_bytes: int
    lcid: Optional[int] = None
    ndi: bool = True
    harq_process_id: int = 0
    rv: int = 0

    def __post_init__(self):
        """
        Валидация после инициализации объекта.

        Raises:
            ValueError: Если размер извлекаемых данных отрицательный или значение
            redundancy version выходит за допустимый диапазон.

        """
        if self.num_bytes < 0:
            raise ValueError(
                f"The num bytes cannot be negative. "
                f"The obtained value: {self.num_bytes}"
            )

        if not (0 <= self.rv <= 3):
            raise ValueError(
                f"The redundancy version value must be between 0 and 3. "
                f"The obtained value: {self.rv}"
            )

    def to_dict(self) -> Dict:
        """
        Преобразование объекта в словарь.

        Returns:
            Dict: Словарь с параметрами гранта:
                ue_id int - Уникальный идентификатор UE.
                num_bytes: int - Размер данных, которые необходимо извечь из буфера (байты).
                lcid: Optional[int] - Идентификатор логического канала.
                ndi: bool - Флаг New Data Indicator.
                harq_process_id: int - Идентификатор HARQ-процесса.
                rv: int - Redundancy Version, определяет версию кодирования при
                HARQ-ретрансляции.

        """
        return {
            'ue_id': self.ue_id,
            'num_bytes': self.num_bytes,
            'lcid': self.lcid,
            'harq_process_id': self.harq_process_id,
            'ndi': self.ndi,
            'rv': self.rv
        }


def _resolve_rbg_cqi(sb_cqi_list: Any, rbg_idx: int, wb_cqi: int) -> int:
    """Вернуть валидный SB CQI (1..15) для RBG либо fallback на WB CQI (иначе 0)."""
    if isinstance(sb_cqi_list, list) and rbg_idx < len(sb_cqi_list):
        sb_val = sb_cqi_list[rbg_idx]
        if _is_valid_cqi(sb_val):
            return sb_val
    return wb_cqi if _is_valid_cqi(wb_cqi) else 0


@dataclass(slots=True)
class SchedulerState:
    """Явное состояние ротации планировщика (шаги M2a/M2b)."""

    rr_ue_offset: int = 0
    rr_rbg_offset: int = 0
    ue_last_served: Dict[int, int] = field(default_factory=dict)
    rr_seq: int = 0


class CqiView(Protocol):
    """Контракт чтения широкополосного (WB) и подполосного (SB) CQI."""

    def get_wb(self, ue_id: int) -> int:
        """Вернуть WB CQI пользователя (1..15 или 0 при отсутствии отчёта)."""

    def get_sb(self, ue_id: int) -> List[int]:
        """Вернуть список SB CQI по RBG (пустой список вне FD-режима)."""


class GridView(Protocol):
    """Контракт доступа к геометрии и аллокации RBG ресурсной сетки LTE."""

    @property
    def rb_per_slot(self) -> int:
        """Количество ресурсных блоков в одном слоте."""

    def rbg_size(self) -> int:
        """Вернуть размер одной группы ресурсных блоков (RBG) в RB."""

    def rbg_indices(self, rbg_idx: int) -> List[int]:
        """Вернуть список частотных индексов RB, входящих в указанный RBG."""

    def allocate_rbg(self, tti: int, rbg_idx: int, ue_id: int) -> bool:
        """Попытаться выделить RBG пользователю на заданном TTI."""

    def snapshot_free(self, tti: int) -> Tuple[int, ...]:
        """Вернуть отсортированный кортеж свободных PRB на TTI без мутации сетки."""


class AmcView(Protocol):
    """Контракт расчёта канальной ёмкости через модуль AMC."""

    def bits_per_rb(self, cqi: int, n_ports: int = 1) -> int:
        """Вернуть число бит на один RB для заданного CQI и числа портов."""


class BuffersView(Protocol):
    """Контракт чтения состояния буферов базовой станции."""

    def has_buffer(self, ue_id: int) -> bool:
        """Проверить наличие буфера для указанного UE."""

    def get_status(self, ue_id: int) -> List:
        """Вернуть список состояний логических каналов (BufferStatus) для UE."""


class StatsView(Protocol):
    """Контракт чтения статистики throughput и параметров QoS."""

    def ue_throughput(self, ue_id: int) -> float:
        """Вернуть исторический средний throughput UE в бит/с (0.0, если нет)."""

    def qci_throughput(self, ue_id: int, qci: int) -> float:
        """Вернуть средний throughput потока (UE, QCI) в бит/с."""

    def gbr_of(self, qci: int, ue_id: Optional[int] = None, lcid: Optional[int] = None) -> Optional[float]:
        """
        Вернуть целевой GBR потока в бит/с (None для non-GBR).

        ue_id и lcid идентифицируют конкретный bearer, чтобы GBR можно было
        привязать к потоку, а не только к классу QCI.
        """

    def is_gbr(self, qci: int, ue_id: Optional[int] = None, lcid: Optional[int] = None) -> bool:
        """Проверить, относится ли поток (ue_id, lcid, qci) к GBR."""

    def delay_budget_of(self, qci: int) -> int:
        """Вернуть максимально допустимую задержку пакета (PDB) для QCI в мс."""


class ReadOnlyStateView(Protocol):
    """Контракт чтения смещений ротации для ранкеров (только чтение)."""

    def get_rr_ue_offset(self) -> int:
        """Прочитать текущее смещение ротации очереди пользователей."""

    def get_rr_rbg_offset(self) -> int:
        """Прочитать текущее смещение ротации по RBG."""

    def get_ue_last_served(self, ue_id: int) -> int:
        """Вернуть номер последнего обслуживания UE или -1."""


class StateView(ReadOnlyStateView, Protocol):
    """Контракт чтения и обновления смещений ротации для аллокаторов."""

    def set_rr_ue_offset(self, offset: int) -> None:
        """Обновить смещение ротации очереди пользователей."""

    def set_rr_rbg_offset(self, offset: int) -> None:
        """Обновить смещение ротации по RBG."""

    def record_ue_served(self, ue_id: int) -> None:
        """Зафиксировать выдачу ресурса абоненту."""


class ResourcePrefilter(Protocol):
    """Контракт стратегии предварительной оценки загрузки PDSCH (шаг M1a)."""

    def prefilter(
        self,
        priority_list: List[Dict],
        tti: int,
        cqi: CqiView,
        grid: GridView,
        amc: AmcView,
        verbose: bool = False,
    ) -> List[Dict]:
        """Отфильтровать список приоритетов с учётом ёмкости PDSCH."""


class DefaultPrefilter:
    """Базовая оценка PDSCH; прекращает отбор, когда оценка покрывает всю полосу."""

    __slots__ = ()

    def prefilter(
        self,
        priority_list: List[Dict],
        tti: int,
        cqi: CqiView,
        grid: GridView,
        amc: AmcView,
        verbose: bool = False,
    ) -> List[Dict]:
        total_rb = grid.rb_per_slot
        estimated_rb = 0.0
        selected_ues = []
        for user in priority_list:
            if selected_ues and estimated_rb >= total_rb:
                if verbose:
                    remaining = len(priority_list) - len(selected_ues)
                    pct = (estimated_rb / total_rb * 100) if total_rb > 0 else 0.0
                    print(
                        f"[SCHEDULER TTI {tti}] PDSCH estimation threshold reached "
                        f"({estimated_rb:.0f}/{total_rb} RB = {pct:.1f}%), "
                        f"{remaining} UE excluded"
                    )
                break

            ue_id = user['UE_ID']
            wb_cqi = cqi.get_wb(ue_id)
            if not _is_valid_cqi(wb_cqi):
                continue
            bits_per_rb = amc.bits_per_rb(wb_cqi)
            if bits_per_rb <= 0:
                continue
            buffer_bits = GLOBALS.bytes_to_bits(user.get('bs_buffer_size', 0))
            rb_needed = min(math.ceil(buffer_bits / bits_per_rb), total_rb)

            selected_ues.append(user)
            estimated_rb = min(estimated_rb + rb_needed, float(max(total_rb, 0)))

        if verbose and selected_ues:
            excluded = len(priority_list) - len(selected_ues)
            pct = (estimated_rb / total_rb * 100) if total_rb > 0 else 0.0
            print(
                f"[SCHEDULER TTI {tti}] After estimation: "
                f"{len(selected_ues)} UE selected, {excluded} UE excluded"
            )
            print(
                f"[SCHEDULER TTI {tti}] Estimated PDSCH: "
                f"{estimated_rb:.0f}/{total_rb} RB ({pct:.1f}%)"
            )

        return selected_ues


class PassThroughPrefilter:
    """Стратегия пропуска предварительной оценки PDSCH (RR, FD, QoS)."""

    __slots__ = ("_reason",)

    def __init__(self, reason: str = "per-RBG selection"):
        self._reason = reason

    def prefilter(
        self,
        priority_list: List[Dict],
        tti: int,
        cqi: CqiView,
        grid: GridView,
        amc: AmcView,
        verbose: bool = False,
    ) -> List[Dict]:
        if verbose:
            print(f"[SCHEDULER TTI {tti}] PDSCH estimation: SKIPPED ({self._reason})")
            print(
                f"[SCHEDULER TTI {tti}] After estimation: "
                f"{len(priority_list)} UE selected, 0 UE excluded"
            )
        return priority_list


class LegacyCqiView:
    """Временный адаптер чтения CQI поверх кэша cqi_map планировщика."""

    __slots__ = ("_scheduler",)

    def __init__(self, scheduler: "SchedulerInterface"):
        self._scheduler = scheduler

    def get_wb(self, ue_id: int) -> int:
        return self._scheduler._get_wb_cqi(ue_id)

    def get_sb(self, ue_id: int) -> List[int]:
        # Возвращаем копию, чтобы стратегии не мутировали список внутри CQIMap.
        return list(self._scheduler._get_sb_cqi(ue_id))


class LegacyGridView:
    """Временный адаптер ресурсной сетки поверх RES_GRID_LTE."""

    __slots__ = ("_grid",)

    def __init__(self, grid):
        self._grid = grid

    @property
    def rb_per_slot(self) -> int:
        return self._grid.rb_per_slot

    def rbg_size(self) -> int:
        return self._grid.GET_RBG_SIZE()

    def rbg_indices(self, rbg_idx: int) -> List[int]:
        return self._grid.GET_RBG_INDICES(rbg_idx)

    def allocate_rbg(self, tti: int, rbg_idx: int, ue_id: int) -> bool:
        return self._grid.ALLOCATE_RBG(tti, rbg_idx, ue_id)

    def snapshot_free(self, tti: int) -> Tuple[int, ...]:
        """Вернуть отсортированный кортеж свободных PRB на TTI без мутации сетки."""
        get_free = getattr(self._grid, "GET_FREE_RB_FOR_TTI", None)
        free = get_free(tti) if callable(get_free) else None
        if isinstance(free, list):
            if len(free) == 2 * self.rb_per_slot:
                return tuple(range(self.rb_per_slot))
            counts = [0] * self.rb_per_slot
            for rb in free:
                counts[rb.freq_idx] += 1
            return tuple(i for i, count in enumerate(counts) if count == 2)

        # Совместимость с сетками, предоставляющими доступ только по одному RB.
        slots = (f"sub_{tti % 10}_slot_0", f"sub_{tti % 10}_slot_1")
        return tuple(i for i in range(self.rb_per_slot)
                     if all((rb := self._grid.GET_RB(tti, slot, i)) is not None
                            and rb.CHCK_RB() for slot in slots))


class LegacyAmcView:
    """Временный адаптер расчёта ёмкости поверх AdaptiveModulationAndCoding."""

    __slots__ = ("_amc",)

    def __init__(self, amc: AdaptiveModulationAndCoding):
        self._amc = amc

    def bits_per_rb(self, cqi: int, n_ports: int = 1) -> int:
        if n_ports == 1:
            return self._amc.GET_BITS_PER_RB(cqi)
        return self._amc.GET_BITS_PER_RB(cqi, n_ports=n_ports)


class LegacyBuffersView:
    """Временный адаптер чтения буферов поверх менеджера буферов БС."""

    __slots__ = ("_buffer_manager",)

    def __init__(self, buffer_manager):
        self._buffer_manager = buffer_manager

    def has_buffer(self, ue_id: int) -> bool:
        return self._buffer_manager.ue_has_buffer(ue_id)

    def get_status(self, ue_id: int) -> List:
        return self._buffer_manager.get_buffer_status(ue_id)


class LegacyStatsView:
    """Временный адаптер чтения статистики UE, QCI-трекера и профилей QoS."""

    __slots__ = ("_ues", "_tracker")

    def __init__(self, ues_by_id: Dict[int, Any], buffer_manager=None):
        self._ues = dict(ues_by_id)
        self._tracker = (
            getattr(buffer_manager, "qci_tput_tracker", None)
            if buffer_manager is not None
            else None
        )

    def ue_throughput(self, ue_id: int) -> float:
        """Проверять метрику только при запросе средней скорости конкретного UE."""
        if ue_id not in self._ues:
            return 0.0
        ue = self._ues[ue_id]
        try:
            return ue.average_throughput
        except AttributeError as exc:
            raise TypeError(
                f"UE {ue_id}: expected a UE object with 'average_throughput', "
                f"got {type(ue).__name__}."
            ) from exc

    def qci_throughput(self, ue_id: int, qci: int) -> float:
        if self._tracker is None:
            return 0.0
        return self._tracker.get_average_throughput(ue_id, qci)

    def gbr_of(self, qci: int, ue_id: Optional[int] = None, lcid: Optional[int] = None) -> Optional[float]:
        return GLOBALS.QCI_PROFILES.get(qci, {}).get("gbr")

    def is_gbr(self, qci: int, ue_id: Optional[int] = None, lcid: Optional[int] = None) -> bool:
        return GLOBALS.is_gbr(qci)

    def delay_budget_of(self, qci: int) -> int:
        return QCI(qci).get_delay_budget()


class LegacyReadOnlyStateView:
    """Временный адаптер чтения смещений ротации планировщика."""

    __slots__ = ("_scheduler",)

    def __init__(self, scheduler: "SchedulerInterface | SchedulerState"):
        self._scheduler = scheduler

    @property
    def _state(self) -> SchedulerState:
        return getattr(self._scheduler, "state", self._scheduler)

    def get_rr_ue_offset(self) -> int:
        return self._state.rr_ue_offset

    def get_rr_rbg_offset(self) -> int:
        return self._state.rr_rbg_offset

    def get_ue_last_served(self, ue_id: int) -> int:
        """Прочитать монотонный индекс последнего обслуживания UE."""
        return self._state.ue_last_served.get(ue_id, -1)


class LegacyStateView(LegacyReadOnlyStateView):
    """Временный адаптер чтения и записи смещений ротации для аллокаторов."""

    __slots__ = ()

    def set_rr_ue_offset(self, offset: int) -> None:
        if not hasattr(self._scheduler, "rr_ue_offset"):
            raise AttributeError("Scheduler does not own rr_ue_offset")
        self._scheduler.rr_ue_offset = offset

    def set_rr_rbg_offset(self, offset: int) -> None:
        if not hasattr(self._scheduler, "rr_rbg_offset"):
            raise AttributeError("Scheduler does not own rr_rbg_offset")
        self._scheduler.rr_rbg_offset = offset

    def record_ue_served(self, ue_id: int) -> None:
        """Зафиксировать факт обслуживания UE в state планировщика."""
        if not hasattr(self._scheduler, "rr_ue_offset"):
            raise AttributeError("Scheduler does not own RR state")
        self._state.rr_seq += 1
        self._state.ue_last_served[ue_id] = self._state.rr_seq


class _ReadOnlyGridView(LegacyGridView):
    """На этапах ранжирования и предфильтрации сетка доступна только для чтения."""

    __slots__ = ()

    def allocate_rbg(self, tti: int, rbg_idx: int, ue_id: int) -> bool:
        raise PermissionError("Only the allocator may reserve an RBG")


@dataclass(frozen=True, slots=True)
class SchedulingViews:
    """Неизменяемый снимок view-адаптеров и параметров TTI для стратегий (M3)."""

    tti: int
    cqi: CqiView
    grid: GridView
    amc: AmcView
    buffers: BuffersView
    stats: StatsView
    max_dl_ue_tti: Optional[int] = None
    prioritized_count: int = 0
    verbose: bool = False


class UserRanker(Protocol):
    """Контракт стратегии первичного ранжирования кандидатов UE (M3)."""

    channel_awareness: Tuple[str, ...]

    def rank(
        self,
        windowed_ues: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> List[Dict]:
        """Рассчитать и записать поле 'priority' для кандидатов окна."""


@dataclass(slots=True)
class AllocationResult:
    """Результат этапа 6. Оба необязательных бюджета измеряются в битах."""

    ue_prbs: Dict[int, List[int]]
    ue_capacity_bits: Optional[Dict[int, int]] = None
    flow_budget_bits: Optional[Dict[Tuple[int, int], int]] = None
    # Формирует оркестратор после проверки бюджетов, до подтверждения выдач.
    ue_grants: Dict[int, List[SchedulingGrant]] = field(default_factory=dict, init=False)


class LegacyAllocationAdapter:
    """Сохранить контракт allocate() существующих стратегий."""

    @staticmethod
    def normalize(raw) -> AllocationResult:
        if isinstance(raw, AllocationResult):
            return raw
        if isinstance(raw, dict):
            return AllocationResult(raw)
        raise TypeError("Allocator must return a PRB mapping or AllocationResult")


class ResourceAllocator(ABC):
    """Базовый абстрактный класс стратегии предфильтрации и аллокации RBG (M3)."""

    channel_awareness: Tuple[str, ...] = ("WB",)
    uses_rr_state: bool = False
    requires_multiplexing: bool = False
    requires_layered_buffer: bool = False
    prefilter_strategy: Optional[ResourcePrefilter] = None

    def prefilter(
        self,
        priority_list: List[Dict],
        views: SchedulingViews,
    ) -> List[Dict]:
        """Использовать предфильтр алгоритма, если он задан."""
        if self.prefilter_strategy is None:
            return priority_list
        return self.prefilter_strategy.prefilter(
            priority_list, views.tti, views.cqi, views.grid, views.amc, verbose=views.verbose
        )

    def on_pdcch_blocked_all(
        self,
        eligible_count: int,
        state: StateView,
    ) -> None:
        """Хук обработки полного отказа PDCCH в TTI."""
        return None

    @abstractmethod
    def allocate(
        self,
        tti: int,
        ues_with_pdcch: List[Dict],
        eligible_ues: List[Dict],
        views: SchedulingViews,
        state: StateView,
    ) -> Dict[int, List[int]]:
        """Распределить RBG между UE, получившими PDCCH."""


    def allocate_result(self, tti, ues_with_pdcch, eligible_ues, views, state):
        """Прежние стратегии возвращают только списки PRB."""
        return self.allocate(tti, ues_with_pdcch, eligible_ues, views, state)


DEFAULT_GROUPING_PARAMETER = 50


@dataclass(slots=True)
class _HolGrouping:
    size: int


class GroupedStrategy:
    """Ранкер и аллокатор BasicQosAware используют общую ширину HOL-группы."""

    __slots__ = ("_grouping",)

    def __init__(self, grouping_parameter: int = DEFAULT_GROUPING_PARAMETER):
        self._grouping = _HolGrouping(_validate_grouping_parameter(grouping_parameter))

    @property
    def grouping_parameter(self) -> int:
        return self._grouping.size

    @grouping_parameter.setter
    def grouping_parameter(self, value: int) -> None:
        self._grouping.size = _validate_grouping_parameter(value)

    def share_grouping(self, other: "GroupedStrategy") -> None:
        if self.grouping_parameter != other.grouping_parameter:
            raise ValueError("Both strategies must use the same grouping_parameter")
        self._grouping = other._grouping


def _validate_grouping_parameter(value: int) -> int:
    if not GLOBALS.is_integer(value) or value <= 0:
        raise ValueError(f"grouping_parameter must be a positive integer, got {value!r}")
    return int(value)


def _wb_bits_per_rb(ue_id: int, views: SchedulingViews) -> int:
    """Оценить ёмкость PRB по валидному WB CQI."""
    cqi = views.cqi.get_wb(ue_id)
    return views.amc.bits_per_rb(int(cqi)) if _is_valid_cqi(cqi) else 0


def _total_rbgs(grid: GridView) -> int:
    """Вычислить общее количество RBG в одном слоте по геометрии сетки."""
    rbg_size = grid.rbg_size()
    return (grid.rb_per_slot + rbg_size - 1) // rbg_size


def _sigmoid_delay_function(hol_delay: int, packet_delay_budget: int) -> float:
    """Рассчитать сигмоидную функцию срочности по HOL-задержке и PDB (мс)."""
    par_a = 0.045
    par_c = 10
    par_d = 2 * packet_delay_budget / 3
    return par_c / (1 + math.exp(-par_a * (hol_delay - par_d)))


class MultiplexingPolicy(Protocol):
    """Контракт стратегии мультиплексирования логических каналов (M7b)."""

    def multiplex(
        self,
        tti: int,
        ue_id: int,
        tb_size: int,
        buffer_status_list: List,
        flow_budget_bits: Dict[Tuple[int, int], int],
        views: SchedulingViews,
    ) -> List[SchedulingGrant]:
        """Сформировать список SchedulingGrant для UE в пределах tb_size."""


@dataclass(frozen=True, slots=True)
class AllocationProposal:
    """Предложение до резервирования. Индексы PRB задаются полными RBG."""

    ue_prbs: Dict[int, Tuple[int, ...]]
    flow_budget_bits: Optional[Dict[Tuple[int, int], int]] = None


class CustomSchedulingPolicy(Protocol):
    """План после PDCCH. Запись в сетку остаётся за оркестратором."""

    def propose(
        self,
        tti: int,
        eligible_ues: List[Dict],
        ues_with_pdcch: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> AllocationProposal: ...
