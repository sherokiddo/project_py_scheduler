"""Этапы планирования, PDCCH и совместимые конструкторы планировщиков."""

import logging
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

import GLOBALS
from AMC import AdaptiveModulationAndCoding, McsSelectionInput
from AMC import is_valid_cqi as _is_valid_cqi
from BS_MODULE import BaseStation
from DL_BUFFER_PROCESSOR import DlBufferProcessor

from .contracts import (
    AllocationResult,
    CustomSchedulingPolicy,
    LegacyAmcView,
    LegacyBuffersView,
    LegacyCqiView,
    LegacyGridView,
    LegacyReadOnlyStateView,
    LegacyStateView,
    LegacyStatsView,
    MultiplexingPolicy,
    ResourceAllocator,
    ResourcePrefilter,
    SchedulerState,
    SchedulingGrant,
    SchedulingViews,
    UserRanker,
    _ReadOnlyGridView,
    _sigmoid_delay_function,
)
from .rankers import BestCQIRanker
from .registry import SCHEDULER_REGISTRY
from .validation import (
    _AllocationGridView,
    _RollbackError,
    _validate_allocation,
    _validated_grants,
)


def default_lcid_for_bearer(bearer_id: int) -> int:
    """Сопоставить DRB и LCID по принятому в проекте смещению для SRB.

    Args:
        bearer_id (int): Идентификатор DRB.

    Returns:
        int: Идентификатор логического канала.
    """
    return bearer_id + GLOBALS.SRB_LCID_OFFSET


@dataclass(slots=True)
class CQIMap:
    """
    Датакласс со всей необходимой информацией CQI по каждому UE (ключ).
    На замену словарям и постоянным вызовам UE_MODULE.py
    Также добавляет элемент оптимизации по памяти и периодичность обновления.

    Предполагаемый жизненный цикл:
    - Created: Первый CQI Report - регистрация на BS
    - Updated: Периодический апдейт (по гибкому таймеру, апериодичный - позже)
    - Deleted: UE дерегистрация (истечение таймера - позже)
    """
    wb_cqi: int              # CQI значения [1-15]
    last_wb_update: int      # TTI посл. обновления (для счетчика)
    #wb_timer: int            # TTI таймер обновления

    sb_cqi: List[int]        # Per-RBG CQI [length = num_rbg]
    last_sb_update: int
    #sb_timer: int

    #TODO: вынести ручки для настройки интервалов в симуляцию

#==============================================================================
#                              ИНТЕРФЕЙС МОДУЛЯ
#==============================================================================

class SchedulerInterface:
    """
    Интерфейс для планировщиков ресурсов.
    Использует factory метод "create"
    для выбора конкретных планировщиков без лишнего импорта

    Args:
        lte_grid: Ресурсная сетка LTE
        bs: Базовая станция
        max_dl_ue_tti: Максимум UE за TTI (None = без ограничений)
        pcfich: PCFICH value
        max_dl_cce_allowance: Лимит CCE
        verbose_pdcch: Отладочный вывод для PDCCH
        enable_window: Включить скользящее окно
        window_size: Максимальное число UE в окне
        verbose: Отладочный вывод для всех этапов планирования (default: False)
    """

    requires_layered_buffer = False

    @classmethod
    def _descriptor(cls) -> Tuple:
        """Прямые конструкторы сохраняют исходную пару при замене маршрута фабрики."""
        return getattr(cls, "_default_pair", ("legacy", cls))

    @staticmethod
    def create(algorithm: str, lte_grid, bs: BaseStation, **kwargs):
        """
        Factory method для создания планировщиков по имени алгоритма.

        Позволяет создавать планировщики без знания конкретных классов.
        Удобно для конфигурирования через параметры или файлы.

        Args:
            algorithm: Имя из available_algorithms().
            lte_grid: Ресурсная сетка LTE
            bs: Базовая станция
            **kwargs: Параметры планировщика (max_dl_ue_tti, verbose, etc.)

        Returns:
            SchedulerInterface: Экземпляр конкретного планировщика

        Raises:
            ValueError: Если алгоритм неизвестен
        """
        if algorithm not in SCHEDULER_REGISTRY:
            valid = ", ".join(SCHEDULER_REGISTRY)
            raise ValueError(f"Unknown algorithm '{algorithm}'. Valid algorithms: {valid}")

        match SCHEDULER_REGISTRY[algorithm]:
            case ("custom", policy_cls, *policies) if len(policies) <= 1:
                return SchedulerInterface(
                    lte_grid, bs, custom_policy=policy_cls(), algorithm_name=algorithm,
                    multiplexing=policies[0]() if policies else None, **kwargs,
                )
            case ("legacy", scheduler_cls):
                return scheduler_cls(lte_grid, bs, **kwargs)
            case ("pair", ranker_cls, allocator_cls, *policies) if len(policies) <= 1:
                scheduler_cls = _SCHEDULER_CLASSES.get(algorithm, SchedulerInterface)
                # При замене legacy-маршрута его переопределения скрыли бы новую пару.
                if scheduler_cls._descriptor() != SCHEDULER_REGISTRY[algorithm]:
                    scheduler_cls = SchedulerInterface
                return scheduler_cls(
                    lte_grid, bs, ranker=ranker_cls(), allocator=allocator_cls(),
                    multiplexing=policies[0]() if policies else None,
                    algorithm_name=algorithm, **kwargs,
                )
            case _:
                raise ValueError(f"Invalid scheduler descriptor for '{algorithm}'")

    @staticmethod
    def available_algorithms():
        """Вернуть имена алгоритмов в порядке регистрации."""
        return list(SCHEDULER_REGISTRY)

    @staticmethod
    def algorithm_requires_layered_buffer(algorithm: str) -> bool:
        """Узнать требования зарегистрированной стратегии без её создания."""
        if algorithm not in SCHEDULER_REGISTRY:
            raise ValueError(f"Unknown algorithm '{algorithm}'")
        descriptor = SCHEDULER_REGISTRY[algorithm]
        if descriptor[0] == "legacy":
            components = descriptor[1:]
        elif descriptor[0] == "pair":
            components = descriptor[1:]
            scheduler_cls = _SCHEDULER_CLASSES.get(algorithm)
            if scheduler_cls is not None and scheduler_cls._descriptor() == descriptor:
                components = (*components, scheduler_cls)
        elif descriptor[0] == "custom":
            components = descriptor[1:]
        else:
            raise ValueError(f"Invalid scheduler descriptor for '{algorithm}'")
        return any(getattr(component, "requires_layered_buffer", False) for component in components)

    @property
    def amc(self) -> AdaptiveModulationAndCoding:
        return self._amc

    @amc.setter
    def amc(self, value: AdaptiveModulationAndCoding) -> None:
        """Привязать AMC к этому Scheduler и обновить обе ссылки на адаптер.

        AMC можно создать автономно. При установке он получает источник
        статистики, а явно переданный AmcConfig сохраняет приоритет.
        Экземпляр, уже принадлежащий другому Scheduler, отклоняется.
        """
        # Подмены с собственным контрактом статистики по-прежнему допустимы.
        if issubclass(type(value), AdaptiveModulationAndCoding):
            if value.scheduler is not None and value.scheduler is not self:
                raise ValueError("AMC is already bound to another scheduler")
            value.scheduler = self
        self._amc = value
        self._amc_view = LegacyAmcView(value)
        self.amc_view = self._amc_view
        if hasattr(self, "_dl_processor"):
            self._dl_processor.amc = value

    def __init__(self, lte_grid, bs,
                 max_dl_ue_tti=None,
                 pcfich=2,
                 max_dl_cce_allowance=None,
                 verbose_pdcch=False,
                 window_size=100,
                 enable_window=True,
                 verbose=False,
                 *,
                 lcid_for_bearer: Callable[[int], int] = default_lcid_for_bearer,
                 ranker: Optional["UserRanker"] = None,
                 allocator: Optional["ResourceAllocator"] = None,
                 multiplexing: Optional["MultiplexingPolicy"] = None,
                 custom_policy: Optional["CustomSchedulingPolicy"] = None,
                 algorithm_name: Optional[str] = None):
        if custom_policy is not None:
            if ranker is not None or allocator is not None:
                raise ValueError("custom_policy cannot be combined with a strategy pair")
            if not callable(getattr(custom_policy, "propose", None)):
                raise TypeError("custom_policy must implement propose")
        elif ranker is None and allocator is None:
            # Прямой вызов старого конструктора получает ту же пару, что и create().
            match self._descriptor():
                case ("pair", ranker_cls, allocator_cls, *policies):
                    ranker, allocator = ranker_cls(), allocator_cls()
                    if policies and multiplexing is None:
                        multiplexing = policies[0]()
        if (ranker is None) != (allocator is None):
            raise ValueError("ranker and allocator must be provided together")
        if getattr(allocator, "requires_multiplexing", False) and multiplexing is None:
            raise ValueError("This allocator requires a multiplexing policy")
        if multiplexing is not None and not callable(getattr(multiplexing, "multiplex", None)):
            raise TypeError("Invalid multiplexing policy")
        # StatsManager и SimulationManager подписывают старые алгоритмы именем класса.
        if type(self) is SchedulerInterface and algorithm_name:
            self.algorithm = algorithm_name
        self._multiplexing = multiplexing
        self._custom_policy = custom_policy
        # До PDCCH custom использует общий порядок по WB CQI.
        self._ranker = BestCQIRanker() if custom_policy is not None else ranker
        self._allocator = allocator
        self._has_rr_state = bool(getattr(allocator, "uses_rr_state", False))
        self._active_views = None
        self._tti_binding = None
        self._bound_bs = bs
        self._requires_layered_buffer = any(
            getattr(component, "requires_layered_buffer", False)
            for component in (type(self), ranker, allocator, multiplexing, custom_policy)
        )
        self._check_buffer_mode(bs)

        self.lte_grid = lte_grid
        self.lte_grid.SET_BS(bs)
        self.amc = AdaptiveModulationAndCoding(self)
        self.pdcch_manager = PDCCHManager(bandwidth=lte_grid.bandwidth,
            pcfich=pcfich,
            max_dl_cce_allowance=max_dl_cce_allowance,
            verbose=verbose_pdcch)

        self.max_dl_ue_tti = max_dl_ue_tti
        self.enable_window = enable_window
        self.active_ue_window = []
        self.window_size = window_size

        self._last_eligible_ue_count = 0
        self._last_allocated_rb_count = 0
        self._last_active_ue_count = 0
        self._last_tti = -1
        self._last_completed_tti = -1
        self._mcs_by_ue: Dict[int, int] = {}
        self._last_allocation = None
        self._last_users = None
        self._last_priority_list = []
        self._last_prioritized_users = []

        self._last_sch_time_us = 0.0
        self._last_priority_calc_time_us = 0.0
        self._last_priority_sort_time_us = 0.0
        self._last_priority_list_size = 0
        self._last_priority_list_full = []
        self._last_avg_priority_value = 0.0
        self._last_pdcch_blocked_count = 0

        self.last_ue_transmitted_bits = {}
        self._last_allocation_result = None
        self._last_ue_capacity_bits: Dict[int, int] = {}
        self.last_dl_batch = None
        self._last_served_lcid: Dict[int, int] = {}
        self._lcid_for_bearer = lcid_for_bearer
        buffers = bs.buffer_manager
        self._dl_processor = DlBufferProcessor(
            buffers,
            self.amc,
            prb_limit=lte_grid.rb_per_slot,
            lcid_for_bearer=None if bs.use_simple_buffer else self._lcid_for_bearer,
        )

        self.cqi_map: Dict[int, CQIMap] = {}
        self.wb_cqi_upd_interval = 1
        self.sb_cqi_upd_interval = 1

        self.verbose = verbose

        self.harq_manager = None  # Заготовка для HARQ
        self.state = SchedulerState()
        self._cqi_view = LegacyCqiView(self)
        self._grid_view = LegacyGridView(self.lte_grid)
        self._ro_grid_view = _ReadOnlyGridView(self.lte_grid)
        self._ro_state_view = LegacyReadOnlyStateView(self)
        self._rw_state_view = LegacyStateView(self)
        self._legacy_prefilter = None

        if self.verbose:
            print(f"[SCHEDULER] Initialized {algorithm_name or self.__class__.__name__}")

    @property
    def rr_ue_offset(self) -> int:
        """Смещение ротации очереди пользователей при использовании state-аллокатора."""
        if not self._has_rr_state:
            raise AttributeError(f"{type(self).__name__} does not own rr_ue_offset")
        return self.state.rr_ue_offset

    @rr_ue_offset.setter
    def rr_ue_offset(self, value: int) -> None:
        if not self._has_rr_state:
            raise AttributeError(f"{type(self).__name__} does not own rr_ue_offset")
        self.state.rr_ue_offset = value

    @property
    def rr_rbg_offset(self) -> int:
        """Смещение ротации по RBG при использовании state-аллокатора."""
        if not self._has_rr_state:
            raise AttributeError(f"{type(self).__name__} does not own rr_rbg_offset")
        return self.state.rr_rbg_offset

    @rr_rbg_offset.setter
    def rr_rbg_offset(self, value: int) -> None:
        if not self._has_rr_state:
            raise AttributeError(f"{type(self).__name__} does not own rr_rbg_offset")
        self.state.rr_rbg_offset = value

    @property
    def prefilter_strategy(self) -> Optional["ResourcePrefilter"]:
        """Совместимый доступ к единственному предфильтру алгоритма."""
        if self._allocator is not None:
            return self._allocator.prefilter_strategy
        return self._legacy_prefilter

    @prefilter_strategy.setter
    def prefilter_strategy(self, value: Optional["ResourcePrefilter"]) -> None:
        if self._allocator is not None:
            self._allocator.prefilter_strategy = value
        else:
            self._legacy_prefilter = value

    def _check_buffer_mode(self, bs):
        if self._requires_layered_buffer and bs.use_simple_buffer:
            raise ValueError("This scheduler requires LayeredBufferManager")

    def _current_buffers(self):
        binding = getattr(self, "_tti_binding", None)
        return binding[1] if binding is not None else self.lte_grid.bs.buffer_manager

    def _uses_simple_buffer(self):
        binding = getattr(self, "_tti_binding", None)
        return binding[2] if binding is not None else self.lte_grid.bs.use_simple_buffer

    def _assert_tti_binding(self):
        if self._tti_binding is None:
            return
        bs, buffers, simple = self._tti_binding
        current_bs = self.lte_grid.bs
        if current_bs is not bs or current_bs.buffer_manager is not buffers or current_bs.use_simple_buffer != simple:
            raise RuntimeError("BaseStation binding may change only between TTIs")

    def _make_views(self, tti: int, users: List[Dict]) -> "SchedulingViews":
        """Собрать представления текущего TTI с актуальными AMC и буферами БС."""
        buffers = self._current_buffers()
        ues = {user["UE_ID"]: user["ue"] for user in users if user.get("ue") is not None}
        return SchedulingViews(
            tti=tti,
            cqi=self._cqi_view,
            grid=self._ro_grid_view,
            amc=self._amc_view,
            buffers=LegacyBuffersView(buffers),
            stats=LegacyStatsView(ues, buffer_manager=buffers),
            max_dl_ue_tti=self.max_dl_ue_tti,
            prioritized_count=len(users),
            verbose=self.verbose,
        )

    def schedule(self, tti: int, users: List[Dict]) -> Dict:
        """Распределить DL-ресурсы и обработать очереди за один TTI.

        Номер TTI должен быть неотрицательным целым числом и строго возрастать.
        Повторный или более ранний TTI вызывает ValueError до сброса отчёта
        и изменения CCE. При смене менеджера очередей обработчик получает
        актуальные очереди и отображение LCID до отбора UE.

        Для каждого UE активного окна AMC выбирает MCS до ранжирования.
        После расчёта приоритетов и назначения PDCCH и PDSCH
        метод вызывает _process_buffers() и обновляет статистику. Если
        назначений нет, _complete_empty_dl_tti() учитывает нулевую передачу.

        Args:
            tti (int): Номер нового интервала планирования.
            users (List[Dict]): Состояния UE и их отчёты CQI.

        Returns:
            Dict: Назначения, статистика, bitmap, pdcch_stats и кортеж
            transport_blocks. При отсутствии данных кортеж пуст.

        Raises:
            ValueError: Номер TTI недопустим или уже использован.
            BufferProcessingError: Ошибка обработки очередей UE.
        """
        if self._tti_binding is not None:
            raise RuntimeError("schedule() is not reentrant")
        if not GLOBALS.is_integer(tti) or tti < 0:
            raise ValueError("TTI должен быть неотрицательным целым числом")
        tti = int(tti)
        if tti <= self._last_tti:
            raise ValueError(f"TTI {tti} уже обработан или был начат")

        users = [dict(user) for user in users]
        for user in users:
            uid = user["UE_ID"]
            if not GLOBALS.is_integer(uid) or uid < 0:
                raise ValueError("UE_ID must be a nonnegative integer")
            user["UE_ID"] = int(uid)
        if len({user["UE_ID"] for user in users}) != len(users):
            raise ValueError("Duplicate UE_ID in schedule()")

        bs = self.lte_grid.bs
        self._check_buffer_mode(bs)
        buffers = bs.buffer_manager
        simple = bs.use_simple_buffer
        lcid_for_bearer = None if simple else self._lcid_for_bearer
        if (bs is not self._bound_bs or buffers is not self._dl_processor.buffers
                or lcid_for_bearer is not self._dl_processor.lcid_for_bearer):
            self._bound_bs = bs
            self._dl_processor.buffers = buffers
            self._dl_processor.lcid_for_bearer = lcid_for_bearer
            self._last_served_lcid.clear()

        t_sch_start = time.perf_counter()
        self._last_tti = tti
        self._tti_binding = (bs, buffers, simple)
        try:
            result = self._schedule_tti(tti, users, t_sch_start)
            self._last_completed_tti = tti
            return result
        finally:
            self._tti_binding = None

    def _schedule_tti(self, tti: int, users: List[Dict], t_sch_start: float) -> Dict:
        """Выполнить принятый TTI, включая обработку пустых очередей.

        Args:
            tti: Номер текущего интервала.
            users: Входные данные UE до копирования.
            t_sch_start: Момент начала измерения времени планирования.

        Returns:
            Результат планирования и сформированные транспортные блоки.
        """
        self.last_dl_batch = None
        self.last_ue_transmitted_bits = {}
        self._last_allocation_result = None
        self._last_ue_capacity_bits = {}
        self._mcs_by_ue.clear()

        # ЭТАП 0: Preparation and CQI Map Check
        if tti % self.wb_cqi_upd_interval == 0:
            self._refresh_cqi(tti, users)

        # ЭТАП 1: Eligibility checks
        eligible_ues = self._filter_eligible_ues(tti, users)
        if not eligible_ues:
            return self._complete_empty_dl_tti(users)

        # ЭТАП 2: Active window update
        self._update_active_window(eligible_ues)

        # ЭТАП 2.5: Window filtering
        windowed_ues = self.filter_by_window(eligible_ues)
        if not windowed_ues:
            return self._complete_empty_dl_tti(users)

        # Выбор MCS для текущего окна до ранжирования и выдачи ресурсов.
        for user in windowed_ues:
            ue_id = user["UE_ID"]
            context = McsSelectionInput(
                wb_cqi=self._get_wb_cqi(ue_id),
                sb_cqi=tuple(self._get_sb_cqi(ue_id)),
            )
            self._mcs_by_ue[ue_id] = self.amc.select_mcs(context)
            user["mcs"] = self._mcs_by_ue[ue_id]

        # ЭТАП 3: Priority calculation
        if self._ranker is not None:
            view_users = eligible_ues if self._custom_policy is not None else windowed_ues
            self._active_views = self._make_views(tti, view_users)
            if view_users is not windowed_ues:
                self._active_views = replace(self._active_views, prioritized_count=len(windowed_ues))
        try:
            return self._schedule_window(tti, users, eligible_ues, windowed_ues, t_sch_start)
        finally:
            self._active_views = None

    def _schedule_window(
        self, tti: int, users: List[Dict], eligible_ues: List[Dict],
        windowed_ues: List[Dict], t_sch_start: float,
    ) -> Dict:
        """Обработать непустое окно UE до формирования итоговой статистики."""
        t_priority_start = time.perf_counter()

        prioritized_ues = self._calculate_priorities(windowed_ues, tti)
        self._last_prioritized_users = prioritized_ues
        t_priority_end = time.perf_counter()
        priority_calc_time_us = (t_priority_end - t_priority_start) * 1_000_000

        # ЭТАП 4: PList formation
        t_sort_start = time.perf_counter()

        priority_list = self._form_priority_list(prioritized_ues, tti)

        t_sort_end = time.perf_counter()
        priority_sort_time_us = (t_sort_end - t_sort_start) * 1_000_000

        if not priority_list:
            return self._complete_empty_dl_tti(users)

        # Этап 4.5: предфильтрация по стратегии аллокатора
        priority_list_filtered = self._apply_pdsch_estimation(priority_list, tti)

        # ЭТАП 5: PDCCH allocation
        ues_with_pdcch = self._allocate_pdcch(priority_list_filtered)
        attempted = len(ues_with_pdcch) + self._last_pdcch_blocked_count
        if attempted < len(priority_list_filtered):
            # Не учитывать резервных кандидатов после заполнения квоты.
            priority_list_filtered = priority_list_filtered[:attempted]
            attempted_ids = {u["UE_ID"] for u in priority_list_filtered}
            priority_list = [u for u in priority_list if u["UE_ID"] in attempted_ids]
        self._last_priority_list = priority_list_filtered
        self._last_priority_list_full = priority_list
        self._last_priority_list_size = len(priority_list)
        self._last_avg_priority_value = (
            sum(u.get('priority', 0) for u in priority_list) / len(priority_list)
            if priority_list
            else 0.0
        )
        if not ues_with_pdcch:
            self._on_pdcch_blocked_all(len(windowed_ues))
            return self._complete_empty_dl_tti(users, preserve_pdcch_blocked=True)

        # ЭТАП 6: PDSCH allocation
        self._last_ue_capacity_bits = {}
        self._last_allocation_result = None
        try:
            allocation = self._allocate_pdsch(tti, ues_with_pdcch, eligible_ues)
        except _RollbackError as exc:
            self._release_unused_cce(ues_with_pdcch, exc.acquired)
            raise
        except Exception:
            self._release_unused_cce(ues_with_pdcch, {})
            raise
        self._release_unused_cce(ues_with_pdcch, allocation)

        # ЭТАП 7: Buffer processing
        self._process_buffers(tti, users, allocation)

        # ЭТАП 7.5: Stats processing
        allocated_rbs = sum(len(rbs) for rbs in allocation.values())
        active_ues = sum(1 for rbs in allocation.values() if len(rbs) > 0)
        self._update_stats(tti, len(eligible_ues), allocated_rbs, active_ues)
        self._last_allocation = allocation.copy()
        self._last_users = users

        t_sch_end = time.perf_counter()
        sch_time_us = (t_sch_end - t_sch_start) * 1_000_000
        self._save_timing_stats(sch_time_us,
                                priority_calc_time_us,
                                priority_sort_time_us,
                                )

        # ЭТАП 8: Result formation
        return self._build_result(allocation, users, eligible_ues, tti)

    def _release_unused_cce(self, ues_with_pdcch, allocation):
        for user in ues_with_pdcch:
            if not allocation.get(user['UE_ID']):
                self.pdcch_manager.release_cce(user['UE_ID'])
                user['allocated_cce'] = 0

    def get_stats(self) -> Dict:
        """
        Получить статистику планировщика за последний TTI.

        Вызывается StatsManager'ом для сбора статистики.
        Возвращает счетчики, обновленные в schedule().

        Returns:
            Dict: {
                "tti": int,                      # Последний обработанный TTI
                "eligible_ue_count": int,        # Кол-во UE в очереди
                "allocated_rb_count": int,       # Всего выделено RB
                "active_ue_count": int,          # Кол-во UE с allocation > 0
                "allocation_efficiency": float   # Среднее RB на одного активного UE
            }
        """
        if self._last_active_ue_count == 0:
            rb_per_ue_avg = 0.0
        else:
            rb_per_ue_avg = self._last_allocated_rb_count / self._last_active_ue_count

        total_rbs = self.lte_grid.rb_per_slot
        prb_utilization_pct = (
            (self._last_allocated_rb_count / total_rbs * 100)
            if total_rbs > 0 else 0.0)

        total_buffer_bytes = 0
        ue_buffer_sizes = {}
        if hasattr(self, '_last_prioritized_users') and self._last_prioritized_users:
            for user in self._last_prioritized_users:
                ue_id = user.get('UE_ID')
                # bs_buffer_size добавляется в _filter_eligible_ues()
                buffer_size = user.get('bs_buffer_size', 0)
                total_buffer_bytes += buffer_size
                if ue_id is not None:
                    ue_buffer_sizes[ue_id] = buffer_size

        stats = {
            'tti': self._last_tti,
            'sch_eligible_ue_count': self._last_eligible_ue_count,
            'sch_active_ue_count': self._last_active_ue_count,
            'dl_rb_allocated_count': self._last_allocated_rb_count,
            'dl_rb_per_ue_avg': round(rb_per_ue_avg, 2),
            'buffer_size_sum_bytes': total_buffer_bytes,
            #TODO: временное решение. избавиться как сделаем buffer.get_stats()
            'dl_prb_utilization_pct': round(prb_utilization_pct, 2),
            'sch_total_time_us': round(self._last_sch_time_us, 2),
            'sch_priority_list': self._last_priority_list_full,
            'sch_priority_calc_time_us': round(self._last_priority_calc_time_us, 2),
            'sch_priority_sort_time_us': round(self._last_priority_sort_time_us, 2),
            'sch_priority_list_size': self._last_priority_list_size,
            'sch_pdcch_blocked_count': self._last_pdcch_blocked_count,
            'sch_avg_priority_value': round(self._last_avg_priority_value, 4),
            "ue_buffer_sizes": ue_buffer_sizes,
            "ue_transmitted_bits": self.last_ue_transmitted_bits.copy()}

        if hasattr(self, '_last_priority_list') and self._last_priority_list:
            stats["ue_priorities"] = {
                u["UE_ID"]: u["priority"]
                for u in self._last_priority_list
            }
        else:
            stats["ue_priorities"] = {}

        return stats

    def _refresh_cqi(self, tti: int, users: List[Dict]) -> None:
        """
        Обновление CQI map.
        Обновляет wideband CQI и SB CQI из ``user['sbb_cqi']``; пустой отчёт
        очищает прежнюю SB-карту.
        Для новых UE создаёт CQIMap entry, для существующих - mutation.
        Вызывается в начале schedule() для синхронизации CQI data.

        Args:
            users: Список всех UE (не filtered!)
            tti: Текущий TTI

        Примечание:
            - WB CQI: берётся из user['cqi'] (индекс 1-15)
            - SB CQI: берётся из user['sbb_cqi'] (List[int])
            - Невалидный CQI (вне [1-15]) сбрасывает существующую запись UE в 0
        """
        for user in users:
            ueid = user.get('UE_ID')
            if ueid is None:
                continue

            cqi = user.get('cqi', 0)

            if _is_valid_cqi(cqi):
                cqi = int(cqi)
                if ueid not in self.cqi_map:
                    self.cqi_map[ueid] = CQIMap(
                        wb_cqi=cqi,
                        last_wb_update=tti,
                        sb_cqi=[],
                        last_sb_update=0
                    )
                    if self.verbose:
                        print(f"[CQI_MAP TTI {tti}] UE {ueid}: Created entry (WB CQI={cqi})")
                else:
                    self.cqi_map[ueid].wb_cqi = cqi
                    self.cqi_map[ueid].last_wb_update = tti

                sb_cqi_list = user.get('sbb_cqi')
                if isinstance(sb_cqi_list, list) and sb_cqi_list:
                    self.cqi_map[ueid].sb_cqi = [
                        int(val) if _is_valid_cqi(val) else 0 for val in sb_cqi_list
                    ]
                    self.cqi_map[ueid].last_sb_update = tti
                else:
                    self.cqi_map[ueid].sb_cqi = []
            elif ueid in self.cqi_map:
                self.cqi_map[ueid].wb_cqi = 0
                self.cqi_map[ueid].last_wb_update = tti
                self.cqi_map[ueid].sb_cqi = []

        if self.verbose and self.cqi_map:
            print(f"[CQI_MAP TTI {tti}] Active entries: {len(self.cqi_map)} UE")

    def _filter_eligible_ues(self, tti: int, users: List[Dict]) -> List[Dict]:
        """
        Фильтрация доступных (допустимых) юзеров.
        Подготовительный этап планирования

        Текущие проверки:
        1. BS buffer существует
        2. Buffer size > 0 (есть данные)
        3. Valid CQI (1-15)
        """
        # Подготовка: Сброс throughput
        for user in users:
            user['ue'].current_dl_throughput = 0

        eligible = []
        buffer_manager = self._current_buffers()

        for user in users:
            ue_id = user['UE_ID']

            # CHECK 1: BS buffer существует?
            if not buffer_manager.ue_has_buffer(ue_id):
                continue # Пропускаем UE без буфера

            # CHECK 2: Получение Buffer status
            buffer_status_list = buffer_manager.get_buffer_status(ue_id)

            buffer_size = 0
            for buffer_status in buffer_status_list:
                buffer_size += buffer_status.buffer_size
            user_cqi = self._get_wb_cqi(ue_id)

            # CHECK 3: Buffer size > 0 и Valid CQI (1-15)
            if buffer_size > 0 and _is_valid_cqi(user_cqi):
                user['bs_buffer_size'] = buffer_size
                eligible.append(user)

            # TODO: Проверка HARQ процессов
            # if harq_manager.all_processes_busy(ue_id):  # Все процессы заняты
            #   continue  # В режиме ретрансляции HARQ не планируем

            # TODO: Проверка DRX state
            # if user['ue'].drx_state == 'SLEEP':  # UE в режиме сна
            #   continue  # В режиме сна не планируем

        # verbose
        if self.verbose:
            print(f"[SCHEDULER TTI {tti}] Eligibility: {len(users)} total -> {len(eligible)} eligible")

        return eligible

    def _update_active_window(self, eligible_ues: List[Dict]) -> None:
        """
        Обновление скользящего окна активных UE.
        Окно размером window_size TTI используется для отслеживания активности UE.
        Скользящее окно очень пригодится, когда количество UE в симуляции намного
        больше, чем десятки. А также для QoS. Ограничивает использование CPU
        Методов скольящего окна существует множество и это проприетарное решение.
        #TODO: Сейчас реализована FIFO-Queue. Можно (и полезно для оптимизации):
            - циклический метод (token ring/cyclic);
            - временной метод (time-based window);
            - экспоненциальный метод (exponential decay);
            - разряженный метод (sparse);
            - и др.

        Args:
            eligible_ues: Список eligible UE
        """
        if not self.enable_window:
            self.active_ue_window = eligible_ues
            return

        current_ue_ids = {ue['UE_ID'] for ue in eligible_ues}

        if not hasattr(self, '_ue_queue') or not self._ue_queue:
            self._ue_queue = list(current_ue_ids)
            if self.verbose:
                print(f"SCHEDULER [Window] Initialized queue with {len(self._ue_queue)} UE")
            return

        existing_ue_set = set(self._ue_queue)
        new_ues = current_ue_ids - existing_ue_set
        removed_ues = existing_ue_set - current_ue_ids

        self._ue_queue.extend(new_ues)

        if removed_ues:
            self._ue_queue = [ue_id for ue_id in self._ue_queue if ue_id not in removed_ues]

        # verbose
        if self.verbose and (new_ues or removed_ues):
            print(f"SCHEDULER [Window] Queue updated: +{len(new_ues)} new, -{len(removed_ues)} removed, "
                  f"total={len(self._ue_queue)} UE")

    def filter_by_window(self, eligible_ues: List[Dict]) -> List[Dict]:
        """
        Фильтрация eligible UE по активному окну.
        Только UE, которые присутствуют в active_ue_window за последние
        windowsize TTI, могут быть рассмотрены для планирования.

        Args:
            eligible_ues: Все eligible UE

        Returns:
            List[Dict]: UE, которые есть в окне
        """
        if not self.enable_window or not hasattr(self, '_ue_queue') or not self._ue_queue:
            return eligible_ues

        window_ue_ids = self._ue_queue[:self.window_size]
        current_ue_ids = {ue['UE_ID']: ue for ue in eligible_ues}
        windowed_ues = []
        for ue_id in window_ue_ids:
            if ue_id in current_ue_ids:
                windowed_ues.append(current_ue_ids[ue_id])
        processed_count = min(self.window_size, len(self._ue_queue))
        self._ue_queue = self._ue_queue[processed_count:] + self._ue_queue[:processed_count]

        if self.verbose:
            print(f"SCHEDULER [Window] TTI window: {len(windowed_ues)}/{len(eligible_ues)} UE selected, "
                  f"order: {[ue['UE_ID'] for ue in windowed_ues[:3]]}..., "
                  f"rotated {processed_count} UE to end of queue")

        return windowed_ues

    def _form_priority_list(self, prioritized_ues: List[Dict], tti: int) -> List[Dict]:
        """
        Сортировка по priority (descending) и выбор top-N UE.

        Args:
            prioritized_ues: UE с рассчитанными приоритетами
            tti: Текущий TTI

        Returns:
            List[Dict]: Top-N UE для планирования
        """
        sorted_ues = sorted(prioritized_ues,
                           key=lambda u: u['priority'],
                           reverse=True)

        if self.max_dl_ue_tti and not getattr(self._ranker, "fill_pdcch_quota", False):
            priority_list = sorted_ues[:self.max_dl_ue_tti]
        else:
            priority_list = sorted_ues

        if self.verbose:
            print(f"[SCHEDULER TTI {tti}] PriorityList: Selected {len(priority_list)} UE")
            if priority_list:
                top3 = priority_list[:3]
                print(f"[SCHEDULER TTI {tti}] Top-3 UE: {[(u['UE_ID'], u['priority']) for u in top3]}")

        return priority_list

    def _apply_pdsch_estimation(self, priority_list: List[Dict], tti: int) -> List[Dict]:
        """
        Предварительная фильтрация priority_list по оценке ёмкости PDSCH.
        Вызывает аллокатор пары или предфильтр старого подкласса.

        Raises:
            NotImplementedError: алгоритм не задал prefilter_strategy в __init__.
        """
        if self._allocator is not None:
            views = self._active_views or self._make_views(tti, priority_list)
            return self._allocator.prefilter(priority_list, views)
        if self._custom_policy is not None:
            return priority_list
        if self.prefilter_strategy is None:
            raise NotImplementedError(
                f"{self.__class__.__name__}: не задана prefilter_strategy "
                f"(используйте DefaultPrefilter() или PassThroughPrefilter(...) в __init__)"
            )
        return self.prefilter_strategy.prefilter(
            priority_list,
            tti,
            self._cqi_view,
            self._grid_view,
            self._amc_view,
            verbose=self.verbose,
        )

    def _allocate_pdcch(self, priority_list: List[Dict]) -> List[Dict]:
        """
        PDCCH allocation.
        Общая выдача CCE для всех алгоритмов, включая RoundRobin.
        После штатного завершения PDSCH освобождаются CCE пользователей без PRB.

        Args:
            priority_list: Список UE для планирования

        Returns:
            List[Dict]: UE с успешно выделенным PDCCH
        """
        self.pdcch_manager.reset_tti()

        ues_with_pdcch = []
        attempted = 0
        for user in priority_list:
            if self.max_dl_ue_tti and len(ues_with_pdcch) == self.max_dl_ue_tti:
                break
            attempted += 1
            ue_id = user['UE_ID']
            cqi = self._get_wb_cqi(ue_id)
            if not _is_valid_cqi(cqi):
                user['allocated_cce'] = 0
                continue

            required_cce = self.pdcch_manager.get_aggregation_level(cqi)

            if self.pdcch_manager.allocate_cce(ue_id, required_cce):
                user['allocated_cce'] = required_cce
                ues_with_pdcch.append(user)
            else:
                user['allocated_cce'] = 0

        self._last_pdcch_blocked_count = attempted - len(ues_with_pdcch)
        if self.verbose:
            blocked_count = self._last_pdcch_blocked_count
            print(f"[SCHEDULER] PDCCH allocation: {attempted} requested -> {len(ues_with_pdcch)} allocated")

            if blocked_count > 0:
                allocated_ids = {u['UE_ID'] for u in ues_with_pdcch}
                blocked_ue_ids = [u['UE_ID'] for u in priority_list[:attempted] if u['UE_ID'] not in allocated_ids]
                print(f"[SCHEDULER] PDCCH blocked: {blocked_count} UE (no CCE available) - UE IDs: {blocked_ue_ids}")

        return ues_with_pdcch

    def _logical_channel_multiplexing(self, tb_size: int, buffer_status_list: List) -> List[SchedulingGrant]:
        """
        Мультиплексирование логических каналов в пределах одного транспортного
        блока. В режиме Simple Buffer весь размер транспортного блока выделяется
        единственному буферу UE. В режиме Layered Buffer предполагается
        распределение TB между несколькими логическими каналами.

        Если байтов меньше, чем непустых каналов, каждый выбранный LC
        получает один байт. Обход продолжается с первого активного LCID
        после последнего обслуженного у этого UE и переходит к началу списка.

        Args:
            tb_size (int): Размер транспортного блока (байты).
            buffer_status_list (List): Список состояний буферов UE.

        Raises:
            ValueError: Если количество полученных BufferStatus'ов в режиме
                Simple Buffer не равно 1, список полученных BufferStatus'ов в режиме
                Layered Buffer пуст или значения UE ID у полученных BufferStatus'ов
                в режиме Layered Buffer отличаются.

        Returns:
            List[SchedulingGrant]: Список грантов, определяющих количество байт,
                для каждого логического канала UE.
        """
        if getattr(self, "_multiplexing", None) is not None:
            if not buffer_status_list:
                return []
            result = self._last_allocation_result
            flows = result.flow_budget_bits if result is not None else None
            views = self._active_views or self._make_views(self._last_tti, [])
            return _validated_grants(
                self._multiplexing, buffer_status_list[0].ue_id, tb_size,
                buffer_status_list, flows, views,
            )

        # Simple buffer mode
        if self._uses_simple_buffer():
            if len(buffer_status_list) != 1:
                raise ValueError(
                    "The size of the buffer status list for Simple Buffer "
                    "must be 1"
                )

            buffer_status = buffer_status_list[0]
            grant = SchedulingGrant(
                ue_id=buffer_status.ue_id,
                num_bytes=tb_size,
            )

            return [grant]

        # Layered buffer mode
        else:
            if not buffer_status_list:
                raise ValueError(
                    "The buffer status list must not be empty."
                )
        
            if not all(status.ue_id == buffer_status_list[0].ue_id for status in buffer_status_list):
                raise ValueError(
                    "The UE ID in all buffer statuses must be the same"
                )
            
            active = [status for status in buffer_status_list if status.buffer_size > 0]
            if not active or tb_size == 0:
                return []

            # При нехватке байт продолжаем со следующего LC этого UE.
            num_bytes_per_lc = tb_size // len(active)
            if num_bytes_per_lc == 0:
                ue_id = active[0].ue_id
                last_lcid = self._last_served_lcid.get(ue_id, -1)
                # Сначала LCID строго больше последнего, затем начало следующего круга.
                active.sort(key=lambda status: (status.lcid <= last_lcid, status.lcid))
                active = active[:tb_size]
                self._last_served_lcid[ue_id] = active[-1].lcid
                num_bytes_per_lc = 1

            return [
                SchedulingGrant(ue_id=status.ue_id, num_bytes=num_bytes_per_lc, lcid=status.lcid)
                for status in active
            ]

    def _process_buffers(self, tti: int, users: List[Dict], allocation: Dict) -> None:
        """Обработать очереди по окончательному PDSCH-назначению текущего TTI.

        Передаёт DlBufferProcessor снимки CQI и PRB и существующий
        мультиплексор Scheduler. Обработчик определяет бюджет по табличному
        TBS, проверяет гранты, извлекает данные и собирает транспортные блоки.

        Из успешного отчёта Scheduler обновляет throughput всех UE и
        статистику QCI для UE с буфером. Отчёт сохраняется в last_dl_batch.
        При ошибке извлечения отчёт не сохраняется. Очереди к этому моменту
        уже могли измениться.

        Args:
            tti (int): Номер текущего интервала.
            users (List[Dict]): Состояния UE с выбранными до планирования MCS.
            allocation (Dict): Частотные индексы назначенных PRB по UE.

        Raises:
            ValueError: Назначение или MCS недопустимы.
            BufferProcessingError: Ошибка извлечения данных или сборки TB.
        """
        self._assert_tti_binding()
        ue_by_id = {
            user["UE_ID"]: user["ue"]
            for user in users
            if user.get("UE_ID") is not None and user.get("ue") is not None
        }
        contexts = {}
        rbg_size = self.lte_grid.GET_RBG_SIZE()
        for ue_id, prbs in allocation.items():
            if prbs:
                contexts[ue_id] = McsSelectionInput(
                    wb_cqi=self._get_wb_cqi(ue_id),
                    sb_cqi=tuple(self._get_sb_cqi(ue_id)),
                    allocated_prbs=tuple(prbs),
                    prb_to_subband=tuple((prb, prb // rbg_size) for prb in prbs),
                )

        prepared = (self._last_allocation_result.ue_grants
                    if self._last_allocation_result is not None else {})

        def multiplex(tb_size, statuses):
            if not statuses:
                return []
            ue_id = statuses[0].ue_id
            if self._multiplexing is not None and ue_id in prepared:
                return prepared[ue_id]
            return self._logical_channel_multiplexing(tb_size, statuses)

        batch = self._dl_processor.process_tti(
            tti, tuple(ue_by_id), contexts, multiplex,
            mcs_by_ue=self._mcs_by_ue,
        )
        qci_tracker = getattr(self._current_buffers(), "qci_tput_tracker", None)
        for result in batch.ue_results:
            ue_by_id[result.ue_id].UPD_DL_THROUGHPUT_BPS(result.transmitted_bits, 1)
            if qci_tracker is not None and result.has_buffer:
                bytes_by_qci = {}
                if result.transport_block is not None:
                    for packet in result.transport_block.buffer:
                        bytes_by_qci[packet.qci] = bytes_by_qci.get(packet.qci, 0) + packet.size
                qci_tracker.update_all_qcis(result.ue_id, bytes_by_qci)
        self.last_ue_transmitted_bits = batch.transmitted_bits
        self.last_dl_batch = batch


    def _build_result(self, allocation: Dict, users: List[Dict],
                     eligible_ues: List[Dict], tti: int) -> Dict:
        """
        Формирование финального результата планирования.

        Результат содержит:
        - allocation: Карта распределения ресурсов (UE_ID -> List[freq_idx])
        - statistics: Throughput статистика для всех UE
        - bitmap: Визуализация ресурсной сетки для eligible UE
        - pdcch_stats: Статистика использования PDCCH

        Args:
            allocation: Allocation map (UE_ID -> List[freq_idx])
            users: Список всех UE
            eligible_ues: Список eligible UE (для bitmap generation)
            tti: Текущий TTI

        Returns:
            Dict с ключами: allocation, statistics, bitmap, pdcch_stats
        """
        bitmap = {
            user['UE_ID']: self.lte_grid.GENERATE_BITMAP(tti, user['UE_ID'])
            for user in eligible_ues}

        pdcch_stats = self.pdcch_manager.get_stats()

        # Verbose
        if self.verbose:
            num_scheduled = sum(1 for rbs in allocation.values() if len(rbs) > 0)
            total_rb_allocated = sum(len(rbs) for rbs in allocation.values())
            print(f"[SCHEDULER TTI {tti}] Result: {num_scheduled} UE scheduled, {total_rb_allocated} RB allocated")

        return {
            'allocation': allocation,
            'statistics': {},
            'bitmap': bitmap,
            'pdcch_stats': pdcch_stats,
            'transport_blocks': self.last_dl_batch.transport_blocks}

    #TODO: метод будет преобразован или полностью убран,
    # когда в планировщиках останется только формирование bitmap

    def _on_pdcch_blocked_all(self, eligible_count: int) -> None:
        """Хук обработки полного отказа PDCCH для всех UE в TTI."""
        if self._allocator is not None:
            self._allocator.on_pdcch_blocked_all(eligible_count, self._rw_state_view)

    def _complete_empty_dl_tti(self, users: List[Dict], *, preserve_pdcch_blocked: bool = False) -> Dict:
        """Завершить TTI без назначений и учесть нулевую передачу.

        EWMA обновляется намеренно один раз за прошедший TTI для каждого
        входного UE и всех зарегистрированных QCI у UE с буфером.
        После сброса прежнего отчёта сохраняется отчёт текущего TTI.

        Args:
            users: Пользователи, для которых нужно учесть нулевую передачу.
            preserve_pdcch_blocked: Сохранить число блокировок PDCCH.

        Returns:
            Dict: Результат без назначений и транспортных блоков.
        """
        result = self._empty_result(preserve_pdcch_blocked=preserve_pdcch_blocked)
        self._process_buffers(self._last_tti, users, {})
        self._last_users = users
        return result

    def _empty_result(self, preserve_pdcch_blocked: bool = False) -> Dict:
        """
        Вдруг пустой результат?

        Используется когда нет UE для планирования:
        - Нет eligible UE (все буферы пустые или неверный CQI)
        - Пустой priority_list
        - Нет UE с выделенным PDCCH (все заблокированы)

        Returns:
            Dict с пустыми результатами и PDCCH статистикой
        """
        if self.verbose:
            print("[SCHEDULER] Empty result: No UE to schedule")
        #TODO: можно добавить *reason чтобы возвращал в консоль причину

        self.pdcch_manager.reset_tti()
        self._last_priority_list_full = []
        self._last_priority_list = []
        self._last_prioritized_users = []
        self._last_priority_list_size = 0
        self._last_avg_priority_value = 0.0
        if not preserve_pdcch_blocked:
            self._last_pdcch_blocked_count = 0
        self._update_stats(self._last_tti, 0, 0, 0)
        self._save_timing_stats(0.0, 0.0, 0.0)
        self._last_allocation = {}
        self._last_users = []
        self.last_ue_transmitted_bits = {}
        self._last_allocation_result = None
        self._last_ue_capacity_bits = {}
        self.last_dl_batch = None

        return {
            'transport_blocks': (),
            'allocation': {},
            'statistics': {},
            'bitmap': {},
            'pdcch_stats': self.pdcch_manager.get_stats()}

    def _get_wb_cqi(self, ueid: int) -> int:
        """
        Получить wideband CQI из map.
        Args:
            ueid: UE ID
        Returns:
            int: CQI value [1-15] или 0 если UE не в map
        Примечание:
            Возврат 0 означает:
            - UE ещё не отправил первый CQI report, ИЛИ
            - UE отключился но ещё в users list
            Планировщик автоматически отфильтрует UE с CQI=0
        """
        if ueid in self.cqi_map:
            return self.cqi_map[ueid].wb_cqi
        else:
            # if self.verbose:
            #     print(f"[CQI_MAP] WARNING: UE {ueid} not in map, returning CQI=0")
            return 0

    def _get_sb_cqi(self, ueid: int) -> List[int]:
        """
        Получить subband CQI из map.
        Args:
            ueid: UE ID
        Returns:
            List[int]: Subband CQI per RBG или пустой список если:
            - UE не в map
            - UE не использует FD (sb_cqi пустой)
        Примечание:
            Пустой список - нормальное состояние для non-FD.
            Caller должен проверить len() перед использованием.
        """
        if ueid in self.cqi_map:
            return self.cqi_map[ueid].sb_cqi
        else:
            if self.verbose:
                print(f"[CQI_MAP] WARNING: UE {ueid} not in map, returning empty SB CQI")
            return []

    def _update_stats(self, tti: int, eligible_count: int, allocated_rbs: int, active_ues: int) -> None:
        """
        Обновить счетчики статистики.

        Args:
            tti (int): Номер текущего TTI
            eligible_count (int): Кол-во eligible UE
            allocated_rbs (int): Всего выделено RB
            active_ues (int): Кол-во UE с allocation > 0
        """
        self._last_eligible_ue_count    = eligible_count
        self._last_allocated_rb_count   = allocated_rbs
        self._last_active_ue_count      = active_ues
        self._last_tti                  = tti

    def _get_active_ue_stats(self) -> Dict:
        """
        Статистика скользящего окна.

        Вспомогательный метод для отладки и анализа активности UE.
        Возвращает информацию о скользящем окне:
        - Включено ли окно
        - Текущее количество активных UE
        - Уникальные UE за весь период окна

        Returns:
            Dict со статистикой окна или None если окно отключено
        """
        if not self.enable_window:
            return {
                'window_enabled': False,
                'message': 'Sliding window is disabled'}

        if not self.active_ue_window:
            return {
                'window_enabled': True,
                'window_size': self.window_size,
                'current_active_count': 0,
                'unique_ues_in_window': 0}

        unique_ues = len(set.union(*self.active_ue_window))

        return {
            "window_enabled": True,
            "window_size_tti": self.window_size,
            "current_depth_tti": len(self.active_ue_window),
            "unique_ues_in_window": unique_ues,
            "avg_ues_per_tti": sum(len(s) for s in self.active_ue_window) / len(self.active_ue_window)
        }

    def _save_timing_stats(self, sch_time_us: float,
                       priority_calc_time_us: float,
                       priority_sort_time_us: float,
                       ) -> None:
        """
        Сохранить timing статистику для get_stats().

        Args:
            total_time_us: Полное время schedule() (микросекунды)
            priority_calc_time_us: Время _calculate_priorities() (микросекунды)
            priority_sort_time_us: Время _form_priority_list() (микросекунды)
        """
        self._last_sch_time_us = sch_time_us
        self._last_priority_calc_time_us = priority_calc_time_us
        self._last_priority_sort_time_us = priority_sort_time_us

#===============АБСТРАКТНЫЕ МЕТОДЫ ДЛЯ АЛГОРИТМОВ ПЛАНИРОВАНИЯ=================

    def _calculate_priorities(self, windowed_ues: List[Dict], tti: int) -> List[Dict]:
        """
        Ранкер выставляет приоритеты до общей сортировки и отбора top-N.
        Для RR порядок определяется ротацией и историей реальной выдачи.
        """
        if self._ranker is not None:
            views = self._active_views or self._make_views(tti, windowed_ues)
            return self._ranker.rank(windowed_ues, views, self._ro_state_view)
        raise NotImplementedError(
            f"{self.__class__.__name__} должен реализовать метод _calculate_priorities()")

    def _allocate_pdsch(self, tti: int, ues_with_pdcch: List[Dict],
                       eligible_ues: List[Dict]) -> Dict[int, List[int]]:
        """
        Выдать RBG пользователям с PDCCH и вернуть карту PRB для всех eligible UE.
        Запись в сетку и состояние ротации разрешена только при аллокации.
        """
        if self._allocator is not None or self._custom_policy is not None:
            views = self._active_views or self._make_views(tti, eligible_ues or ues_with_pdcch)
            eligible = dict.fromkeys(u["UE_ID"] for u in eligible_ues)
            ues_with_pdcch = [u for u in ues_with_pdcch if u["UE_ID"] in eligible]
            granted = {u["UE_ID"] for u in ues_with_pdcch}
            grid = _AllocationGridView(self.lte_grid, tti, granted)
            proposal = self._custom_policy is not None
            pending = None
            try:
                if proposal:
                    def candidates(users):
                        return [{k: u[k] for k in ("UE_ID", "priority", "bs_buffer_size") if k in u}
                                for u in users]

                    raw = self._custom_policy.propose(
                        tti, candidates(eligible_ues), candidates(ues_with_pdcch),
                        views, self._ro_state_view,
                    )
                else:
                    if self._has_rr_state:
                        pending = replace(self.state, ue_last_served=self.state.ue_last_served.copy())
                    raw = self._allocator.allocate_result(
                        tti, ues_with_pdcch, eligible_ues,
                        replace(views, grid=grid),
                        LegacyStateView(pending) if pending is not None else self._rw_state_view,
                    )
                self._assert_tti_binding()
                reserved_count = len(grid.acquired)
                result = _validate_allocation(
                    raw, eligible, grid, views, proposal=proposal, multiplexing=self._multiplexing,
                    subband=proposal or "SB" in getattr(self._allocator, "channel_awareness", ()),
                    mcs_by_ue=self._mcs_by_ue or None,
                )
                self._assert_tti_binding()
                if not proposal:
                    grid.rollback(uid for uid in grid.acquired if not result.ue_prbs.get(uid))
                elif not grid.commit(result.ue_prbs):
                    logging.getLogger(__name__).warning("TTI %s failed to commit proposal", tti)
                    result = AllocationResult({uid: [] for uid in eligible})
                self._assert_tti_binding()
            except _RollbackError as exc:
                # Шаг прерван: освобождаем также ранее валидные выдачи.
                # CCE сохраняются только для действительно оставшихся PRB.
                grid.rollback(tuple(grid.acquired))
                raise _RollbackError(tti, grid.acquired) from exc
            except Exception:
                # Ни один выделенный этой операцией RBG не должен остаться
                # занятым, если стратегия или валидация прервали планирование.
                grid.rollback(tuple(grid.acquired))
                raise
            if pending is not None and grid.acquired:
                # После частичного отказа смещения рассчитаны для другой очереди.
                if len(grid.acquired) == reserved_count:
                    self.rr_ue_offset = pending.rr_ue_offset
                    self.rr_rbg_offset = pending.rr_rbg_offset
                served = pending.ue_last_served
                for uid in sorted(grid.acquired.keys() & served.keys(), key=served.get):
                    if served[uid] > self.state.rr_seq:
                        self._rw_state_view.record_ue_served(uid)
            self._last_allocation_result = result
            self._last_ue_capacity_bits = result.ue_capacity_bits or {}
            return result.ue_prbs
        raise NotImplementedError(
            f"{self.__class__.__name__} должен реализовать метод _allocate_pdsch()")

# =================================HARQ========================================

    def _get_harq_retransmissions(self, tti: int) -> List[Dict]:
        """
        Когда HARQ Manager будет реализован, этот метод должен возвращать
        список UE, требующих retransmission на данном TTI.

        Retransmissions имеют приоритет над new transmissions и должны
        обрабатываться до основного планирования (до ЭТАПА 3).

        #TODO: Интеграция HARQ Manager
        - Добавить self.harq_manager в __init__
        - Вызывать этот метод в schedule() перед ЭТАПОМ 3
        - Обработать retransmissions в _allocate_pdsch() с высоким приоритетом
        - Retransmissions используют тот же HARQ process ID

        Args:
            tti: Текущий TTI

        Returns:
            List[Dict]: UE с pending retransmissions (пока пустой список)
        """
        if self.harq_manager is not None:
            return self.harq_manager.get_retransmissions(tti)
        return []  # Пока HARQ не реализован

#TODO: Задачка оптимизаторам. С секретом. Посмотрите как сортируется
# priority_list. Интересно, почему же он не ограничен по количеству элементов?

#==============================================================================
#                              ЛОГИКА PDCCH
#==============================================================================

class PDCCHManager:
    def __init__(self, bandwidth: int,
                 pcfich: int = 2,
                 max_dl_cce_allowance: Optional[int] = None,
                 verbose: bool = False):
        """
        Args:
            bandwidth: Ширина полосы, влияет на кол-во CCE
            pcfich: Число OFDM символов для PDCCH (1, 2, или 3)
            max_dl_cce_allowance: Максимум CCE для DL UE-specifiс
                                  None = использовать весь Total_CCE
            verbose: режим детального логирования для дебага
        Raises:
            ValueError: при некорректных параметрах
        """

        self._validate_parameters(bandwidth, pcfich)
        pcfich = int(pcfich)

        self.bandwidth = bandwidth
        self.pcfich    = pcfich
        self.verbose   = verbose

        self.total_cce = self._calculate_total_cce()

        # определение лимита для DL по PDCCH
        if max_dl_cce_allowance is None:
            self.max_dl_cce = self.total_cce
        else:
            if (not GLOBALS.is_integer(max_dl_cce_allowance)
                    or not 1 <= max_dl_cce_allowance <= self.total_cce):
                raise ValueError(f"max_dl_cce_allowance must be an integer in [1, {self.total_cce}]")
            self.max_dl_cce = int(max_dl_cce_allowance)

        # определение текущего tti
        self.num_assigned_cce = 0
        self.cce_allocations  = {}    # {ue_id: cce_count}
        self.history          = []

        # для дебага
        if self.verbose:
            print(
                f"[PDCCH] Initialized: Bandwidth={bandwidth} MHz, PCFICH={pcfich}, "
                f"Total CCE={self.total_cce}, Max DL CCE={self.max_dl_cce}")

    def _validate_parameters(self, bandwidth: float, pcfich: int):
        """
        Валидация входных параметров.

        Args:
            bandwidth: Ширина полосы в МГц
            pcfich: Число OFDM символов

        Raises:
            ValueError: При некорректных значениях
        """
        # Проверка bandwidth
        valid_bandwidths = list(GLOBALS.BANDWIDTH_TO_RB)
        if bandwidth not in valid_bandwidths:
            raise ValueError(
                f"Unsupported bandwidth: {bandwidth} MHz. "
                f"Valid values: {valid_bandwidths}"
            )

        # Проверка pcfich в зависимости от bandwidth
        if bandwidth == 1.4:
            valid_pcfich = [2, 3]  # (1.4, 4) отсутствует в таблице CCE модели.
        else:  # >= 3 MHz
            valid_pcfich = [1, 2, 3]

        if not GLOBALS.is_integer(pcfich) or pcfich not in valid_pcfich:
            raise ValueError(
                f"Invalid pcfich: {pcfich} for bandwidth {bandwidth} MHz. "
                f"Valid values: {valid_pcfich}"
            )

        # Предупреждение для граничных случаев
        if bandwidth == 5 and pcfich == 1:
            import warnings
            warnings.warn(
                "PCFICH=1 with 5MHz bandwidth provides only 3 CCE, "
                "which may be insufficient for Common/Broadcast messages. "
                "Consider using PCFICH=2 (12 CCE) or PCFICH=3 (20 CCE).",
                stacklevel=2,
            )

    def _calculate_total_cce(self) -> int:
        """
        Расчет общего числа CCE (Control Channel Elements) на основе
        ширины полосы пропускания и PCFICH.

        Таблица взята из LTE Release 15 Scheduler Design Document, Table 8.

        Returns:
            int: Общее число CCE, доступных в одном subframe

        Raises:
            ValueError: Если комбинация (bandwidth, pcfich) не поддерживается

        Note:
            - Для 1.4 MHz: в текущей таблице поддерживаются PCFICH 2 и 3
            - Для >= 3 MHz: PCFICH может быть 1, 2 или 3
            - PCFICH=2 - наиболее распространенное значение (баланс между PDCCH и PDSCH)
        """
        # Таблица CCE (bandwidth_MHz, pcfich) -> total_cce
        # для полос 1.4 и 3 МГц очень спорно, нет информации в стандартах
        cce_table = {
            # 1.4 MHz (6 RB)
            (1.4, 1): 2, # НЕ используется, слишком маленькое!
            (1.4, 2): 4, # используется редко, для служебн. инф. или VoLTE
            (1.4, 3): 6,

            # 3 MHz (15 RB)
            (3, 1): 2,
            (3, 2): 7,
            (3, 3): 12,

            # 5 MHz (25 RB)
            (5, 1): 3,
            (5, 2): 12,
            (5, 3): 20,

            # 10 MHz (50 RB)
            (10, 1): 8,
            (10, 2): 25,
            (10, 3): 41,

            # 15 MHz (75 RB)
            (15, 1): 12,
            (15, 2): 37,
            (15, 3): 62,

            # 20 MHz (100 RB)
            (20, 1): 17,
            (20, 2): 50,
            (20, 3): 84,
        }

        key = (self.bandwidth, self.pcfich)

        if key not in cce_table:
            raise ValueError(
                f"Unsupported combination: bandwidth={self.bandwidth} MHz, pcfich={self.pcfich}. "
                f"Please check LTE standard specifications (TS 36.211, TS 36.213)."
            )

        total_cce = cce_table[key]

        if self.verbose:
            print(f"[PDCCH] Calculated Total CCE: {total_cce} "
                  f"(Bandwidth={self.bandwidth}MHz, PCFICH={self.pcfich})")

        return total_cce
    #TODO: вынести таблицы в GLOBALS при следующем апдейте

    def get_aggregation_level(self, cqi: int) -> int:
        """
        Определение Aggregation Level (уровня агрегации CCE) на основе CQI.

        Aggregation Level показывает, сколько CCE требуется для передачи PDCCH
        одному пользователю. Зависит от качества канала (CQI): чем хуже канал,
        тем больше CCE нужно для надежной передачи управляющей информации.

        Args:
            cqi: Channel Quality Indicator (1-15)
                15 = отличное качество канала
                1 = очень плохое качество канала

        Returns:
            int: Aggregation Level - число CCE (1, 2, 4 или 8)

        Raises:
            ValueError: Если CQI вне диапазона [1-15]

        Mapping (упрощенная модель):
            CQI 13-15: 1 CCE  (отличное качество, минимальные ресурсы)
            CQI 10-12: 2 CCE  (хорошее качество)
            CQI 7-9:   4 CCE  (среднее качество)
            CQI 1-6:   8 CCE  (плохое качество, максимальная защита)

        Note:
            В реальных системах используются более сложные алгоритмы с учетом
            SINR, interference, mobility, и истории HARQ NACK. Текущая упрощенная
            модель нам подходит для симуляции на уровне планировщика.
        """
        if not _is_valid_cqi(cqi):
            raise ValueError(
                f"Invalid CQI: {cqi}. CQI must be an integer in range [1-15]."
            )

        if cqi >= 13:
            aggregation_level = 1
        elif cqi >= 10:
            aggregation_level = 2
        elif cqi >= 7:
            aggregation_level = 4
        else:  # cqi <= 6
            aggregation_level = 8

        if self.verbose:
            print(f"[PDCCH] CQI={cqi} -> Aggregation Level={aggregation_level} CCE")

        return aggregation_level

    def check_cce_availability(self, required_cce: int) -> bool:
        """
        Проверка доступности CCE для выделения PDCCH.

        Метод проверяет, достаточно ли свободных CCE для выделения PDCCH
        с заданным Aggregation Level, не превышая лимит max_dl_cce.

        Args:
            required_cce: Требуемое количество CCE (обычно 1, 2, 4 или 8)

        Returns:
            bool: True если CCE доступны, False если недостаточно

        Note:
            Метод НЕ изменяет состояние PDCCHManager, только проверяет.
            Для фактического выделения используйте allocate_cce().
        """
        if not GLOBALS.is_integer(required_cce) or required_cce <= 0:
            raise ValueError("required_cce must be a positive integer")
        available_cce = self.max_dl_cce - self.num_assigned_cce

        is_available  = required_cce <= available_cce

        if self.verbose:
            if is_available:
                print(f"[PDCCH] Check: {required_cce} CCE requested, "
                      f"{available_cce} available -> ✅ ALLOCATED")
            else:
                print(f"[PDCCH] Check: {required_cce} CCE requested, "
                      f"{available_cce} available -> ❌ INSUFFICIENT")

        return is_available

    def allocate_cce(self, ue_id: int, cce_count: int) -> bool:
        """
        Выделение CCE для PDCCH конкретного пользователя.

        Метод выполняет:
        1. Проверку доступности CCE
        2. Увеличение счетчика выделенных CCE
        3. Сохранение информации о выделении

        Args:
            ue_id: Идентификатор пользователя (UE ID)
            cce_count: Количество CCE для выделения (обычно 1, 2, 4 или 8)

        Returns:
            bool: True если выделение успешно, False если:
                  - Недостаточно CCE
                  - Пользователь уже получил PDCCH в этом TTI (warning)

        Note:
            - Метод изменяет состояние PDCCHManager (num_assigned_cce, cce_allocations)
            - Перед вызовом рекомендуется использовать check_cce_availability()
            - При повторном выделении одному UE выдается warning и возвращается False
        """
        if not GLOBALS.is_integer(ue_id) or ue_id < 0:
            raise ValueError("UE_ID must be a nonnegative integer")
        if not GLOBALS.is_integer(cce_count) or cce_count <= 0:
            raise ValueError("cce_count must be a positive integer")
        ue_id, cce_count = int(ue_id), int(cce_count)
        # Проверка получил ли уже этот UE CCE в этом TTI
        if ue_id in self.cce_allocations:
            if self.verbose:
                print(f"[PDCCH] WARNING: UE {ue_id} already has PDCCH allocated "
                      f"({self.cce_allocations[ue_id]} CCE). Ignoring second allocation.")
            return False

        # Проверка доступности CCE
        if not self.check_cce_availability(cce_count):
            if self.verbose:
                available = self.max_dl_cce - self.num_assigned_cce
                print(f"[PDCCH] BLOCKED: UE {ue_id} cannot allocate {cce_count} CCE. "
                      f"Only {available} CCE available.")
            return False

        # Выделение CCE
        self.num_assigned_cce      += cce_count
        self.cce_allocations[ue_id] = cce_count

        if self.verbose:
            utilization = (self.num_assigned_cce / self.max_dl_cce) * 100
            print(f"[PDCCH] ALLOCATED: UE {ue_id} → {cce_count} CCE. "
                  f"Total used: {self.num_assigned_cce}/{self.max_dl_cce} ({utilization:.1f}%)")

        return True

    def reset_tti(self) -> None:
        """
        Сброс состояния CCE для нового TTI.

        Метод вызывается в начале каждого TTI перед планированием PDCCH
        для обнуления счетчиков и освобождения информации о выделениях
        предыдущего TTI.

        Выполняет:
            1. Обнуление счетчика выделенных CCE (num_assigned_cce = 0)
            2. Очистку словаря выделений (cce_allocations = {})

        Returns:
            None
        """
        self.num_assigned_cce = 0

        self.cce_allocations.clear()

        if self.verbose:
            print(f"[PDCCH] TTI reset: CCE counters cleared. "
                  f"Available CCE: {self.max_dl_cce}/{self.max_dl_cce}")

    def release_cce(self, ue_id: int) -> bool:
        """
        Освобождение CCE, выделенных для пользователя в текущем TTI.

        Args:
            ue_id: Идентификатор пользователя

        Returns:
            bool: True если CCE освобождены, False если у UE нет выделения в текущем TTI
        """
        if ue_id not in self.cce_allocations:
            if self.verbose:
                print(f"[PDCCH] WARNING: release_cce() called for UE {ue_id} with no allocation.")
            return False

        cce_count = self.cce_allocations.pop(ue_id)
        self.num_assigned_cce = max(0, self.num_assigned_cce - cce_count)

        if self.verbose:
            print(f"[PDCCH] RELEASED: UE {ue_id} -> {cce_count} CCE. "
                  f"Total used: {self.num_assigned_cce}/{self.max_dl_cce}")

        return True

#=============================GETTER-МЕТОДЫ====================================

    def get_total_cce(self) -> int:
        """
        Получить общее число CCE в системе.

        Returns:
            int: Total CCE
        """
        return self.total_cce

    def get_max_dl_cce(self) -> int:
        """
        Получить максимум CCE для DL UE-specific передач.

        Returns:
            int: Max DL CCE (DBdlNumCceAllowance или total_cce)
        """
        return self.max_dl_cce

    def get_used_cce(self) -> int:
        """
        Получить число выделенных CCE в текущем TTI.

        Returns:
            int: Количество выделенных CCE (0 до max_dl_cce)
        """
        return self.num_assigned_cce

    def get_available_cce(self) -> int:
        """
        Получить число доступных CCE для выделения.

        Returns:
            int: Количество доступных CCE (max_dl_cce - used_cce)
        """
        return self.max_dl_cce - self.num_assigned_cce

    def get_stats(self) -> Dict:
        """
        Получение статистики использования CCE в текущем TTI.

        Возвращает детальную информацию о состоянии PDCCH, включая:
        - Общие параметры конфигурации
        - Текущее использование CCE
        - Коэффициент утилизации
        - Детальную информацию о выделениях по пользователям

        Returns:
            dict: Словарь со статистикой, содержащий:
                - 'total_cce': int - Общее число CCE в системе
                - 'max_dl_cce': int - Максимум CCE для DL UE-specific
                - 'used_cce': int - Количество выделенных CCE
                - 'available_cce': int - Количество доступных CCE
                - 'utilization': float - Коэффициент утилизации (0.0-1.0)
                - 'utilization_percent': float - Утилизация в процентах
                - 'num_scheduled_users': int - Число пользователей с PDCCH
                - 'allocations': dict - Словарь {ue_id: cce_count}
        """
        # available_cce = self.max_dl_cce - self.num_assigned_cce

        if self.max_dl_cce > 0:
            cce_utilization = self.num_assigned_cce / self.max_dl_cce
        else:
            cce_utilization = 0.0

        stats = {
            'pdcch_cce_total_count': self.total_cce,
            #'max_dl_cce': self.max_dl_cce,
            'pdcch_cce_allocated_count': self.num_assigned_cce,
            #'pdcch_cce_available_count': available_cce,
            'pdcch_cce_utilization_pct': round(cce_utilization*100, 2),
            #'num_scheduled_users': len(self.cce_allocations),
            'pdcch_ue_cce_allocations': self.cce_allocations.copy()} #Копия, не оригинал

        return stats

#==============================================================================
#                              ЛОГИКА SCHEDULER_NEW
#==============================================================================

class BestCQIScheduler(SchedulerInterface):
    """
    Best CQI Scheduler.
    Жадный алгоритм: выбирает UE с лучшим CQI (максимальный мгновенный throughput).
    Фокус на максимизацию системного throughput, но может приводить к голоданию
    для UE с плохими условиями канала.

    Алгоритм:
    1. Priority = CQI (чем выше CQI, тем выше приоритет)
    2. Сортировка UE по priority (descending)
    3. Жадное распределение RBG лучшему UE пока есть данные

    Args:
        lte_grid: Ресурсная сетка LTE
        bs: Базовая станция
        max_dl_ue_tti: Максимум UE за TTI (default: None = без ограничений)
        pcfich: PCFICH value (default: 2)
        max_dl_cce_allowance: Лимит CCE (default: None)
        verbose_pdcch: Отладочный вывод для PDCCH (default: False)
        enable_window: Включить скользящее окно (default: True)
        window_size: Максимальное число UE в окне (default: 100)
        verbose: Отладочный вывод для планировщика (default: False)
    """

    _registry_key = "BestCQI"
    _default_pair = SCHEDULER_REGISTRY[_registry_key]

    def _calculate_priorities(self, eligible_ues: List[Dict], tti: int) -> List[Dict]:
        """Сохранить имя параметра для старых вызовов по ключу eligible_ues."""
        return super()._calculate_priorities(eligible_ues, tti)


class RoundRobinScheduler(SchedulerInterface):
    """
    Round Robin Scheduler - циклическое распределение с ротацией.
    Использует счетчик для справедливой ротации UE между TTI.
    """

    _registry_key = "RoundRobin"
    _default_pair = SCHEDULER_REGISTRY[_registry_key]


class ProportionalFairScheduler(SchedulerInterface):
    """
    Proportional Fair Scheduler - баланс между throughput и fairness.

    Priority: instant_rate / avg_throughput
    - instant_rate: Потенциальный throughput в текущем TTI (зависит от CQI)
    - avg_throughput: Средний throughput UE (из history)

    UE с низким avg_throughput получают высший приоритет (fairness).
    UE с хорошим CQI тоже получают бонус (efficiency).
    """

    _registry_key = "ProportionalFair"
    _default_pair = SCHEDULER_REGISTRY[_registry_key]

    def _calculate_priorities(self, eligible_ues: List[Dict], tti: int) -> List[Dict]:
        """Сохранить имя параметра для старых вызовов по ключу eligible_ues."""
        return super()._calculate_priorities(eligible_ues, tti)


class FDxBestCQIScheduler(SchedulerInterface):
    """Приоритет по WB CQI, выбор UE на каждом RBG по SB с возвратом к WB."""

    _registry_key = "FD_BCQI"
    _default_pair = SCHEDULER_REGISTRY[_registry_key]

    def _calculate_priorities(self, eligible_ues: List[Dict], tti: int) -> List[Dict]:
        return super()._calculate_priorities(eligible_ues, tti)


class FDxFairGreedyScheduler(SchedulerInterface):
    """Раундовый FD-планировщик с ротацией при равном CQI."""

    _registry_key = "FD_FGS"
    _default_pair = SCHEDULER_REGISTRY[_registry_key]


class FDxProportionalFairScheduler(SchedulerInterface):
    """PF с пересчётом метрики для каждого RBG."""

    _registry_key = "FD_PF"
    _default_pair = SCHEDULER_REGISTRY[_registry_key]


class BasicQosAwareScheduler(SchedulerInterface):
    """Группировка по HOL с приоритетом GBR, метрика Coita или PF."""

    requires_layered_buffer = True
    _registry_key = "BasicQosAware"
    _default_pair = SCHEDULER_REGISTRY[_registry_key]

    def __init__(self, lte_grid, bs, grouping_parameter=50, metric_mode="coita", **kwargs):
        super().__init__(lte_grid, bs, **kwargs)
        self.grouping_parameter = grouping_parameter
        self.metric_mode = metric_mode

    @property
    def grouping_parameter(self):
        return self._ranker.grouping_parameter

    @grouping_parameter.setter
    def grouping_parameter(self, value):
        if value <= 0:
            raise ValueError("grouping_parameter must be positive")
        self._ranker.grouping_parameter = self._allocator.grouping_parameter = value

    @property
    def metric_mode(self):
        return self._allocator.metric_mode

    @metric_mode.setter
    def metric_mode(self, value):
        if value not in ("coita", "pf"):
            raise ValueError("metric_mode must be coita or pf")
        self._allocator.metric_mode = value


class QosAwareScheduler(SchedulerInterface):
    """QoS с отдельным бюджетом каждого потока UE/QCI."""

    requires_layered_buffer = True
    _registry_key = "QosAware"
    _default_pair = SCHEDULER_REGISTRY[_registry_key]

    @property
    def allocation_flow(self):
        """Совместимое представление единственного бюджета этапа 6."""
        result = self._last_allocation_result
        if result is None or result.flow_budget_bits is None:
            return {}
        return result.flow_budget_bits

    @allocation_flow.setter
    def allocation_flow(self, value):
        if self._last_allocation_result is None:
            self._last_allocation_result = AllocationResult({})
        self._last_allocation_result.flow_budget_bits = value

    def _sigmoid_delay_function(self, hol_delay: int, packet_delay_budget: int) -> float:
        return _sigmoid_delay_function(hol_delay, packet_delay_budget)


#TODO: Финальный аккорд модуля. Новая архитектура готова. Теперь можно подумать
# о развитии. Хочу отметить, что требуется еще много доработок. Вот список:
#   1) Разобраться с buffer_processing. Выпилить его из планировщика. ЗАЧЕМ?
#   - прежде всего, оптимизация. Обрабатывать буфер это не задача scheduler;
#   - неизбежно при работе с HARQ;
#   - потому что так правильно.
#   РЕШЕНИЕ: BufferManager
#   2) Избавиться от связи с RES_GRID.
#   - это кушает ресурсы планировщика;
#   - потому что так правильно.
#   РЕШЕНИЕ: реализовать DCI и AllocationTracker
#   3) Каноничный результат работы планировщика (output) и DCI
#   - нет нормального сбора статистики;
#   - нет нормального DCI;
#   - нет важных выводов что есть в реальном планировщике.
#   РЕШЕНИЕ: будет.
#   4) QoS-aware планировщики
#   5) Исследование механизмов tie-brake когда метрики приоритетов совпадают
#   6) Исследование механизма распределения RBG, венгерский, жадный и др.
#   7) Исследование механизма оценки средней пропускной способности для PF
#   8) Исследование механизмов защиты голодающих UE


# ENVIRONMENT и старые клиенты используют конкретный класс для подписи графика.
_SCHEDULER_CLASSES = {
    cls._registry_key: cls for cls in (
        BestCQIScheduler, ProportionalFairScheduler, RoundRobinScheduler,
        FDxBestCQIScheduler, FDxFairGreedyScheduler, FDxProportionalFairScheduler,
        BasicQosAwareScheduler, QosAwareScheduler,
    )
}
