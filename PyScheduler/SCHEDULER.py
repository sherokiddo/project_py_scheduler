"""
#------------------------------------------------------------------------------
# Модуль: SCHEDULER - Планировщик ресурсов для сети LTE
#------------------------------------------------------------------------------
# Описание:
# Предоставляет классы и методы для распределения ресурсных блоков между
# пользовательскими устройствами (UE) в сети LTE. Реализует алгоритмы
# планирования Round Robin, Best CQI и Proportional Fair с поддержкой PDCCH.
#
# Версия: 2.1.2
# Дата последнего изменения: 2026-12-05
# Версия Python Kernel: 3.12.9
# Автор: Брагин Кирилл, Норицин Иван
#
# Зависимости:
# - BS_MODULE.py (модуль базовой станции)
# Опосредованные зависимости
# - UE_MODULE.py (модели пользовательского оборудования)
# - RES_GRID (модель ресурсной сетки LTE)
# - BS_MODULE.py (модуль базовой станции)
#
# Изменения v1.0.5:
# - пофикшен баг с выделением ресурсов пользователям в ситуациях, когда количество
# юзеров намного больше чем количество RB в слоте. Выявлена ошибка в расчете последнего
# обслуженного UE last_served_user метода schedule
# - RES_GRID (модель ресурсной сетки LTE)
#
# Изменения v1.0.6:
# - Обновлен планировщик RR в связи с изменением принципа работы буфера
# и изменения UE_MODULE.
# - Добавлен модуль AMC
# - Добавлены тесты планировщика
# - По итогам тестов оказалось, что АМС не работает полноценно. Это печально.
# - Для дальнейшей коррекции работы, необходимо ввести фрагментацию пакетов.
#
# Изменения v1.0.7:
# - Доделан планировщик RR.Дебаг работы планировщика при работе со слотами и буфером
# - Исправлено некорректное распределение блоков по времени.
# - Расширены тесты планировщика, добавлены доп. валидации для проверки работы АМС.
# - Отложить фрагментацию пакетов. Подумать над принципом работы с буфером, корректное
# извлечение пакетов и его уменьшение. А затем перейти к формированию концепции
# транспортных блоков.
# - АМС - пофикшено, работает правильно, статистику считает правильно. Успех!
# - На будущее: тесты выпилить в отдельный блок, чтобы больше тут не жили.
#
# Изменения v1.0.8:
# - Реализован класс PDCCHManager для управления ресурсами Physical Downlink Control
#   Channel (PDCCH) с расчетом CCE (Control Channel Elements) на основе bandwidth и PCFICH.
# - Интегрирован PDCCH во все планировщики с поддержкой Aggregation Level (1/2/4/8 CCE)
# - RoundRobinScheduler: использует Sequential PDCCH Pre-Allocation подход - PDCCH
#   выделяется до цикла RBG. Минимальный waste благодаря циклическому распределению.
# - BestCQIScheduler: использует Concurrent PDCCH allocation - PDCCH выделяется
#   итеративно в момент первого RBG для каждого UE. Предотвращает waste для жадного алгоритма.
# - Добавлен новый планировщик ProportionalFairScheduler с метрикой
#   PF = instant_rate / average_throughput. Использует
#   Concurrent PDCCH подход для минимизации waste CCE.
# - Добавлены параметры конфигурации PDCCH: pcfich (1/2/3), max_dl_cce_allowance,
#   verbose_pdcch для детального логирования.
# - Все планировщики теперь возвращают 'pdcch_stats' с детальной статистикой
#   использования CCE (total/used/available/utilization).
# - Исправлена опечатка в ProportionalFair: 'PF_metric' -> 'pf_metric' для соответствия
#   Python naming conventions (PEP8).
# - Добавлен метод release_cce() в PDCCHManager как заглушка для будущей разработки
#   (освобождение CCE при неудаче PDSCH allocation).
#
# Изменения v2.0.0:
# - Полностью новая, модульная архитектура. Старые методы сохранены и
#   временно перенесены в секцию *LEGACY*.
# - Новый API. Переход на Factory pattern. Теперь масштабировать и добавлять
#   новые алгоритмы проще. Вызов стал удобнее.
# - Введен базовый абстрактный класс SchedulerInterface. Унифицированы этапы
#   планирования и приближены к реально существующим системам.
# - PDCCHManager теперь полноценная часть пайплайна планирования
# - Механизм скользящего окна добавлен (не оптимальный, но рабочий)
# - Enhanced verbose. Теперь для всего модуля verbose обязателен и становится
#   базовым инструментом отладки и тестирования.
# - Расширенная статистика по разным этапам планирования.
# - Полный рефакторинг, naming (PEP8), docstrings, типы, обработка DRY кейсов.
# - Небольшие изменения в логике работы с буфером.
# - Новый подход при расчете метрики Proportional Fair.
# - Все новые функции протестированы. Но старые сохранены.
# - Подготовлено к внедрению HARQ.
# - Составлен список планирумых фич для следующих версий.
# - Полный лист изменений и документация на текущий момент составляется.
#
# Изменения v2.1.0:
# - Старые методы *LEGACY* полностью удалены из модуля.
# - Добавлена поддержка subband_cqi получаемых через модель TDL.
# - Введен датакласс CQIMap для хранения значений sb_cqi и wb_cqi per UE.
# - Весь модуль теперь поддерживает только функции работы с CQIMap -
#   'def _get_wb_cqi' и 'def _get_sb_cqi'. Теперь это единственный источник cqi.
# - Добавлена поддержка интервального обновления cqi (CQI_reports) через
#   функцию 'def _refresh_cqi', интервал настраиваемый в 'class CQIMap'.
# - 'class SchedulingGrant' начата подготовка к переносу работы модуля на
#   SchedulingGrant.
# - Функция 'def GET_BITS_PER_RB' улучшена калькуляция расчетов для учета
#   служебного overhead по ресурсам. Для дальнейшего улучшения необходима
#   дорботка модуля AMC.
# - Очередной рефакторинг, удаление мертвого кода, небольшая оптимизация
# - Мажорные изменения - разработаны и интегрированы планировщики с частотной
#   селективностью. Всего их три: FD_PF, FD_RR, FD_BCQI.
# - Все новые функции протестированы, тесты сохранены. Результат успешный.
# - Составлен список дальнейших фич для следующих версий.
# - Полный лист изменений и документация на текущий момент составляется.
#
# Изменения 2.1.1:
# - M1: Protocol-контракты и Legacy*View-адаптеры в конце файла.
# - M1a: оценка PDSCH вынесена в стратегии ResourcePrefilter (DefaultPrefilter /
#   PassThroughPrefilter); каждый алгоритм задаёт стратегию явно в __init__.
# - M2a/M2b: смещения ротации RR и FD_FGS вынесены в SchedulerState
#   (владелец — SchedulerInterface; свойства rr_*_offset сохранены).
#
# Изменения 2.1.2:
# - CQI валидируется единообразно; невалидный отчёт не оставляет устаревший CQI.
# - DefaultPrefilter не отсекает UE, пока оценка оставляет незанятый RB.
# - Для пустой истории QoS сохранён прежний ненулевой знаменатель метрик.
#------------------------------------------------------------------------------
"""

import logging
from numbers import Integral
import GLOBALS
from AMC import AdaptiveModulationAndCoding, is_valid_cqi as _is_valid_cqi
from TRANSPORT_BLOCK import TransportBlock as TransportBlock
import time
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from BS_MODULE import BaseStation
from TRAFFIC_MODEL import QCI
from typing import Any, Dict, List, Optional, Protocol, Tuple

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

#TODO: Интегрировать SchedulingGrant в пайплайн работы модуля

#==============================================================================
#                              РАЗДЕЛ DATACLASS
#==============================================================================


def _resolve_rbg_cqi(sb_cqi_list: Any, rbg_idx: int, wb_cqi: int) -> int:
    """Вернуть валидный SB CQI (1..15) для RBG либо fallback на WB CQI (иначе 0)."""
    if isinstance(sb_cqi_list, list) and rbg_idx < len(sb_cqi_list):
        sb_val = sb_cqi_list[rbg_idx]
        if _is_valid_cqi(sb_val):
            return sb_val
    return wb_cqi if _is_valid_cqi(wb_cqi) else 0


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

    @classmethod
    def _descriptor(cls) -> Tuple:
        """До переноса алгоритма фабрика использует его прежний конструктор."""
        return ("legacy", cls)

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

    def __init__(self, lte_grid, bs,
                 max_dl_ue_tti=None,
                 pcfich=2,
                 max_dl_cce_allowance=None,
                 verbose_pdcch=False,
                 window_size=100,
                 enable_window=True,
                 verbose=False,
                 *,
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
        self._multiplexing = multiplexing
        self._custom_policy = custom_policy
        # До PDCCH custom использует общий порядок по WB CQI.
        self._ranker = BestCQIRanker() if custom_policy is not None else ranker
        self._allocator = allocator
        self._has_rr_state = bool(getattr(allocator, "uses_rr_state", False))
        self._active_views = None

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

    def _make_views(self, tti: int, users: List[Dict]) -> "SchedulingViews":
        """Собрать представления текущего TTI с актуальными AMC и буферами БС."""
        buffers = self.lte_grid.bs.buffer_manager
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
        """
        Основной оркестратор этапов планирования ресурсов
        Этапы:
        0. Обновление CQI по интервалу
        1. Фильтрация UE с данными и валидным CQI
        2. Выбор до window_size UE и ротация очереди
        3. Priority calculation - расчет приоритетов
        4. PList formation - выбор Priority UE
        5. PDCCH allocation - выделение управляющих ресурсов
        6. PDSCH allocation - распределение RBG
        7. Buffer processing - обработка буферов
        8. Result formation - формирование результата и статс

        3, 6 реализуются в конкретных планировщиках
        """
        t_sch_start = time.perf_counter()
        self._last_tti = tti
        users = [dict(user) for user in users]

        # ЭТАП 0: Preparation and CQI Map Check
        if tti % self.wb_cqi_upd_interval == 0:
            self._refresh_cqi(tti, users)

        # ЭТАП 1: Eligibility checks
        eligible_ues = self._filter_eligible_ues(tti, users)
        if not eligible_ues:
            return self._empty_result()

        # ЭТАП 2: Active window update
        self._update_active_window(eligible_ues)

        # ЭТАП 2.5: Window filtering
        windowed_ues = self.filter_by_window(eligible_ues)
        if not windowed_ues:
            return self._empty_result()

        # ЭТАП 3: Priority calculation
        if self._ranker is not None:
            self._active_views = self._make_views(tti, windowed_ues)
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

        self._last_priority_list_size = len(priority_list)

        if priority_list:
            self._last_avg_priority_value = sum(u.get('priority', 0) for u in priority_list) / len(priority_list)
        else:
            return self._empty_result()

        # Этап 4.5: предфильтрация по стратегии аллокатора
        priority_list_filtered = self._apply_pdsch_estimation(priority_list, tti)
        self._last_priority_list = priority_list_filtered
        self._last_priority_list_full = priority_list

        # ЭТАП 5: PDCCH allocation
        ues_with_pdcch = self._allocate_pdcch(priority_list_filtered)
        self._last_pdcch_blocked_count = len(priority_list_filtered) - len(ues_with_pdcch)
        if not ues_with_pdcch:
            self._on_pdcch_blocked_all(len(windowed_ues))
            return self._empty_result(preserve_pdcch_blocked=True)

        # ЭТАП 6: PDSCH allocation
        self._last_ue_capacity_bits = {}
        allocation = self._allocate_pdsch(tti, ues_with_pdcch, eligible_ues)
        for user in ues_with_pdcch:
            if not allocation.get(user['UE_ID']):
                self.pdcch_manager.release_cce(user['UE_ID'])
                user['allocated_cce'] = 0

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
                        val if _is_valid_cqi(val) else 0 for val in sb_cqi_list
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
        buffer_manager = self.lte_grid.bs.buffer_manager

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

        if self.max_dl_ue_tti:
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

        for user in priority_list:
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

        # verbose
        if self.verbose:
            blocked_count = len(priority_list) - len(ues_with_pdcch)
            print(f"[SCHEDULER] PDCCH allocation: {len(priority_list)} requested -> {len(ues_with_pdcch)} allocated")

            if blocked_count > 0:
                allocated_ids = {u['UE_ID'] for u in ues_with_pdcch}
                blocked_ue_ids = [u['UE_ID'] for u in priority_list if u['UE_ID'] not in allocated_ids]
                print(f"[SCHEDULER] PDCCH blocked: {blocked_count} UE (no CCE available) - UE IDs: {blocked_ue_ids}")

        return ues_with_pdcch

    def _logical_channel_multiplexing(self, tb_size: int, buffer_status_list: List) -> List[SchedulingGrant]:
        """
        Мультиплексирование логических каналов  в пределах одного транспортного 
        блока. В режиме Simple Buffer весь размер транспортного блока выделяется 
        единственному буферу UE. В режиме Layered Buffer предполагается 
        распределение TB между несколькими логическими каналами.
        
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
            return self._multiplexing.multiplex(
                views.tti, buffer_status_list[0].ue_id, tb_size, buffer_status_list,
                flows or {}, views,
            )

        # Simple buffer mode
        if self.lte_grid.bs.use_simple_buffer:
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
            
            # Просто делим транспортный блок на равные части между всеми активными LC.
            # Несправедливая стратегия, т.к. LC с малым количеством данных получает такой же
            # объём транспортного блока, что и LC с большим количеством данных.
            active_lcs = sum(1 for status in buffer_status_list if status.buffer_size > 0)
            if active_lcs == 0:
                return []
            num_bytes_per_lc = tb_size // active_lcs

            grants = []
            for buffer_status in buffer_status_list:
                if buffer_status.buffer_size > 0:
                    grant = SchedulingGrant(
                        ue_id=buffer_status.ue_id,
                        num_bytes=num_bytes_per_lc,
                        lcid=buffer_status.lcid,
                    )

                    grants.append(grant)

            return grants
                
    def _process_buffers(self, tti: int, users: List[Dict], allocation: Dict) -> None:
        """
        Обработка буферов и обновление throughput статистики.
        Извлечение пакетов из BS буферов для всех UE на основе allocation.

        Для каждого UE:
        1. Рассчитывает сколько RB было выделено
        2. Определяет максимальное количество байт для передачи (на основе CQI и RB)
        3. Извлекает пакеты из BS буфера
        4. Обновляет DL throughput статистику UE

        Args:
            tti: Текущий TTI
            users: Список всех UE (не только запланированных)
            allocation: Allocation map (UE_ID -> List[freq_idx])
        """
        total_bits_transmitted = 0
        ues_transmitted = 0
        time_interval_ms = 1
        self.last_ue_transmitted_bits = {}
        buffer_manager = self.lte_grid.bs.buffer_manager
        qci_tput_tracker = getattr(buffer_manager, "qci_tput_tracker", None)

        for user in users:
            ue   = user.get('ue')
            ueid = user.get('UE_ID')

            if ue is None or ueid is None:
                continue

            allocated_rbs = len(allocation.get(ueid, []))

            if allocated_rbs == 0:
                ue.UPD_DL_THROUGHPUT_BPS(0, time_interval_ms)
                self.last_ue_transmitted_bits[ueid] = 0

                if qci_tput_tracker is not None and buffer_manager.ue_has_buffer(ueid):
                    qci_tput_tracker.update_all_qcis(ueid, {})

                continue

            if not buffer_manager.ue_has_buffer(ueid):
                self.last_ue_transmitted_bits[ueid] = 0
            # UE нет в буферах BS — обновить на 0
                ue.UPD_DL_THROUGHPUT_BPS(0, time_interval_ms)
                continue

            cqi = self._get_wb_cqi(ueid)
            bits_per_rb = self.amc.GET_BITS_PER_RB(cqi) if _is_valid_cqi(cqi) else 0

            # Частотный аллокатор передаёт ёмкость выбранных RBG в битах.
            # Если бюджет не задан, используем прежнюю оценку по WB CQI.
            max_bits = self._last_ue_capacity_bits.get(ueid, allocated_rbs * bits_per_rb)
            max_bytes = max_bits // GLOBALS.BITS_PER_BYTE

            if max_bytes <= 0:
                ue.UPD_DL_THROUGHPUT_BPS(0, time_interval_ms)
                self.last_ue_transmitted_bits[ueid] = 0

                if qci_tput_tracker is not None and buffer_manager.ue_has_buffer(ueid):
                    qci_tput_tracker.update_all_qcis(ueid, {})

                continue

            buffer_status_list = buffer_manager.get_buffer_status(ueid)

            # На вход мультиплексора передаётся доступное число целых байтов.
            grants = self._logical_channel_multiplexing(max_bytes, buffer_status_list)

            try:
                packets, total_bytes = buffer_manager.get_packets(grants)

            except Exception as e:
                if self.verbose:
                    print(f"[ERROR] TTI {tti} UE {ueid}: Buffer extraction failed - {e}")
                ue.UPD_DL_THROUGHPUT_BPS(0, time_interval_ms)
                self.last_ue_transmitted_bits[ueid] = 0

                if qci_tput_tracker is not None and buffer_manager.ue_has_buffer(ueid):
                    qci_tput_tracker.update_all_qcis(ueid, {})

                continue

            if qci_tput_tracker is not None:
                bytes_per_qci = {}

                for packet in packets:
                    bytes_per_qci[packet.qci] = (
                        bytes_per_qci.get(packet.qci, 0) + packet.size
                    )

                qci_tput_tracker.update_all_qcis(ueid, bytes_per_qci)

            transmitted_bits = GLOBALS.bytes_to_bits(total_bytes)
            self.last_ue_transmitted_bits[ueid] = transmitted_bits
            ue.UPD_DL_THROUGHPUT_BPS(transmitted_bits, time_interval_ms)

            total_bits_transmitted += transmitted_bits
            if total_bytes > 0:
                ues_transmitted += 1

            if self.verbose:
                throughput_kbps = (transmitted_bits * 1000) / (time_interval_ms * 1000)  # Кбит/с
                print(f"[BUFFER] TTI {tti} UE {ueid}: "
                      f"RB={allocated_rbs}, CQI={cqi}, bits/RB={bits_per_rb}, "
                      f"MaxBytes={max_bytes}, Transmitted={total_bytes}B ({transmitted_bits}bits, {throughput_kbps:.1f}Kbps)")

        if self.verbose and (total_bits_transmitted > 0 or ues_transmitted > 0):
            print(f"[SCHEDULER] TTI {tti}: Buffer processing - "
                  f"Total {total_bits_transmitted} bits to {ues_transmitted} UE")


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
            'pdcch_stats': pdcch_stats}

    #TODO: метод будет преобразован или полностью убран,
    # когда в планировщиках останется только формирование bitmap

    def _on_pdcch_blocked_all(self, eligible_count: int) -> None:
        """Хук обработки полного отказа PDCCH для всех UE в TTI."""
        if self._allocator is not None:
            self._allocator.on_pdcch_blocked_all(eligible_count, self._rw_state_view)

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

        return {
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
            granted = {u["UE_ID"] for u in ues_with_pdcch if u["UE_ID"] in eligible}
            grid = _AllocationGridView(self.lte_grid, tti, granted)
            proposal = self._custom_policy is not None
            if proposal:
                def candidates(users):
                    return [{k: u[k] for k in ("UE_ID", "priority", "bs_buffer_size") if k in u}
                            for u in users]

                raw = self._custom_policy.propose(
                    tti, candidates(eligible_ues), candidates(ues_with_pdcch),
                    views, self._ro_state_view,
                )
            else:
                raw = self._allocator.allocate_result(
                    tti, ues_with_pdcch, eligible_ues,
                    replace(views, grid=grid), self._rw_state_view,
                )
                if isinstance(raw, (AllocationResult, dict)):
                    raw = LegacyAllocationAdapter.normalize(raw)
            result = _validate_allocation(
                raw, eligible, grid, views, proposal=proposal, has_mux=self._multiplexing is not None,
            )
            if proposal and not grid.commit(result.ue_prbs):
                logging.getLogger(__name__).warning("TTI %s failed to commit proposal", tti)
                result = AllocationResult({uid: [] for uid in eligible})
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

        self.bandwidth = bandwidth
        self.pcfich    = pcfich
        self.verbose   = verbose

        self.total_cce = self._calculate_total_cce()

        # определение лимита для DL по PDCCH
        if max_dl_cce_allowance is None:
            self.max_dl_cce = self.total_cce
        else:
            if max_dl_cce_allowance > self.total_cce:
                raise ValueError(
                    f"max_dl_cce_allowance ({max_dl_cce_allowance})"
                    f"Cannot exceed total_cce! ({self.total_cce})")
            self.max_dl_cce = max_dl_cce_allowance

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
        valid_bandwidths = [1.4, 3, 5, 10, 15, 20]
        if bandwidth not in valid_bandwidths:
            raise ValueError(
                f"Unsupported bandwidth: {bandwidth} MHz. "
                f"Valid values: {valid_bandwidths}"
            )

        # Проверка pcfich в зависимости от bandwidth
        if bandwidth == 1.4:
            valid_pcfich = [2, 3, 4]
        else:  # >= 3 MHz
            valid_pcfich = [1, 2, 3]

        if pcfich not in valid_pcfich:
            raise ValueError(
                f"Invalid pcfich: {pcfich} for bandwidth {bandwidth} MHz. "
                f"Valid values: {valid_pcfich}"
            )

        # Предупреждение для граничных случаев
        if bandwidth == 5 and pcfich == 1:
            import warnings
            warnings.warn(
                "PCFICH=1 with 5MHz bandwidth provides only 8 CCE, "
                "which may be insufficient for Common/Broadcast messages. "
                "Consider using PCFICH=2 (12 CCE) or PCFICH=3 (20 CCE)."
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
            - Для 1.4 MHz: PCFICH может быть 2, 3 или 4
            - Для >= 3 MHz: PCFICH может быть 1, 2 или 3
            - PCFICH=2 - наиболее распространенное значение (баланс между PDCCH и PDSCH)
        """
        # Таблица CCE (bandwidth_MHz, pcfich) -> total_cce
        # для полос 1.4 и 3 МГц очень спорно, нет информации в стандартах
        CCE_TABLE = {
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

        if key not in CCE_TABLE:
            raise ValueError(
                f"Unsupported combination: bandwidth={self.bandwidth} MHz, pcfich={self.pcfich}. "
                f"Please check LTE standard specifications (TS 36.211, TS 36.213)."
            )

        total_cce = CCE_TABLE[key]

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

    @staticmethod
    def _descriptor() -> Tuple:
        return ("pair", BestCQIRanker, TDGreedyAllocator)

    def _calculate_priorities(self, eligible_ues: List[Dict], tti: int) -> List[Dict]:
        """Сохранить имя параметра для старых вызовов по ключу eligible_ues."""
        return super()._calculate_priorities(eligible_ues, tti)


class RoundRobinScheduler(SchedulerInterface):
    """
    Round Robin Scheduler - циклическое распределение с ротацией.
    Использует счетчик для справедливой ротации UE между TTI.
    """

    @staticmethod
    def _descriptor() -> Tuple:
        return ("pair", RoundRobinRanker, RRCyclicAllocator)


class ProportionalFairScheduler(SchedulerInterface):
    """
    Proportional Fair Scheduler - баланс между throughput и fairness.

    Priority: instant_rate / avg_throughput
    - instant_rate: Потенциальный throughput в текущем TTI (зависит от CQI)
    - avg_throughput: Средний throughput UE (из history)

    UE с низким avg_throughput получают высший приоритет (fairness).
    UE с хорошим CQI тоже получают бонус (efficiency).
    """

    @staticmethod
    def _descriptor() -> Tuple:
        return ("pair", ProportionalFairRanker, TDGreedyAllocator)

    def _calculate_priorities(self, eligible_ues: List[Dict], tti: int) -> List[Dict]:
        """Сохранить имя параметра для старых вызовов по ключу eligible_ues."""
        return super()._calculate_priorities(eligible_ues, tti)


class FDxBestCQIScheduler(SchedulerInterface):
    """Приоритет по WB CQI, выбор UE на каждом RBG по SB с возвратом к WB."""

    @staticmethod
    def _descriptor() -> Tuple:
        return ("pair", FDBestCQIRanker, FDPerRBGAllocator)

    def _calculate_priorities(self, eligible_ues: List[Dict], tti: int) -> List[Dict]:
        return super()._calculate_priorities(eligible_ues, tti)


class FDxFairGreedyScheduler(SchedulerInterface):
    """Раундовый FD-планировщик с ротацией при равном CQI."""

    @staticmethod
    def _descriptor() -> Tuple:
        return ("pair", FDFairGreedyRanker, FDFairGreedyAllocator)


class FDxProportionalFairScheduler(SchedulerInterface):
    """PF с пересчётом метрики для каждого RBG."""

    @staticmethod
    def _descriptor() -> Tuple:
        return ("pair", FDProportionalFairRanker, FDProportionalFairAllocator)


class BasicQosAwareScheduler(SchedulerInterface):
    """Группировка по HOL с приоритетом GBR, метрика Coita или PF."""

    @staticmethod
    def _descriptor() -> Tuple:
        return ("pair", BasicQosAwareRanker, BasicQosAwareAllocator)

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

    @staticmethod
    def _descriptor() -> Tuple:
        return ("pair", QosAwareRanker, QosAwareAllocator, QosMultiplexingPolicy)

    @property
    def allocation_flow(self):
        """Совместимое представление единственного бюджета этапа 6."""
        result = self._last_allocation_result
        if result is None or result.flow_budget_bits is None:
            self.allocation_flow = {}
        return self._last_allocation_result.flow_budget_bits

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


#==============================================================================
#                    ИНТЕРФЕЙСЫ СТРАТЕГИЙ И VIEW-АДАПТЕРЫ
#==============================================================================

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
            buffer_bits = user.get('bs_buffer_size', 0) * 8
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

    def __init__(self, scheduler: SchedulerInterface):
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

    def __init__(self, scheduler: SchedulerInterface):
        self._scheduler = scheduler

    def get_rr_ue_offset(self) -> int:
        return getattr(self._scheduler, "state", self._scheduler).rr_ue_offset

    def get_rr_rbg_offset(self) -> int:
        return getattr(self._scheduler, "state", self._scheduler).rr_rbg_offset

    def get_ue_last_served(self, ue_id: int) -> int:
        """Прочитать монотонный индекс последнего обслуживания UE."""
        return self._scheduler.state.ue_last_served.get(ue_id, -1)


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
        self._scheduler.state.rr_seq += 1
        self._scheduler.state.ue_last_served[ue_id] = self._scheduler.state.rr_seq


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


def _wb_bits_per_rb(ue_id: int, views: SchedulingViews) -> int:
    """Оценить ёмкость PRB по валидному WB CQI."""
    cqi = views.cqi.get_wb(ue_id)
    return views.amc.bits_per_rb(int(cqi)) if _is_valid_cqi(cqi) else 0


def _total_rbgs(grid: GridView) -> int:
    """Вычислить общее количество RBG в одном слоте по геометрии сетки."""
    rbg_size = grid.rbg_size()
    return (grid.rb_per_slot + rbg_size - 1) // rbg_size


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


class FDBestCQIRanker(BestCQIRanker):
    """Стратегия ранжирования FD BestCQI с учётом SB-осведомлённости аллокатора (M6a)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()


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
                if metric > best_metric:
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


class FDProportionalFairRanker(ProportionalFairRanker):
    """Стратегия ранжирования FD Proportional Fair с SB-осведомлённостью (M6b)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()


class FDProportionalFairAllocator(FDPerRBGAllocator):
    """Частотно-селективный per-RBG аллокатор Proportional Fair (M6b)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    uses_rr_state: bool = False
    _prefilter_reason: str = "FD-PF per-RBG selection"
    _log_tag: str = "FDxProportionalFair"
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


class FDFairGreedyRanker:
    """Стратегия ранжирования FD_FGS по rr_ue_offset без пересортировки ue_last_served (M6c)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()

    def rank(
        self,
        windowed_ues: List[Dict],
        views: SchedulingViews,
        state: ReadOnlyStateView,
    ) -> List[Dict]:
        """Повернуть windowed_ues по rr_ue_offset и присвоить нисходящий priority."""
        if not windowed_ues:
            return windowed_ues

        rr_ue_offset = state.get_rr_ue_offset()
        rotated_ues, ues_to_plan = _rotate_window(
            windowed_ues, rr_ue_offset, views.max_dl_ue_tti
        )

        for idx, user in enumerate(rotated_ues):
            user["priority"] = ues_to_plan - idx

        if views.verbose:
            top_ue = rotated_ues[0]["UE_ID"]
            print(
                f"[SCHEDULER.FDxFGS TTI {views.tti}] Priority: "
                f"Rotated (start UE {top_ue}, offset={rr_ue_offset})"
            )

        return rotated_ues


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


class QosMultiplexingPolicy:
    """Выдать гранты по приоритету QCI в пределах бюджета UE и потока."""

    def multiplex(self, tti, ue_id, tb_size, buffer_status_list, flow_budget_bits, views):
        grants = []
        for status in sorted(buffer_status_list, key=lambda bs: QCI(bs.qci).get_priority()):
            bits = flow_budget_bits.get((ue_id, status.qci), 0)
            if bits <= 0:
                continue
            take = min(GLOBALS.bits_to_bytes(bits), tb_size)
            grants.append(SchedulingGrant(ue_id=status.ue_id, num_bytes=take, lcid=status.lcid))
            tb_size -= take
            if tb_size <= 0:
                break
        return grants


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


class FDRoundRobinRanker(RoundRobinRanker):
    """Стратегия ранжирования FD Round Robin с осведомлённостью WB+SB (M8d)."""

    channel_awareness: Tuple[str, ...] = ("WB", "SB")
    __slots__ = ()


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


class ProposalOnlyMockPolicy:
    """Демонстрация proposal-only. Предложить по одному свободному RBG на UE."""

    def propose(self, tti, eligible_ues, ues_with_pdcch, views, state):
        free = set(views.grid.snapshot_free(tti))
        groups = (tuple(views.grid.rbg_indices(i)) for i in range(_total_rbgs(views.grid)))
        available = (group for group in groups if free.issuperset(group))
        return AllocationProposal(
            {ue["UE_ID"]: group for ue, group in zip(ues_with_pdcch, available, strict=False)}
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
        self.free = set(self.snapshot_free(tti))
        self.total_groups = _total_rbgs(self)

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
        for i in sorted({rb // self.rbg_size() for rb in self.acquired.pop(uid, ())}):
            self._grid.RELEASE_RBG(self.tti, i)

    def commit(self, plan):
        """Применять проверенный план последовательно. При отказе снять свои выдачи."""
        for uid, indices in plan.items():
            for i in dict.fromkeys(rb // self.rbg_size() for rb in indices):
                if not self.allocate_rbg(self.tti, i, uid):
                    for owner in list(self.acquired):
                        self.release_user(owner)
                    return False
        return True


def _validate_allocation(raw, eligible, grid, views, *, proposal, has_mux):
    """Для пары сверить результат с выдачами, для плана — со свободными RBG."""

    def reject(reason):
        logging.getLogger(__name__).warning("TTI %s rejected allocation: %s", views.tti, reason)
        for owner in list(grid.acquired):
            grid.release_user(owner)
        return AllocationResult({uid: [] for uid in eligible})

    expected = AllocationProposal if proposal else AllocationResult
    if not isinstance(raw, expected) or not isinstance(raw.ue_prbs, dict):
        return reject("invalid allocation structure")
    caps = None if proposal else raw.ue_capacity_bits
    flows = raw.flow_budget_bits
    if caps is not None and not isinstance(caps, dict):
        return reject("invalid capacity map")
    if flows is not None and (not has_mux or not isinstance(flows, dict)):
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
    for uid, bits in totals.items():
        if uid in invalid:
            continue
        limit = (
            len(raw.ue_prbs.get(uid, ())) * _wb_bits_per_rb(uid, views)
            if proposal
            else (caps or {}).get(uid, 0)
        )
        if bits > limit:
            invalid.add(uid)
    if proposal:
        if invalid or not taken:
            return reject("empty or inconsistent proposal")
        return AllocationResult(
            {uid: list(raw.ue_prbs.get(uid, ())) for uid in eligible}, flow_budget_bits=flows
        )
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


# ENVIRONMENT и старые клиенты используют конкретный класс для подписи графика.
_SCHEDULER_CLASSES = {
    "BestCQI": BestCQIScheduler,
    "ProportionalFair": ProportionalFairScheduler,
    "RoundRobin": RoundRobinScheduler,
    "FD_BCQI": FDxBestCQIScheduler,
    "FD_FGS": FDxFairGreedyScheduler,
    "FD_PF": FDxProportionalFairScheduler,
    "BasicQosAware": BasicQosAwareScheduler,
    "QosAware": QosAwareScheduler,
}

SCHEDULER_REGISTRY = {
    **{name: cls._descriptor() for name, cls in _SCHEDULER_CLASSES.items()},
    "FD_RR": ("pair", FDRoundRobinRanker, FDRoundRobinAllocator),
}
