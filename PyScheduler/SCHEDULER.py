"""
#------------------------------------------------------------------------------
# Модуль: SCHEDULER - Планировщик ресурсов для сети LTE
#------------------------------------------------------------------------------
# Точка входа для старых импортов. Реализация находится в пакете scheduler.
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

# Старые импорты разрешаются в те же классы, что и в пакете scheduler.
import GLOBALS as GLOBALS
from AMC import AdaptiveModulationAndCoding
from BS_MODULE import BaseStation
from scheduler.allocators import (
    BasicQosAwareAllocator,
    FDFairGreedyAllocator,
    FDPerRBGAllocator,
    FDProportionalFairAllocator,
    FDRoundRobinAllocator,
    QosAwareAllocator,
    RRCyclicAllocator,
    TDGreedyAllocator,
)
from scheduler.allocators import _advance_rr_on_pdcch_block as _advance_rr_on_pdcch_block
from scheduler.allocators import _finalize_rr_state as _finalize_rr_state
from scheduler.allocators import _ResultAllocateMixin as _ResultAllocateMixin
from scheduler.contracts import (
    AllocationProposal,
    AllocationResult,
    AmcView,
    BuffersView,
    CqiView,
    CustomSchedulingPolicy,
    DefaultPrefilter,
    GridView,
    LegacyAllocationAdapter,
    LegacyAmcView,
    LegacyBuffersView,
    LegacyCqiView,
    LegacyGridView,
    LegacyReadOnlyStateView,
    LegacyStateView,
    LegacyStatsView,
    MultiplexingPolicy,
    PassThroughPrefilter,
    ReadOnlyStateView,
    ResourceAllocator,
    ResourcePrefilter,
    SchedulerState,
    SchedulingGrant,
    SchedulingViews,
    StateView,
    StatsView,
    UserRanker,
)
from scheduler.contracts import _ReadOnlyGridView as _ReadOnlyGridView
from scheduler.contracts import _resolve_rbg_cqi as _resolve_rbg_cqi
from scheduler.contracts import _sigmoid_delay_function as _sigmoid_delay_function
from scheduler.contracts import _total_rbgs as _total_rbgs
from scheduler.contracts import _wb_bits_per_rb as _wb_bits_per_rb
from scheduler.core import _SCHEDULER_CLASSES as _SCHEDULER_CLASSES
from scheduler.core import (
    BasicQosAwareScheduler,
    BestCQIScheduler,
    CQIMap,
    FDxBestCQIScheduler,
    FDxFairGreedyScheduler,
    FDxProportionalFairScheduler,
    PDCCHManager,
    ProportionalFairScheduler,
    QosAwareScheduler,
    RoundRobinScheduler,
    SchedulerInterface,
)
from scheduler.core import _is_valid_cqi as _is_valid_cqi
from scheduler.policies import (
    ProposalOnlyMockPolicy,
    QosMultiplexingPolicy,
)
from scheduler.rankers import (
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
from scheduler.rankers import _rotate_window as _rotate_window
from scheduler.registry import SCHEDULER_REGISTRY
from scheduler.validation import _AllocationGridView as _AllocationGridView
from scheduler.validation import _is_index as _is_index
from scheduler.validation import _validate_allocation as _validate_allocation
from TRAFFIC_MODEL import QCI
from TRANSPORT_BLOCK import TransportBlock

__all__ = [
    "AdaptiveModulationAndCoding",
    "AllocationProposal",
    "AllocationResult",
    "AmcView",
    "BaseStation",
    "BasicQosAwareAllocator",
    "BasicQosAwareRanker",
    "BasicQosAwareScheduler",
    "BestCQIRanker",
    "BestCQIScheduler",
    "BuffersView",
    "CQIMap",
    "CqiView",
    "CustomSchedulingPolicy",
    "DefaultPrefilter",
    "FDBestCQIRanker",
    "FDFairGreedyAllocator",
    "FDFairGreedyRanker",
    "FDPerRBGAllocator",
    "FDProportionalFairAllocator",
    "FDProportionalFairRanker",
    "FDRoundRobinAllocator",
    "FDRoundRobinRanker",
    "FDxBestCQIScheduler",
    "FDxFairGreedyScheduler",
    "FDxProportionalFairScheduler",
    "GridView",
    "LegacyAllocationAdapter",
    "LegacyAmcView",
    "LegacyBuffersView",
    "LegacyCqiView",
    "LegacyGridView",
    "LegacyReadOnlyStateView",
    "LegacyStateView",
    "LegacyStatsView",
    "MultiplexingPolicy",
    "PDCCHManager",
    "PassThroughPrefilter",
    "ProportionalFairRanker",
    "ProportionalFairScheduler",
    "ProposalOnlyMockPolicy",
    "QCI",
    "QosAwareAllocator",
    "QosAwareRanker",
    "QosAwareScheduler",
    "QosMultiplexingPolicy",
    "RRCyclicAllocator",
    "ReadOnlyStateView",
    "ResourceAllocator",
    "ResourcePrefilter",
    "RoundRobinRanker",
    "RoundRobinScheduler",
    "SCHEDULER_REGISTRY",
    "SchedulerInterface",
    "SchedulerState",
    "SchedulingGrant",
    "SchedulingViews",
    "StateView",
    "StatsView",
    "TDGreedyAllocator",
    "TransportBlock",
    "UserRanker",
]
