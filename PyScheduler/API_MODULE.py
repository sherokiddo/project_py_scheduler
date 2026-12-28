"""
#------------------------------------------------------------------------------
# Модуль: API_MODULE - прослойка между ядром и внешними интерфейсами
#------------------------------------------------------------------------------
# Описание:
# Принимает SimulationSpec от внешнего потребителя (CLI, FastAPI),
# валидирует его, передаёт в SimulationRunner и возвращает
# SimulationResult. Не создаёт объекты ядра напрямую — сборка
# сценария вынесена в Runner (архитектура v2).
#
# Архитектура (v2):
#     CLI / FastAPI
#         | (SimulationSpec)
#         v
#     SimulationAPI(ISimulationAPI)
#         | (runner.run(spec))
#         v
#     SimulationRunner(ISimulationRunner)
#         | (создаёт BS, UE, Scheduler и т.д.)
#         v
#     SimulationManager.start_simulation()
#         | (пишет файлы)
#         v
#     API парсит CSV -> SimulationResult
#
# Версия: 1.1.7
# Дата последнего изменения: 2026-12-23
# Версия Python Kernel: 3.12.9
# Автор: Кудрявцев Александр
#
# Зависимости:
# - ISimulationRunner.py (контракт раннера и параметры моделей трафика)
# Опосредованные зависимости (через фабрику раннеров):
# - SIMULATION_RUNNER.py (сборщик сценария)
# - SIMULATION_MANAGER.py (оркестратор TTI-цикла)
#
# Структура модуля:
# 0: Импорты
# 1: Конфиги (вход)      — SimulationSpec + вложенные DTO
# 2: Результат (выход)   — SimulationResult
# 3: ISimulationAPI (ABC)
# 4: SimulationAPI (реализация)
# 5: Парсинг файлов      — парсинг CSV StatsManager
#
# Изменения v1.0.0:
# - Первоначальная версия. Архитектура v2.
# - DTO: SimulationSpec, BSConfig, UEConfig, SchedulerConfig, StatsConfig.
# - Контракт ISimulationAPI с методами run, validate, list_*.
# - DI через runner_factory. Хардкод списков удалён, делегирование в Runner.
# - Валидация разделена: инварианты в __post_init__, совместимость в validate().
#
# Изменения v1.0.1 (круг 1.2):
# - Добавлен сценарий qos: get_default_spec(scenario) возвращает
#   эталонный конфиг для обоих сценариев.
# - Добавлен get_qos_preset() — структура bearer-пресета для отображения в CLI.
# - StatsConfig расширен полем qos_level.
# - get_default_spec объявлен в ISimulationAPI как абстрактный метод.
#
# Изменения v1.1.0 (круг 2):
# - Добавлены DTO профилей трафика: BearerProfile (frozen), UEProfile (frozen).
# - SimulationSpec расширен полем traffic_profiles: Optional[List[UEProfile]].
# - Валидация профилей: scenario, count, ue_id, QCI, лимит 8 DRB.
# - TrafficConfig расширен параметрами моделей (OnOff, Periodic, ConstBitrate).
# - Снято ограничение "только Poisson" — каждая модель несёт свои параметры.
# - Реализован парсинг CSV StatsManager (locale='ru', разделитель ';').
#
# Изменения v1.1.1:
# - Требования к параметрам моделей берутся из контракта (TRAFFIC_MODEL_PARAMS):
#   единственный источник для API и раннера.
# - Добавлена валидация BSConfig, SchedulerConfig, StatsConfig.
# - validate() проверяет model_type трафика и mobility_model по реестрам раннера.
# - ue_id профилей проверяется на диапазон [1, ues.count].
# - UEProfile.bearers типизирован, элементы проверяются, список приводится к tuple.
# - packet_interval типизирован как int: PeriodicModel не принимает float.
# - Пути в SimulationResult отражают реальное наличие файлов.
# - Парсинг CSV: общий сбор колонок, аннотация возврата учитывает None.
#
# Изменения v1.1.2 (правки по ревью dokbrawn, PR #78):
# - bandwidth ограничен LTE-полосами: RES_GRID_LTE и PDCCHManager принимают
#   только {1.4, 3, 5, 10, 15, 20}.
# - pcfich проверяется в validate() по полосе; из SchedulerConfig убран:
#   связь двух DTO там недоступна.
# - max_dl_cce_allowance <= 0 отклоняется: ядро это пропускает, что даёт
#   тихую деградацию (throughput=0) вместо ошибки.
# - QoS-алгоритмы отклоняются в сценарии simple: требуют Layered-буфер.
#
# Изменения v1.1.3 (правки по ревью SilverPulse, PR #78):
# - pcfich для 1.4 МГц ограничен {2,3}: CCE_TABLE не содержит ключа (1.4, 4).
# - При stats.enabled=False файлы не ищутся на диске: исключён подхват
#   чужого CSV от прошлого прогона с тем же префиксом.
# - В SimulationResult добавлен qos_csv_path (третий файл сценария qos).
# - Числовые поля DTO отклоняют bool, NaN и inf; проверки вынесены в хелперы
#   _require_positive_int и _require_positive_finite.
# - _validate_traffic_model проверяет только параметры своей модели,
#   конечность rate, знак duration_on/off и формат bitrate.
# - list_traffic_models и list_channel_models скрывают MMPP и *-SC до фиксов ядра.
# - run() создаёт один инстанс раннера; validate() делегирует в _validate().
# - Эталонный qos-спек использует amc_level='advanced': без него колонки
#   JFI и SE в CSV не пишутся.
# - Регрессионная матрица tests/test_api_review78.py и tests/conftest.py
#   для запуска pytest из каталога tests.
#
# Изменения v1.1.4 (контракт режима буфера, дискуссия PR #78):
# - Режим буфера выводится только из сценария; bs.use_simple_buffer стал
#   Optional[bool] = None: явное значение проверяется на согласованность
#   в SimulationSpec.__post_init__ и отклоняется при противоречии.
# - SIMULATION_RUNNER._build_bs больше не переопределяет флаг молча.
# - Эталонный qos-спек не задаёт флаг явно: демонстрирует вывод из сценария.
#
# Изменения v1.1.5 (правки по ревью AndreyDvornikov, PR #78):
# - Парсинг CSV за один проход: убраны list(...) и четырёхкратный обход
#   колонок, дублирующая проверка существования файла.
# - np.random.seed вызывается всегда: прогон с seed=None больше не продолжает
#   последовательность предыдущего прогона.
# - Ленивый кэш раннера: фабрика вызывается один раз на инстанс
#   SimulationAPI, list_* и run() переиспользуют раннер.
# - Сценарии вынесены в константу SCENARIOS контракта ISimulationRunner.
# - Модель трафика MMPP поддержана в DTO и валидации: параметр packet_rates
#   добавлен в TrafficConfig, BearerProfile и TRAFFIC_MODEL_PARAMS.
#
# Изменения v1.1.6 (правки по ревью sherokiddo, PR #78):
# - buffer_provider передаётся в StatsManager явно, без legacy-извлечения
#   через scheduler.lte_grid.bs.
# - Конфигурация прогона передаётся целостно через set_sim_config();
#   update_interval влияет на частоту обновления физики в run_tti.
# - SimulationSpec и вложенные DTO заморожены: мутация после создания невозможна,
#   согласованность проверяется при конструировании.
# - _validate() работает с переданным раннером; политика исключений вынесена
#   в общие фильтры списков для validate() и публичных list_*.
# - В SPEC зафиксированы ограничения изоляции, перспектива multi-cell и
#   направление пересмотра контракта возврата результатов.
#
# Изменения v1.1.7 (правки по ревью KBACokk и SilverPulse, PR #78):
# - Сброс словарей состояния канала между прогонами: состояние канала
#   больше не "протекает" в следующий последовательный запуск.
# - Убран избыточный вызов enable_verbose_log: флаг передаётся через
#   SimulationConfig.
# - Усилены guard'ы: seed проверяется на тип, битрейт отклоняет 0 и <= 0,
#   file_prefix отклоняет пробельные строки и не-строки, координаты
#   проверяются на конечность.
# - Длина списка интенсивностей для MMPP ограничена 1 или 3 состояниями
#   без переходной матрицы.
# - Изменяемые коллекции в замороженных DTO приводятся к кортежам,
#   что закрывает мутацию после создания и делает объекты хешируемыми.
#------------------------------------------------------------------------------
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable, Tuple
from pathlib import Path
import csv
import math
import re

from ISimulationRunner import ISimulationRunner, TRAFFIC_MODEL_PARAMS, SCENARIOS

# GLOBALS содержит константы стандарта LTE (единый источник правды, #81).
# Модуль не тянет тяжёлых зависимостей, поэтому изоляция от ядра сохраняется.
import GLOBALS
import RNG

# ==============================================================================
# 1. КОНФИГИ (ВХОД)
# ==============================================================================

_METRIC_LEVELS: Tuple[str, ...] = ("none", "basic", "advanced", "full")

# Параметры, которые ядро принимает только целыми (PeriodicModel).
_INT_TRAFFIC_PARAMS: Tuple[str, ...] = ("packet_interval", "packet_size")


def _require_positive_int(value: Any, name: str) -> None:
    """Отклонить bool, не-целое и неположительное значение."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}: ожидалось целое число, получено {value!r}")
    if value <= 0:
        raise ValueError(f"{name}: ожидалось значение > 0, получено {value!r}")


def _require_positive_finite(value: Any, name: str) -> None:
    """Отклонить bool, не-число, NaN, inf и неположительное значение."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: ожидалось число, получено {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name}: ожидалось конечное число, получено {value!r}")
    if value <= 0:
        raise ValueError(f"{name}: ожидалось значение > 0, получено {value!r}")


def _require_finite(value: Any, name: str) -> None:
    """Отклонить bool, не-число, NaN и inf (знак не проверяется)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: ожидалось число, получено {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name}: ожидалось конечное число, получено {value!r}")


_BITRATE_RE = re.compile(r"^(\d+(\.\d+)?)\s*[kmg]?bps$", re.IGNORECASE)


def _validate_bitrate(value: Any) -> None:
    """Проверить формат и значение битрейта '<число> [k|m|g]bps', число > 0."""
    if not isinstance(value, str):
        raise ValueError(f"bitrate: ожидалась строка, получено {value!r}")
    match = _BITRATE_RE.match(value.strip())
    if not match:
        raise ValueError(
            f"bitrate: ожидался формат '<число> [k|m|g]bps', получено {value!r}"
        )
    number = float(match.group(1))
    if number <= 0:
        raise ValueError(f"bitrate: значение должно быть > 0, получено {number}")


def _validate_packet_rates(value: Any) -> None:
    """Проверить список интенсивностей MMPP: непустой, конечные значения >= 0."""
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ValueError(
            f"packet_rates: ожидался непустой список чисел, получено {value!r}"
        )
    # MMPP без переходной матрицы поддерживает только 1 или 3 состояния.
    # Когда переходная матрица станет конфигурируемой, ограничение снимается.
    if len(value) not in (1, 3):
        raise ValueError(
            f"packet_rates: MMPP поддерживает 1 или 3 состояния, получено {len(value)}"
        )
    for rate in value:
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise ValueError(f"packet_rates: ожидалось число, получено {rate!r}")
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(
                f"packet_rates: ожидалось конечное число >= 0, получено {rate!r}"
            )


def _validate_traffic_model(model_type: str, source: Any) -> None:
    """
    Проверить, что модель трафика известна и все её параметры заданы,
    имеют допустимый тип, знак и формат.

    Проверяются только параметры, которые модель реально принимает
    (по TRAFFIC_MODEL_PARAMS): неиспользуемые поля игнорируются, поэтому
    Periodic с packet_rate=-5 больше не отклоняется.

    Args:
        model_type: Название модели трафика.
        source: Объект с полями параметров (TrafficConfig или BearerProfile).

    Raises:
        ValueError: Модель не поддерживается, параметр отсутствует,
            имеет неверный тип, знак или формат.
    """
    allowed = TRAFFIC_MODEL_PARAMS.get(model_type)
    if allowed is None:
        supported = ", ".join(sorted(TRAFFIC_MODEL_PARAMS))
        raise ValueError(
            f"Модель '{model_type}' не поддерживается конфигурацией трафика. "
            f"Доступные: {supported}"
        )

    for name in allowed:
        value = getattr(source, name, None)
        if value is None:
            raise ValueError(f"Для модели {model_type} обязателен параметр: {name}")
        if name in _INT_TRAFFIC_PARAMS:
            _require_positive_int(value, name)
        elif name == "bitrate":
            _validate_bitrate(value)
        elif name == "packet_rates":
            _validate_packet_rates(value)
        else:
            _require_positive_finite(value, name)


@dataclass(frozen=True, slots=True)
class BSConfig:
    """Конфигурация базовой станции."""
    x: float = 0.0
    y: float = 0.0
    height: float = 35.0
    frequency_GHz: float = 1.8
    bandwidth: float = 10
    ch_model_type: str = "UMa"
    # None: режим буфера выводится из сценария (simple -> Simple, qos -> Layered).
    # Явное значение должно совпадать с выводом, иначе SimulationSpec отклонит конфиг.
    use_simple_buffer: Optional[bool] = None
    enable_tdl: bool = False

    def __post_init__(self):
        _require_finite(self.x, "x БС")
        _require_finite(self.y, "y БС")
        _require_positive_finite(self.height, "Высота БС")
        _require_positive_finite(self.frequency_GHz, "Частота БС")

        if self.bandwidth not in GLOBALS.LTE_VALID_BANDWIDTHS:
            raise ValueError(
                f"bandwidth должен быть одной из LTE-полос "
                f"{sorted(GLOBALS.LTE_VALID_BANDWIDTHS)}, "
                f"получено {self.bandwidth}"
            )

@dataclass(frozen=True, slots=True)
class UEConfig:
    """Конфигурация пользовательских устройств."""
    count: int = 5
    ue_class: str = "random"
    x_min: float = -500
    x_max: float = 500
    y_min: float = -500
    y_max: float = 500

    def __post_init__(self):
        _require_positive_int(self.count, "Количество UE")
        valid_classes = {"random", "pedestrian", "cyclist", "car"}
        if self.ue_class not in valid_classes:
            raise ValueError(
                f"Неизвестный ue_class '{self.ue_class}'. Допустимые: {sorted(valid_classes)}"
            )
        for name in ("x_min", "x_max", "y_min", "y_max"):
            _require_finite(getattr(self, name), name)
        if self.x_min >= self.x_max:
            raise ValueError(f"x_min должен быть < x_max, получено {self.x_min} >= {self.x_max}")
        if self.y_min >= self.y_max:
            raise ValueError(f"y_min должен быть < y_max, получено {self.y_min} >= {self.y_max}")


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    """Конфигурация планировщика."""
    algorithm: str = "RoundRobin"
    max_dl_ue_tti: Optional[int] = None
    pcfich: int = 2
    max_dl_cce_allowance: Optional[int] = None
    window_size: int = 100
    enable_window: bool = True

    def __post_init__(self):
        if isinstance(self.pcfich, bool) or not isinstance(self.pcfich, int):
            raise ValueError(f"pcfich: ожидалось целое число, получено {self.pcfich!r}")
        _require_positive_int(self.window_size, "window_size")
        if self.max_dl_ue_tti is not None:
            _require_positive_int(self.max_dl_ue_tti, "max_dl_ue_tti")
        if self.max_dl_cce_allowance is not None:
            _require_positive_int(self.max_dl_cce_allowance, "max_dl_cce_allowance")


@dataclass(frozen=True, slots=True)
class StatsConfig:
    """Конфигурация сбора статистики."""
    enabled: bool = True
    collect_interval: int = 1
    scheduler_level: str = "basic"
    amc_level: str = "basic"
    pdcch_level: str = "none"
    qos_level: str = "none"
    file_prefix: str = "sim_stats"

    def __post_init__(self):
        _require_positive_int(self.collect_interval, "collect_interval")
        for name in ("scheduler_level", "amc_level", "pdcch_level", "qos_level"):
            value = getattr(self, name)
            if value not in _METRIC_LEVELS:
                raise ValueError(
                    f"{name}='{value}' недопустим. Допустимые: {', '.join(_METRIC_LEVELS)}"
                )
        if not isinstance(self.file_prefix, str) or not self.file_prefix.strip():
            raise ValueError("file_prefix должен быть непустой строкой")


@dataclass(frozen=True, slots=True)
class TrafficConfig:
    """
    Глобальная конфигурация трафика.

    Используется в сценарии simple (одна модель на всех UE) и как основа
    пресета qos. Для остальных моделей нужны свои параметры.
    """
    model_type: str = "Poisson"
    packet_rate: float = 5000.0
    # OnOff
    duration_on: Optional[float] = None
    duration_off: Optional[float] = None
    # Periodic
    packet_interval: Optional[int] = None
    packet_size: Optional[int] = None
    # ConstBitrate
    bitrate: Optional[str] = None
    # MMPP
    packet_rates: Optional[List[float]] = None

    def __post_init__(self):
        # Список сделал бы замороженный конфиг мутабельным изнутри.
        if self.packet_rates is not None and isinstance(self.packet_rates, list):
            object.__setattr__(self, "packet_rates", tuple(self.packet_rates))
        _validate_traffic_model(self.model_type, self)


@dataclass(frozen=True)
class BearerProfile:
    """
    Профиль одного потока трафика (круг 2).

    Неизменяемый: проходит через несколько слоёв
    (API -> Runner -> SM -> PacketManager), мутация недопустима.
    """
    qci: int
    model_type: str
    packet_rate: Optional[float] = None
    duration_on: Optional[float] = None
    duration_off: Optional[float] = None
    packet_interval: Optional[int] = None
    packet_size: Optional[int] = None
    bitrate: Optional[str] = None
    packet_rates: Optional[List[float]] = None

    def __post_init__(self):
        _require_positive_int(self.qci, "QCI")
        if not 1 <= self.qci <= 9:
            raise ValueError(f"QCI должен быть от 1 до 9, получено {self.qci}")
        # Список сделал бы замороженный профиль мутабельным изнутри.
        if self.packet_rates is not None and isinstance(self.packet_rates, list):
            object.__setattr__(self, "packet_rates", tuple(self.packet_rates))
        _validate_traffic_model(self.model_type, self)


@dataclass(frozen=True)
class UEProfile:
    """
    Профиль одного UE с набором потоков (круг 2).

    Неизменяемый: проходит через несколько слоёв, мутация недопустима.
    Ограничения ядра: максимум 8 DRB, QCI уникальны в пределах UE.
    """
    ue_id: int
    bearers: Tuple[BearerProfile, ...]

    def __post_init__(self):
        _require_positive_int(self.ue_id, "ue_id")

        # Список снаружи сделал бы frozen-профиль мутабельным изнутри.
        if isinstance(self.bearers, list):
            object.__setattr__(self, "bearers", tuple(self.bearers))

        if len(self.bearers) == 0:
            raise ValueError("UE должен иметь хотя бы один поток")
        if len(self.bearers) > 8:
            raise ValueError(
                f"UE не может иметь больше 8 потоков (лимит LTE), получено {len(self.bearers)}"
            )

        for b in self.bearers:
            if not isinstance(b, BearerProfile):
                raise TypeError(
                    f"bearers должен содержать BearerProfile, получено {type(b).__name__}"
                )

        qcis = [b.qci for b in self.bearers]
        if len(set(qcis)) != len(qcis):
            raise ValueError("QCI потоков должны быть уникальны в пределах UE")


@dataclass(frozen=True, slots=True)
class SimulationSpec:
    """Полный конфиг симуляции."""
    duration: int = 5000
    update_interval: int = 1
    mobility_interval: int = 500
    channel_interval: int = 1
    seed: Optional[int] = None
    verbose: bool = False

    scenario: str = "simple"
    mobility_model: str = "RandomWaypoint"

    bs: BSConfig = field(default_factory=BSConfig)
    ues: UEConfig = field(default_factory=UEConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    traffic_profiles: Optional[List[UEProfile]] = None

    def __post_init__(self):
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise ValueError(f"seed: ожидалось целое число или None, получено {self.seed!r}")
            # Диапазон согласован с контрактом RNG (MRG32k3a): [0, MAX_SEED].
            if not 0 <= self.seed <= RNG.MAX_SEED:
                raise ValueError(
                    f"seed должен быть в диапазоне [0, {RNG.MAX_SEED}], "
                    f"получено {self.seed}"
                )
        _require_positive_int(self.duration, "Длительность симуляции")
        _require_positive_int(self.update_interval, "Интервал обновления")
        _require_positive_int(self.mobility_interval, "Интервал мобильности")
        _require_positive_int(self.channel_interval, "Интервал канала")
        if self.scenario not in SCENARIOS:
            raise ValueError(
                f"Неизвестный сценарий '{self.scenario}'. "
                f"Допустимые: {', '.join(SCENARIOS)}"
            )

        # Режим буфера определяется сценарием; явный флаг должен совпадать.
        if self.bs.use_simple_buffer is not None:
            expected = self.scenario == "simple"
            if self.bs.use_simple_buffer != expected:
                mode = "Simple" if expected else "Layered"
                raise ValueError(
                    f"scenario='{self.scenario}' определяет режим буфера {mode}; "
                    f"use_simple_buffer={self.bs.use_simple_buffer} противоречит ему. "
                    f"Оставьте None (вывод из сценария) или приведите флаг в соответствие."
                )

        if self.traffic_profiles is not None:
            # Список сделал бы замороженный спек мутабельным изнутри.
            if isinstance(self.traffic_profiles, list):
                object.__setattr__(self, "traffic_profiles", tuple(self.traffic_profiles))
            self._validate_traffic_profiles()

    def _validate_traffic_profiles(self) -> None:
        """
        Инварианты кастомных профилей: сценарий, количество, идентификаторы.

        Профили задают потоки на конкретных UE, поэтому требуют Layered-буфера
        (сценарий qos) и полного покрытия всех UE без пропусков и дублей.
        """
        if self.scenario != "qos":
            raise ValueError("traffic_profiles допустимы только при scenario='qos'")

        if len(self.traffic_profiles) != self.ues.count:
            raise ValueError(
                f"Количество профилей ({len(self.traffic_profiles)}) "
                f"не совпадает с ues.count ({self.ues.count})"
            )

        ue_ids = [p.ue_id for p in self.traffic_profiles]
        if len(set(ue_ids)) != len(ue_ids):
            raise ValueError("ue_id в профилях должны быть уникальными")

        for uid in ue_ids:
            if not 1 <= uid <= self.ues.count:
                raise ValueError(
                    f"ue_id={uid} вне диапазона [1, {self.ues.count}]. "
                    f"ADD_RANDOM_USERS нумерует UE с 1."
                )


# ==============================================================================
# 2. РЕЗУЛЬТАТ (ВЫХОД)
# ==============================================================================

@dataclass(slots=True)
class SimulationResult:
    """Результат симуляции.

    jain_fairness и avg_spectral_efficiency заполняются только при
    amc_level >= 'advanced': соответствующие колонки CSV StatsManager пишет
    лишь с этого уровня. jain_fairness — среднее по TTI, а не итоговый JFI
    из консоли SimulationManager.
    """
    duration_tti: int
    algorithm: str
    num_ues: int

    jain_fairness: Optional[float] = None
    avg_cell_throughput_kbps: float = 0.0
    avg_spectral_efficiency: float = 0.0
    avg_prb_utilization_pct: float = 0.0

    csv_path: Optional[str] = None
    detailed_csv_path: Optional[str] = None
    qos_csv_path: Optional[str] = None

    def to_files(self) -> Dict[str, Optional[str]]:
        return {
            "main": self.csv_path,
            "detailed": self.detailed_csv_path,
            "qos": self.qos_csv_path,
        }

    def to_json(self) -> Dict[str, Any]:
        return {
            "duration_tti": self.duration_tti,
            "algorithm": self.algorithm,
            "num_ues": self.num_ues,
            "jain_fairness": self.jain_fairness,
            "avg_cell_throughput_kbps": self.avg_cell_throughput_kbps,
            "avg_spectral_efficiency": self.avg_spectral_efficiency,
            "avg_prb_utilization_pct": self.avg_prb_utilization_pct,
            "files": self.to_files(),
        }


# ==============================================================================
# 3. ИНТЕРФЕЙС API
# ==============================================================================

class ISimulationAPI(ABC):
    """
    Публичный интерфейс API-модуля.
    CLI и FastAPI работают через ISimulationAPI.
    """

    @abstractmethod
    def run(self, spec: SimulationSpec) -> SimulationResult:
        """Запустить симуляцию по конфигу. Вернуть результат."""
        ...

    @abstractmethod
    def validate(self, spec: SimulationSpec) -> List[str]:
        """Проверить конфиг. Вернуть список ошибок (пустой = ок)."""
        ...

    @abstractmethod
    def get_default_spec(self, scenario: str = "simple") -> SimulationSpec:
        """Эталонный конфиг для сценария."""
        ...

    @abstractmethod
    def get_qos_preset(self) -> List[Dict[str, Any]]:
        """Структура bearer-пресета для сценария qos."""
        ...

    @abstractmethod
    def list_scenarios(self) -> List[str]:
        """Доступные сценарии симуляции."""
        ...

    @abstractmethod
    def list_algorithms(self) -> List[str]:
        """Доступные алгоритмы планировщика."""
        ...

    @abstractmethod
    def list_channel_models(self) -> List[str]:
        """Доступные модели канала."""
        ...

    @abstractmethod
    def list_traffic_models(self) -> List[str]:
        """Доступные модели трафика."""
        ...

    @abstractmethod
    def list_mobility_models(self) -> List[str]:
        """Доступные модели мобильности."""
        ...


# ==============================================================================
# 4. РЕАЛИЗАЦИЯ API
# ==============================================================================

class SimulationAPI(ISimulationAPI):
    """Реализация API. Работает через DI (фабрику раннеров)."""

    def __init__(self, runner_factory: Callable[[], ISimulationRunner]):
        """
        Args:
            runner_factory: Функция/класс, создающий ISimulationRunner.
                В CLI это lambda: SimulationRunner(), в тестах — FakeRunner.
        """
        self._runner_factory = runner_factory
        self._runner: Optional[ISimulationRunner] = None

    def _get_runner(self) -> ISimulationRunner:
        """Лениво создать раннер один раз и переиспользовать его."""
        if self._runner is None:
            self._runner = self._runner_factory()
        return self._runner

    def run(self, spec: SimulationSpec) -> SimulationResult:
        """
        Запуск симуляции.

        1. Валидация совместимости параметров.
        2. Раннер собирает ядро, запускает SM, возвращает file_prefix.
        3. API читает файлы и собирает результат.
        """
        runner = self._get_runner()
        errors = self._validate(spec, runner)
        if errors:
            raise ValueError(f"Ошибка валидации конфига: {errors}")

        file_prefix = runner.run(spec)

        # При выключенной статистике файлы не пишутся вовсе. Проверять диск
        # нельзя: иначе прочитается чужой CSV от прошлого прогона с тем же
        # префиксом и вернутся неверные метрики.
        if not spec.stats.enabled:
            csv_path = None
            detailed_csv_path = None
            qos_csv_path = None
        else:
            # Принадлежность файлов текущему прогону (#85): берём только те
            # файлы, которые фактически экспортировал StatsManager в этом
            # прогоне, а не ищем на диске по префиксу.
            exported = runner.get_last_exported_files()
            csv_path = _find_exported(exported, f"{file_prefix}.csv")
            detailed_csv_path = _find_exported(exported, f"{file_prefix}_detailed.csv")
            qos_csv_path = _find_exported(exported, f"{file_prefix}_qos.csv")

        metrics = _parse_stats_files(csv_path)

        return SimulationResult(
            duration_tti=spec.duration,
            algorithm=spec.scheduler.algorithm,
            num_ues=spec.ues.count,
            jain_fairness=metrics["jain_fairness"],
            avg_cell_throughput_kbps=metrics["avg_throughput_kbps"],
            avg_spectral_efficiency=metrics["avg_se"],
            avg_prb_utilization_pct=metrics["avg_prb_utilization_pct"],
            csv_path=csv_path,
            detailed_csv_path=detailed_csv_path,
            qos_csv_path=qos_csv_path,
        )

    def validate(self, spec: SimulationSpec) -> List[str]:
        """
        Проверка совместимости параметров со справочниками ядра.

        Инварианты проверяются в __post_init__ DTO; здесь — только то,
        что требует знания реестров раннера.
        """
        return self._validate(spec, self._get_runner())

    def _validate(self, spec: SimulationSpec, runner: ISimulationRunner) -> List[str]:
        """Внутренняя проверка с готовым раннером: run() не создаёт второго."""
        errors: List[str] = []

        if spec.scenario not in runner.list_scenarios():
            errors.append(f"Сценарий '{spec.scenario}' не поддерживается API.")

        if spec.scheduler.algorithm not in runner.list_algorithms():
            errors.append(f"Алгоритм '{spec.scheduler.algorithm}' не найден.")

        # Знание о требованиях алгоритма к буферу принадлежит ядру.
        # Временное решение до декларации в SCHEDULER: #80
        qos_algorithms = {"QosAware", "BasicQosAware"}
        if spec.scheduler.algorithm in qos_algorithms and spec.scenario == "simple":
            errors.append(
                f"Алгоритм '{spec.scheduler.algorithm}' требует Layered-буфер "
                f"(сценарий 'qos'), но задан сценарий 'simple'."
            )

        # pcfich зависит от полосы. Правило берётся из GLOBALS (единый
        # источник правды, #81).
        valid_pcfich = GLOBALS.LTE_PCFICH_BY_BANDWIDTH[spec.bs.bandwidth]
        if spec.scheduler.pcfich not in valid_pcfich:
            errors.append(
                f"pcfich={spec.scheduler.pcfich} недопустим для bandwidth="
                f"{spec.bs.bandwidth}. Допустимые: {sorted(valid_pcfich)}."
            )

        # Верхняя граница max_dl_cce_allowance: не должна превышать total_cce,
        # вычисленный из GLOBALS.LTE_CCE_TABLE. Проверяем только если сочетание
        # (полоса, пчфич) валидно — иначе ошибка уже добавлена выше.
        if spec.scheduler.max_dl_cce_allowance is not None:
            cce_key = (spec.bs.bandwidth, spec.scheduler.pcfich)
            if cce_key in GLOBALS.LTE_CCE_TABLE:
                total_cce = GLOBALS.LTE_CCE_TABLE[cce_key]
                if spec.scheduler.max_dl_cce_allowance > total_cce:
                    errors.append(
                        f"max_dl_cce_allowance={spec.scheduler.max_dl_cce_allowance} "
                        f"превышает total_cce={total_cce} для "
                        f"bandwidth={spec.bs.bandwidth}, pcfich={spec.scheduler.pcfich}."
                    )

        # Списки берём у переданного раннера (того, что выполнит прогон),
        # но применяем ту же политику фильтрации, что и в публичных list_*.
        channel_models = _usable_channel_models(runner.list_channel_models())
        if spec.bs.ch_model_type not in channel_models:
            errors.append(f"Модель канала '{spec.bs.ch_model_type}' не найдена.")

        if spec.mobility_model not in runner.list_mobility_models():
            errors.append(f"Модель мобильности '{spec.mobility_model}' не найдена.")

        traffic_models = _configurable_traffic_models(runner.list_traffic_models())
        if spec.traffic.model_type not in traffic_models:
            errors.append(f"Модель трафика '{spec.traffic.model_type}' не найдена.")

        if spec.traffic_profiles is not None:
            for profile in spec.traffic_profiles:
                for bearer in profile.bearers:
                    if bearer.model_type not in traffic_models:
                        errors.append(
                            f"UE {profile.ue_id}, QCI {bearer.qci}: "
                            f"модель трафика '{bearer.model_type}' не найдена."
                        )

        return errors

    def get_default_spec(self, scenario: str = "simple") -> SimulationSpec:
        """Эталонный конфиг для справки и CI."""
        if scenario == "simple":
            return SimulationSpec(
                duration=1000,
                seed=42,
                scenario="simple",
                ues=UEConfig(count=5, ue_class="pedestrian"),
                traffic=TrafficConfig(model_type="Poisson", packet_rate=1000),
                scheduler=SchedulerConfig(algorithm="RoundRobin"),
            )
        elif scenario == "qos":
            return SimulationSpec(
                duration=1000,
                seed=42,
                scenario="qos",
                bs=BSConfig(enable_tdl=True),
                ues=UEConfig(count=5, ue_class="pedestrian"),
                traffic=TrafficConfig(model_type="Poisson", packet_rate=1000),
                scheduler=SchedulerConfig(algorithm="QosAware"),
                stats=StatsConfig(
                    scheduler_level="advanced",
                    amc_level="advanced",
                    qos_level="basic",
                ),
            )
        raise ValueError(f"Неизвестный сценарий '{scenario}'")

    def get_qos_preset(self) -> List[Dict[str, Any]]:
        return self._get_runner().get_qos_preset()

    def list_scenarios(self) -> List[str]:
        """Доступные сценарии симуляции."""
        return self._get_runner().list_scenarios()

    def list_algorithms(self) -> List[str]:
        """Доступные алгоритмы планировщика."""
        return self._get_runner().list_algorithms()

    def list_channel_models(self) -> List[str]:
        """Модели канала, работоспособные в текущем состоянии ядра."""
        return _usable_channel_models(self._get_runner().list_channel_models())

    def list_traffic_models(self) -> List[str]:
        """Модели трафика, которые API умеет сконфигурировать."""
        return _configurable_traffic_models(self._get_runner().list_traffic_models())

    def list_mobility_models(self) -> List[str]:
        """Доступные модели мобильности."""
        return self._get_runner().list_mobility_models()


# ==============================================================================
# 5. ПАРСИНГ ФАЙЛОВ
# ==============================================================================

def _find_exported(exported: List[str], target_path: str) -> Optional[str]:
    """Найти файл среди фактически экспортированных в последнем прогоне.

    Поддерживает вложенные префиксы ('nested/run'): сравнивает как полный
    путь, так и базовое имя файла. Файл из списка экспорта гарантированно
    принадлежит текущему прогону.
    """
    target_name = Path(target_path).name
    for path in exported:
        if path == target_path or Path(path).name == target_name:
            return path
    return None


def _usable_channel_models(registry: List[str]) -> List[str]:
    """Модели канала, работоспособные в текущем состоянии ядра (#75)."""
    return [m for m in registry if not m.endswith("-SC")]


def _configurable_traffic_models(registry: List[str]) -> List[str]:
    """Модели трафика, которые API умеет сконфигурировать."""
    return [m for m in registry if m in TRAFFIC_MODEL_PARAMS]


# Соответствие полей SimulationResult колонкам CSV StatsManager.
_RESULT_COLUMNS: Dict[str, str] = {
    "jain_fairness": "dl_fairness_jain_index",
    "avg_throughput_kbps": "dl_throughput_sum_kbps",
    "avg_se": "dl_spectral_efficiency_bps_hz",
    "avg_prb_utilization_pct": "dl_prb_utilization_pct",
}


def _parse_stats_files(csv_path: Optional[str]) -> Dict[str, Optional[float]]:
    """
    Парсинг основного CSV, сгенерированного StatsManager.

    Формат: разделитель ';', числа с запятой (locale='ru').
    Метрики усредняются по всем TTI за один проход по файлу.

    Существование файла гарантируется _existing() до вызова,
    повторная проверка на диске здесь не нужна.

    Args:
        csv_path: Путь к основному CSV или None, если файла нет.

    Returns:
        Словарь метрик. jain_fairness равен None, если колонка отсутствует
        или пуста (уровень метрик ниже ADVANCED).
    """
    result: Dict[str, Optional[float]] = {
        "jain_fairness": None,
        "avg_throughput_kbps": 0.0,
        "avg_se": 0.0,
        "avg_prb_utilization_pct": 0.0,
    }

    if csv_path is None:
        return result

    sums = {key: 0.0 for key in _RESULT_COLUMNS}
    counts = {key: 0 for key in _RESULT_COLUMNS}

    with open(csv_path, "r", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            for key, column in _RESULT_COLUMNS.items():
                raw = row.get(column, "")
                if not raw:
                    continue
                try:
                    value = float(raw.replace(",", "."))
                except ValueError:
                    continue
                sums[key] += value
                counts[key] += 1

    for key in _RESULT_COLUMNS:
        if counts[key]:
            result[key] = sums[key] / counts[key]

    return result