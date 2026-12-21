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
# Версия: 1.1.0
# Дата последнего изменения: 2026-12-20
# Версия Python Kernel: 3.12.9
# Автор: Кудрявцев Александр
#
# Зависимости:
# - ISimulationRunner.py (контракт раннера, внедряется через DI)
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
# 5: Парсинг файлов      — реальный парсинг CSV StatsManager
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
#------------------------------------------------------------------------------
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable, Tuple
from pathlib import Path
import csv

from ISimulationRunner import ISimulationRunner

# ==============================================================================
# 1. КОНФИГИ (ВХОД)
# ==============================================================================

@dataclass(slots=True)
class BSConfig:
    """Конфигурация базовой станции."""
    x: float = 0.0
    y: float = 0.0
    height: float = 35.0
    frequency_GHz: float = 1.8
    bandwidth: float = 10
    ch_model_type: str = "UMa"
    use_simple_buffer: bool = True
    enable_tdl: bool = False


@dataclass(slots=True)
class UEConfig:
    """Конфигурация пользовательских устройств."""
    count: int = 5
    ue_class: str = "random"
    x_min: float = -500
    x_max: float = 500
    y_min: float = -500
    y_max: float = 500

    def __post_init__(self):
        if self.count <= 0:
            raise ValueError(f"Количество UE должно быть > 0, получено {self.count}")
        valid_classes = {"random", "pedestrian", "cyclist", "car"}
        if self.ue_class not in valid_classes:
            raise ValueError(f"Неизвестный ue_class '{self.ue_class}'. Допустимые: {sorted(valid_classes)}")
        if self.x_min >= self.x_max:
            raise ValueError(f"x_min должен быть < x_max, получено {self.x_min} >= {self.x_max}")
        if self.y_min >= self.y_max:
            raise ValueError(f"y_min должен быть < y_max, получено {self.y_min} >= {self.y_max}")


@dataclass(slots=True)
class SchedulerConfig:
    """Конфигурация планировщика."""
    algorithm: str = "RoundRobin"
    max_dl_ue_tti: Optional[int] = None
    pcfich: int = 2
    max_dl_cce_allowance: Optional[int] = None
    window_size: int = 100
    enable_window: bool = True


@dataclass(slots=True)
class StatsConfig:
    enabled: bool = True
    collect_interval: int = 1
    scheduler_level: str = "basic"
    amc_level: str = "basic"
    pdcch_level: str = "none"
    qos_level: str = "none" 
    file_prefix: str = "sim_stats"


@dataclass(slots=True)
class TrafficConfig:
    """
    Конфигурация трафика.
    По умолчанию работает с Poisson (packet_rate).
    Для остальных моделей нужны дополнительные параметры (круг 1, снятие ограничения).
    """
    model_type: str = "Poisson"
    packet_rate: float = 5000.0
    # OnOff
    duration_on: Optional[float] = None
    duration_off: Optional[float] = None
    # Periodic
    packet_interval: Optional[float] = None
    packet_size: Optional[int] = None
    # ConstBitrate
    bitrate: Optional[str] = None

    def __post_init__(self):
        if self.model_type == "OnOff":
            if self.duration_on is None or self.duration_off is None:
                raise ValueError("Для модели OnOff нужны duration_on и duration_off")
        if self.model_type == "Periodic":
            if self.packet_interval is None or self.packet_size is None:
                raise ValueError("Для модели Periodic нужны packet_interval и packet_size")
        if self.model_type == "ConstBitrate":
            if self.bitrate is None or self.packet_size is None:
                raise ValueError("Для модели ConstBitrate нужны bitrate и packet_size")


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
    packet_interval: Optional[float] = None
    packet_size: Optional[int] = None
    bitrate: Optional[str] = None

    def __post_init__(self):
        if not 1 <= self.qci <= 9:
            raise ValueError(f"QCI должен быть от 1 до 9, получено {self.qci}")
        if self.model_type == "Poisson":
            if self.packet_rate is None or self.packet_rate <= 0:
                raise ValueError("Для Poisson packet_rate должен быть > 0")
        if self.model_type == "OnOff":
            if self.duration_on is None or self.duration_off is None:
                raise ValueError("Для OnOff нужны duration_on и duration_off")
        if self.model_type == "Periodic":
            if self.packet_interval is None or self.packet_size is None:
                raise ValueError("Для Periodic нужны packet_interval и packet_size")
        if self.model_type == "ConstBitrate":
            if self.bitrate is None or self.packet_size is None:
                raise ValueError("Для ConstBitrate нужны bitrate и packet_size")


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
        if self.ue_id <= 0:
            raise ValueError(f"ue_id должен быть > 0, получено {self.ue_id}")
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


@dataclass(slots=True)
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
    traffic_profiles: Optional[List[UEProfile]] = None  # круг 2: кастомные профили

    def __post_init__(self):
        if self.duration <= 0:
            raise ValueError(f"Длительность симуляции должна быть > 0, получено {self.duration}")
        if self.update_interval <= 0:
            raise ValueError(f"Интервал обновления должен быть > 0, получено {self.update_interval}")
        if self.mobility_interval <= 0:
            raise ValueError(f"Интервал мобильности должен быть > 0, получено {self.mobility_interval}")
        if self.channel_interval <= 0:
            raise ValueError(f"Интервал канала должен быть > 0, получено {self.channel_interval}")
        if self.scenario not in {"simple", "qos"}:
            raise ValueError(f"Неизвестный сценарий '{self.scenario}'. Допустимые: simple, qos")
        if self.traffic_profiles is not None:  # Валидация кастомных профилей (круг 2)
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


# ==============================================================================
# 2. РЕЗУЛЬТАТ (ВЫХОД)
# ==============================================================================

@dataclass(slots=True)
class SimulationResult:
    """Результат симуляции."""
    duration_tti: int
    algorithm: str
    num_ues: int

    jain_fairness: Optional[float] = None
    avg_cell_throughput_kbps: float = 0.0
    avg_spectral_efficiency: float = 0.0
    avg_prb_utilization_pct: float = 0.0

    csv_path: Optional[str] = None
    detailed_csv_path: Optional[str] = None

    def to_files(self) -> Dict[str, Optional[str]]:
        return {"main": self.csv_path, "detailed": self.detailed_csv_path}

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
    CLI (Ника) и FastAPI работают через ISimulationAPI.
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
                            В CLI это будет lambda: SimulationRunner().
                            В тестах это FakeRunner.
        """
        self._runner_factory = runner_factory

    def run(self, spec: SimulationSpec) -> SimulationResult:
        """
        Запуск симуляции.
        1. Получаем раннер через фабрику
        2. Раннер собирает ядро, запускает SM и возвращает file_prefix
        3. API читает файлы и собирает результат
        """
        errors = self.validate(spec)
        if errors:
            raise ValueError(f"Ошибка валидации конфига: {errors}")

        runner = self._runner_factory()
        
        file_prefix = runner.run(spec)

        # Пути отражают реальное наличие файлов: детальный CSV появляется
        # только при уровне FULL, при stats.enabled=False файлов нет вовсе.
        csv_path = f"{file_prefix}.csv"
        detailed_csv_path = f"{file_prefix}_detailed.csv"

        csv_path = csv_path if Path(csv_path).exists() else None
        detailed_csv_path = detailed_csv_path if Path(detailed_csv_path).exists() else None

        metrics = _parse_stats_files(csv_path)

        return SimulationResult(
            duration_tti=spec.duration,
            algorithm=spec.scheduler.algorithm,
            num_ues=spec.ues.count,
            jain_fairness=metrics.get("jain_fairness"),
            avg_cell_throughput_kbps=metrics.get("avg_throughput_kbps", 0.0),
            avg_spectral_efficiency=metrics.get("avg_se", 0.0),
            avg_prb_utilization_pct=metrics.get("avg_prb_utilization_pct", 0.0),
            csv_path=csv_path,
            detailed_csv_path=detailed_csv_path,
        )

    def validate(self, spec: SimulationSpec) -> List[str]:
        """
        Проверка совместимости параметров (логическая валидация).
        """
        errors: List[str] = []

        if spec.scenario not in self.list_scenarios():
            errors.append(f"Сценарий '{spec.scenario}' не поддерживается API.")

        if spec.scheduler.algorithm not in self.list_algorithms():
            errors.append(f"Алгоритм '{spec.scheduler.algorithm}' не найден.")

        if spec.bs.ch_model_type not in self.list_channel_models():
            errors.append(f"Модель канала '{spec.bs.ch_model_type}' не найдена.")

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
                bs=BSConfig(use_simple_buffer=False, enable_tdl=True),
                ues=UEConfig(count=5, ue_class="pedestrian"),
                traffic=TrafficConfig(model_type="Poisson", packet_rate=1000),
                scheduler=SchedulerConfig(algorithm="QosAware"),
                stats=StatsConfig(
                    scheduler_level="advanced",
                    qos_level="basic",
                ),
            )
        raise ValueError(f"Неизвестный сценарий '{scenario}'")

    def get_qos_preset(self) -> List[Dict[str, Any]]:
        return self._runner_factory().get_qos_preset()
    
    def list_scenarios(self) -> List[str]:
        """
        Доступные сценарии симуляции.
        """
        return self._runner_factory().list_scenarios()

    def list_algorithms(self) -> List[str]:
        """
        Доступные алгоритмы планировщика.
        """
        return self._runner_factory().list_algorithms()

    def list_channel_models(self) -> List[str]:
        """
        Доступные модели каналов.
        """
        return self._runner_factory().list_channel_models()

    def list_traffic_models(self) -> List[str]:
        """
        Доступные модели трафика.
        """
        return self._runner_factory().list_traffic_models()

    def list_mobility_models(self) -> List[str]:
        """
        Доступные модели мобильности.
        """
        return self._runner_factory().list_mobility_models()


# ==============================================================================
# 5. ПАРСИНГ ФАЙЛОВ (ВРЕМЕННЫЙ)
# ==============================================================================

def _parse_stats_files(csv_path: Optional[str]) -> Dict[str, float]:
    """
    Парсинг основного CSV, сгенерированного StatsManager.

    Формат: разделитель ';', числа с запятой (locale='ru').
    Метрики усредняются по всем TTI.
    При отсутствии файла возвращаются нулевые значения.
    """

    result = {
        "jain_fairness": None,
        "avg_throughput_kbps": 0.0,
        "avg_se": 0.0,
        "avg_prb_utilization_pct": 0.0,
    }

    if csv_path is None:
        return result

    csv_file = Path(csv_path)
    if not csv_file.exists():
        return result
    
    jain_values = []
    throughput_values = []
    se_values = []
    prb_values = []
    
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            # Jain's Fairness Index
            jain_str = row.get("dl_fairness_jain_index", "")
            if jain_str:
                try:
                    jain_values.append(float(jain_str.replace(",", ".")))
                except ValueError:
                    pass
            
            # Throughput (kbps)
            tp_str = row.get("dl_throughput_sum_kbps", "")
            if tp_str:
                try:
                    throughput_values.append(float(tp_str.replace(",", ".")))
                except ValueError:
                    pass
            
            # Spectral Efficiency (bps/Hz)
            se_str = row.get("dl_spectral_efficiency_bps_hz", "")
            if se_str:
                try:
                    se_values.append(float(se_str.replace(",", ".")))
                except ValueError:
                    pass
            
            # PRB Utilization (%)
            prb_str = row.get("dl_prb_utilization_pct", "")
            if prb_str:
                try:
                    prb_values.append(float(prb_str.replace(",", ".")))
                except ValueError:
                    pass
    
    # Усредняем
    if jain_values:
        result["jain_fairness"] = sum(jain_values) / len(jain_values)
    if throughput_values:
        result["avg_throughput_kbps"] = sum(throughput_values) / len(throughput_values)
    if se_values:
        result["avg_se"] = sum(se_values) / len(se_values)
    if prb_values:
        result["avg_prb_utilization_pct"] = sum(prb_values) / len(prb_values)
    
    return result