"""
Модуль STATS_MANAGER: универсальная событийно-коллекторная телеметрия LTE-симуляции.

===============================================================================
Архитектурный статус: Универсальная событийно-коллекторная архитектура (OCP).
===============================================================================
Модуль реализует Open-Closed Principle (OCP):
- Ядро StatsManager больше НЕ привязано к конкретному набору модулей симулятора.
- Владелец любого доменного модуля (Scheduler, AMC, PDCCH, Buffer/QoS, Channel,
  Mobility, Traffic, HARQ и др.) реализует универсальный контракт IStatsCollector
  (или наследуется от BaseStatsCollector) внутри своего модуля.
- Новый коллектор подключается через stats_manager.register_collector(collector).
- Добавление новой телеметрии НЕ ТРЕБУЕТ изменений кода StatsManager,
  модификации метода collect() или переписывания конфигурационных структур.

Для сохранения 100% обратной совместимости с существующим кодом и тестовыми стендами
предусмотрены встроенные адаптеры (LegacySchedulerCollector, LegacyAmcCollector,
LegacyBufferCollector, LegacyPdcchCollector), которые регистрируются автоматически
при передаче scheduler и base_station в StatsManager.
"""

import csv
import json
import math
import os
import warnings
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Union, runtime_checkable

import GLOBALS
import numpy as np


# =============================================================================
# Уровни детализации телеметрии
# =============================================================================

class MetricLevel(IntEnum):
    """
    Уровни детализации сбора метрик.

    - NONE: Не собирать (0% накладных расходов).
    - BASIC: Только базовые агрегаты и счетчики (total, avg, count).
    - ADVANCED: Расчетные индексы, мин/макс/стд, распределения и эффективность.
    - FULL: Полная детализация, включая поабонентные (per-UE) метрики.
    """

    NONE = 0
    BASIC = 1
    ADVANCED = 2
    FULL = 3

    @classmethod
    def from_value(cls, val: Union["MetricLevel", int, str]) -> "MetricLevel":
        """Безопасное преобразование строки или числа в MetricLevel."""
        if isinstance(val, MetricLevel):
            return val
        if isinstance(val, int):
            try:
                return cls(val)
            except ValueError:
                return cls.BASIC
        if isinstance(val, str):
            clean = val.strip().lower()
            mapping = {
                "none": cls.NONE,
                "0": cls.NONE,
                "basic": cls.BASIC,
                "1": cls.BASIC,
                "advanced": cls.ADVANCED,
                "2": cls.ADVANCED,
                "full": cls.FULL,
                "3": cls.FULL,
            }
            return mapping.get(clean, cls.BASIC)
        return cls.BASIC


# =============================================================================
# Универсальный контракт коллектора телеметрии
# =============================================================================

@runtime_checkable
class IStatsCollector(Protocol):
    """
    Универсальный контракт коллектора метрик (Protocol).
    Каждый модуль системы (Scheduler, AMC, PDCCH, Buffer/QoS, Channel,
    Mobility, HARQ, Traffic и др.) реализует этот контракт.
    """

    def get_collector_name(self) -> str:
        """
        Уникальный строковый идентификатор коллектора (например, 'scheduler', 'channel').
        Используется как ключ в реестре и для настройки уровня детализации.
        """
        ...

    def collect_aggregated(self, tti: int, level: MetricLevel) -> Dict[str, Any]:
        """
        Собрать агрегированные системные метрики модуля на текущем TTI.

        Args:
            tti (int): Номер текущего TTI симуляции.
            level (MetricLevel): Запрошенный уровень детализации (BASIC, ADVANCED, FULL).

        Returns:
            Dict[str, Any]: Плоский словарь метрик вида {'metric_name': value}.
            Если на данном уровне метрики не собираются, возвращается пустой dict {}.
        """
        ...

    def collect_detailed(self, tti: int, level: MetricLevel) -> Optional[Dict[Any, Dict[str, Any]]]:
        """
        (Опционально) Собрать поабонентные (per-UE) метрики модуля на текущем TTI.

        Args:
            tti (int): Номер текущего TTI симуляции.
            level (MetricLevel): Запрошенный уровень детализации (обычно FULL).

        Returns:
            Dict[Any, Dict[str, Any]] вида {ue_id: {'metric_name': value, ...}},
            или None / {}, если модуль не предоставляет поабонентных данных.
        """
        ...

    def collect_custom_records(self, tti: int, level: MetricLevel) -> Optional[Any]:
        """
        (Опционально) Собрать специфичные многомерные записи (например, QoS per-UE-per-QCI).

        Returns:
            Любая структура данных (например, словарь с записями) или None.
        """
        ...


class BaseStatsCollector:
    """
    Базовый класс для коллекторов с реализациями по умолчанию.
    Разработчикам модулей рекомендуется наследоваться от него.
    """

    default_level: MetricLevel = MetricLevel.BASIC

    def __init__(self, name: str):
        self.name = str(name).lower().strip()

    def get_collector_name(self) -> str:
        return self.name

    def collect_aggregated(self, tti: int, level: MetricLevel) -> Dict[str, Any]:
        return {}

    def collect_detailed(self, tti: int, level: MetricLevel) -> Optional[Dict[Any, Dict[str, Any]]]:
        return None

    def collect_custom_records(self, tti: int, level: MetricLevel) -> Optional[Any]:
        return None


# =============================================================================
# Legacy Protocols для этапа E0 (Extraction с сохранением legacy polling)
# =============================================================================

@runtime_checkable
class ILteGridStatsProvider(Protocol):
    """
    Legacy-протокол доступа к параметрам сетки LTE (Этап E0).
    Явно объявляет bs для соответствия реальным зависимостям fallback-пути.
    """
    num_rb: int
    bandwidth: float
    bs: Optional[Any]


@runtime_checkable
class IAmcStatsProvider(Protocol):
    """Legacy-протокол доступа к статистике AMC (Этап E0)."""

    def get_stats(self) -> Dict[str, Any]:
        ...


@runtime_checkable
class IPdcchStatsProvider(Protocol):
    """Legacy-протокол доступа к статистике PDCCH (Этап E0)."""

    def get_stats(self) -> Dict[str, Any]:
        ...


@runtime_checkable
class ISchedulerStatsProvider(Protocol):
    """
    Legacy-протокол доступа к планировщику (Этап E0).
    Отражает существующие связи Scheduler с AMC, PDCCH и Grid.
    В этапе E1 эти зависимости будут полностью разорваны через реестр коллекторов.
    """
    lte_grid: Optional[ILteGridStatsProvider]
    amc: Optional[IAmcStatsProvider]
    pdcch_manager: Optional[IPdcchStatsProvider]

    def get_stats(self) -> Dict[str, Any]:
        ...



# =============================================================================
# Конфигурационные структуры
# =============================================================================

@dataclass
class LevelsConfig:
    """Конфигурация уровней детализации для зарегистрированных коллекторов."""

    scheduler: MetricLevel = MetricLevel.BASIC
    amc: MetricLevel = MetricLevel.BASIC
    pdcch: MetricLevel = MetricLevel.NONE
    qos: MetricLevel = MetricLevel.NONE
    buffer: MetricLevel = MetricLevel.BASIC
    channel: Optional[MetricLevel] = None
    mobility: Optional[MetricLevel] = None
    traffic: Optional[MetricLevel] = None
    harq: Optional[MetricLevel] = None

    custom_levels: Dict[str, MetricLevel] = field(default_factory=dict)

    def get_level(self, collector_name: str, default: MetricLevel = MetricLevel.BASIC) -> MetricLevel:
        """Получить уровень детализации для коллектора по его имени."""
        cname = collector_name.lower().strip()
        if cname in self.custom_levels:
            return self.custom_levels[cname]
        if hasattr(self, cname):
            val = getattr(self, cname)
            if val is None:
                return default
            if isinstance(val, MetricLevel):
                return val
            return MetricLevel.from_value(val)
        return default

    def set_level(self, collector_name: str, level: Union[MetricLevel, int, str]) -> None:
        """Установить уровень детализации для коллектора."""
        cname = collector_name.lower().strip()
        lvl = MetricLevel.from_value(level)
        if hasattr(self, cname):
            setattr(self, cname, lvl)
        else:
            self.custom_levels[cname] = lvl


@dataclass
class StatisticsConfig:
    """Конфигурация сбора и экспорта статистики."""

    enabled: bool = True
    collect_interval: int = 1
    file_prefix: str = "lte_stats"
    output_dir: str = "."
    export_format: str = "csv"
    export_detailed_format: str = "csv"
    history_max_len: Optional[int] = None
    levels: LevelsConfig = field(default_factory=LevelsConfig)
    auto_register_legacy: bool = True

    def __post_init__(self):
        if self.collect_interval <= 0:
            raise ValueError(f"collect_interval must be >= 1, got {self.collect_interval}")
        if self.history_max_len is not None and self.history_max_len <= 0:
            raise ValueError(f"history_max_len must be > 0, got {self.history_max_len}")
        if not isinstance(self.export_format, str) or self.export_format.strip().lower() not in ("csv", "json"):
            raise ValueError(f"export_format must be 'csv' or 'json', got {self.export_format!r}")
        self.export_format = self.export_format.strip().lower()
        if (
            not isinstance(self.export_detailed_format, str)
            or self.export_detailed_format.strip().lower() not in ("csv", "json")
        ):
            raise ValueError(
                f"export_detailed_format must be 'csv' or 'json', got {self.export_detailed_format!r}"
            )
        self.export_detailed_format = self.export_detailed_format.strip().lower()


@dataclass
class StatsManagerConfig:
    """Конфигурация StatsManager для обратной совместимости."""

    enabled: bool = True
    collect_interval: int = 1
    file_prefix: str = "lte_stats"
    output_dir: str = "."
    export_format: str = "csv"
    export_detailed_format: str = "csv"
    history_max_len: Optional[int] = None

    scheduler_level: Union[MetricLevel, str] = MetricLevel.BASIC
    amc_level: Union[MetricLevel, str] = MetricLevel.BASIC
    pdcch_level: Union[MetricLevel, str] = MetricLevel.NONE
    qos_level: Union[MetricLevel, str] = MetricLevel.NONE
    buffer_level: Union[MetricLevel, str] = MetricLevel.BASIC
    channel_level: Optional[Union[MetricLevel, str]] = None
    mobility_level: Optional[Union[MetricLevel, str]] = None
    traffic_level: Optional[Union[MetricLevel, str]] = None
    harq_level: Optional[Union[MetricLevel, str]] = None

    def to_statistics_config(self) -> StatisticsConfig:
        """Преобразование legacy-конфига в актуальный StatisticsConfig."""
        levels = LevelsConfig(
            scheduler=MetricLevel.from_value(self.scheduler_level),
            amc=MetricLevel.from_value(self.amc_level),
            pdcch=MetricLevel.from_value(self.pdcch_level),
            qos=MetricLevel.from_value(self.qos_level),
            buffer=MetricLevel.from_value(self.buffer_level),
            channel=MetricLevel.from_value(self.channel_level) if self.channel_level is not None else None,
            mobility=MetricLevel.from_value(self.mobility_level) if self.mobility_level is not None else None,
            traffic=MetricLevel.from_value(self.traffic_level) if self.traffic_level is not None else None,
            harq=MetricLevel.from_value(self.harq_level) if self.harq_level is not None else None,
        )
        return StatisticsConfig(
            enabled=self.enabled,
            collect_interval=self.collect_interval,
            file_prefix=self.file_prefix,
            output_dir=self.output_dir,
            export_format=self.export_format,
            export_detailed_format=self.export_detailed_format,
            history_max_len=self.history_max_len,
            levels=levels,
        )


# =============================================================================
# Математические и вспомогательные функции
# =============================================================================

def calculate_std(values: list) -> float:
    """Вычисление стандартного отклонения (выборочного или генерального)."""
    if not values or len(values) < 2:
        return 0.0
    arr = np.array(values, dtype=float)
    return float(np.std(arr, ddof=1 if len(arr) > 1 else 0))


def calculate_cv(values: list) -> float:
    """Вычисление коэффициента вариации CV = std / mean."""
    if not values:
        return 0.0
    mean_val = float(np.mean(values))
    if mean_val == 0.0:
        return 0.0
    return calculate_std(values) / mean_val


def calculate_fairness_dict(ue_throughputs: dict) -> dict:
    """
    Расчет метрик справедливости распределения ресурсов (Jain's Fairness Index, Gini).

    Args:
        ue_throughputs (dict): Словарь вида {ue_id: throughput_bps}

    Returns:
        dict: Метрики справедливости и распределения пропускной способности.
    """
    if not ue_throughputs:
        return {
            "dl_fairness_jain_index": None,
            "dl_throughput_total_bps": 0.0,
            "dl_throughput_mean_bps": 0.0,
            "dl_throughput_min_bps": 0.0,
            "dl_throughput_max_bps": 0.0,
            "dl_throughput_std_bps": 0.0,
            "dl_throughput_cv": 0.0,
            "dl_fairness_gini_index": 0.0,
        }

    vals = [float(v) for v in ue_throughputs.values()]
    n = len(vals)
    total = sum(vals)

    if total == 0.0 or n == 0:
        return {
            "dl_fairness_jain_index": None,
            "dl_throughput_total_bps": 0.0,
            "dl_throughput_mean_bps": 0.0,
            "dl_throughput_min_bps": 0.0,
            "dl_throughput_max_bps": 0.0,
            "dl_throughput_std_bps": 0.0,
            "dl_throughput_cv": 0.0,
            "dl_fairness_gini_index": 0.0,
        }

    sum_sq = sum(x * x for x in vals)
    jain = (total * total) / (n * sum_sq) if sum_sq > 0 else 0.0
    mean = total / n

    # Gini coefficient calculation
    sorted_vals = sorted(vals)
    diff_sum = sum(abs(xi - xj) for xi in sorted_vals for xj in sorted_vals)
    gini = diff_sum / (2 * n * total) if total > 0 else 0.0

    return {
        "dl_fairness_jain_index": round(float(jain), 4),
        "dl_throughput_total_bps": round(float(total), 2),
        "dl_throughput_mean_bps": round(float(mean), 2),
        "dl_throughput_min_bps": round(float(min(vals)), 2),
        "dl_throughput_max_bps": round(float(max(vals)), 2),
        "dl_throughput_std_bps": round(calculate_std(vals), 2),
        "dl_throughput_cv": round(calculate_cv(vals), 4),
        "dl_fairness_gini_index": round(float(gini), 4),
    }


# =============================================================================
# Встроенные адаптеры существующих модулей (Legacy Adapters)
# =============================================================================

def _is_stale_tti(payload: Mapping[str, Any], expected_tti: Optional[int], label: str) -> bool:
    """Проверить, что снимок явно помечен прошлым TTI, отличным от expected_tti."""
    if expected_tti is None or payload.get("tti") is None:
        return False
    try:
        snap_tti = int(payload["tti"])
        if snap_tti != int(expected_tti):
            warnings.warn(f"[StatsManager] Пропущен устаревший снимок {label}: tti={snap_tti} != {expected_tti}")
            return True
    except (TypeError, ValueError):
        pass
    return False


def _read_mapping_stats(provider: Any, label: str, expected_tti: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Безопасно вызвать provider.get_stats() и отбросить устаревший по TTI снимок."""
    if provider is None or not (hasattr(provider, "get_stats") and callable(provider.get_stats)):
        return None
    try:
        snap = provider.get_stats()
        if isinstance(snap, Mapping):
            return None if _is_stale_tti(snap, expected_tti, label) else dict(snap)
    except Exception as exc:
        warnings.warn(f"[StatsManager] Ошибка чтения get_stats() из {label}: {exc}")
    return None


def _merge_ue_metrics(target: Dict[str, Any], incoming: Mapping[str, Any]) -> None:
    """Объединить per-UE метрики (отсутствует только None; 0 — валидное значение)."""
    for key, val in incoming.items():
        if key in target and val is None and target[key] is not None:
            continue
        target[key] = val


def _merge_qos_ue_metrics(target: Dict[str, Any], incoming: Mapping[str, Any]) -> None:
    """Объединить QoS-метрики по (ue_id, metric_name, qci), сохраняя разные QCI и убирая дубли."""
    for ue_id, q_metrics in incoming.items():
        if not isinstance(q_metrics, Mapping):
            continue
        ue_target = target.setdefault(str(ue_id), {})
        for metric_name, val in q_metrics.items():
            if isinstance(val, Mapping):
                ue_target.setdefault(metric_name, {}).update(val)
            elif val is not None or metric_name not in ue_target:
                ue_target[metric_name] = val


class LegacySchedulerCollector(BaseStatsCollector):
    """
    Адаптер телеметрии планировщика ресурсов (SCHEDULER).
    Совместим как со старыми интерфейсами (scheduler.get_stats()),
    так и с результатами вызова scheduler.schedule(tti, users).
    """

    def __init__(self, scheduler: Any):
        super().__init__(name="scheduler")
        self.scheduler = scheduler
        self._last_result: Optional[dict] = None
        self._last_tti: Optional[int] = None

    def record_schedule_result(self, tti: int, result: dict) -> None:
        """Сохранить результат работы планировщика за текущий TTI."""
        self._last_tti = tti
        self._last_result = result

    def _get_schedule_result(self, tti: int) -> Optional[Mapping]:
        if self._last_result is not None:
            return self._last_result if self._last_tti == tti else None
        return getattr(self.scheduler, "_last_schedule_result", None)

    def _read_snapshot(self, tti: int) -> Dict[str, Any]:
        """Получить снимок состояния планировщика."""
        # 1. Если у объекта есть метод get_stats()
        if hasattr(self.scheduler, "get_stats") and callable(self.scheduler.get_stats):
            snap = _read_mapping_stats(self.scheduler, "Scheduler", expected_tti=tti)
            return snap if snap is not None else {}

        # 2. Если результат передан через record_schedule_result
        res = self._get_schedule_result(tti)
        if isinstance(res, Mapping):
            allocation = res.get("allocation", {})
            stats = res.get("statistics", {})

            active_ues = [ue_id for ue_id, rbs in allocation.items() if len(rbs) > 0]
            active_count = len(active_ues)
            eligible_count = len(allocation) if allocation else active_count

            # Вычисление выделенных RB (allocation[ue_id] хранит индексы RB)
            if "total_allocated_rbs" in stats:
                allocated_rbs = stats["total_allocated_rbs"]
            else:
                allocated_rbs = sum(len(rbs) for rbs in allocation.values())

            avg_rbs = (allocated_rbs / active_count) if active_count > 0 else 0.0

            # Расчет использования PRB из сетки, если доступна
            total_rbs = 50  # дефолт для 10 MHz
            grid = getattr(self.scheduler, "lte_grid", None)
            if grid is not None:
                total_rbs = getattr(grid, "rb_per_slot", getattr(grid, "num_rb", 50))
            prb_util = (allocated_rbs / total_rbs * 100.0) if total_rbs > 0 else 0.0

            return {
                "tti": tti,
                "sch_eligible_ue_count": eligible_count,
                "sch_active_ue_count": active_count,
                "dl_rb_allocated_count": allocated_rbs,
                "dl_rb_per_ue_avg": round(avg_rbs, 2),
                "dl_prb_utilization_pct": round(min(prb_util, 100.0), 2),
                "buffer_size_sum_bytes": stats.get("total_effective_bits", 0) // 8,
                "sch_total_time_us": stats.get("sch_total_time_us", 0.0),
                "raw_result": res,
            }

        return {}

    def collect_aggregated(self, tti: int, level: MetricLevel) -> Dict[str, Any]:
        if level == MetricLevel.NONE:
            return {}

        data = self._read_snapshot(tti)
        if not data:
            return {
                "sch_eligible_ue_count": 0,
                "sch_active_ue_count": 0,
                "dl_rb_allocated_count": 0,
                "dl_rb_per_ue_avg": 0.0,
                "dl_prb_utilization_pct": 0.0,
                "buffer_size_sum_bytes": 0,
                "sch_total_time_us": 0.0,
            }

        metrics = {
            "sch_eligible_ue_count": data.get("sch_eligible_ue_count", 0),
            "sch_active_ue_count": data.get("sch_active_ue_count", 0),
            "dl_rb_allocated_count": data.get("dl_rb_allocated_count", 0),
            "dl_rb_per_ue_avg": data.get("dl_rb_per_ue_avg", 0.0),
            "dl_prb_utilization_pct": data.get("dl_prb_utilization_pct", 0.0),
            "buffer_size_sum_bytes": data.get("buffer_size_sum_bytes", 0),
            "sch_total_time_us": data.get("sch_total_time_us", 0.0),
        }

        if level >= MetricLevel.ADVANCED:
            active = metrics["sch_active_ue_count"]
            eligible = metrics["sch_eligible_ue_count"]
            ratio = round((active / eligible) * 100.0, 2) if eligible > 0 else 0.0
            algo_name = getattr(self.scheduler, "algorithm", None) or self.scheduler.__class__.__name__

            priority_list = data.get("sch_priority_list", [])
            if priority_list:
                priority_values = [float(u.get("priority", 0.0)) for u in priority_list]
                p_min = round(min(priority_values), 4)
                p_max = round(max(priority_values), 4)
                mean_p = sum(priority_values) / len(priority_values)
                var_p = sum((x - mean_p) ** 2 for x in priority_values) / len(priority_values)
                p_std = round(var_p ** 0.5, 2) if len(priority_values) >= 2 else 0.0
            else:
                p_min = data.get("sch_priority_min", 0.0)
                p_max = data.get("sch_priority_max", 0.0)
                p_std = data.get("sch_priority_std", 0.0)

            metrics.update({
                "sch_algorithm": str(algo_name),
                "sch_eligible_to_active_ratio": ratio,
                "sch_priority_calc_time_us": data.get("sch_priority_calc_time_us", 0.0),
                "sch_priority_sort_time_us": data.get("sch_priority_sort_time_us", 0.0),
                "sch_priority_list_size": data.get("sch_priority_list_size", eligible),
                "sch_pdcch_blocked_count": data.get("sch_pdcch_blocked_count", 0),
                "sch_avg_priority_value": data.get("sch_avg_priority_value", 0.0),
                "sch_priority_min": p_min,
                "sch_priority_max": p_max,
                "sch_priority_std": p_std,
            })

        return metrics

    def collect_detailed(self, tti: int, level: MetricLevel) -> Optional[Dict[Any, Dict[str, Any]]]:
        if level < MetricLevel.FULL:
            return None

        detailed = {}
        if hasattr(self.scheduler, "get_stats") and callable(self.scheduler.get_stats):
            snap = _read_mapping_stats(self.scheduler, "Scheduler", expected_tti=tti)
            if snap is None:
                return None
        else:
            snap = {}

        if "detailed" in snap and isinstance(snap["detailed"], Mapping) and snap["detailed"]:
            for ue_id, u_info in snap["detailed"].items():
                detailed[ue_id] = {
                    "rb_allocated": u_info.get("rb_allocated", 0),
                    "cce_allocated": u_info.get("cce_allocated", 0),
                    "priority": u_info.get("priority", 0.0),
                }
            return detailed

        priority_list = snap.get("sch_priority_list", [])
        ue_priorities = {
            u["UE_ID"]: u.get("priority", 0.0)
            for u in priority_list
            if isinstance(u, Mapping) and "UE_ID" in u
        }
        if not ue_priorities and isinstance(snap.get("ue_priorities"), Mapping):
            ue_priorities = dict(snap["ue_priorities"])

        ue_buffer_sizes = snap.get("ue_buffer_sizes", {}) if isinstance(snap.get("ue_buffer_sizes"), Mapping) else {}
        ue_transmitted_bits = snap.get("ue_transmitted_bits", {}) if isinstance(snap.get("ue_transmitted_bits"), Mapping) else {}

        res = self._get_schedule_result(tti)
        allocation: Dict[Any, Any] = {}
        user_tp: Dict[Any, Any] = {}
        if isinstance(res, Mapping):
            allocation = res.get("allocation", {}) or {}
            stats = res.get("statistics", {}) or {}
            user_tp = stats.get("user_throughput", {}) or {}
        elif hasattr(self.scheduler, "_last_allocation") and isinstance(self.scheduler._last_allocation, Mapping):
            allocation = dict(self.scheduler._last_allocation)

        all_ue_ids = (
            set(ue_priorities.keys())
            | set(ue_buffer_sizes.keys())
            | set(ue_transmitted_bits.keys())
            | set(allocation.keys())
            | set(user_tp.keys())
        )

        field_sources = (
            ("priority", ue_priorities),
            ("buffer_size_bytes", ue_buffer_sizes),
            ("bits_transmitted", ue_transmitted_bits),
            ("throughput_bps", user_tp),
        )
        for ue_id in all_ue_ids:
            entry = {k: src[ue_id] for k, src in field_sources if ue_id in src}
            if allocation or ue_id in allocation:
                entry["rb_allocated"] = len(allocation.get(ue_id, []))
            if entry:
                detailed[ue_id] = entry

        return detailed if detailed else None


class LegacyAmcCollector(BaseStatsCollector):
    """
    Адаптер телеметрии модуля Адаптивной Модуляции и Кодирования (AMC).
    """

    def __init__(self, scheduler: Any):
        super().__init__(name="amc")
        self.scheduler = scheduler

    def _get_amc_module(self):
        return getattr(self.scheduler, "amc", None)

    @staticmethod
    def _safe_stats_from_dict(
        values_dict: Mapping,
        prefix: str,
        precision: int = 2,
        scale: float = 1.0,
        filter_zeros: bool = True,
    ) -> Dict[str, float]:
        if not values_dict:
            return {
                f"{prefix}_min": 0.0,
                f"{prefix}_max": 0.0,
                f"{prefix}_avg": 0.0,
                f"{prefix}_std": 0.0,
            }
        if filter_zeros:
            vals = [float(v) / scale for v in values_dict.values() if v is not None and v > 0]
        else:
            vals = [float(v) / scale for v in values_dict.values() if v is not None]
        if not vals:
            return {
                f"{prefix}_min": 0.0,
                f"{prefix}_max": 0.0,
                f"{prefix}_avg": 0.0,
                f"{prefix}_std": 0.0,
            }
        min_v = min(vals)
        max_v = max(vals)
        avg_v = sum(vals) / len(vals)
        var_v = sum((x - avg_v) ** 2 for x in vals) / len(vals)
        std_v = var_v ** 0.5
        return {
            f"{prefix}_min": round(min_v, precision),
            f"{prefix}_max": round(max_v, precision),
            f"{prefix}_avg": round(avg_v, precision),
            f"{prefix}_std": round(std_v, precision),
        }

    @staticmethod
    def _cv_pct(values: List[float]) -> float:
        if not values or len(values) < 2:
            return 0.0
        mean_v = sum(values) / len(values)
        if mean_v == 0.0:
            return 0.0
        var_v = sum((x - mean_v) ** 2 for x in values) / len(values)
        return round((var_v ** 0.5 / mean_v) * 100.0, 2)

    def collect_aggregated(self, tti: int, level: MetricLevel) -> Dict[str, Any]:
        if level == MetricLevel.NONE:
            return {}

        amc = self._get_amc_module()
        # 1. Если есть amc.get_stats()
        if amc is not None and hasattr(amc, "get_stats") and callable(amc.get_stats):
            snap = _read_mapping_stats(amc, "AMC", expected_tti=tti)
            if snap is None:
                return {}
            cap_bits = snap.get("dl_capacity_bits_sum_tti", 0)
            tx_bits = snap.get(
                "dl_transmitted_bits_sum_tti",
                snap.get("amc_total_bits_transmitted", 0),
            )
            tput_kbps = snap.get("dl_throughput_sum_kbps", 0.0)
            bits_per_rb = snap.get(
                "dl_bits_per_rb_avg",
                snap.get("amc_avg_bits_per_rb", 0.0),
            )
            cqi_avg = snap.get(
                "dl_cqi_wb_avg_idx",
                snap.get("amc_avg_cqi", 0.0),
            )
            sinr_avg = snap.get("dl_sinr_avg", 0.0)

            metrics: Dict[str, Any] = {
                "dl_bits_per_rb_avg": bits_per_rb,
                "dl_capacity_bits_sum_tti": cap_bits,
                "dl_transmitted_bits_sum_tti": tx_bits,
                "dl_throughput_sum_kbps": tput_kbps,
                "dl_cqi_wb_avg_idx": cqi_avg,
                "dl_sinr_avg": sinr_avg,
            }

            if level >= MetricLevel.ADVANCED:
                ue_throughputs = snap.get("dl_ue_throughputs", {}) or {}
                ue_cqi = snap.get("ue_cqi", {}) or {}
                ue_sinr = snap.get("ue_sinr", {}) or {}
                ue_rb = snap.get("ue_rb_allocated", {}) or {}

                metrics.update(self._safe_stats_from_dict(
                    ue_throughputs, "dl_throughput_kbps", precision=2, scale=1000.0, filter_zeros=True
                ))
                metrics.update(self._safe_stats_from_dict(
                    ue_cqi, "dl_cqi_wb_idx", precision=0, filter_zeros=False
                ))
                metrics.update(self._safe_stats_from_dict(
                    ue_sinr, "dl_sinr", precision=2, filter_zeros=False
                ))

                # RB efficiency
                grid = getattr(self.scheduler, "lte_grid", None)
                total_rbs = getattr(grid, "rb_per_slot", getattr(grid, "num_rb", 50)) if grid else 50
                alloc_rbs = sum(ue_rb.values()) if ue_rb else 0
                if alloc_rbs == 0:
                    sched_snap = _read_mapping_stats(self.scheduler, "Scheduler", expected_tti=tti)
                    if sched_snap is not None:
                        alloc_rbs = sched_snap.get("dl_rb_allocated_count", 0)
                rb_util = (tx_bits / cap_bits * 100.0) if cap_bits > 0 else 0.0
                wasted = int(alloc_rbs * (1.0 - tx_bits / cap_bits)) if cap_bits > 0 else 0
                metrics.update({
                    "dl_rb_utilization_pct": round(rb_util, 2),
                    "dl_rb_wasted_count": wasted,
                    "dl_rb_idle_count": total_rbs - alloc_rbs,
                })

                # Spectral efficiency
                bw_mhz = getattr(grid, "bandwidth", 10.0) if grid else 10.0
                bw_hz = bw_mhz * 1_000_000.0
                if bw_hz > 0:
                    active_tps = [float(tp) for tp in ue_throughputs.values() if tp > 0]
                    se_total = (float(tput_kbps) * 1000.0) / bw_hz
                    se_per_ue = [tp / bw_hz for tp in active_tps]
                    se_avg = (sum(se_per_ue) / len(se_per_ue)) if se_per_ue else 0.0
                    se_peak = max(se_per_ue) if se_per_ue else 0.0
                    cv_se = self._cv_pct(se_per_ue)
                else:
                    se_total = se_avg = se_peak = cv_se = 0.0

                metrics.update({
                    "dl_spectral_efficiency_bps_hz": round(se_total, 4),
                    "dl_spectral_efficiency_avg_ue": round(se_avg, 4),
                    "dl_spectral_efficiency_peak": round(se_peak, 4),
                    "dl_throughput_cv_pct": self._cv_pct([float(tp) for tp in ue_throughputs.values() if tp > 0]),
                    "dl_cqi_cv_pct": self._cv_pct([float(c) for c in ue_cqi.values() if c > 0]),
                    "dl_sinr_cv_pct": self._cv_pct([float(s) for s in ue_sinr.values() if s > 0]),
                    "dl_rb_allocation_cv_pct": self._cv_pct([float(r) for r in ue_rb.values() if r > 0]),
                    "dl_spectral_efficiency_cv_pct": cv_se,
                })

                # Fairness (по мгновенному throughput из ue_throughputs)
                if len(ue_throughputs) >= 2:
                    tps = [float(v) for v in ue_throughputs.values()]
                    s_tp = sum(tps)
                    s_sq = sum(x * x for x in tps)
                    jain = round((s_tp * s_tp) / (len(tps) * s_sq), 4) if (s_tp > 0 and s_sq > 0) else None
                    mean_tp = s_tp / len(tps)
                    var_tp = sum((x - mean_tp) ** 2 for x in tps) / len(tps)
                    metrics.update({
                        "dl_fairness_jain_index": jain,
                        "dl_throughput_variance": round(var_tp, 2),
                        "dl_throughput_std": round(var_tp ** 0.5, 2),
                    })
                elif ue_throughputs:
                    metrics.update({
                        "dl_fairness_jain_index": 1.0,
                        "dl_throughput_variance": 0.0,
                        "dl_throughput_std": 0.0,
                    })

            return metrics

        # 2. Извлечение из результатов планирования
        res = getattr(self.scheduler, "_last_schedule_result", None)
        if isinstance(res, Mapping):
            stats = res.get("statistics", {})
            eff_bits = stats.get("total_effective_bits", 0)
            avg_tp = stats.get("average_dl_throughput", 0.0)

            grid = getattr(self.scheduler, "lte_grid", None)
            bw_mhz = getattr(grid, "bandwidth", 10.0) if grid else 10.0
            spec_eff = (avg_tp / (bw_mhz * 1e6)) if bw_mhz > 0 else 0.0

            return {
                "dl_bits_per_rb_avg": round(stats.get("avg_bits_per_rb", 0.0), 2),
                "dl_capacity_bits_sum_tti": stats.get("total_capacity_bits", 0),
                "dl_transmitted_bits_sum_tti": eff_bits,
                "dl_throughput_sum_kbps": round(avg_tp / 1000.0, 2),
                "dl_cqi_wb_avg_idx": round(stats.get("avg_cqi", 0.0), 2),
                "dl_sinr_avg": round(stats.get("avg_sinr", 0.0), 2),
                "dl_spectral_efficiency_bps_hz": round(spec_eff, 4),
            }

        return {
            "dl_bits_per_rb_avg": 0.0,
            "dl_capacity_bits_sum_tti": 0,
            "dl_transmitted_bits_sum_tti": 0,
            "dl_throughput_sum_kbps": 0.0,
            "dl_cqi_wb_avg_idx": 0.0,
            "dl_sinr_avg": 0.0,
        }

    def collect_detailed(self, tti: int, level: MetricLevel) -> Optional[Dict[Any, Dict[str, Any]]]:
        if level < MetricLevel.FULL:
            return None

        detailed: Dict[Any, Dict[str, Any]] = {}
        amc = self._get_amc_module()
        if amc is not None and hasattr(amc, "get_stats") and callable(amc.get_stats):
            snap = _read_mapping_stats(amc, "AMC", expected_tti=tti)
            if snap is None:
                return None
            if "detailed" in snap and isinstance(snap["detailed"], Mapping) and snap["detailed"]:
                for ue_id, u in snap["detailed"].items():
                    detailed[ue_id] = {
                        "cqi": u.get("cqi", 0),
                        "bits_per_rb": u.get("bits_per_rb", 0),
                        "modulation_order": u.get("modulation_order", 0),
                        "code_rate": u.get("code_rate", 0.0),
                    }
                return detailed

            ue_throughputs = snap.get("dl_ue_throughputs", {}) or {}
            ue_cqi = snap.get("ue_cqi", {}) or {}
            ue_cqi_sbb = snap.get("ue_cqi_sbb", {}) or {}
            ue_sinr = snap.get("ue_sinr", {}) or {}
            ue_rb = snap.get("ue_rb_allocated", {}) or {}

            all_ue_ids = (
                set(ue_throughputs.keys())
                | set(ue_cqi.keys())
                | set(ue_cqi_sbb.keys())
                | set(ue_sinr.keys())
                | set(ue_rb.keys())
            )
            amc_fields = (
                ("cqi", ue_cqi),
                ("cqi_sbb", ue_cqi_sbb),
                ("sinr", ue_sinr),
                ("rb_allocated", ue_rb),
                ("throughput_bps", ue_throughputs),
            )
            for ue_id in all_ue_ids:
                entry = {k: src[ue_id] for k, src in amc_fields if ue_id in src}
                if entry:
                    detailed[ue_id] = entry
            if detailed:
                return detailed

        # Извлечение из пользователей планировщика
        res = getattr(self.scheduler, "_last_schedule_result", None)
        if isinstance(res, Mapping):
            stats = res.get("statistics", {})
            u_tps = stats.get("user_throughput", {})
            u_max = stats.get("user_max_throughput", {})
            for ue_id, tp in u_tps.items():
                detailed[ue_id] = {
                    "throughput_bps": tp,
                    "max_throughput_bps": u_max.get(ue_id, 0),
                }

        return detailed if detailed else None


class LegacyPdcchCollector(BaseStatsCollector):
    """
    Адаптер телеметрии PDCCH (Control Channel Elements).
    """

    def __init__(self, scheduler: Any):
        super().__init__(name="pdcch")
        self.scheduler = scheduler

    def _get_pdcch(self):
        return getattr(self.scheduler, "pdcch_manager", None)

    def collect_aggregated(self, tti: int, level: MetricLevel) -> Dict[str, Any]:
        if level == MetricLevel.NONE:
            return {}

        pdcch = self._get_pdcch()
        if pdcch is not None and hasattr(pdcch, "get_stats") and callable(pdcch.get_stats):
            snap = _read_mapping_stats(pdcch, "PDCCH", expected_tti=tti)
            if snap is None:
                return {}
            metrics: Dict[str, Any] = {
                "pdcch_cce_total_count": snap.get(
                    "pdcch_cce_total_count", snap.get("pdcch_cce_total", 0)
                ),
                "pdcch_cce_allocated_count": snap.get(
                    "pdcch_cce_allocated_count", snap.get("pdcch_cce_used", 0)
                ),
            }
            if level >= MetricLevel.ADVANCED:
                metrics["pdcch_cce_utilization_pct"] = snap.get("pdcch_cce_utilization_pct", 0.0)
            return metrics

        metrics = {
            "pdcch_cce_total_count": 0,
            "pdcch_cce_allocated_count": 0,
        }
        if level >= MetricLevel.ADVANCED:
            metrics["pdcch_cce_utilization_pct"] = 0.0
        return metrics

    def collect_detailed(self, tti: int, level: MetricLevel) -> Optional[Dict[Any, Dict[str, Any]]]:
        if level < MetricLevel.FULL:
            return None

        pdcch = self._get_pdcch()
        snap = _read_mapping_stats(pdcch, "PDCCH", expected_tti=tti)
        if snap is not None:
            ue_cce = snap.get("pdcch_ue_cce_allocations", {})
            if isinstance(ue_cce, Mapping) and ue_cce:
                return {
                    ue_id: {"cce_allocated": int(cce_cnt)}
                    for ue_id, cce_cnt in ue_cce.items()
                }
        return None


def _resolve_buffer_manager(buffer_provider: Any) -> Any:
    """Извлечь IBufferManager из переданного провайдера (BaseStation или BufferManager)."""
    if buffer_provider is None:
        return None
    if hasattr(buffer_provider, "get_stats") and callable(buffer_provider.get_stats):
        return buffer_provider
    bm = getattr(buffer_provider, "buffer_manager", None)
    if bm is not None:
        return bm
    return buffer_provider


def _extract_qos_snapshot(tti: int, buffer_provider: Any) -> Optional[Dict[str, Any]]:
    """Построить снимок QoS (per-UE-per-QCI) из LayeredBufferManager.get_stats()."""
    bm = _resolve_buffer_manager(buffer_provider)
    buffer_stats = _read_mapping_stats(bm, "BufferManager", expected_tti=tti)
    if buffer_stats is None:
        return None

    ue_buffer_size_per_qci = buffer_stats.get("buffer_size_per_ue_per_qci") or {}
    ue_transmitted_bytes_per_qci = buffer_stats.get("extracted_bytes_per_ue_per_qci") or {}
    ue_packets_ext_per_qci = buffer_stats.get("packets_ext_per_ue_per_qci") or {}
    ue_packets_ext_late_per_qci = buffer_stats.get("packets_ext_late_per_ue_per_qci") or {}
    ue_packets_added_per_qci = buffer_stats.get("packets_added_per_ue_per_qci") or {}
    ue_packets_dropped_per_qci = buffer_stats.get("packets_dropped_per_ue_per_qci") or {}
    ue_packets_expired_per_qci = buffer_stats.get("packets_expired_per_ue_per_qci") or {}
    ue_oldest_delay_per_qci = buffer_stats.get("oldest_delay_per_ue_per_qci") or {}
    avg_delay_per_ue_per_qci = buffer_stats.get("avg_delay_per_ue_per_qci") or {}

    all_ue_ids = (
        set(ue_buffer_size_per_qci.keys())
        | set(ue_transmitted_bytes_per_qci.keys())
        | set(ue_packets_ext_per_qci.keys())
        | set(ue_packets_ext_late_per_qci.keys())
        | set(ue_packets_added_per_qci.keys())
        | set(ue_packets_dropped_per_qci.keys())
        | set(ue_packets_expired_per_qci.keys())
        | set(ue_oldest_delay_per_qci.keys())
        | set(avg_delay_per_ue_per_qci.keys())
    )

    if not all_ue_ids:
        return None

    qos_snapshot: Dict[str, Any] = {"tti": tti, "qos_ue_metrics": {}}
    for ue_id in all_ue_ids:
        qos_snapshot["qos_ue_metrics"][str(ue_id)] = {
            "buffer_size": ue_buffer_size_per_qci.get(ue_id, {}),
            "bytes_transmitted": ue_transmitted_bytes_per_qci.get(ue_id, {}),
            "packets_transmitted": ue_packets_ext_per_qci.get(ue_id, {}),
            "late_packets_transmitted": ue_packets_ext_late_per_qci.get(ue_id, {}),
            "packets_added": ue_packets_added_per_qci.get(ue_id, {}),
            "packets_dropped": ue_packets_dropped_per_qci.get(ue_id, {}),
            "packets_expired": ue_packets_expired_per_qci.get(ue_id, {}),
            "hol_delay": ue_oldest_delay_per_qci.get(ue_id, {}),
            "avg_delay": avg_delay_per_ue_per_qci.get(ue_id, {}),
        }

    return qos_snapshot


class LegacyBufferCollector(BaseStatsCollector):
    """
    Адаптер телеметрии буферов базовой станции и очередей.
    Поддерживает SimpleBufferManager / LayeredBufferManager (через get_stats()),
    а также legacy-провайдеры.
    """

    def __init__(self, buffer_provider: Any, manager: Any = None, include_qos: bool = True):
        super().__init__(name="buffer")
        self.buffer_provider = buffer_provider
        self.manager = manager
        self._include_qos = include_qos

    def collect_aggregated(self, tti: int, level: MetricLevel) -> Dict[str, Any]:
        if level == MetricLevel.NONE:
            return {}

        bp = _resolve_buffer_manager(self.buffer_provider)
        if bp is None:
            return {}

        # 1. Актуальный контракт SimpleBufferManager / LayeredBufferManager: get_stats()
        if hasattr(bp, "get_stats") and callable(bp.get_stats):
            st = _read_mapping_stats(bp, "BufferManager", expected_tti=tti)
            if st is None:
                return {}
            avg_delays: List[float] = []
            max_delays: List[float] = []

            if isinstance(st.get("avg_delay_per_ue"), Mapping):
                avg_delays = [
                    float(v) for v in st["avg_delay_per_ue"].values()
                    if v is not None and v > 0
                ]
                max_delays = [
                    float(v) for v in st.get("oldest_delay_per_ue", {}).values()
                    if v is not None
                ]
            elif isinstance(st.get("avg_delay_per_ue_per_qci"), Mapping):
                for qci_map in st["avg_delay_per_ue_per_qci"].values():
                    if isinstance(qci_map, Mapping):
                        avg_delays.extend(
                            float(v) for v in qci_map.values() if v is not None and v > 0
                        )
                for qci_map in st.get("oldest_delay_per_ue_per_qci", {}).values():
                    if isinstance(qci_map, Mapping):
                        max_delays.extend(
                            float(v) for v in qci_map.values() if v is not None
                        )

            avg_delay = round(sum(avg_delays) / len(avg_delays), 2) if avg_delays else 0.0
            max_delay = round(max(max_delays), 2) if max_delays else 0.0

            return {
                "buf_occupancy_total_bytes": st.get("total_buffer_size", 0),
                "buf_packets_added": st.get("total_packets_added", 0),
                "buf_dropped_packets": (
                    st.get("total_packets_dropped", 0) + st.get("global_packets_dropped", 0)
                ),
                "buf_expired_packets": st.get("total_packets_expired", 0),
                "buf_avg_packet_delay_ms": avg_delay,
                "buf_max_hol_delay_ms": max_delay,
            }

        # 2. Fallback: если это мок BaseStation с методом GET_GLOBAL_BUFFER_STATUS
        if hasattr(bp, "GET_GLOBAL_BUFFER_STATUS") and callable(bp.GET_GLOBAL_BUFFER_STATUS):
            try:
                status = bp.GET_GLOBAL_BUFFER_STATUS(tti)
                return {
                    "buf_occupancy_total_bytes": status.get("total_size", 0),
                    "buf_total_packets": status.get("total_packets", 0),
                    "buf_dropped_packets": status.get("total_dropped", 0),
                    "buf_expired_packets": status.get("total_expired", 0),
                    "buf_avg_packet_delay_ms": round(status.get("avg_delay", 0.0), 2),
                    "buf_max_hol_delay_ms": round(float(status.get("max_delay", 0.0)), 2),
                }
            except Exception as exc:
                warnings.warn(f"[StatsManager] Ошибка GET_GLOBAL_BUFFER_STATUS: {exc}")

        # 3. Fallback: если это мок с методом get_summary()
        if hasattr(bp, "get_summary") and callable(bp.get_summary):
            try:
                summary = bp.get_summary()
                return {
                    "buf_occupancy_total_bytes": summary.get("total_bytes", 0),
                    "buf_total_packets": summary.get("total_packets", 0),
                    "buf_dropped_packets": summary.get("dropped_packets", 0),
                    "buf_expired_packets": summary.get("expired_packets", 0),
                    "buf_avg_packet_delay_ms": round(summary.get("avg_delay_ms", 0.0), 2),
                    "buf_max_hol_delay_ms": round(summary.get("max_hol_delay_ms", 0.0), 2),
                }
            except Exception as exc:
                warnings.warn(f"[StatsManager] Ошибка get_summary() буфера: {exc}")

        return {}

    def collect_detailed(self, tti: int, level: MetricLevel) -> Optional[Dict[Any, Dict[str, Any]]]:
        if level < MetricLevel.FULL:
            return None

        bp = _resolve_buffer_manager(self.buffer_provider)
        if bp is None:
            return None

        detailed: Dict[Any, Dict[str, Any]] = {}
        st = _read_mapping_stats(bp, "BufferManager", expected_tti=tti)
        if st is not None:
            added_per_ue = st.get("packets_added_per_ue", {}) or {}
            dropped_per_ue = st.get("packets_dropped_per_ue", {}) or {}
            expired_per_ue = st.get("packets_expired_per_ue", {}) or {}

            if isinstance(st.get("buffer_size_per_ue"), Mapping):
                sz_map = st["buffer_size_per_ue"]
                avg_map = st.get("avg_delay_per_ue", {}) or {}
                hol_map = st.get("oldest_delay_per_ue", {}) or {}
                for ue_id in sz_map.keys():
                    detailed[ue_id] = {
                        "buffer_size_bytes": sz_map.get(ue_id, 0),
                        "buf_packets_added": added_per_ue.get(ue_id, 0),
                        "buf_packets_dropped": dropped_per_ue.get(ue_id, 0),
                        "buf_packets_expired": expired_per_ue.get(ue_id, 0),
                        "buf_avg_delay_ms": round(float(avg_map.get(ue_id, 0.0) or 0.0), 2),
                        "buf_hol_delay_ms": round(float(hol_map.get(ue_id, 0.0) or 0.0), 2),
                    }
                return detailed if detailed else None

            if isinstance(st.get("buffer_size_per_ue_per_qci"), Mapping):
                qci_sz_map = st["buffer_size_per_ue_per_qci"]
                for ue_id, per_qci in qci_sz_map.items():
                    total_sz = sum(per_qci.values()) if isinstance(per_qci, Mapping) else 0
                    detailed[ue_id] = {
                        "buffer_size_bytes": total_sz,
                        "buf_packets_added": added_per_ue.get(ue_id, 0),
                        "buf_packets_dropped": dropped_per_ue.get(ue_id, 0),
                        "buf_packets_expired": expired_per_ue.get(ue_id, 0),
                    }
                return detailed if detailed else None

        return None

    def collect_custom_records(self, tti: int, level: MetricLevel) -> Optional[Any]:
        if not self._include_qos or level == MetricLevel.NONE:
            return None
        return _extract_qos_snapshot(tti, self.buffer_provider)


class LegacyQosCollector(BaseStatsCollector):
    """
    Адаптер QoS-телеметрии (per-UE-per-QCI) поверх LayeredBufferManager.get_stats().
    Управляется отдельным уровнем `qos` в LevelsConfig / StatsManagerConfig.
    """

    default_level: MetricLevel = MetricLevel.NONE

    def __init__(self, buffer_provider: Any):
        super().__init__(name="qos")
        self.buffer_provider = buffer_provider

    def collect_custom_records(self, tti: int, level: MetricLevel) -> Optional[Any]:
        if level == MetricLevel.NONE:
            return None
        return _extract_qos_snapshot(tti, self.buffer_provider)


# =============================================================================
# Готовые коллекторы физики (Channel, Mobility, Traffic)
# =============================================================================

class ChannelStatsCollector(BaseStatsCollector):
    """Коллектор метрик радиоканала (SINR, CQI, Pathloss)."""

    def __init__(self, channel_source: Any):
        super().__init__(name="channel")
        self.channel_source = channel_source

    def collect_aggregated(self, tti: int, level: MetricLevel) -> Dict[str, Any]:
        if level == MetricLevel.NONE:
            return {}

        sinrs = []
        # Источник может быть UECollection или ChannelModel
        if hasattr(self.channel_source, "GET_ALL_USERS"):
            for ue in self.channel_source.GET_ALL_USERS():
                if hasattr(ue, "SINR") and ue.SINR is not None:
                    sinrs.append(float(ue.SINR))
        elif hasattr(self.channel_source, "get_all_ue_sinr"):
            sinrs = list(self.channel_source.get_all_ue_sinr().values())

        if not sinrs:
            return {"ch_sinr_avg": 0.0, "ch_active_links": 0}

        avg_sinr = sum(sinrs) / len(sinrs)
        res = {
            "ch_sinr_avg": round(avg_sinr, 2),
            "ch_active_links": len(sinrs),
        }
        if level >= MetricLevel.ADVANCED:
            res["ch_sinr_min"] = round(min(sinrs), 2)
            res["ch_sinr_max"] = round(max(sinrs), 2)
        return res

    def collect_detailed(self, tti: int, level: MetricLevel) -> Optional[Dict[Any, Dict[str, Any]]]:
        if level < MetricLevel.FULL:
            return None

        detailed = {}
        if hasattr(self.channel_source, "GET_ALL_USERS"):
            for ue in self.channel_source.GET_ALL_USERS():
                raw_sinr = getattr(ue, "SINR", None)
                sinr_val = round(float(raw_sinr), 2) if raw_sinr is not None else 0.0
                raw_cqi = getattr(ue, "cqi", None)
                cqi_val = int(raw_cqi) if raw_cqi is not None else 0
                detailed[ue.UE_ID] = {
                    "ch_sinr": sinr_val,
                    "ch_cqi": cqi_val,
                }
        return detailed if detailed else None


class MobilityStatsCollector(BaseStatsCollector):
    """Коллектор метрик перемещения терминалов (координаты, скорость, дистанция)."""

    def __init__(self, mobility_source: Any):
        super().__init__(name="mobility")
        self.mobility_source = mobility_source

    def collect_aggregated(self, tti: int, level: MetricLevel) -> Dict[str, Any]:
        if level == MetricLevel.NONE:
            return {}

        speeds = []
        distances = []
        if hasattr(self.mobility_source, "GET_ALL_USERS"):
            for ue in self.mobility_source.GET_ALL_USERS():
                vel = getattr(ue, "velocity", None)
                if vel is not None:
                    speeds.append(float(vel))
                dist = getattr(ue, "dist_to_BS_2D", None)
                if dist is not None:
                    distances.append(float(dist))

        if not speeds and not distances:
            return {}

        res = {}
        if speeds:
            res["mob_speed_avg_ms"] = round(sum(speeds) / len(speeds), 2)
        if distances:
            res["mob_distance_avg_m"] = round(sum(distances) / len(distances), 1)

        return res

    def collect_detailed(self, tti: int, level: MetricLevel) -> Optional[Dict[Any, Dict[str, Any]]]:
        if level < MetricLevel.FULL:
            return None

        detailed = {}
        if hasattr(self.mobility_source, "GET_ALL_USERS"):
            for ue in self.mobility_source.GET_ALL_USERS():
                pos = getattr(ue, "position", None) or (0.0, 0.0)
                vel = getattr(ue, "velocity", None)
                detailed[ue.UE_ID] = {
                    "mob_x": round(float(pos[0]), 2),
                    "mob_y": round(float(pos[1]), 2),
                    "mob_speed_ms": round(float(vel), 2) if vel is not None else 0.0,
                }
        return detailed if detailed else None


# =============================================================================
# Главный фасад: StatsManager (Универсальный реестр коллекторов)
# =============================================================================

class StatsManager:
    """
    Менеджер сбора и экспорта статистики LTE-симуляции.

    Архитектура:
    - Универсальный реестр коллекторов (IStatsCollector).
    - Опрашивает зарегистрированные коллекторы на каждом TTI в соответствии
      с их уровнем детализации (MetricLevel).
    - Автоматически агрегирует системные метрики (history) и поабонентные метрики (detailed_history).
    - Предоставляет экспорт в CSV и JSON с динамическим формированием столбцов.
    """

    def __init__(
        self,
        scheduler: Optional[Any] = None,
        config: Optional[Union[StatisticsConfig, StatsManagerConfig]] = None,
        *,
        buffer_provider: Optional[Any] = None,
    ):
        """
        Инициализация менеджера статистики.

        Args:
            scheduler (Optional[Any]): Планировщик ресурсов (для legacy адаптеров).
            config (Optional[Union[StatisticsConfig, StatsManagerConfig]]): Конфигурация.
            buffer_provider (Optional[Any]): Базовая станция или провайдер буферов.
        """
        if isinstance(config, StatsManagerConfig):
            self.config = config.to_statistics_config()
        elif isinstance(config, StatisticsConfig):
            self.config = config
        else:
            self.config = StatisticsConfig()

        self._collectors: Dict[str, IStatsCollector] = {}

        self.history = deque(maxlen=self.config.history_max_len)
        self.detailed_history = deque(maxlen=self.config.history_max_len)
        self.qos_history = deque(maxlen=self.config.history_max_len)

        self.scheduler = scheduler
        self.buffer_provider = buffer_provider

        # Fallback для buffer_provider из scheduler (временный legacy path этапа E0)
        if self.buffer_provider is None and self.scheduler is not None:
            grid = getattr(self.scheduler, "lte_grid", None)
            bs = getattr(grid, "bs", None)
            if bs is not None:
                warnings.warn(
                    "[StatsManager] Неявное извлечение buffer_provider через scheduler.lte_grid.bs "
                    "является временным legacy fallback (этап E0) и будет удалено в этапе E1. "
                    "Передавайте buffer_provider явно в StatsManager.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                if not getattr(bs, "use_simple_buffer", True) and hasattr(bs, "buffer_manager"):
                    self.buffer_provider = getattr(bs, "buffer_manager", None)
                else:
                    self.buffer_provider = bs

        # Автоматическая регистрация адаптеров существующих модулей
        if self.config.auto_register_legacy:
            self._register_legacy_adapters()

    def _register_legacy_adapters(self) -> None:
        """Регистрация встроенных адаптеров для переданных scheduler и buffer_provider."""
        if self.scheduler is not None:
            self.register_collector(LegacySchedulerCollector(self.scheduler))
            self.register_collector(LegacyAmcCollector(self.scheduler))
            self.register_collector(LegacyPdcchCollector(self.scheduler))

        if self.buffer_provider is not None:
            self.register_collector(LegacyBufferCollector(self.buffer_provider, manager=self, include_qos=False))
            self.register_collector(LegacyQosCollector(self.buffer_provider))

    # -------------------------------------------------------------------------
    # API Реестра коллекторов (Collector Registry)
    # -------------------------------------------------------------------------

    def register_collector(
        self,
        collector: IStatsCollector,
        name: Optional[str] = None,
        level: Optional[Union[MetricLevel, int, str]] = None,
    ) -> None:
        """
        Зарегистрировать коллектор в реестре StatsManager.

        Args:
            collector (IStatsCollector): Экземпляр коллектора.
            name (Optional[str]): Имя коллектора (если None, берется из get_collector_name()).
            level (Optional[Union[MetricLevel, int, str]]): Уровень детализации сбора.
        """
        if name is not None:
            col_name = str(name).lower().strip()
        elif hasattr(collector, "get_collector_name") and callable(collector.get_collector_name):
            col_name = str(collector.get_collector_name()).lower().strip()
        else:
            col_name = collector.__class__.__name__.lower().strip()

        self._collectors[col_name] = collector

        if level is not None:
            self.config.levels.set_level(col_name, MetricLevel.from_value(level))
        elif hasattr(collector, "default_level"):
            # Применяем default_level только если для коллектора нет явно заданного уровня
            explicitly_set = (
                col_name in self.config.levels.custom_levels
                or (
                    hasattr(self.config.levels, col_name)
                    and getattr(self.config.levels, col_name) is not None
                )
            )
            if not explicitly_set:
                self.config.levels.set_level(col_name, getattr(collector, "default_level"))

    def unregister_collector(self, name: str) -> Optional[IStatsCollector]:
        """Удалить коллектор по имени."""
        return self._collectors.pop(name.lower().strip(), None)

    def get_collector(self, name: str) -> Optional[IStatsCollector]:
        """Получить коллектор по имени."""
        return self._collectors.get(name.lower().strip(), None)

    def has_collector(self, name: str) -> bool:
        """Проверить, зарегистрирован ли коллектор с данным именем."""
        return name.lower().strip() in self._collectors

    def set_collector_level(self, name: str, level: Union[MetricLevel, int, str]) -> None:
        """Установить уровень детализации для коллектора."""
        self.config.levels.set_level(name, level)

    @property
    def collectors(self) -> Dict[str, IStatsCollector]:
        """Словарь всех зарегистрированных коллекторов."""
        return dict(self._collectors)

    def record_schedule_result(self, tti: int, sched_result: dict) -> None:
        """
        Передать результат работы планировщика в адаптеры.
        Позволяет LegacySchedulerCollector и LegacyAmcCollector извлекать метрики.
        """
        if hasattr(self.scheduler, "_last_schedule_result"):
            self.scheduler._last_schedule_result = sched_result

        sched_col = self.get_collector("scheduler")
        if isinstance(sched_col, LegacySchedulerCollector):
            sched_col.record_schedule_result(tti, sched_result)

    # -------------------------------------------------------------------------
    # Сбор метрик
    # -------------------------------------------------------------------------

    def collect(self, tti: int) -> None:
        """
        Собрать метрики на текущем TTI со всех зарегистрированных коллекторов.
        """
        if not self.config.enabled:
            return

        snapshot: Dict[str, Any] = {"tti": tti}
        detailed_ue_metrics: Dict[str, Dict[str, Any]] = {}
        qos_ue_metrics_map: Dict[str, Any] = {}
        qos_ue_metrics_list: List[Any] = []
        qos_list_seen_keys = set()

        has_authoritative_buffer = (
            self.has_collector("buffer")
            and self.config.levels.get_level("buffer", MetricLevel.BASIC) >= MetricLevel.FULL
        )

        for name, collector in list(self._collectors.items()):
            level = self.config.levels.get_level(name, MetricLevel.BASIC)

            if level == MetricLevel.NONE:
                continue

            # 1. Агрегированные системные метрики
            if hasattr(collector, "collect_aggregated") and callable(collector.collect_aggregated):
                try:
                    agg = collector.collect_aggregated(tti, level)
                    if isinstance(agg, Mapping) and not _is_stale_tti(agg, tti, name):
                        snapshot.update(agg)
                except Exception as e:
                    warnings.warn(f"[StatsManager] Ошибка collect_aggregated в коллекторе '{name}': {e}")

            # 2. Поабонентные метрики (FULL)
            if level >= MetricLevel.FULL and hasattr(collector, "collect_detailed") and callable(collector.collect_detailed):
                try:
                    detailed = collector.collect_detailed(tti, level)
                    if isinstance(detailed, Mapping):
                        for ue_id, u_metrics in detailed.items():
                            if not isinstance(u_metrics, Mapping):
                                continue
                            incoming = u_metrics
                            if name == "scheduler" and has_authoritative_buffer and "buffer_size_bytes" in incoming:
                                incoming = {k: v for k, v in incoming.items() if k != "buffer_size_bytes"}
                            _merge_ue_metrics(detailed_ue_metrics.setdefault(str(ue_id), {}), incoming)
                except Exception as e:
                    warnings.warn(f"[StatsManager] Ошибка collect_detailed в коллекторе '{name}': {e}")

            # 3. Специфичные многомерные структуры (QoS и др.)
            if hasattr(collector, "collect_custom_records") and callable(collector.collect_custom_records):
                try:
                    custom = collector.collect_custom_records(tti, level)
                    if custom and isinstance(custom, Mapping) and "qos_ue_metrics" in custom and not _is_stale_tti(custom, tti, name):
                        raw_qos = custom["qos_ue_metrics"]
                        if isinstance(raw_qos, Mapping):
                            _merge_qos_ue_metrics(qos_ue_metrics_map, raw_qos)
                        elif isinstance(raw_qos, list):
                            for item in raw_qos:
                                if isinstance(item, Mapping):
                                    dedup_key = (str(item.get("ue_id")), str(item.get("qci")))
                                    if dedup_key not in qos_list_seen_keys:
                                        qos_list_seen_keys.add(dedup_key)
                                        qos_ue_metrics_list.append(item)
                except Exception as e:
                    warnings.warn(f"[StatsManager] Ошибка collect_custom_records в коллекторе '{name}': {e}")

        # Сохранение агрегированного снимка
        self.history.append(deepcopy(snapshot))

        # Сохранение поабонентной детализации
        if detailed_ue_metrics:
            self.detailed_history.append(deepcopy({
                "tti": tti,
                "ue_metrics": detailed_ue_metrics,
            }))

        # Сохранение дедуплицированного QoS-снимка за текущий TTI
        if qos_ue_metrics_map:
            self.qos_history.append(deepcopy({
                "tti": tti,
                "qos_ue_metrics": qos_ue_metrics_map,
            }))
        elif qos_ue_metrics_list:
            self.qos_history.append(deepcopy({
                "tti": tti,
                "qos_ue_metrics": qos_ue_metrics_list,
            }))

    def get_history(self) -> List[Dict[str, Any]]:
        """Вернуть независимую копию агрегированной истории."""
        return deepcopy(list(self.history))

    def get_detailed_history(self) -> List[Dict[str, Any]]:
        """Вернуть независимую копию детальной истории."""
        return deepcopy(list(self.detailed_history))

    def clear_history(self) -> None:
        """Очистить накопленную историю."""
        self.history.clear()
        self.detailed_history.clear()
        self.qos_history.clear()

    def calculate_fairness(self, ue_throughputs: dict) -> dict:
        """Расчет коэффициентов справедливости (Jain's index, Gini)."""
        return calculate_fairness_dict(ue_throughputs)

    # -------------------------------------------------------------------------
    # Экспорт телеметрии
    # -------------------------------------------------------------------------

    def export_all(self, locale: str = "ru") -> List[str]:
        """Экспортировать всю накопленную статистику и вернуть список созданных файлов."""
        paths = []
        prefix = self.config.file_prefix
        out_dir = Path(self.config.output_dir)

        if self.history:
            filename = str(out_dir / f"{prefix}.{self.config.export_format}")
            if self.config.export_format == "json":
                self.export_json(filename)
            else:
                self.export_csv(filename, locale=locale)
            paths.append(filename)

        if self.detailed_history:
            filename = str(out_dir / f"{prefix}_detailed.{self.config.export_detailed_format}")
            if self.config.export_detailed_format == "json":
                self.export_detailed_json(filename)
            else:
                self.export_detailed_csv(filename, locale=locale)
            paths.append(filename)

        if self.qos_history:
            filename = str(out_dir / f"{prefix}_qos.csv")
            self.export_qos_csv(filename, locale=locale)
            paths.append(filename)

        return paths

    def export_csv(self, filename: Optional[str] = None, locale: str = "ru") -> None:
        """
        Экспорт агрегированной истории в CSV.
        Заголовки формируются динамически на основе ключей зарегистрированных коллекторов.
        """
        if not self.history:
            print("[StatsManager] Нет данных для экспорта (history пуста)")
            return

        filename = filename or f"{self.config.file_prefix}.csv"

        # Сбор уникальных заголовков с сохранением порядка
        headers = []
        for snapshot in self.history:
            for k in snapshot.keys():
                if k not in headers:
                    headers.append(k)

        delimiter = ";" if locale == "ru" else ","
        rows = []
        for snapshot in self.history:
            row = {}
            for key in headers:
                val = snapshot.get(key, 0)
                if isinstance(val, dict):
                    row[key] = json.dumps(val, ensure_ascii=False)
                elif isinstance(val, float):
                    row[key] = str(val).replace(".", ",") if locale == "ru" else val
                else:
                    row[key] = val
            rows.append(row)

        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers, delimiter=delimiter)
            writer.writeheader()
            writer.writerows(rows)

        print(f"[StatsManager] Экспортировано {len(rows)} снимков TTI в {filename}")

    def export_json(self, filename: Optional[str] = None) -> None:
        """Экспорт агрегированной истории в JSON."""
        filename = filename or f"{self.config.file_prefix}.json"
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with open(filename, "w", encoding="utf-8") as stream:
            json.dump(self.get_history(), stream, ensure_ascii=False, indent=2)

    def export_detailed_csv(self, filename: Optional[str] = None, locale: str = "ru") -> None:
        """
        Экспорт детальной поабонентной истории в CSV.
        Динамически включает столбцы из любых коллекторов.
        """
        if not self.detailed_history:
            return

        filename = filename or f"{self.config.file_prefix}_detailed.csv"
        delimiter = ";" if locale == "ru" else ","

        standard_order = [
            "tti", "ue_id", "rb_allocated", "throughput_bps",
            "buffer_size_bytes", "cqi", "sinr", "cce_allocated",
        ]
        extra_keys = set()
        for snap in self.detailed_history:
            for u_metrics in snap.get("ue_metrics", {}).values():
                for k in u_metrics.keys():
                    if k not in standard_order:
                        extra_keys.add(k)

        fieldnames = standard_order + sorted(extra_keys)

        rows = []
        for snap in self.detailed_history:
            tti = snap.get("tti", 0)
            for ue_id, u_metrics in snap.get("ue_metrics", {}).items():
                row = {"tti": tti, "ue_id": ue_id}
                for k in fieldnames:
                    if k in ("tti", "ue_id"):
                        continue
                    val = u_metrics.get(k, 0)
                    if isinstance(val, (dict, list)):
                        row[k] = json.dumps(val, ensure_ascii=False)
                    elif isinstance(val, float):
                        row[k] = str(val).replace(".", ",") if locale == "ru" else val
                    else:
                        row[k] = val
                rows.append(row)

        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
            writer.writeheader()
            writer.writerows(rows)

        print(f"[StatsManager] Экспортировано {len(rows)} детальных записей в {filename}")

    def export_detailed_json(self, filename: Optional[str] = None) -> None:
        """Экспорт детальной истории в JSON."""
        filename = filename or f"{self.config.file_prefix}_detailed.json"
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with open(filename, "w", encoding="utf-8") as stream:
            json.dump(self.get_detailed_history(), stream, ensure_ascii=False, indent=2)

    def export_qos_csv(self, filename: Optional[str] = None, locale: str = "ru") -> None:
        """Экспорт специфичной статистики QoS (per-UE-per-QCI) в CSV."""
        if not self.qos_history:
            return

        filename = filename or f"{self.config.file_prefix}_qos.csv"
        delimiter = ";" if locale == "ru" else ","

        def _fmt(v: Any) -> Any:
            if isinstance(v, float):
                return str(v).replace(".", ",") if locale == "ru" else v
            return v

        first_metrics = self.qos_history[0].get("qos_ue_metrics")

        if isinstance(first_metrics, Mapping):
            fieldnames = [
                "tti",
                "ue_id",
                "qci",
                "buffer_size",
                "bits_transmitted",
                "packets_transmitted",
                "late_packets_transmitted",
                "packets_added",
                "packets_dropped",
                "packets_expired",
                "hol_delay",
                "avg_delay",
            ]
            rows = []
            for snap in self.qos_history:
                tti = snap.get("tti", 0)
                qos_map = snap.get("qos_ue_metrics", {})
                if not isinstance(qos_map, Mapping):
                    continue
                for ue_id, metrics in qos_map.items():
                    buffer_size = metrics.get("buffer_size", {})
                    bytes_transmitted = metrics.get("bytes_transmitted", {})
                    packets_transmitted = metrics.get("packets_transmitted", {})
                    late_packets_transmitted = metrics.get("late_packets_transmitted", {})
                    packets_added = metrics.get("packets_added", {})
                    packets_dropped = metrics.get("packets_dropped", {})
                    packets_expired = metrics.get("packets_expired", {})
                    hol_delay = metrics.get("hol_delay", {})
                    avg_delay = metrics.get("avg_delay", {})

                    qci_keys = sorted(
                        set(buffer_size.keys())
                        | set(bytes_transmitted.keys())
                        | set(packets_transmitted.keys())
                        | set(late_packets_transmitted.keys())
                        | set(packets_added.keys())
                        | set(packets_dropped.keys())
                        | set(packets_expired.keys())
                        | set(hol_delay.keys())
                        | set(avg_delay.keys()),
                        key=str,
                    )

                    for qci in qci_keys:
                        tx_bytes = bytes_transmitted.get(qci, 0)
                        tx_bits = (
                            GLOBALS.bytes_to_bits(tx_bytes)
                            if hasattr(GLOBALS, "bytes_to_bits")
                            else int(tx_bytes) * 8
                        )
                        rows.append({
                            "tti": tti,
                            "ue_id": ue_id,
                            "qci": qci,
                            "buffer_size": buffer_size.get(qci, 0),
                            "bits_transmitted": tx_bits,
                            "packets_transmitted": packets_transmitted.get(qci, 0),
                            "late_packets_transmitted": late_packets_transmitted.get(qci, 0),
                            "packets_added": packets_added.get(qci, 0),
                            "packets_dropped": packets_dropped.get(qci, 0),
                            "packets_expired": packets_expired.get(qci, 0),
                            "hol_delay": _fmt(hol_delay.get(qci, 0)),
                            "avg_delay": _fmt(avg_delay.get(qci, 0)),
                        })
        else:
            fieldnames = [
                "tti", "ue_id", "qci", "tx_packets", "tx_bytes",
                "dropped_packets", "dropped_bytes", "avg_delay_ms",
            ]
            rows = []
            for snap in self.qos_history:
                tti = snap.get("tti", 0)
                for item in snap.get("qos_ue_metrics", []):
                    row = {"tti": tti}
                    for fld in fieldnames:
                        if fld == "tti":
                            continue
                        row[fld] = _fmt(item.get(fld, 0))
                    rows.append(row)

        if not rows:
            return

        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
            writer.writeheader()
            writer.writerows(rows)

        print(f"[StatsManager] Экспортировано {len(rows)} QoS-записей в {filename}")


__all__ = [
    "MetricLevel",
    "IStatsCollector",
    "BaseStatsCollector",
    "LevelsConfig",
    "StatisticsConfig",
    "StatsManagerConfig",
    "StatsManager",
    "LegacySchedulerCollector",
    "LegacyAmcCollector",
    "LegacyPdcchCollector",
    "LegacyBufferCollector",
    "LegacyQosCollector",
    "ChannelStatsCollector",
    "MobilityStatsCollector",
    "calculate_fairness_dict",
    "calculate_std",
    "calculate_cv",
]
