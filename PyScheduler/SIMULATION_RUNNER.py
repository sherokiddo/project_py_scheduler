"""
#------------------------------------------------------------------------------
# Модуль: SIMULATION_RUNNER - сборщик сценария (Composition Root)
#------------------------------------------------------------------------------
# Описание:
# Принимает SimulationSpec, создаёт объекты ядра (BS, UE, Grid, Scheduler,
# Stats), настраивает модели (Traffic, Mobility), передаёт в SimulationManager
# и запускает симуляцию. Возвращает file_prefix для API.
#
# Версия: 1.1.0
# Дата последнего изменения: 2026-12-20
# Версия Python Kernel: 3.12.9
# Автор: Кудрявцев Александр
#
# Зависимости:
# - BS_MODULE.py (базовая станция)
# - UE_MODULE.py (пользователи)
# - RES_GRID.py (ресурсная сетка)
# - SCHEDULER.py (планировщик)
# - MOBILITY_MODEL.py (модели мобильности)
# - CHANNEL_MODEL.py (модели канала)
# - TRAFFIC_MODEL.py (модели трафика)
# - SIMULATION_MANAGER.py (оркестратор TTI-цикла)
# - GLOBALS.py (глобальное состояние)
#
# Изменения v1.0.0:
# - Первоначальная версия. Composition Root для сборки сценария.
# - Методы _build_* для создания объектов ядра.
# - _setup_traffic для настройки трафика (simple/qos).
# - Сброс глобального состояния перед каждым прогоном.
#
# Изменения v1.1.0 (круг 2):
# - Трёхуровневая логика _setup_traffic: кастомные профили > пресет > одна модель.
# - Добавлены методы _build_custom_profiles и _collect_model_params.
# - Интерфейс ISimulationRunner перенесён из отдельного файла в этот модуль.
#------------------------------------------------------------------------------
"""

import numpy as np
from typing import Callable, Dict, List, Optional

from SIMULATION_MANAGER import (
    SimulationManager, StatisticsConfig, LevelsConfig, MetricLevel, StatsManager,
)
from BS_MODULE import BaseStation
from UE_MODULE import UECollection
from RES_GRID import RES_GRID_LTE
from SCHEDULER import SchedulerInterface
from MOBILITY_MODEL import MapBorders, MobilityInterface
from CHANNEL_MODEL import ChannelInterface, ChannelModel
from TRAFFIC_MODEL import TrafficModelFactory
import GLOBALS

from abc import ABC, abstractmethod
from typing import Any


class ISimulationRunner(ABC):
    """Контракт сборщика сценария."""

    @abstractmethod
    def run(self, spec: Any) -> str:
        """Собирает сценарий, запускает SM, возвращает file_prefix."""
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

    @abstractmethod
    def get_qos_preset(self) -> List[Dict]:
        """Структура bearer-пресета для сценария qos."""
        ...


class SimulationRunner(ISimulationRunner):
    """Реализация сборщика сценария."""

    # Пресет qos: (QCI, доля от traffic.packet_rate).
    # Сумма долей = 1.0 → нагрузка совпадает со сценарием simple.
    _QOS_PRESET = (
        (1, 0.2),   # VoIP, GBR
        (5, 0.2),   # IMS, non-GBR, приоритет 1
        (9, 0.6),   # Default, best-effort
    )

    _LEVEL_MAP = {
        "none": MetricLevel.NONE,
        "basic": MetricLevel.BASIC,
        "advanced": MetricLevel.ADVANCED,
        "full": MetricLevel.FULL,
    }

    def __init__(self, sm_factory: Callable[[], SimulationManager] = SimulationManager):
        self._sm_factory = sm_factory

    def run(self, spec) -> str:
        """Собрать сценарий, запустить симуляцию, вернуть file_prefix."""
        # 1. Глобальное состояние
        self._setup_seed_and_map(spec)

        # 2. Граф объектов ядра
        bs = self._build_bs(spec)
        ues = self._build_ues(spec, bs)
        grid = self._build_grid(spec, bs)
        scheduler = self._build_scheduler(spec, grid, bs)
        stats = self._build_stats(spec, scheduler)

        # 3. Передача в SM
        sm = self._sm_factory()
        sm.set_base_station(bs)
        sm.set_ue_collection(ues)
        sm.set_lte_grid(grid)
        sm.set_scheduler(scheduler)
        sm.set_stats_manager(stats)
        sm.set_sim_duration(spec.duration)
        sm.set_upd_interval(spec.update_interval)
        sm.set_mobility_interval(spec.mobility_interval)
        sm.set_channel_interval(spec.channel_interval)

        # 4. Модели
        ues.SET_MOBILITY_MODEL(spec.mobility_model)
        self._setup_traffic(sm, ues, spec)

        # 5. Запуск (verbose строго по флагу)
        if spec.verbose:
            sm.enable_verbose_log(to_file=False)
        sm.start_simulation()

        # 6. Префикс для API
        return spec.stats.file_prefix
    
    def _setup_seed_and_map(self, spec) -> None:
        """
        Сброс глобального состояния перед прогоном.
        SEED присваивается всегда (включая None) для изоляции прогонов.
        Словари ChannelModel очищаются для детерминизма.
        """
        GLOBALS.SEED = spec.seed
        GLOBALS.CURRENT_TIME = 0
        if spec.seed is not None:
            np.random.seed(spec.seed)

        ChannelModel.SHADOW_FADING_INFO.clear()
        ChannelModel.CHANNEL_COND_INFO.clear()
        ChannelModel.O2I_INFO.clear()

        MapBorders.reset()
        MapBorders(spec.ues.x_min, spec.ues.x_max, spec.ues.y_min, spec.ues.y_max)

    def _build_bs(self, spec) -> BaseStation:
        """
        Создать БС. Режим буфера выводится из сценария:
        для qos всегда Layered, иначе — по флагу пользователя.
        """
        return BaseStation(
            x=spec.bs.x,
            y=spec.bs.y,
            height=spec.bs.height,
            frequency_GHz=spec.bs.frequency_GHz,
            bandwidth=spec.bs.bandwidth,
            use_simple_buffer=spec.bs.use_simple_buffer and spec.scenario == "simple",
            ch_model_type=spec.bs.ch_model_type,
            enable_tdl=spec.bs.enable_tdl,
        )

    def _build_ues(self, spec, bs) -> UECollection:
        ues = UECollection()
        ues.ADD_RANDOM_USERS(
            num_ue=spec.ues.count,
            x_min=spec.ues.x_min, x_max=spec.ues.x_max,
            y_min=spec.ues.y_min, y_max=spec.ues.y_max,
            ue_class=spec.ues.ue_class,
        )
        ues.REG_USERS_TO_BS(bs)
        return ues

    def _build_grid(self, spec, bs) -> RES_GRID_LTE:
        num_frames = int(np.ceil(spec.duration / 10))
        return RES_GRID_LTE(bandwidth=bs.bandwidth, num_frames=num_frames)

    def _build_scheduler(self, spec, grid, bs):
        return SchedulerInterface.create(
            algorithm=spec.scheduler.algorithm,
            lte_grid=grid,
            bs=bs,
            max_dl_ue_tti=spec.scheduler.max_dl_ue_tti,
            pcfich=spec.scheduler.pcfich,
            max_dl_cce_allowance=spec.scheduler.max_dl_cce_allowance,
            window_size=spec.scheduler.window_size,
            enable_window=spec.scheduler.enable_window,
            verbose=spec.verbose,
            verbose_pdcch=spec.verbose,
        )

    def _build_stats(self, spec, scheduler) -> Optional[StatsManager]:
        """
        Собрать StatsManager. Возвращает None при stats.enabled=False.
        history_max_len считается из duration/collect_interval.
        """
        if not spec.stats.enabled:
            return None

        snapshots = int(np.ceil(spec.duration / spec.stats.collect_interval))
        stats_cfg = StatisticsConfig(
            collect_interval=spec.stats.collect_interval,
            levels=LevelsConfig(
                scheduler=self._LEVEL_MAP[spec.stats.scheduler_level],
                amc=self._LEVEL_MAP[spec.stats.amc_level],
                pdcch=self._LEVEL_MAP[spec.stats.pdcch_level],
                qos=self._LEVEL_MAP[spec.stats.qos_level],
            ),
            history_max_len=max(1, snapshots),
            file_prefix=spec.stats.file_prefix,
        )
        return StatsManager(scheduler, stats_cfg)

    def _setup_traffic(self, sm, ues, spec) -> None:
        """
        Настройка трафика. Три уровня приоритета:
        1. Кастомные профили (круг 2) — если заданы
        2. Пресет для qos (круг 1.2)
        3. Одна модель для simple (круг 1.1)
        """
        # Приоритет 1: кастомные профили (круг 2)
        if spec.traffic_profiles is not None:
            sm.setup_traffic_profiles(self._build_custom_profiles(spec))
            return

        # Приоритет 2: пресет для qos (круг 1.2)
        if spec.scenario == "qos":
            sm.setup_traffic_profiles(self._build_qos_profiles(ues, spec))
            return

        # Приоритет 3: одна модель для simple (круг 1.1)
        for ue in ues.GET_ALL_USERS():
            sm.setup_ue_traffic(
                ue_id=ue.UE_ID,
                model_type=spec.traffic.model_type,
                **self._collect_model_params(spec.traffic),
            )

    def _build_qos_profiles(self, ues, spec) -> List[Dict]:
        """
        Развернуть пресет в список профилей для setup_traffic_profiles.
        packet_rate ограничен снизу 1.0 (защита от деления на ноль).
        """
        profiles = []
        for ue in ues.GET_ALL_USERS():
            bearers = []
            for qci, share in self._QOS_PRESET:
                bearers.append({
                    "model_type": spec.traffic.model_type,
                    "qci": qci,
                    "packet_rate": max(1.0, spec.traffic.packet_rate * share),
                })
            profiles.append({"ue_id": ue.UE_ID, "bearers": bearers})
        return profiles
    
    def _build_custom_profiles(self, spec) -> List[Dict]:
        """
        Конвертирует DTO-профили (круг 2) в формат для
        setup_traffic_profiles. Собирает только заданные параметры модели.
        """
        profiles = []
        for profile in spec.traffic_profiles:
            bearers = []
            for b in profile.bearers:
                bearer_dict = {
                    "model_type": b.model_type,
                    "qci": b.qci,
                }
                bearer_dict.update(self._collect_model_params(b))
                bearers.append(bearer_dict)
            profiles.append({"ue_id": profile.ue_id, "bearers": bearers})
        return profiles

    def _collect_model_params(self, obj) -> Dict:
        """
        Собирает только заданные (не None) параметры модели трафика.
        Работает и с TrafficConfig, и с BearerProfile.
        """
        params = {}
        if getattr(obj, "packet_rate", None) is not None:
            params["packet_rate"] = obj.packet_rate
        if getattr(obj, "duration_on", None) is not None:
            params["duration_on"] = obj.duration_on
        if getattr(obj, "duration_off", None) is not None:
            params["duration_off"] = obj.duration_off
        if getattr(obj, "packet_interval", None) is not None:
            params["packet_interval"] = obj.packet_interval
        if getattr(obj, "packet_size", None) is not None:
            params["packet_size"] = obj.packet_size
        if getattr(obj, "bitrate", None) is not None:
            params["bitrate"] = obj.bitrate
        return params

    # ==================================================================
    # СПРАВОЧНИКИ ДЛЯ API
    # ==================================================================

    def list_scenarios(self) -> List[str]:
        return ["simple", "qos"]

    def list_algorithms(self) -> List[str]:
        return SchedulerInterface.available_algorithms()

    def list_channel_models(self) -> List[str]:
        return list(ChannelInterface.get_conditions().keys())

    def list_traffic_models(self) -> List[str]:
        return TrafficModelFactory.get_available_models()

    def list_mobility_models(self) -> List[str]:
        return list(MobilityInterface.get_models().keys())

    def get_qos_preset(self) -> List[Dict]:
        """Структура пресета для отображения в CLI."""
        return [
            {"qci": qci, "share": share}
            for qci, share in self._QOS_PRESET
        ]