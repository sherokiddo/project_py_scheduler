"""
#------------------------------------------------------------------------------
# Модуль: SIMULATION_RUNNER - сборщик сценария (Composition Root)
#------------------------------------------------------------------------------
# Описание:
# Принимает SimulationSpec, создаёт объекты ядра (BS, UE, Grid, Scheduler,
# Stats), настраивает модели (Traffic, Mobility), передаёт в SimulationManager
# и запускает симуляцию. Возвращает file_prefix для API.
#
# Версия: 1.1.1
# Дата последнего изменения: 2026-12-21
# Версия Python Kernel: 3.12.9
# Автор: Кудрявцев Александр
#
# Зависимости:
# - ISimulationRunner.py (контракт раннера)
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
#
# Изменения v1.1.1:
# - _collect_model_params фильтрует параметры по модели: TrafficConfig несёт
#   дефолтный packet_rate, который не должен попадать в Periodic/ConstBitrate.
# - Требования к параметрам берутся из контракта (TRAFFIC_MODEL_PARAMS).
# - Пресет qos масштабирует packet_rate только для моделей, которые его принимают.
# - Убран неиспользуемый импорт ChannelModel.
# - Аннотации spec через TYPE_CHECKING, без runtime-зависимости от API_MODULE.
#------------------------------------------------------------------------------
"""

from typing import Callable, Dict, List, Optional, TYPE_CHECKING

import numpy as np

from ISimulationRunner import ISimulationRunner, TRAFFIC_MODEL_PARAMS, SCENARIOS
from SIMULATION_MANAGER import (
    SimulationManager, SimulationConfig, StatisticsConfig, LevelsConfig,
    MetricLevel, StatsManager,
)
from BS_MODULE import BaseStation
from UE_MODULE import UECollection
from RES_GRID import RES_GRID_LTE
from SCHEDULER import SchedulerInterface
from MOBILITY_MODEL import MapBorders, MobilityInterface
from CHANNEL_MODEL import ChannelInterface
from TRAFFIC_MODEL import TrafficModelFactory
import GLOBALS

if TYPE_CHECKING:
    from API_MODULE import SimulationSpec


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
        self._last_exported_files: List[str] = []

    def run(self, spec: "SimulationSpec") -> str:
        """Собрать сценарий, запустить симуляцию, вернуть file_prefix."""
        # 1. Глобальное состояние
        self._setup_seed_and_map(spec)

        # 2. Граф объектов ядра
        bs = self._build_bs(spec)
        ues = self._build_ues(spec, bs)
        grid = self._build_grid(spec, bs)
        scheduler = self._build_scheduler(spec, grid, bs)
        stats = self._build_stats(spec, scheduler, bs)

        # 3. Передача в SM: целостная конфигурация + компоненты.
        #    Порядок важен: сначала конфиг, потом БС, потому что
        #    set_base_station перезаписывает use_legacy_traffic под тип буфера.
        sm = self._sm_factory()
        sm.set_sim_config(SimulationConfig(
            sim_duration=spec.duration,
            update_interval=spec.update_interval,
            mobility_update_interval=spec.mobility_interval,
            channel_update_interval=spec.channel_interval,
            bandwidth=spec.bs.bandwidth,
            verbose=spec.verbose,
        ))
        sm.set_base_station(bs)
        sm.set_ue_collection(ues)
        sm.set_lte_grid(grid)
        sm.set_scheduler(scheduler)
        sm.set_stats_manager(stats)

        # 4. Модели
        ues.SET_MOBILITY_MODEL(spec.mobility_model)
        self._setup_traffic(sm, ues, spec)

        # 5. Запуск.
        #    verbose уже передан в SimulationConfig выше; повторный вызов
        #    enable_verbose_log избыточен и дублировал флаг.
        sm.start_simulation()

        # 6. Список фактически экспортированных файлов (принадлежность
        #    текущему прогону, #85).
        self._last_exported_files = list(getattr(sm, "exported_stats_files", []))

        # 7. Префикс для API
        return spec.stats.file_prefix

    def _setup_seed_and_map(self, spec: "SimulationSpec") -> None:
        """
        Сброс глобального состояния перед прогоном.

        SEED присваивается всегда (включая None) для изоляции прогонов.
        Словари состояния ChannelModel — атрибуты экземпляра, они пустые
        у каждой новой модели, явная очистка не требуется.
        """
        GLOBALS.SEED = spec.seed
        GLOBALS.CURRENT_TIME = 0
        # np.random.seed(None) пересевает генератор из системной энтропии.
        # Вызываем всегда: иначе прогон с seed=None продолжит детерминированную
        # последовательность предыдущего прогона и изоляции не будет.
        np.random.seed(spec.seed)

        MapBorders.reset()
        MapBorders(spec.ues.x_min, spec.ues.x_max, spec.ues.y_min, spec.ues.y_max)

    def _build_bs(self, spec: "SimulationSpec") -> BaseStation:
        """
        Создать БС. Режим буфера выводится из сценария:
        simple -> Simple, qos -> Layered. Явный флаг bs.use_simple_buffer
        проверен на согласованность в SimulationSpec.__post_init__,
        поэтому здесь он либо None, либо совпадает с выводом.
        """
        use_simple_buffer = (
            spec.scenario == "simple"
            if spec.bs.use_simple_buffer is None
            else spec.bs.use_simple_buffer
        )
        return BaseStation(
            x=spec.bs.x,
            y=spec.bs.y,
            height=spec.bs.height,
            frequency_GHz=spec.bs.frequency_GHz,
            bandwidth=spec.bs.bandwidth,
            use_simple_buffer=use_simple_buffer,
            ch_model_type=spec.bs.ch_model_type,
            enable_tdl=spec.bs.enable_tdl,
        )

    def _build_ues(self, spec: "SimulationSpec", bs: BaseStation) -> UECollection:
        """Создать UE и зарегистрировать их на БС."""
        ues = UECollection()
        ues.ADD_RANDOM_USERS(
            num_ue=spec.ues.count,
            x_min=spec.ues.x_min, x_max=spec.ues.x_max,
            y_min=spec.ues.y_min, y_max=spec.ues.y_max,
            ue_class=spec.ues.ue_class,
        )
        ues.REG_USERS_TO_BS(bs)
        return ues

    def _build_grid(self, spec: "SimulationSpec", bs: BaseStation) -> RES_GRID_LTE:
        """Создать ресурсную сетку. Один кадр = 10 TTI."""
        num_frames = int(np.ceil(spec.duration / 10))
        return RES_GRID_LTE(bandwidth=bs.bandwidth, num_frames=num_frames)

    def _build_scheduler(self, spec: "SimulationSpec", grid: RES_GRID_LTE, bs: BaseStation):
        """Создать планировщик через фабрику ядра."""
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

    def _build_stats(self, spec: "SimulationSpec", scheduler, buffer_provider) -> Optional[StatsManager]:
        """
        Собрать StatsManager. Возвращает None при stats.enabled=False.
        history_max_len считается из duration/collect_interval.
        buffer_provider передаётся явно для устранения неявной зависимости
        через scheduler.lte_grid.bs (этап E1).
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
        return StatsManager(scheduler, stats_cfg, buffer_provider=buffer_provider)

    def _setup_traffic(self, sm: SimulationManager, ues: UECollection,
                       spec: "SimulationSpec") -> None:
        """
        Настройка трафика. Три уровня приоритета:
        1. Кастомные профили (круг 2) — если заданы
        2. Пресет для qos (круг 1.2)
        3. Одна модель для simple (круг 1.1)
        """
        if spec.traffic_profiles is not None:
            sm.setup_traffic_profiles(self._build_custom_profiles(spec))
            return

        if spec.scenario == "qos":
            sm.setup_traffic_profiles(self._build_qos_profiles(ues, spec))
            return

        params = self._collect_model_params(spec.traffic)
        for ue in ues.GET_ALL_USERS():
            sm.setup_ue_traffic(
                ue_id=ue.UE_ID,
                model_type=spec.traffic.model_type,
                **params,
            )

    def _build_qos_profiles(self, ues: UECollection, spec: "SimulationSpec") -> List[Dict]:
        """
        Развернуть пресет в список профилей для setup_traffic_profiles.

        packet_rate делится по долям пресета и ограничен снизу 1.0.
        Модели без скалярного packet_rate (Periodic, ConstBitrate, MMPP)
        получают одинаковые параметры на каждый bearer — делить там нечего.
        """
        base_params = self._collect_model_params(spec.traffic)
        profiles = []
        for ue in ues.GET_ALL_USERS():
            bearers = []
            for qci, share in self._QOS_PRESET:
                params = dict(base_params)
                if "packet_rate" in params:
                    params["packet_rate"] = max(1.0, params["packet_rate"] * share)
                bearers.append({
                    "model_type": spec.traffic.model_type,
                    "qci": qci,
                    **params,
                })
            profiles.append({"ue_id": ue.UE_ID, "bearers": bearers})
        return profiles

    def _build_custom_profiles(self, spec: "SimulationSpec") -> List[Dict]:
        """Конвертировать DTO-профили в формат setup_traffic_profiles."""
        profiles = []
        for profile in spec.traffic_profiles:
            bearers = []
            for bearer in profile.bearers:
                bearers.append({
                    "model_type": bearer.model_type,
                    "qci": bearer.qci,
                    **self._collect_model_params(bearer),
                })
            profiles.append({"ue_id": profile.ue_id, "bearers": bearers})
        return profiles

    def _collect_model_params(self, source) -> Dict:
        """
        Собрать параметры, относящиеся к модели источника.

        Отбор идёт по TRAFFIC_MODEL_PARAMS, а не по признаку "не None":
        TrafficConfig.packet_rate имеет дефолт 5000.0 и присутствует всегда,
        но Periodic и ConstBitrate его не принимают.

        Args:
            source: TrafficConfig или BearerProfile.

        Returns:
            Словарь параметров для конструктора модели трафика.
        """
        allowed = TRAFFIC_MODEL_PARAMS.get(source.model_type, ())
        params = {}
        for name in allowed:
            value = getattr(source, name, None)
            if value is not None:
                params[name] = value
        return params

    # ==================================================================
    # СПРАВОЧНИКИ ДЛЯ API
    # ==================================================================

    def get_last_exported_files(self) -> List[str]:
        """Список фактически экспортированных файлов последнего прогона."""
        return list(self._last_exported_files)

    def list_scenarios(self) -> List[str]:
        """Сценарии, которые умеет собирать раннер."""
        return list(SCENARIOS)

    def list_algorithms(self) -> List[str]:
        """Алгоритмы планировщика из реестра ядра."""
        return SchedulerInterface.available_algorithms()

    def list_channel_models(self) -> List[str]:
        """Модели канала из реестра ядра."""
        return list(ChannelInterface.get_conditions().keys())

    def list_traffic_models(self) -> List[str]:
        """Модели трафика из реестра ядра."""
        return TrafficModelFactory.get_available_models()

    def list_mobility_models(self) -> List[str]:
        """Модели мобильности из реестра ядра."""
        return list(MobilityInterface.get_models().keys())

    def get_qos_preset(self) -> List[Dict]:
        """Структура пресета для отображения в CLI."""
        return [{"qci": qci, "share": share} for qci, share in self._QOS_PRESET]