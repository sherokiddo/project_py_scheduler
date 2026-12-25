"""
#------------------------------------------------------------------------------
# Модуль: ISimulationRunner - контракт сборщика сценария
#------------------------------------------------------------------------------
# Описание:
# Абстрактный интерфейс, через который API_MODULE работает с раннером.
# Вынесен в отдельный файл намеренно: не содержит импортов ядра,
# поэтому API и заглушки работают без загрузки модулей симулятора.
#
# Здесь же живут параметры моделей трафика — общая часть контракта:
# API проверяет полноту параметров, раннер отбирает нужные при передаче в ядро.
#
# Версия: 1.1.0
# Дата последнего изменения: 2026-12-21
# Версия Python Kernel: 3.12.9
# Автор: Кудрявцев Александр
#
# Зависимости:
# - только стандартная библиотека (abc, typing)
#
# Реализация: SIMULATION_RUNNER.py
#
# Изменения v1.0.0:
# - Контракт из семи методов: run, list_*, get_qos_preset.
#
# Изменения v1.1.0:
# - Добавлен TRAFFIC_MODEL_PARAMS: единый источник требований к параметрам
#   моделей трафика для API и раннера.
#------------------------------------------------------------------------------
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

# Параметры моделей трафика — часть контракта между API и раннером.
# API проверяет, что обязательные параметры заданы; раннер отбирает
# только эти параметры, чтобы лишние не попадали в конструктор модели.
TRAFFIC_MODEL_PARAMS: Dict[str, Tuple[str, ...]] = {
    "Poisson": ("packet_rate",),
    "OnOff": ("duration_on", "duration_off", "packet_rate"),
    "Periodic": ("packet_interval", "packet_size"),
    "ConstBitrate": ("bitrate", "packet_size"),
    # MMPP: обязателен список интенсивностей по состояниям.
    # transition_matrix пока не конфигурируется через API:
    # ядро само строит матрицу по умолчанию для 1 или 3 состояний.
    "MMPP": ("packet_rates",),
}

# Сценарии симуляции — единый источник для API и раннера.
# Устраняет дублирование литерала {"simple", "qos"} в нескольких местах.
SCENARIOS: Tuple[str, ...] = ("simple", "qos")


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

    @abstractmethod
    def get_last_exported_files(self) -> List[str]:
        """Список фактически экспортированных файлов последнего прогона."""
        ...