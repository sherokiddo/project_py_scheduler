"""
#------------------------------------------------------------------------------
# Модуль: ISimulationRunner - контракт сборщика сценария
#------------------------------------------------------------------------------
# Описание:
# Абстрактный интерфейс, через который API_MODULE работает с раннером.
# Вынесен в отдельный файл намеренно: не содержит импортов ядра,
# поэтому API и заглушки работают без загрузки модулей симулятора.
#
# Версия: 1.0.0
# Дата последнего изменения: 2026-12-21
# Версия Python Kernel: 3.12.9
# Автор: Кудрявцев Александр
#
# Зависимости:
# - только стандартная библиотека (abc, typing)
#
# Реализация: SIMULATION_RUNNER.py
#------------------------------------------------------------------------------
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List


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