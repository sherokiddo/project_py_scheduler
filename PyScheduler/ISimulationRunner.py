"""
ISimulationRunner.py — контракт для SimulationRunner.

API работает через этот интерфейс. Реализация — в SIMULATION_RUNNER.py.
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