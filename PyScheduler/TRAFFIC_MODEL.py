"""
#------------------------------------------------------------------------------
# Модуль: TRAFFIC_MODEL - Модели генерации сетевого трафика
#------------------------------------------------------------------------------
# Описание:
#   Модуль содержит высокоуровневые инструменты генерации сетевого трафика:
#   1. SimpleGenerator - легковесный генератор для обратной совместимости.
#   2. PacketManager - продвинутый менеджер с поддержкой Multi-bearer и QoS (QCI).
#   3. Набор статистических моделей (Poisson, On/Off, MMPP), реализующих
#      интерфейс ITrafficModel (паттерн Strategy).
#
#   Модели используются для имитации поведения реального сетевого трафика в симуляциях
#   и тестовых сценариях.
#
# Версия: 1.2.0
# Дата последнего изменения: 2026-11-25
# Автор: Норицин Иван, Дворников Андрей
# Версия Python Kernel: 3.12.9
#
# Изменения v1.1.0:
# - Глобальный рефакторинг: внедрены паттерны «Фабрика» и «Стратегия».
# - Реализована гибридная архитектура управления: добавлен SimpleGenerator
#   (Phase 1) и PacketManager (Phase 2/3) с поддержкой QoS.
# - Логика генерации и маршрутизации пакетов полностью перенесена из UE и BS
#   на уровень SimulationManager (принцип централизации управления).
# - Добавлен метод reset_ue для управления жизненным циклом контекста трафика
#   (задел под Handover и Detach сценарии).
#
# Изменения v1.1.0:
# - Добавлена передача rng и tdl_rng через RandomProvider.
# - Вызовы numpy.random заменены методами провайдера RNG.
# - Добавлена передача UE_ID в случайные операции канала и TDL.
# - Разделено хранение состояний UE и позиций обновления LOS/SF.
# - Исправлены передача параметров и проверки входных данных.
#------------------------------------------------------------------------------
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional, Tuple
from RNG import RandomGenerator, RandomProvider, StreamAllocator

import numpy as np

import GLOBALS


class QCI(IntEnum):
    """
    Значения QCI (QoS Class Identifier) согласно 3GPP.
    """
    VOIP = 1  # Голосовые звонки
    CONV_VIDEO = 2  # Видеозвонки
    REAL_TIME_GAMING = 3  # Онлайн игры
    NON_CONV_VIDEO = 4  # Потоковое видео
    IMS = 5  # IMS сервисы
    VIDEO_TCP = 6  # Видео через TCP
    VOICE_VIDEO_GAMING = 7  # Голос + видео + игры
    WEB_SERVICES = 8  # Веб-сервисы
    DEFAULT = 9  # Стандартный трафик

    def get_delay_budget(self) -> int:
        """
        Получить Delay Budget (мс) для QCI.

        Returns:
            int: Значение Delay Budget (мс).
        """
        delay_mapping = {
            QCI.VOIP: 100,
            QCI.CONV_VIDEO: 150,
            QCI.REAL_TIME_GAMING: 50,
            QCI.NON_CONV_VIDEO: 300,
            QCI.IMS: 100,
            QCI.VIDEO_TCP: 300,
            QCI.VOICE_VIDEO_GAMING: 100,
            QCI.WEB_SERVICES: 300,
            QCI.DEFAULT: 300,
        }
        return delay_mapping[self]
    
    def get_priority(self) -> int:
        """
        Получить значение приоритета для QCI.

        Returns:
            int: Значение приоритета.
        """
        priority_mapping = {
            QCI.VOIP: 2,
            QCI.CONV_VIDEO: 4,
            QCI.REAL_TIME_GAMING: 3,
            QCI.NON_CONV_VIDEO: 5,
            QCI.IMS: 1,
            QCI.VIDEO_TCP: 6,
            QCI.VOICE_VIDEO_GAMING: 7,
            QCI.WEB_SERVICES: 8,
            QCI.DEFAULT: 9,
        }
        return priority_mapping[self]


@dataclass
class Packet:
    """
    Пакет данных в LTE сети.

    Attributes:
        size: Размер пакета (байты)
        ue_id: ID пользователя
        creation_time: Время создания пакета (мс)
        qci: Quality Class Identifier (1-9)
        priority: Приоритет (0 = highest)
        ttl_ms: Time-to-live (мс)
        deadline: Абсолютный deadline (creation_time + delay_budget)
        is_fragment: Является ли пакет фрагментом
        bearer_id: Уникальный идентефикатор bearer'a.
    """

    size: int
    ue_id: int
    creation_time: int
    qci: Optional[QCI] = None
    priority: int = 0
    ttl_ms: int = 1000
    deadline: Optional[float] = None
    is_fragment: bool = False
    bearer_id: Optional[int] = None

    def __post_init__(self):
        """Установка deadline по умолчанию"""
        self.deadline = self.creation_time + self.ttl_ms

    def age(self, current_time: int) -> int:
        """
        Возраст пакета в мс относительно текущего времени симуляции.

        Args:
            current_time: Текущее время симуляции (мс)

        Returns:
            int: Возраст пакета в миллисекундах
        """
        return current_time - self.creation_time
    
    def split_packet(self, fragment_size: int) -> "Packet":
        """
        Получение фрагмента пакета заданного размера.

        Args:
            fragment_size (int): Размер фрагмента.

        Raises:
            ValueError: Если значение размера фрагмента меньше или равно 0 или 
            значение размера фрагмента больше размера исходного пакета.

        Returns:
            Packet: Фрагмент исходного пакета.

        """
        if fragment_size <= 0:
            raise ValueError("Fragment size must be positive")
        
        if fragment_size > self.size:
            raise ValueError("Fragment size cannot exceed original packet size")
        
        self.size -= fragment_size
        self.is_fragment = True

        return Packet(
            size=fragment_size,
            ue_id=self.ue_id,
            creation_time=self.creation_time,
            qci=self.qci,
            priority=self.priority,
            ttl_ms=self.ttl_ms,
            deadline=self.deadline,
            is_fragment=True,
            bearer_id=self.bearer_id,
        )

    def to_dict(self) -> Dict:
        """
        Конвертация в dict для legacy совместимости.

        Returns:
            Dict: Словарь с полями пакета
        """
        return {
            "size": self.size,
            "creation_time": self.creation_time,
            "priority": self.priority,
            "qci": self.qci,
            "ue_id": self.ue_id,
            "ttl_ms": self.ttl_ms,
            "deadline": self.deadline,
            "is_fragment": self.is_fragment,
            "bearer_id": self.bearer_id,
        }

    @staticmethod
    def from_dict(data: Dict, ue_id: int) -> "Packet":
        """
        Создать Packet из dict (для legacy кода).

        Args:
            data: Словарь с полями пакета
            ue_id: ID пользователя

        Returns:
            Packet: Созданный пакет
        """
        return Packet(
            size=data["size"],
            ue_id=ue_id,
            creation_time=data["creation_time"],
            priority=data.get("priority", 0),
            qci=data.get("qci"),
            ttl_ms=data.get("ttl_ms", 1000),
            is_fragment=data.get("is_fragment", False),
            bearer_id=data.get("bearer_id"),
        )


class ITrafficModel(ABC):
    """
    Базовый интерфейс для всех моделей трафика.

    Все модели должны наследоваться от этого класса и реализовать
    абстрактные методы.

    Паттерн: Strategy
    """

    def __init__(self, min_packet_size: int = 150, max_packet_size: int = 1500):
        """
        Базовая инициализация.

        Args:
            min_packet_size: Минимальный размер пакета (байты)
            max_packet_size: Максимальный размер пакета (байты)
        """
        self.min_packet_size = min_packet_size
        self.max_packet_size = max_packet_size

    @abstractmethod
    def generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]:
        """
        Генерация трафика за указанный интервал.

        ⚠️ ВАЖНО: Все модели должны принимать ue_id, даже если не используют!

        Args:
            ue_id: ID пользователя
            current_time: Текущее время симуляции (мс)
            update_interval: Интервал генерации (мс)

        Returns:
            List[Packet]: Список сгенерированных пакетов
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """
        Получить название модели.

        Returns:
            str: Название модели (например, 'Poisson', 'OnOff')
        """
        pass

    def get_model_info(self) -> Dict:
        """
        Получить информацию о модели (параметры, состояние).

        Returns:
            Dict: Словарь с информацией о модели
        """
        return {
            "name": self.get_model_name(),
            "min_packet_size": self.min_packet_size,
            "max_packet_size": self.max_packet_size,
        }

class _TrafficRngStreams:
    def __init__(
        self,
        source: RandomProvider | StreamAllocator | None,
        scope: str,
    ):
        if source is None:
            source = StreamAllocator()
        elif isinstance(source, RandomGenerator):
            scope = f"{scope}:BASE={source.base_stream_idx}"
            source = StreamAllocator(
                seed=source.seed,
                run_idx=source.run_idx,
                engine=source.engine,
            )

        self.source = source
        self.scope = scope
        self.providers: dict[tuple[int, str], RandomProvider] = {}

    def get(self, ue_id: int, purpose: str) -> RandomProvider:
        if not isinstance(self.source, StreamAllocator):
            return self.source

        key = (int(ue_id), purpose)
        if key not in self.providers:
            self.providers[key] = self.source.get_provider(
                "TRAFFIC", f"{self.scope}:{purpose}", key[0]
            )

        return self.providers[key]
    
class PoissonModel(ITrafficModel):
    """
    Пуассоновская модель трафика (stateless).

    Генерирует пакеты с экспоненциально распределёнными интервалами.
    Модель не имеет внутреннего состояния - каждый вызов независим.

    Паттерн: Strategy (конкретная реализация)
    """

    def __init__(
        self,
        packet_rate: float, 
        min_packet_size: int = 150, 
        max_packet_size: int = 1500,
        rng_scope: str = "",
        rng: Optional[RandomProvider | StreamAllocator] = None,
    
    ):
        """
        Args:
            packet_rate: Интенсивность трафика (пакетов/сек)
            min_packet_size: Минимальный размер пакета (байты)
            max_packet_size: Максимальный размер пакета (байты)
            rng: Переданный экземпляр генератора случайных чисел.
        """
        super().__init__(min_packet_size, max_packet_size)

        self.packet_rate = packet_rate
        self.rng=rng
        self._rng_scope = f"{type(self).__name__}:{rng_scope}"
        self._rng_streams: _TrafficRngStreams | None = None

    def generate_traffic(
        self, 
        ue_id: int, 
        current_time: int, 
        update_interval: int
    ) -> List[Packet]:
        """
        Генерация пуассоновского трафика.
        """

        if self.packet_rate < 0:
            raise ValueError("packet_rate must be non-negative")

        if self.packet_rate == 0 or update_interval <= 0:
            return []

        if self._rng_streams is None:
            source = getattr(GLOBALS, "RNG", None)
            if source is None:
                source = self.rng
            self._rng_streams = _TrafficRngStreams(source, self._rng_scope)

        interval_rng = self._rng_streams.get(ue_id, "INTERVAL")
        size_rng = self._rng_streams.get(ue_id, "SIZE")

        packets = []
        generate_time = current_time - update_interval
        end_generate = current_time

        mean_interval_ms = 1000.0 / self.packet_rate

        while generate_time < end_generate:
            interval = interval_rng.exponential(
                mean=mean_interval_ms,
            )
            generate_time += interval

            if generate_time > end_generate:
                break

            packet_size = size_rng.get_integer(
                self.min_packet_size,
                self.max_packet_size - 1,
            )
            packets.append(
                Packet(
                    size=packet_size,
                    ue_id=ue_id,
                    creation_time=generate_time,
                    priority=0,
                )
            )

        return packets

    def get_model_name(self) -> str:
        return "Poisson"

    def get_model_info(self) -> Dict:
        info = super().get_model_info()
        info["packet_rate"] = self.packet_rate
        return info


class OnOffModel(ITrafficModel):
    """
    ON/OFF модель трафика (stateful).

    Устройство чередует активные (ON) и неактивные (OFF) фазы.
    Хранит состояние для каждого UE отдельно.

    Паттерн: Strategy (конкретная реализация)
    """

    def __init__(
        self,
        duration_on: float,
        duration_off: float,
        packet_rate: float,
        min_packet_size: int = 150,
        max_packet_size: int = 1500,
        rng_scope: str = "",
        rng: Optional[RandomProvider | StreamAllocator] = None,

    ):
        """
        Args:
            duration_on: Средняя длительность ON фазы (секунды)
            duration_off: Средняя длительность OFF фазы (секунды)
            packet_rate: Интенсивность в ON фазе (пакетов/сек)
            rng: Переданный экземпляр генератора случайных чисел.
        """
        super().__init__(min_packet_size, max_packet_size)

        self.duration_on = duration_on
        self.duration_off = duration_off
        self.packet_rate = packet_rate
        self.rng = rng
        self._rng_scope = f"{type(self).__name__}:{rng_scope}"
        self._rng_streams: _TrafficRngStreams | None = None
        self._device_states: Dict[int, Dict] = {}
        

    def generate_traffic(
        self, 
        ue_id: int, 
        current_time: int, 
        update_interval: int
    ) -> List[Packet]:
        """Генерация ON/OFF трафика"""

        if self.packet_rate < 0:
            raise ValueError("packet_rate must be non-negative")

        if self.packet_rate == 0 or update_interval <= 0:
            return []
        
        # Инициализация состояния для нового UE
        if ue_id not in self._device_states:
            self._initialize_state(ue_id, current_time, update_interval)

        state = self._device_states[ue_id]
        packets = []

        packet_size = self.max_packet_size
        packet_interval_ms = 1000.0 / self.packet_rate

        if "remaining_packet_ms" not in state:
            state["remaining_packet_ms"] = packet_interval_ms

        t = current_time - update_interval


        while t < current_time:
            phase_end = state["end_state_time"]
            segment_end = min(phase_end, current_time)

            if state["state"] == "ON":
                remaining = state["remaining_packet_ms"]

                # Генерируем пакеты только в пределах текущей ON-фазы и обрабатываемого интервала симуляции.
                while t + remaining <= segment_end:
                    t += remaining

                    packets.append(
                        Packet(
                            size=packet_size,
                            ue_id=ue_id,
                            creation_time=t,
                            priority=0,
                        )
                    )
                    remaining = packet_interval_ms

                state["remaining_packet_ms"] = (remaining - (segment_end - t))

            t = segment_end

            if phase_end <= current_time:
                if state["state"] == "ON":
                    self._switch_to_off(ue_id)
                else:
                    self._switch_to_on(ue_id)

        return packets
    
    def _get_state_rng(self, ue_id: int) -> RandomProvider:
        if self._rng_streams is None:
            source = getattr(GLOBALS, "RNG", None)
            if source is None:
                source = self.rng
            self._rng_streams = _TrafficRngStreams(source, self._rng_scope)

        return self._rng_streams.get(ue_id, "STATE")

    def _initialize_state(
        self, 
        ue_id: int, 
        current_time: int, 
        update_interval: int
    ):
        """Инициализация состояния для нового UE"""

        rng = self._get_state_rng(ue_id)

        initial_state = (
            "ON"
            if rng.uniform(0.0, 1.0,) > 0.5
            else "OFF"
        )

        mean_duration = (
            self.duration_on
            if initial_state == "ON"
            else self.duration_off
        )

        duration_ms = rng.exponential(
            mean=mean_duration,
        ) * 1000.0

        self._device_states[ue_id] = {
            "state": initial_state,
            "end_state_time": (
                current_time - update_interval + duration_ms
            ),
        }

    def _switch_to_off(self, ue_id: int):
        """Переключение в OFF состояние"""
     
        rng = self._get_state_rng(ue_id)

        duration_ms = rng.exponential(
            mean=self.duration_off,
        ) * 1000.0

        state = self._device_states[ue_id]
        state["state"] = "OFF"
        state["end_state_time"] += duration_ms
        
    def _switch_to_on(self, ue_id: int):
        """Переключение в ON состояние"""

        rng = self._get_state_rng(ue_id)

        duration_ms = rng.exponential(
            mean=self.duration_on,
        ) * 1000.0

        state = self._device_states[ue_id]
        state["state"] = "ON"
        state["end_state_time"] += duration_ms

    def clear_state(self, ue_id: int):
        """
        Предотвращает утечку памяти!

        Args:
            ue_id: ID пользователя для очистки
        """
        if ue_id in self._device_states:
            del self._device_states[ue_id]

    def get_model_name(self) -> str:
        return "OnOff"

    def get_model_info(self) -> Dict:
        info = super().get_model_info()
        info.update(
            {
                "duration_on": self.duration_on,
                "duration_off": self.duration_off,
                "packet_rate": self.packet_rate,
                "active_devices": len(self._device_states),  # Сколько UE в памяти
            }
        )
        return info


class MMPPModel(ITrafficModel):
    """
    Модель трафика с марковским модулированным пуассоновским процессом (MMPP).
    Модель описывает систему, которая может находиться в нескольких состояниях,
    каждое из которых характеризуется своей интенсивностью генерации пакетов.
    Переходы между состояниями происходят согласно марковскому процессу.
    """

    def __init__(
        self,
        packet_rates: List[float],
        transition_matrix: np.ndarray,
        min_packet_size: float = 150,
        max_packet_size: float = 1500,
        rng_scope: str = "",
        rng: Optional[RandomProvider | StreamAllocator] = None,
    ):
        """
        Инициализация MMPP модели трафика.

        Args:
            packet_rates: Список интенсивностей трафика для каждого состояния (пакетов/сек)
            min_packet_size: Минимальный размер пакета (по умолчанию 150 байт)
            max_packet_size: Максимальный размер пакета (по умолчанию 1500 байт)
            rng: Переданный экземпляр генератора случайных чисел.
        """

        super().__init__(min_packet_size, max_packet_size)

        self.transition_matrix = transition_matrix
        self.packet_rates = packet_rates
        self.rng = rng
        self._rng_scope = f"{type(self).__name__}:{rng_scope}"
        self._rng_streams: _TrafficRngStreams | None = None
        self._device_states: Dict[int, Dict] = {}
    def _rng_for_ue(self, ue_id: int, purpose: str) -> RandomProvider:
        if self._rng_streams is None:
            source = getattr(GLOBALS, "RNG", None)
            if source is None:
                source = self.rng
            self._rng_streams = _TrafficRngStreams(source, self._rng_scope)

        return self._rng_streams.get(ue_id, purpose)

    def _get_next_state(
        self, 
        current_state: int,
        ue_id: int = 0,
    ) -> Tuple[int, float]:
        """
        Определение следующего состояния и времени до перехода.

        Args:
            current_state: Текущее состояние системы

        Returns:
            next_state: следующее состояние
            time_to_transition: время до перехода (мс)
        """

        rates = self.transition_matrix[current_state]
        total_rate = sum(rates)

        if total_rate == 0:
            return current_state, float("inf")

        rng = self._rng_for_ue(ue_id, "STATE")

        time_to_transition = rng.exponential(
            mean=1.0 / total_rate,
        ) * 1000.0

        probabilities = rates / total_rate

        u = rng.uniform(
            0.0,
            1.0,
        )

        cumulative_probability = 0.0
        next_state = len(self.packet_rates) - 1

        for idx, probability in enumerate(probabilities):
            cumulative_probability += probability

            if u < cumulative_probability:
                next_state = idx
                break

        return next_state, time_to_transition

    def generate_traffic(
        self, 
        ue_id: int, 
        current_time: int, 
        update_interval: int
    ) -> List[Packet]:
        """
        Генерация трафика для конкретного устройства за указанный интервал времени.

        Args:
            UE_ID: Идентификатор устройства
            current_time: Текущее время моделирования (мс)
            update_interval: Интервал времени для генерации трафика (мс)

        Returns:
            Список словарей с характеристиками сгенерированных пакетов:
            [{
                'size': размер пакета (байт),
                'creation_time': время создания (мс),
                'priority': приоритет пакета
            }]
        """

        if update_interval <= 0:
            return []

        state_rng = self._rng_for_ue(ue_id, "STATE")
        packet_rng = self._rng_for_ue(ue_id, "PACKET")
        
        start_time = current_time - update_interval

        if ue_id not in self._device_states:
            initial_state = state_rng.get_integer(
                0,
                len(self.packet_rates) - 1,
            )

            next_state, delay = self._get_next_state(
                initial_state,
                ue_id=ue_id,
            )

            self._device_states[ue_id] = {
                "current_state": initial_state,
                "next_state": next_state,
                "transition_time": start_time + delay,
            }

        state = self._device_states[ue_id]
        packets = []
        t = start_time

        while t < current_time:
            transition_time = state["transition_time"]

            if transition_time <= t:
                state["current_state"] = state["next_state"]

                next_state, delay = self._get_next_state(
                    state["current_state"],
                    ue_id=ue_id,
                )

                next_transition = transition_time + delay

                if next_transition <= transition_time:
                    raise RuntimeError(
                        "MMPP: время перехода не увеличивается"
                    )

                state["next_state"] = next_state
                state["transition_time"] = next_transition
                continue

            segment_end = min(transition_time, current_time)
            packet_rate = float(
                self.packet_rates[state["current_state"]]
            )

            if packet_rate > 0:
                mean_interval_ms = 1000.0 / packet_rate
                generate_time = t

                while generate_time < segment_end:
                    interval = packet_rng.exponential(
                        mean=mean_interval_ms,
                    )
                    next_time = generate_time + interval

                    if next_time <= generate_time:
                        raise RuntimeError(
                            "MMPP: время генерации не увеличивается"
                        )

                    if next_time > segment_end:
                        break

                    generate_time = next_time

                    packet_size = packet_rng.get_integer(
                        self.min_packet_size,
                        self.max_packet_size - 1,
                    )

                    packets.append(
                        Packet(
                            size=packet_size,
                            ue_id=ue_id,
                            creation_time=generate_time,
                            priority=0,
                        )
                    )

            t = segment_end

        return packets

    def clear_state(self, ue_id: int):
        """
        Предотвращает утечку памяти!

        Args:
            ue_id: ID пользователя для очистки
        """
        if ue_id in self._device_states:
            del self._device_states[ue_id]

    def get_model_name(self) -> str:
        return "MMPP"

    def get_model_info(self) -> Dict:
        info = super().get_model_info()
        info.update(
            {
                "packet_rates": self.packet_rates,
                "num_states": len(self.packet_rates),
                "transition_matrix": self.transition_matrix.tolist(),  # для JSON-сериализации
                "active_devices": len(self._device_states),
            }
        )
        return info
    

class PeriodicModel(ITrafficModel):
    """
    Переодическая модель генерации трафика.
    
    Генерирует пакеты одинакого размера с фиксированным интервалом между ними.
    """
    def __init__(self, packet_interval: int = 1, packet_size: int = 1500):
        """
        Инициализация переодической модели генерации трафика.

        Args:
            packet_interval (int, optional): Интервал между пакетами (мс). 
                По умолчанию 1.
            packet_size (int, optional): Размер пакета (байты). По умолчанию 1500.

        """
        if not isinstance(packet_interval, int) or not isinstance(packet_size, int):
            raise TypeError(
                "Packet interval and packet size must be integers"
            )

        if packet_interval <= 0 or packet_size <= 0:
            raise ValueError(
                "Packet interval and packet size must be greater than 0"
            )

        super().__init__(
            min_packet_size=packet_size, 
            max_packet_size=packet_size
        )

        self.packet_interval = packet_interval
        self.packet_size = packet_size

        self._next_packet_time: Dict[int, int] = {}
    
    def generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]:
        """
        Генерация трафика для конкретного устройства за указанный интервал времени.

        Args:
            ue_id (int): Уникальный идентификатор UE.
            current_time (int): Текущее время моделирования (мс).
            update_interval (int): Интервал времени для генерации трафика (мс).

        Returns:
            List[Packet]: Список сгенерированных пакетов.

        """
        packets = []

        start_time = current_time - update_interval

        if ue_id not in self._next_packet_time:
            self._next_packet_time[ue_id] = current_time

        next_packet_time = self._next_packet_time[ue_id]

        while next_packet_time <= current_time:

            if next_packet_time >= start_time:
                packets.append(
                    Packet(
                        size=self.packet_size,
                        ue_id=ue_id,
                        creation_time=next_packet_time,
                    )
                )

            next_packet_time += self.packet_interval

        self._next_packet_time[ue_id] = next_packet_time

        return packets
    
    def clear_state(self, ue_id: int):
        """
        Очистка состояния модели для указанного UE.

        Args:
            ue_id (int): Уникальный идентификатор UE.

        """
        if ue_id in self._next_packet_time:
            del self._next_packet_time[ue_id]

    def get_model_name(self) -> str:
        """
        Получение названия модели трафика.

        Returns:
            str: Название модели.

        """
        return "Periodic"
    
    def get_model_info(self) -> Dict:
        """
        Получение информации о параметрах модели.

        Returns:
            Dict: Словарь с параметрами модели.

        """
        info = super().get_model_info()
        info.update(
            {
                "packet_interval": self.packet_interval,
                "packet_size": self.packet_size,
                "active_devices": len(self._next_packet_time),
            }
        )
        return info
    
class ConstBitrateModel(ITrafficModel):
    """
    Модель генерации трафика с постоянным битрейтом.
    
    Генерирует пакеты одинакого размера для обеспечения заданного значения
    битрейта.
    """
    def __init__(self, bitrate: str = "1 Mbps", packet_size: int = 1500):
        """
        Инициализация модели генерации трафика с постоянным битрейтом.

        Args:
            bitrate (str, optional): Битрейт. По умолчанию "1 Mbps".
            packet_size (int, optional): Размер пакета (байты). По умолчанию 1500.

        """
        if not isinstance(packet_size, int):
            raise TypeError(
                "Packet size must be an integer"
            )

        if packet_size <= 0:
            raise ValueError(
                "Packet size must be greater than 0"
            )

        super().__init__(
            min_packet_size=packet_size, 
            max_packet_size=packet_size
        )

        self.bitrate = self._parse_bitrate(bitrate)
        self.packet_size = packet_size

        self.packet_size_bits = packet_size * 8

        self._bit_buffer: Dict[int, int] = {}

    def _parse_bitrate(self, bitrate: str) -> float:
        """
        Преобразование строки с битрейтом в значение бит/с.

        Args:
            bitrate (str): Строка со значением битрейта.

        Raises:
            ValueError: Если получен некорректный формат битрейта.

        Returns:
            float: Значение битрейта (бит/с).

        """
        bitrate = bitrate.strip()
        pattern = r"^([\d.]+)\s*([KMG]?bps)$"

        import re
        match = re.match(pattern, bitrate, re.IGNORECASE)

        if not match:
            raise ValueError(
                f"Invalid bitrate format: '{bitrate}'"
            )
        
        value = float(match.group(1))
        unit = match.group(2).lower()

        multipliers = {
            "bps": 1,
            "kbps": 1e3,
            "mbps": 1e6,
            "gbps": 1e9,
        }

        return value * multipliers[unit]
    
    def generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]:
        """
        Генерация трафика для конкретного устройства за указанный интервал времени.

        Args:
            ue_id (int): Уникальный идентификатор UE.
            current_time (int): Текущее время моделирования (мс).
            update_interval (int): Интервал времени для генерации трафика (мс).

        Returns:
            List[Packet]: Список сгенерированных пакетов.

        """
        packets = []

        if ue_id not in self._bit_buffer:
            self._bit_buffer[ue_id] = 0.0

        bits_to_add = self.bitrate * update_interval / 1000.0

        self._bit_buffer[ue_id] += bits_to_add

        while self._bit_buffer[ue_id] >= self.packet_size_bits:

            packets.append(
                Packet(
                    size=self.packet_size,
                    ue_id=ue_id,
                    creation_time=current_time,
                )
            )

            self._bit_buffer[ue_id] -= self.packet_size_bits

        return packets

    def clear_state(self, ue_id: int):
        """
        Очистка состояния модели для указанного UE.

        Args:
            ue_id (int): Уникальный идентификатор UE.

        """
        if ue_id in self._bit_buffer:
            del self._bit_buffer[ue_id]

    def get_model_name(self) -> str:
        """
        Получение названия модели трафика.

        Returns:
            str: Название модели.

        """
        return "ConstBitrate"

    def get_model_info(self) -> Dict:
        """
        Получение информации о параметрах модели.

        Returns:
            Dict: Словарь с параметрами модели.

        """
        info = super().get_model_info()
        info.update(
            {
                "bitrate": self.bitrate,
                "packet_size": self.packet_size,
                "active_devices": len(self._bit_buffer),
            }
        )
        return info

class TrafficModelFactory:
    """
    Фабрика для создания моделей трафика.

    Паттерн: Factory
    """

    # TODO: Добавить валидацию параметров моделей

    @staticmethod
    def create_model(
        model_type: str,
        rng: Optional[RandomProvider | StreamAllocator] = None,
        rng_scope: str = "",
        **kwargs,
    ) -> ITrafficModel:
        """
        Создать модель трафика по типу.

        Args:
            model_type (str): Тип создаваемой модели.
                - 'Poisson': Пакеты генерируются с постоянной интенсивностью.
                - 'OnOff': Модель с чередованием фаз активности (ON) и молчания (OFF).
                - 'MMPP': Марковская модель (2-state Markov Modulated Poisson Process).
                - 'Periodic': Переодическая модель генерации трафика.
                - 'ConstBitrate': Модель генерации трафика с постоянным битрейтом.

            **kwargs: Параметры, специфичные для каждой модели:
                Для 'Poisson':
                    - packet_rate (float): Интенсивность трафика (пакетов/сек).
                    - min_packet_size (int): Минимальный размер пакета (байт).
                    - max_packet_size (int): Максимальный размер пакета (байт).

                Для 'OnOff':
                    - packet_rate (float): Интенсивность в активной фазе (пакетов/сек).
                    - duration_on (float): Средняя длительность фазы ON (мс).
                    - duration_off (float): Средняя длительность фазы OFF (мс).
                    - min_packet_size (int): Минимальный размер пакета (байт).
                    - max_packet_size (int): Максимальный размер пакета (байт).

                Для 'MMPP':
                    - lambda_1 (float): Интенсивность в состоянии 1 (пакетов/сек).
                    - lambda_2 (float): Интенсивность в состоянии 2 (пакетов/сек).
                    - q12 (float): Скорость перехода из состояния 1 в 2.
                    - q21 (float): Скорость перехода из состояния 2 в 1.
                    - min_packet_size (int): Минимальный размер пакета (байт).
                    - max_packet_size (int): Максимальный размер пакета (байт).

                Для 'Periodic':
                    - packet_interval (int): Интервал между пакетами (мс).
                    - packet_size (int): Размер пакета (байты).

                Для 'ConstBitrate':
                    - bitrate (str): Значение битрейта.
                    - packet_size (int): Размер пакета (байты).

        Returns:
            ITrafficModel: Экземпляр созданной модели трафика.

        Raises:
            ValueError: Если передан неизвестный тип model_type.

        Example:
            >>> # Создание Poisson модели
            >>> model = TrafficModelFactory.create_model(
            ...     'Poisson',
            ...     packet_rate=100,
            ...     min_packet_size=150,
            ...     max_packet_size=1500
            ... )
        """
        if model_type == "Poisson":
            return PoissonModel(
                rng=rng,
                rng_scope=rng_scope,
                **kwargs,
            )
        elif model_type == "OnOff":
            return OnOffModel(
                rng=rng,
                rng_scope=rng_scope,
                **kwargs,
            )
        elif model_type == "MMPP":
            if kwargs.get("transition_matrix") is None:
                kwargs["transition_matrix"] = np.array(
                    [
                        [0, 0.07, 0.03], 
                        [0.12, 0, 0.08], 
                        [0.4, 0.1, 0]
                    ]
                )
            return MMPPModel(
                rng=rng,
                rng_scope=rng_scope,
                **kwargs,
            )
        elif model_type == "Periodic":
            return PeriodicModel(**kwargs)
        elif model_type == "ConstBitrate":
            return ConstBitrateModel(**kwargs)
        else:
            available = TrafficModelFactory.get_available_models()
            raise ValueError(f"Unknown model type: '{model_type}'. Available: {available}")

    @staticmethod
    def get_available_models() -> List[str]:
        """Список доступных моделей"""
        return ["Poisson", "OnOff", "MMPP", "Periodic", "ConstBitrate"]

    @staticmethod
    def create_poisson_model(packet_rate: float, **kwargs) -> PoissonModel:
        """Удобный метод для создания Poisson модели"""
        return PoissonModel(packet_rate=packet_rate, **kwargs)

    @staticmethod
    def create_onoff_model(
        duration_on: float, duration_off: float, packet_rate: float, **kwargs
    ) -> OnOffModel:
        """Удобный метод для создания OnOff модели"""
        return OnOffModel(
            duration_on=duration_on, duration_off=duration_off, packet_rate=packet_rate, **kwargs
        )

    @staticmethod
    def create_mmpp_model(
        packet_rates: List[float], 
        transition_matrix: Optional[np.ndarray] = None, 
        **kwargs,
    ) -> MMPPModel:
        """Удобный метод для создания MMPP модели"""
        return TrafficModelFactory.create_model(
            model_type="MMPP",
            packet_rates=packet_rates, 
            transition_matrix=transition_matrix, 
            **kwargs
            )
    
    @staticmethod
    def create_periodic_model(packet_interval: int, packet_size: int) -> PeriodicModel:
        """Удобный метод для создания Periodic модели"""
        return PeriodicModel(packet_interval=packet_interval, packet_size=packet_size)
    
    @staticmethod
    def create_const_bitrate_model(bitrate: str, packet_size: int) -> ConstBitrateModel:
        """Удобный метод для создания ConstBitrate модели"""
        return ConstBitrateModel(bitrate=bitrate, packet_size=packet_size)


class ITrafficGeneratorInterface(ABC):
    """
    Внешний интерфейс для модулей SIMULATOR, BS, UE.

    Паттерн: Facade
    """

    @abstractmethod
    def generate_packets(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]:
        """Генерация пакетов для UE"""
        pass

    @abstractmethod
    def set_model(self, ue_id: int, model_type: str, qci: Optional[QCI | int] = None, **params):
        """Установить модель трафика для UE"""
        pass

    @abstractmethod
    def get_statistics(self, ue_id: Optional[int] = None) -> Dict:
        """Статистика генерации"""
        pass

    @abstractmethod
    def reset_ue(self, ue_id: int):
        """Сброс состояния UE"""
        pass


class SimpleGenerator(ITrafficGeneratorInterface):
    """
    Простой генератор трафика для legacy поддержки.

    Особенности:
    - Один UE = одна модель
    - Прямое возвращение пакетов (без callback)

    Паттерн: Facade
    """

    def __init__(self):
        """
        """
        self.models: Dict[int, ITrafficModel] = {}
        self._rng_generations: Dict[int, int] = {}
        
        # Статистика
        self._total_packets_generated = 0
        self._packets_per_ue: Dict[int, int] = {}

    def generate_packets(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]:
        """Генерация пакетов для одного UE"""
        if ue_id not in self.models:
            return []

        model = self.models[ue_id]
        packets = model.generate_traffic(ue_id, current_time, update_interval)

        # Статистика
        self._total_packets_generated += len(packets)
        self._packets_per_ue[ue_id] = self._packets_per_ue.get(ue_id, 0) + len(packets)

        return packets

    def set_model(self, ue_id: int, model_type: str, qci: Optional[QCI | int] = None, **params):
        """Установить модель через Factory"""
        if qci is not None:
            print(
                "[TRAFFIC] WARNING: Got QCI parameter. SimpleGenerator does not support QoS traffic."
            )

        generation = self._rng_generations.get(ue_id, 0)
        scope = params.get("rng_scope", "")
        params["rng_scope"] = f"{scope}:SimpleGenerator:{generation}"

        model = TrafficModelFactory.create_model(model_type, **params)
        self.models[ue_id] = model
        self._rng_generations[ue_id] = generation + 1

    def get_statistics(self, ue_id: Optional[int] = None) -> Dict:
        """Статистика генерации"""
        if ue_id is None:
            return {
                "total_packets": self._total_packets_generated,
                "active_ues": len(self.models),
                "per_ue": self._packets_per_ue.copy(),
            }
        else:
            return {
                "ue_id": ue_id,
                "packets_generated": self._packets_per_ue.get(ue_id, 0),
                "model": self.models[ue_id].get_model_name() if ue_id in self.models else None,
            }

    def reset_ue(self, ue_id: int):
        """
        Полный сброс контекста генерации трафика для указанного UE.

        TODO: Внедрить вызов этого метода при реализации:
              1. передача UE на другую БС.
              2. удаление UE из симуляции или выход за пределы покрытия.
              3. Обрыв связи.

        Что именно сбрасывается:
        - Удаляется привязанная модель трафика (TrafficModel).
        - Очищаются внутренние состояния stateful-моделей (например, текущая фаза
          в MMPP или время воспроизведения в VideoModel).
        - Предотвращаются утечки памяти при пересоздании UE с тем же ID.

        Args:
            ue_id (int): ID пользователя.
        """
        if ue_id in self.models:
            model = self.models[ue_id]

            # ✅ Автоматическая очистка состояния (если stateful)
            if hasattr(model, "clear_state"):
                model.clear_state(ue_id)

            del self.models[ue_id]

        # Очистка статистики
        if ue_id in self._packets_per_ue:
            del self._packets_per_ue[ue_id]


@dataclass(slots=True)
class BearerInfo:
    """
    Информация о конкретном bearer'е пользователя.

    Attributes:
        bearer_id (int): Уникальный ID bearer внутри UE.
        model (str): Модель генерации трафика.
        qci (int): QoS Class Identifier (1-9).
        gbr (Optional[int]): Гарантированный bitrate для данного bearer'а, если задан.
        mbr (Optional[int]): Максимальный bitrate для данного bearer'а, если задан.
        enabled (bool): Активен ли данный bearer.

    """
    bearer_id: int
    model: str
    qci: int
    gbr: Optional[int]
    mbr: Optional[int]
    enabled: bool


@dataclass
class Bearer:
    """
    Один поток трафика (bearer) внутри UE.

    В LTE один UE может иметь несколько bearers для разных сервисов:
    - Default bearer (всегда есть)
    - Dedicated bearers (для GBR трафика: VOIP, VIDEO)

    Attributes:
        bearer_id: Уникальный ID bearer внутри UE
        model: Модель генерации трафика
        qci: QoS Class Identifier (1-9)
        gbr: Гарантированный bitrate для данного bearer (Для QCI 1-4)
        mbr: Максимальный bitrate для данного bearer (Для QCI 1-4)
        enabled: Активен ли bearer
    """
    bearer_id: int
    model: ITrafficModel
    qci: QCI
    gbr: Optional[int] = None
    mbr: Optional[int] = None
    enabled: bool = True

    def __post_init__(self):
        """Валидация"""
        if isinstance(self.qci, int):
            if not 1 <= self.qci <= 9:
                raise ValueError(f"QCI must be 1-9, got {self.qci}")
            
            self.qci = QCI(self.qci)

        qci_profile = GLOBALS.QCI_PROFILES.get(self.qci.value)
        if qci_profile:
            if self.gbr is None:
                self.gbr = qci_profile.get("gbr")
            if self.mbr is None:
                self.mbr = qci_profile.get("mbr")

        if self.gbr is not None and self.gbr <= 0:
            raise ValueError(f"GBR value must be > 0, got {self.gbr}")
        if self.mbr is not None and self.mbr <= 0:
            raise ValueError(f"MBR value must be > 0, got {self.mbr}")

    def get_info(self) -> BearerInfo:
        """Информация о bearer"""
        return BearerInfo(
            bearer_id=self.bearer_id,
            model=self.model.get_model_name(),
            qci=self.qci.value,
            gbr=self.gbr,
            mbr=self.mbr,
            enabled=self.enabled,
        )


@dataclass(slots=True)
class UeBearersInfo:
    """
    Информация о bearer'ах пользователя (UE).

    Содержит сводные данные по всем bearer'ам пользователя,
    а также информацию по каждому из них.

    Attributes:
        ue_id (int): Уникальный идентификатор UE.
        num_bearers (int): Общее количество bearer'ов.
        active_bearers (int): Количество активных bearer'ов.
        bearers (Dict[int, BearerInfo]): Словарь информации по bearer'ам:

    """
    ue_id: int
    num_bearers: int
    active_bearers: int
    bearers: Dict[int, BearerInfo]


class UeTrafficProfile:
    """
    Профиль трафика для одного UE (Composite pattern).

    Управляет всеми bearers одного пользователя.
    Один UE может иметь несколько потоков трафика одновременно.

    Паттерн: Composite (композиция моделей)
    """
    def __init__(self, ue_id: int):
        """
        Args:
            ue_id: ID пользователя
        """
        self.ue_id = ue_id
        self.bearers: Dict[int, Bearer] = {}
        self._next_bearer_id = 1  # Auto-increment для bearer_id

    def add_bearer(
        self,
        model: ITrafficModel,
        qci: QCI | int,
        bearer_id: Optional[int] = None,
    ) -> int:
        """
        Добавить bearer.

        Args:
            model: Модель генерации трафика
            qci: QoS Class Identifier
            bearer_id: ID bearer (если None - auto-increment)

        Returns:
            int: ID созданного bearer
        """
        # UE не может иметь больше 8 DRB
        if len(self.bearers) == 8:
            raise ValueError(f"UE {self.ue_id} cannot have more than 8 DRB")

        if any(b.qci == qci for b in self.bearers.values()):
            raise ValueError(f"UE {self.ue_id} already has a bearer with QCI {qci}")

        if bearer_id is None:
            bearer_id = self._next_bearer_id
            self._next_bearer_id += 1

        if bearer_id in self.bearers:
            raise ValueError(f"Bearer {bearer_id} already exists for UE {self.ue_id}")

        bearer = Bearer(
            bearer_id=bearer_id,
            model=model,
            qci=qci,
        )

        self.bearers[bearer_id] = bearer
        return bearer_id

    def remove_bearer(self, bearer_id: int):
        """Удалить bearer"""
        if bearer_id not in self.bearers:
            raise ValueError(f"Bearer {bearer_id} not found for UE {self.ue_id}")

        bearer = self.bearers[bearer_id]

        # Очистка состояния stateful моделей
        if hasattr(bearer.model, "clear_state"):
            bearer.model.clear_state(self.ue_id)

        del self.bearers[bearer_id]

    def generate_all_traffic(self, current_time: int, update_interval: int) -> List[Packet]:
        """
        Генерация трафика со ВСЕХ активных bearers.

        Args:
            current_time: Текущее время (мс)
            update_interval: Интервал генерации (мс)

        Returns:
            List[Packet]: Пакеты со всех bearers (с проставленным bearer_id)
        """
        all_packets = []

        for bearer_id, bearer in self.bearers.items():
            if not bearer.enabled:
                continue

            # Генерация для этого bearer
            packets = bearer.model.generate_traffic(
                ue_id=self.ue_id, current_time=current_time, update_interval=update_interval
            )

            # Проставляем параметры bearer
            for pkt in packets:
                pkt.bearer_id = bearer_id
                pkt.qci = bearer.qci
                pkt.priority = bearer.qci.get_priority()

                # Обновляем deadline на основе QCI
                if bearer.qci:
                    delay_budget = bearer.qci.get_delay_budget()
                    pkt.deadline = pkt.creation_time + delay_budget

            all_packets.extend(packets)

        return all_packets

    def get_active_bearers(self) -> List[Bearer]:
        """Список активных bearers"""
        return [b for b in self.bearers.values() if b.enabled]

    def set_bearer_enabled(self, bearer_id: int, enabled: bool):
        """Включить/выключить bearer"""
        if bearer_id not in self.bearers:
            raise ValueError(f"Bearer {bearer_id} not found")
        self.bearers[bearer_id].enabled = enabled

    def get_bearers_info(self) -> UeBearersInfo:
        """Информация о профиле"""
        return UeBearersInfo(
            ue_id=self.ue_id,
            num_bearers=len(self.bearers),
            active_bearers=len(self.get_active_bearers()),
            bearers={bid: b.get_info() for bid, b in self.bearers.items()},
        )

    def clear_all(self):
        """Очистка всех bearers"""
        for bearer_id in list(self.bearers.keys()):
            self.remove_bearer(bearer_id)


class TrafficStatistics:
    """
    Сбор детальной статистики по генерации трафика.

    Поддерживает метрики:
    - По UE (общий bitrate, packets/sec, dropped)
    - По QCI (bitrate per QCI, latency distribution)
    - По bearer (индивидуальная статистика)
    - Глобальные (total bitrate, total packets)
    """

    def __init__(self, window_ms: int = 1000):
        """
        Args:
            window_ms: Окно для расчёта bitrate (мс)
        """
        self.window_ms = window_ms
        self.start_time = None

        # Per-UE статистика
        self._ue_packets: Dict[int, int] = defaultdict(int)
        self._ue_bytes: Dict[int, int] = defaultdict(int)
        self._ue_first_time: Dict[int, float] = {}
        self._ue_last_time: Dict[int, float] = {}

        # Per-QCI статистика
        self._qci_packets: Dict[int, int] = defaultdict(int)
        self._qci_bytes: Dict[int, int] = defaultdict(int)

        # Per-bearer статистика
        self._bearer_packets: Dict[tuple, int] = defaultdict(int)  # (ue_id, bearer_id) → count
        self._bearer_bytes: Dict[tuple, int] = defaultdict(int)

        # Глобальная
        self._total_packets = 0
        self._total_bytes = 0

    def update(self, packets: List[Packet]):
        """
        Обновить статистику на основе сгенерированных пакетов.

        Args:
            packets: Список пакетов для учёта
        """
        if not packets:
            return

        if self.start_time is None:
            self.start_time = min(p.creation_time for p in packets)

        for pkt in packets:
            ue_id = pkt.ue_id
            qci = pkt.qci
            bearer_id = pkt.bearer_id
            size = pkt.size

            # Per-UE
            self._ue_packets[ue_id] += 1
            self._ue_bytes[ue_id] += size

            if ue_id not in self._ue_first_time:
                self._ue_first_time[ue_id] = pkt.creation_time
            self._ue_last_time[ue_id] = pkt.creation_time

            # Per-QCI
            self._qci_packets[qci] += 1
            self._qci_bytes[qci] += size

            # Per-bearer
            if bearer_id is not None:
                key = (ue_id, bearer_id)
                self._bearer_packets[key] += 1
                self._bearer_bytes[key] += size

            # Global
            self._total_packets += 1
            self._total_bytes += size

    def get_ue_stats(self, ue_id: int) -> Dict:
        """
        Статистика по конкретному UE.

        Returns:
            Dict: {
                'packets': int,
                'bytes': int,
                'avg_packet_size': float,
                'bitrate_bps': float,
                'bitrate_mbps': float,
                'duration_ms': float
            }
        """
        packets = self._ue_packets.get(ue_id, 0)
        total_bytes = self._ue_bytes.get(ue_id, 0)

        if packets == 0:
            return {
                "packets": 0,
                "bytes": 0,
                "avg_packet_size": 0.0,
                "bitrate_bps": 0.0,
                "bitrate_mbps": 0.0,
                "duration_ms": 0.0,
            }

        # Длительность
        first_time = self._ue_first_time[ue_id]
        last_time = self._ue_last_time[ue_id]
        duration_ms = last_time - first_time

        # Bitrate
        if duration_ms > 0:
            bitrate_bps = (total_bytes * 8) / (duration_ms / 1000.0)
        else:
            bitrate_bps = 0.0

        return {
            "packets": packets,
            "bytes": total_bytes,
            "avg_packet_size": total_bytes / packets,
            "bitrate_bps": bitrate_bps,
            "bitrate_mbps": bitrate_bps / 1e6,
            "duration_ms": duration_ms,
        }

    def get_qci_stats(self, qci: int) -> Dict:
        """Статистика по конкретному QCI"""
        packets = self._qci_packets.get(qci, 0)
        total_bytes = self._qci_bytes.get(qci, 0)

        return {
            "qci": qci,
            "packets": packets,
            "bytes": total_bytes,
            "avg_packet_size": total_bytes / packets if packets > 0 else 0.0,
        }

    def get_bearer_stats(self, ue_id: int, bearer_id: int) -> Dict:
        """Статистика по конкретному bearer"""
        key = (ue_id, bearer_id)
        packets = self._bearer_packets.get(key, 0)
        total_bytes = self._bearer_bytes.get(key, 0)

        return {
            "ue_id": ue_id,
            "bearer_id": bearer_id,
            "packets": packets,
            "bytes": total_bytes,
            "avg_packet_size": total_bytes / packets if packets > 0 else 0.0,
        }

    def get_global_stats(self) -> Dict:
        """Глобальная статистика"""
        return {
            "total_packets": self._total_packets,
            "total_bytes": self._total_bytes,
            "total_mbits": self._total_bytes * 8 / 1e6,
            "num_ues": len(self._ue_packets),
            "num_qcis": len(self._qci_packets),
            "avg_packet_size": self._total_bytes / self._total_packets
            if self._total_packets > 0
            else 0.0,
        }

    def get_qci_distribution(self) -> Dict[int, float]:
        """
        Распределение трафика по QCI (%).

        Returns:
            Dict[int, float]: qci → процент байтов
        """
        if self._total_bytes == 0:
            return {}

        return {
            qci: (bytes_val / self._total_bytes) * 100 for qci, bytes_val in self._qci_bytes.items()
        }

    def reset(self):
        """Сброс всей статистики"""
        self.start_time = None
        self._ue_packets.clear()
        self._ue_bytes.clear()
        self._ue_first_time.clear()
        self._ue_last_time.clear()
        self._qci_packets.clear()
        self._qci_bytes.clear()
        self._bearer_packets.clear()
        self._bearer_bytes.clear()
        self._total_packets = 0
        self._total_bytes = 0


class PacketManager(ITrafficGeneratorInterface):
    """
    Advanced генератор трафика с поддержкой:
    - Multi-bearer per UE
    - QoS aware traffic generation
    - Bitrate control
    - Callback система для буферов
    - Детальная статистика

    Паттерн: Facade + Observer (callback)
    """

    def __init__(
        self,
        bitrate_window_ms: int = 1000,
    ):
        """
        Инициализация advanced генератора трафика.

        Args:
            bitrate_window_ms: Окно для расчёта bitrate (мс).

        """
        # UE profiles (multi-bearer support)
        self.ue_profiles: Dict[int, UeTrafficProfile] = {}
        self._rng_generations: Dict[Tuple[int, int], int] = {}

        # Статистика
        self.statistics = TrafficStatistics(window_ms=bitrate_window_ms)

    def generate_packets(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]:
        """
        Генерация пакетов для UE (со всех его bearers).

        Args:
            ue_id: ID пользователя
            current_time: Текущее время (мс)
            update_interval: Интервал генерации (мс)

        Returns:
            List[Packet]: Сгенерированные пакеты
        """
        if ue_id not in self.ue_profiles:
            return []

        profile = self.ue_profiles[ue_id]

        # Генерация со всех bearers
        packets = profile.generate_all_traffic(current_time, update_interval)

        # Статистика
        self.statistics.update(packets)

        return packets

    def set_model(self, ue_id: int, model_type: str, qci: Optional[QCI | int] = None, **params):
        """
        Установить модель генерации трафика для заданного QCI.
        Если не указать значение QCI, то модель будет создана для QCI по умолчанию (QCI 9).

        Args:
            ue_id (int):  Уникальный идентификатор UE.
            model_type (str): Тип модели ('Poisson', 'OnOff', 'MMPP').
            qci (Optional[QCI | int], optional): Идентификатор класса QoS. По умолчанию None.
            **params: Параметры модели генерации трафика.

        """
        # Создаём профиль если нет
        if ue_id not in self.ue_profiles:
            self.ue_profiles[ue_id] = UeTrafficProfile(ue_id)

        # Создаём модель через Factory
        model = TrafficModelFactory.create_model(model_type, **params)

        # Если не задали QCI - создаём default
        if qci is None:
            qci = QCI.DEFAULT

        key = (ue_id, int(qci))
        generation = self._rng_generations.get(key, 0)
        scope = params.get("rng_scope", "")
        params["rng_scope"] = f"{scope}:PacketManager:QCI={int(qci)}:{generation}"

        model = TrafficModelFactory.create_model(model_type, **params)

        # Добавляем bearer
        profile = self.ue_profiles[ue_id]
        _ = profile.add_bearer(
            model=model,
            qci=qci,
        )

        self._rng_generations[key] = generation + 1

    def remove_bearer(self, ue_id: int, bearer_id: int):
        """Удалить bearer"""
        if ue_id not in self.ue_profiles:
            raise ValueError(f"UE {ue_id} not found")

        self.ue_profiles[ue_id].remove_bearer(bearer_id)

    def get_statistics(self, ue_id: Optional[int] = None) -> Dict:
        """
        Получить статистику.

        Args:
            ue_id: ID пользователя (если None - глобальная статистика)

        Returns:
            Dict: Статистика
        """
        if ue_id is None:
            return self.statistics.get_global_stats()
        else:
            return self.statistics.get_ue_stats(ue_id)

    def get_qos_statistics(self, ue_id: int, qci: Optional[int] = None) -> Dict:
        """
        Статистика QoS для UE.

        Args:
            ue_id: ID пользователя
            qci: Конкретный QCI (если None - по всем QCI)

        Returns:
            Dict: QoS статистика
        """
        if qci is not None:
            return self.statistics.get_qci_stats(qci)
        else:
            # Статистика по всем QCI для этого UE
            ue_stats = self.statistics.get_ue_stats(ue_id)
            qci_dist = self.statistics.get_qci_distribution()

            return {"ue_id": ue_id, "ue_stats": ue_stats, "qci_distribution": qci_dist}

    def reset_ue(self, ue_id: int):
        """
        Полный сброс контекста генерации трафика для указанного UE.

        TODO: Внедрить вызов этого метода при реализации:
              1. передача UE на другую БС.
              2. удаление UE из симуляции или выход за пределы покрытия.
              3. Обрыв связи.

        Что именно сбрасывается:
        - Удаляется привязанная модель трафика (TrafficModel).
        - Очищаются внутренние состояния stateful-моделей (например, текущая фаза
          в MMPP или время воспроизведения в VideoModel).
        - Предотвращаются утечки памяти при пересоздании UE с тем же ID.

        Args:
            ue_id (int): ID пользователя.
        """
        if ue_id in self.ue_profiles:
            profile = self.ue_profiles[ue_id]
            profile.clear_all()
            del self.ue_profiles[ue_id]

    def get_bearers_info(self, ue_id: int) -> Optional[UeBearersInfo]:
        """
        Информация о bearers UE.

        Args:
            ue_id: ID пользователя

        Returns:
            UeBearersInfo: Информация о bearers
        """
        if ue_id not in self.ue_profiles:
            return None

        profile = self.ue_profiles[ue_id]
        return profile.get_bearers_info()
