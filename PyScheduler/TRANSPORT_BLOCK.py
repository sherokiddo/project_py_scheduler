"""План DL-транспортного блока, табличный размер и снимок сегментов."""

from dataclasses import dataclass, field
from typing import Sequence

import AMC
import numpy as np
from GLOBALS import BITS_PER_BYTE, is_integer
from TRAFFIC_MODEL import Packet, QCI


@dataclass(frozen=True)
class PacketSnapshot:
    """Неизменяемые метаданные пакета или сегмента после списания из очереди.

    Attributes:
        size: Размер сегмента в байтах.
        ue_id: Получатель сегмента.
        creation_time: Время создания исходного пакета.
        qci: Класс обслуживания.
        priority: Приоритет пакета.
        ttl_ms: Срок жизни пакета в миллисекундах.
        deadline: Предельное время доставки, если задано.
        is_fragment: Признак фрагментации.
        bearer_id: Идентификатор bearer.
        lcid: Канал выдачи или None для Simple Buffer.
    """

    size: int
    ue_id: int
    creation_time: int
    qci: QCI | None
    priority: int
    ttl_ms: int
    deadline: float | None
    is_fragment: bool
    bearer_id: int | None
    lcid: int | None

    @classmethod
    def from_packet(cls, packet: Packet, lcid: int | None) -> "PacketSnapshot":
        """Скопировать поля Packet и записать LCID очереди выдачи.

        Args:
            packet: Извлечённый пакет или сегмент.
            lcid: Канал выдачи или None для Simple Buffer.

        Returns:
            PacketSnapshot: Независимый снимок сегмента.
        """
        return cls(**packet.to_dict(), lcid=lcid)


@dataclass(frozen=True)
class TransportBlock:
    """Транспортный блок с TBS в битах и числом частотных PRB в rb.

    В пути DlBufferProcessor buffer содержит кортеж PacketSnapshot.
    Совместимый конструктор без метаданных TTI сохраняет переданную
    последовательность как есть. ndi, rv и harq_id зарезервированы
    для интеграции HARQ.

    Attributes:
        ue_id: Получатель блока.
        tbs: Табличный размер блока в битах.
        mcs: Индекс схемы модуляции и кодирования.
        rb: Количество назначенных PRB.
        buffer: Последовательность пакетов или снимков сегментов.
        ndi: Индикатор новых данных.
        rv: Версия избыточности.
        harq_id: Идентификатор процесса HARQ.
        tti: Номер интервала передачи, если задан.
        prb_indices: Частотные индексы PRB.
        overhead_bytes: Размер служебных данных в байтах.
    """

    ue_id: int
    tbs: int = field(init=False)
    mcs: int
    rb: int
    buffer: Sequence[Packet | PacketSnapshot] = field(default_factory=list)
    ndi: int = 1
    rv: int = 0
    harq_id: int = 0
    tti: int | None = field(default=None, kw_only=True)
    prb_indices: tuple[int, ...] = field(default=(), kw_only=True)
    overhead_bytes: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        """Вычислить TBS и проверить метаданные блока с расширенными полями.

        Проверяет MCS, число PRB и неотрицательный целый overhead в байтах.
        Для расширенного вызова проверяются уникальность и число переданных
        индексов PRB, размеры и получатели сегментов, а
        также вместимость блока.

        Raises:
            ValueError: Некорректный UE ID, HARQ ID, TTI, назначение, overhead,
                недопустимый сегмент или превышение размера TB.
        """
        for name in ("ue_id", "harq_id", "tti"):
            value = getattr(self, name)
            if name == "tti" and value is None:
                continue
            if not is_integer(value) or isinstance(value, np.timedelta64) or value < 0:
                raise ValueError(f"{name} должен быть неотрицательным целым числом")
            object.__setattr__(self, name, int(value))
        tbs = AMC.get_tbs_bits(self.mcs, self.rb)
        object.__setattr__(self, "tbs", tbs)
        if not is_integer(self.overhead_bytes) or self.overhead_bytes < 0:
            raise ValueError("Overhead должен быть неотрицательным целым числом байт")
        object.__setattr__(self, "overhead_bytes", int(self.overhead_bytes))
        # Совместимый вызов без метаданных TTI допускает переданный список пакетов.
        if self.tti is None and not self.prb_indices and self.overhead_bytes == 0:
            return
        if self.prb_indices and (
            len(self.prb_indices) != self.rb or len(set(self.prb_indices)) != self.rb
        ):
            raise ValueError("Список PRB должен содержать rb уникальных индексов")
        if any(
            not is_integer(packet.size) or packet.size <= 0 or packet.ue_id != self.ue_id
            for packet in self.buffer
        ):
            raise ValueError("Некорректный размер или получатель пакета TB")
        if self.padding_bytes < 0:
            raise ValueError("Payload и overhead превышают TBS")

    @property
    def tb_id(self) -> tuple[int, int] | None:
        """Вернуть пару (TTI, UE ID) или None для блока без TTI."""
        return (self.tti, self.ue_id) if self.tti is not None else None

    @property
    def payload_bytes(self) -> int:
        """Сложить размеры сегментов в байтах с использованием Python int."""
        return sum(int(packet.size) for packet in self.buffer)

    @property
    def padding_bytes(self) -> int:
        """Вернуть остаток целых байт TBS после вычета payload и overhead."""
        return self.tbs // BITS_PER_BYTE - self.overhead_bytes - self.payload_bytes


@dataclass(frozen=True)
class TbPlan:
    """Снимок назначения и бюджета TB до списания данных.

    Attributes:
        tti: Номер интервала передачи.
        ue_id: Получатель блока.
        prb_indices: Индексы фактически назначенных PRB.
        mcs: Индекс MCS, выбранный для UE.
        tbs_bits: Вместимость блока в битах.
    """

    tti: int
    ue_id: int
    prb_indices: tuple[int, ...]
    mcs: int
    tbs_bits: int

    @property
    def payload_budget_bytes(self) -> int:
        """Вернуть число целых байт TBS при нулевом модельном overhead."""
        return self.tbs_bits // BITS_PER_BYTE

    def build(self, packets: tuple[PacketSnapshot, ...]) -> TransportBlock:
        """Собрать TB из снимков и сверить рассчитанный TBS с TBS плана.

        Args:
            packets: Снимки сегментов одного UE.

        Returns:
            TransportBlock: Блок с параметрами назначения и полезной нагрузкой.

        Raises:
            ValueError: Параметры блока некорректны или TBS расходится с планом.
        """
        block = TransportBlock(
            self.ue_id,
            self.mcs,
            len(self.prb_indices),
            buffer=packets,
            tti=self.tti,
            prb_indices=self.prb_indices,
        )
        if block.tbs != self.tbs_bits:
            raise ValueError("TBS плана и транспортного блока расходятся")
        return block
