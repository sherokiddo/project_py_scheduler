"""Исполнение окончательных DL-назначений за один TTI.

Scheduler вызывает обработчик после PDSCH и передаёт свой callback
мультиплексирования. Буферы списывают пакеты, транспортные блоки хранят
снимки сегментов, Scheduler применяет результат к статистике.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence

from AMC import AdaptiveModulationAndCoding, McsSelectionInput, is_integer
from GLOBALS import bytes_to_bits
from TRAFFIC_MODEL import Packet
from TRANSPORT_BLOCK import PacketSnapshot, TbPlan, TransportBlock


class BufferStatusView(Protocol):
    """Поля статуса очереди, которые нужны обработчику и мультиплексору.

    `buffer_size` — объём данных в очереди в байтах. `lcid` определяется
    для логического канала и равен `None` для Simple Buffer.
    """

    ue_id: int
    buffer_size: int
    lcid: int | None


class GrantView(Protocol):
    """Команда на извлечение данных из очереди одного UE.

    `num_bytes` — максимальный объём извлечения для указанного `lcid`.
    `SchedulingGrant` удовлетворяет этому протоколу по своим полям.
    """

    ue_id: int
    num_bytes: int
    lcid: int | None


class BufferAccess(Protocol):
    """Операции менеджера буферов, используемые при обработке назначения.

    Проверка наличия буфера и получение его статусов читают состояние
    очередей. `get_packets()` изменяет очереди и возвращает извлечённые
    пакеты или сегменты вместе с их суммарным размером в байтах.
    """

    def ue_has_buffer(self, ue_id: int) -> bool:
        """Проверить, зарегистрирован ли буфер UE, включая пустую очередь."""
        ...
    def get_buffer_status(self, ue_id: int) -> Sequence[BufferStatusView]:
        """Получить состояния очередей UE для выбора грантов."""
        ...
    def get_packets(self, grants: Sequence[GrantView]) -> tuple[list[Packet], int]:
        """Списать данные по грантам и вернуть сегменты и число списанных байт."""
        ...


@dataclass(frozen=True)
class UeTransmission:
    """Результат обработки одного UE за TTI.

    План хранит расчётную ёмкость назначения. Готовый транспортный блок
    появляется при извлечении полезной нагрузки. `has_buffer` показывает,
    зарегистрирован ли буфер UE, включая случай пустой очереди.
    """

    ue_id: int
    has_buffer: bool
    plan: TbPlan | None = None
    transport_block: TransportBlock | None = None

    @property
    def transmitted_bits(self) -> int:
        """Вернуть размер полезной нагрузки в битах или ноль при отсутствии TB."""
        return bytes_to_bits(self.transport_block.payload_bytes) if self.transport_block else 0


@dataclass(frozen=True)
class DlTransmissionBatch:
    """Отчёт за один TTI по всем переданным обработчику UE.

    Ёмкость в битах суммируется по планам. Переданные биты считаются по
    полезной нагрузке готовых блоков и равны нулю для UE без блока.
    """

    tti: int
    ue_results: tuple[UeTransmission, ...]

    @property
    def transport_blocks(self) -> tuple[TransportBlock, ...]:
        """Вернуть готовые блоки в порядке обработки UE."""
        return tuple(result.transport_block for result in self.ue_results if result.transport_block)

    @property
    def capacity_bits(self) -> int:
        """Суммировать TBS всех планов, включая назначения без payload."""
        return sum(result.plan.tbs_bits for result in self.ue_results if result.plan)

    @property
    def transmitted_bits(self) -> dict[int, int]:
        """Вернуть объём payload в битах для каждого входного UE."""
        return {result.ue_id: result.transmitted_bits for result in self.ue_results}


class BufferProcessingError(RuntimeError):
    """Обработка TTI прервана из-за ошибки при обработке UE.

    К моменту ошибки часть пакетов уже могла быть извлечена из очередей.
    Обработчик не восстанавливает эти пакеты и отклоняет повтор того же TTI.
    """


class DlBufferProcessor:
    """Исполнить окончательные DL-назначения и собрать отчёт за TTI.

    Обработчик определяет MCS и TBS через AMC, получает гранты от
    переданного мультиплексора и проверяет их перед извлечением данных.
    Готовые блоки содержат снимки извлечённых сегментов. Планировщик
    применяет отчёт к статистике UE и QCI.

    Args:
        buffers: Менеджер очередей базовой станции.
        amc: Модуль для выбора MCS и расчёта табличного TBS.
        prb_limit: Число частотных PRB в полосе станции. Допустимые
            индексы лежат в диапазоне от нуля до `prb_limit - 1`.
        lcid_for_bearer: Преобразование bearer ID в LCID при извлечении
            из Layered Buffer. Для Simple Buffer передаётся `None`.
    """

    def __init__(
        self,
        buffers: BufferAccess,
        amc: AdaptiveModulationAndCoding,
        *,
        prb_limit: int,
        lcid_for_bearer: Callable[[int], int] | None = None,
    ):
        """Сохранить доступ к очередям, AMC, границу PRB и отображение bearer в LCID."""
        self.buffers = buffers
        self.amc = amc
        self.prb_limit = prb_limit
        self.lcid_for_bearer = lcid_for_bearer
        self._last_started_tti = None

    def process_tti(
        self,
        tti: int,
        ue_ids: Sequence[int],
        cqi_by_ue: Mapping[int, McsSelectionInput],
        multiplex: Callable[[int, list[BufferStatusView]], Sequence[GrantView]],
    ) -> DlTransmissionBatch:
        """Обработать назначения текущего TTI и вернуть результат для каждого UE.

        Для TTI, ID UE, индексов PRB и размеров выдачи допустимы целые
        числа Python и NumPy. Логические значения исключены. Обработчик
        проверяет все назначения до обращения к очередям. После начала
        обработки UE повтор шага запрещён даже при ошибке выдачи.

        Args:
            tti: Неотрицательный номер TTI. После начала обработки очередей
                следующий вызов должен иметь больший номер.
            ue_ids: Уникальные идентификаторы всех UE текущего шага.
            cqi_by_ue: Контексты окончательных назначений. Пустое назначение
                или WB-CQI=0 оставляет UE без плана передачи.
            multiplex: Callback, принимающий бюджет полезной нагрузки в байтах
                и список состояний очередей одного UE и возвращающий гранты.

        Returns:
            Отчёт с планами, готовыми TB и нулём переданных бит для UE без TB.

        Raises:
            ValueError: Входные назначения или параметры расчёта недопустимы.
                Эта проверка выполняется до обработки очередей.
            BufferProcessingError: Ошибка при обработке конкретного UE.
                Ранее списанные данные остаются списанными.
        """
        if not is_integer(tti) or tti < 0:
            raise ValueError("TTI должен быть неотрицательным целым числом")
        tti = int(tti)
        if self._last_started_tti is not None and tti <= self._last_started_tti:
            raise ValueError(f"TTI {tti} уже обработан или был начат")
        if len(set(ue_ids)) != len(ue_ids) or any(not is_integer(ue) or ue < 0 for ue in ue_ids):
            raise ValueError("Нужны уникальные неотрицательные идентификаторы UE")
        ue_ids = tuple(int(ue) for ue in ue_ids)
        if any(not is_integer(key) for key in cqi_by_ue) or cqi_by_ue.keys() - set(ue_ids):
            raise ValueError("Назначен PRB для UE вне снимка текущего TTI")
        plans = {}
        occupied = set()
        for ue_id, context in cqi_by_ue.items():
            prbs = context.allocated_prbs
            for prb in prbs:
                if not is_integer(prb) or not 0 <= prb < self.prb_limit or prb in occupied:
                    raise ValueError(f"UE {ue_id}: недопустимый или повторный PRB {prb}")
                occupied.add(prb)
            if len(prbs) and not is_integer(context.wb_cqi):
                raise ValueError("WB-CQI должен быть целым числом")
            if len(prbs) and context.wb_cqi != 0:
                mcs, tbs_bits = self.amc.select_mcs_and_tbs(context)
                plans[int(ue_id)] = TbPlan(tti, int(ue_id), tuple(map(int, prbs)), mcs, tbs_bits)

        # После начала извлечения текущий TTI нельзя повторить на тех же очередях.
        self._last_started_tti = tti
        results = []
        for ue_id in ue_ids:
            try:
                results.append(self._process_ue(ue_id, plans.get(ue_id), multiplex))
            except Exception as exc:
                raise BufferProcessingError(
                    f"TTI {tti}, UE {ue_id}: обработка DL прервана: {exc}"
                ) from exc
        return DlTransmissionBatch(tti, tuple(results))

    def _process_ue(self, ue_id, plan, multiplex):
        """Проверить гранты, списать данные и собрать снимок TB для одного UE.

        Суммарный грант ограничен бюджетом плана, каждый извлечённый сегмент
        сопоставляется с очередью, а фактический объём сверяется по LCID.
        При отсутствии извлечённых данных возвращается результат без TB.
        """
        has_buffer = self.buffers.ue_has_buffer(ue_id)
        if not has_buffer or plan is None or not plan.payload_budget_bytes:
            return UeTransmission(ue_id, has_buffer, plan)

        statuses = list(self.buffers.get_buffer_status(ue_id))
        by_lcid = {status.lcid: status for status in statuses}
        if len(by_lcid) != len(statuses) or any(status.ue_id != ue_id for status in statuses):
            raise ValueError("Статусы буфера содержат чужой UE ID или повторяющийся LCID")
        if not any(status.buffer_size > 0 for status in statuses):
            return UeTransmission(ue_id, has_buffer, plan)

        grants = []
        granted_by_lcid = {}
        for grant in multiplex(plan.payload_budget_bytes, statuses):
            if (
                grant.ue_id != ue_id
                or grant.lcid not in by_lcid
                or grant.lcid in granted_by_lcid
                or not is_integer(grant.num_bytes)
                or grant.num_bytes < 0
            ):
                raise ValueError("Некорректный грант для буфера UE")
            if grant.num_bytes:
                grants.append(grant)
                granted_by_lcid[grant.lcid] = int(grant.num_bytes)
        if sum(granted_by_lcid.values()) > plan.payload_budget_bytes:
            raise ValueError("Гранты превышают бюджет TB")
        if not grants:
            return UeTransmission(ue_id, has_buffer, plan)
        if self.lcid_for_bearer is None and granted_by_lcid.keys() != {None}:
            raise ValueError("Для Layered Buffer нужна функция отображения bearer ID в LCID")

        packets, actual_bytes = self.buffers.get_packets(grants)
        segments = []
        extracted_by_lcid = Counter()
        for packet in packets:
            if packet.ue_id != ue_id or not is_integer(packet.size) or packet.size <= 0:
                raise ValueError("BufferManager вернул некорректный сегмент")
            lcid = self.lcid_for_bearer(packet.bearer_id) if self.lcid_for_bearer else None
            segments.append(PacketSnapshot.from_packet(packet, lcid))
            extracted_by_lcid[lcid] += int(packet.size)
        if (
            not is_integer(actual_bytes)
            or actual_bytes != sum(extracted_by_lcid.values())
            or any(size > granted_by_lcid.get(lcid, 0) for lcid, size in extracted_by_lcid.items())
        ):
            raise ValueError("Объём извлечённых данных не соответствует грантам")
        block = plan.build(tuple(segments)) if actual_bytes else None
        return UeTransmission(ue_id, has_buffer, plan, block)
