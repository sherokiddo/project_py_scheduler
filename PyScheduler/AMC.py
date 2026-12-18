"""Адаптивная модуляция и кодирование для DL LTE.

Планировщик использует GET_BITS_PER_RB для предварительной оценки
ресурсов. После выделения PRB DlBufferProcessor выбирает MCS через
AMC и ограничивает извлечение данных табличным TBS. По умолчанию MCS
выбирается по WB-CQI. Входные данные политики также содержат SB-CQI,
выделенные PRB и отображение PRB в поддиапазоны.

SCHEDULER сохраняет совместимый импорт AdaptiveModulationAndCoding.
Вычисления доступны без Scheduler. Для отчёта за TTI используются
данные привязанного Scheduler.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Dict, Protocol
import GLOBALS

SPECTRAL_EFFICIENCY_FOR_CQI = [
    0.0,
    0.15, 0.23, 0.38, 0.6, 0.88, 1.18, 1.48,
    1.91, 2.41, 2.73, 3.32, 3.9, 4.52, 5.12, 5.55,
]
 
# Индекс = MCS (0..31, валидны 0..28; 29..31 зарезервированы и равны 0).
SPECTRAL_EFFICIENCY_FOR_MCS = [
    0.15, 0.19, 0.23, 0.31, 0.38, 0.49, 0.6, 0.74,
    0.88, 1.03, 1.18, 1.33, 1.48, 1.7, 1.91, 2.16,
    2.41, 2.57, 2.73, 3.03, 3.32, 3.61, 3.9, 4.21,
    4.52, 4.82, 5.12, 5.33, 5.55, 0, 0, 0,
]


def is_integer(value: object) -> bool:
    """Принять целые числа Python и NumPy, исключая логические значения."""
    return isinstance(value, Integral) and not isinstance(value, bool)


def is_valid_cqi(cqi: object) -> bool:
    """Проверить, что CQI — целое число (не bool) в диапазоне 1..15."""
    return is_integer(cqi) and 1 <= int(cqi) <= 15


def get_tbs_bits(mcs: int, rb: int) -> int:
    """Вернуть TBS в битах по GLOBALS.mcs_to_itbs и GLOBALS.TBS_TABLE.

    MCS и число PRB принимаются как целые Python или NumPy. Перед
    индексированием таблицы значения приводятся к int.

    Args:
        mcs: Целый индекс MCS от 0 до 28.
        rb: Целое число PRB от 1 до длины выбранной строки таблицы.

    Raises:
        ValueError: Индекс MCS или число PRB имеет недопустимый тип
            либо находится вне допустимого диапазона.
    """
    if not is_integer(mcs) or not 0 <= mcs <= 28:
        raise ValueError("MCS должен быть целым числом от 0 до 28")
    row = GLOBALS.TBS_TABLE[GLOBALS.mcs_to_itbs[int(mcs)]]
    if not is_integer(rb) or not 1 <= rb <= len(row):
        raise ValueError(f"Число PRB должно быть целым числом от 1 до {len(row)}")
    return row[int(rb) - 1]


def legacy_mcs_selection(cqi: int) -> int:
    """Выбрать MCS по спектральной эффективности WB-CQI в диапазоне 0–15.

    Выбирается наибольший MCS с эффективностью не выше эффективности CQI.
    Значение CQI=0 сопоставляется с MCS=0 для совместимости API.
    """
    if not is_integer(cqi) or not 0 <= cqi <= 15:
        raise ValueError(f"CQI must be in [0..15] = {cqi}")
    efficiency = SPECTRAL_EFFICIENCY_FOR_CQI[int(cqi)]
    mcs = 0
    while mcs < 28 and SPECTRAL_EFFICIENCY_FOR_MCS[mcs + 1] <= efficiency:
        mcs += 1
    return mcs


@dataclass(frozen=True)
class AmcConfig:
    """Настройка числа управляющих OFDM-символов для GET_BITS_PER_RB."""
    control_symbols: int = 2
    def __post_init__(self):
        """Проверить диапазон 1–4 и сохранить число символов как Python int.

        Полосу знает PDCCHManager, который отдельно проверяет допустимое
        для неё число символов. Согласованность с активным PDCCH находится вне
        ответственности AmcConfig.

        Raises:
            ValueError: Недопустимый тип или число управляющих символов.
        """
        if not is_integer(self.control_symbols) or not 1 <= self.control_symbols <= 4:
            raise ValueError("control_symbols должно быть целым числом в интервале [1..4]")
        object.__setattr__(self, "control_symbols", int(self.control_symbols))


@dataclass(frozen=True)
class McsSelectionInput:
    """Снимок входных данных для выбора одного MCS на назначение.

    wb_cqi — широкополосное значение, sb_cqi — кортеж по поддиапазонам,
    allocated_prbs — фактические частотные индексы PRB, prb_to_subband —
    пары (индекс PRB, индекс поддиапазона). Интерпретацию SB-CQI и
    обработку пропусков определяет политика выбора MCS.
    """
    wb_cqi: int
    sb_cqi: tuple[int, ...] = ()
    allocated_prbs: tuple[int, ...] = ()
    prb_to_subband: tuple[tuple[int, int], ...] = ()


class McsSelectionPolicy(Protocol):
    """Контракт выбора индекса MCS для одного назначения."""
    def select_mcs(self, context: McsSelectionInput) -> int:
        """
        Выбрать индекс MCS по данным контекста передачи.

        Конкретная политика определяет, как использовать WB-CQI, SB-CQI
        и сведения о выделенных PRB.

        Args:
            context (McsSelectionInput): Снимок CQI и параметров выделения ресурсов.
        """
        ...

class LegacyWbMcsPolicy:
    """Штатная политика проекта на основе спектральной эффективности WB-CQI."""
    def select_mcs(self, context: McsSelectionInput) -> int:
        """
        Выбрать MCS по WB-CQI согласно унаследованной политике проекта.

        Делегирует расчёт legacy_mcs_selection. SB-CQI и сведения
        о выделенных PRB не используются. При WB-CQI=0 возвращает MCS=0;
        это правило выбора индекса, а не разрешение на передачу.

        Args:
            context (McsSelectionInput): Контекст с WB-CQI в диапазоне 0..15.

        Returns:
            int: Индекс MCS в диапазоне 0..28.

        Raises:
            ValueError: Если WB-CQI имеет неверный тип или выходит за пределы 0–15.
        """
        return legacy_mcs_selection(context.wb_cqi)


class AdaptiveModulationAndCoding:
    """Выбирает MCS, оценивает ёмкость PRB и формирует отчёт по DL."""
    
    def get_mcs_from_cqi(self, cqi: int) -> int:
        """Вернуть MCS по штатному WB-правилу для CQI от 0 до 15.

        Совместимый вызов напрямую использует legacy_mcs_selection.
        Настраиваемая политика применяется в select_mcs().
        """
        return legacy_mcs_selection(cqi)

    # Таблица соответствия CQI → (Modulation Order, Code Rate)
    CQI_TO_MCS = {
        1: (2, 0.152),   # QPSK
        2: (2, 0.234),   # QPSK
        3: (2, 0.377),   # QPSK
        4: (2, 0.601),   # QPSK
        5: (4, 0.369),   # 16QAM
        6: (4, 0.479),   # 16QAM
        7: (4, 0.601),   # 16QAM
        8: (6, 0.455),   # 64QAM
        9: (6, 0.554),   # 64QAM
        10: (6, 0.650),  # 64QAM
        11: (6, 0.754),  # 64QAM
        12: (6, 0.852),  # 64QAM
        13: (6, 0.926),  # 64QAM
        14: (6, 0.953),  # 64QAM
        15: (6, 0.978)   # 64QAM
    }

    def __init__(self, scheduler=None, *, config: AmcConfig | None = None,
                 mcs_policy: McsSelectionPolicy | None = None):
        """Создать AMC с необязательным источником статистики.

        scheduler задаёт источник статистики и PCFICH по умолчанию.
        Явный config задаёт число символов для формульной оценки.
        mcs_policy задаёт выбор MCS, по умолчанию берётся LegacyWbMcsPolicy.
        """
        if config is not None and not isinstance(config, AmcConfig):
            raise TypeError("config must be AmcConfig")
        self.scheduler = scheduler
        self.config = config
        self.mcs_policy = mcs_policy if mcs_policy is not None else LegacyWbMcsPolicy()

    def select_mcs(self, context: McsSelectionInput) -> int:
        """Вызвать настроенную политику и вернуть целый индекс MCS от 0 до 28.

        ValueError возникает, если результат политики имеет неверный тип
        или выходит за допустимый диапазон.
        """
        mcs = self.mcs_policy.select_mcs(context)
        if not is_integer(mcs) or not 0 <= mcs <= 28:
            raise ValueError("MCS policy must return an integer in [0..28]")
        return int(mcs)

    def select_mcs_and_tbs(self, context: McsSelectionInput) -> tuple[int, int]:
        """Вернуть пару (MCS, TBS в битах) для окончательного DL-назначения.

        Требуется WB-CQI от 1 до 15 и число PRB в пределах строки TBS_TABLE.
        MCS выбирается один раз для всего назначения.
        """
        if not is_valid_cqi(context.wb_cqi):
            raise ValueError("Для новой DL-передачи требуется WB-CQI от 1 до 15")
        mcs = self.select_mcs(context)
        return mcs, get_tbs_bits(mcs, len(context.allocated_prbs))

    def GET_BITS_PER_RB(self, cqi: int, n_ports: int = 1) -> int:
        """Оценить число бит на частотный PRB за TTI по CQI от 1 до 15.

        Формула использует CQI_TO_MCS, число антенных портов для CRS и число
        управляющих символов из config, текущего PDCCH или значение 2 для
        автономного AMC. Планировщик использует оценку при отборе UE и
        распределении ресурсов. Окончательный бюджет извлечения задаёт TBS.
        """
        if not is_valid_cqi(cqi):
            raise ValueError(f"Invalid CQI {cqi}. Must be 1-15.")

        # Explicit config wins; otherwise preserve live legacy PDCCH reading.
        pcfich = (self.config.control_symbols if self.config is not None else
                  self.scheduler.pdcch_manager.pcfich if self.scheduler else 2)

        modulation, code_rate = self.CQI_TO_MCS[cqi]

        rs_per_slot           = n_ports * 4          # CRS: 4 RE/slot при 1 порте
        re_slot0              = (7 - pcfich) * 12 - rs_per_slot
        re_slot1              = 7 * 12 - rs_per_slot
        re_per_rb_tti         = re_slot0 + re_slot1

        return int(re_per_rb_tti * modulation * code_rate)

    # @sherokiddo: "Добавить зависимость от CP"

    def get_stats(self) -> Dict:
        """Вернуть сохранённые DL-метрики последнего TTI для StatsManager.

        Ёмкость берётся из актуального batch, а при его отсутствии — из
        сохранённой ёмкости назначения или оценки по WB-CQI. Фактически
        переданные биты и throughput (бит/с на UE) берутся из статистики UE.
        dl_throughput_sum_kbps выражен в кбит/с, dl_bits_per_rb_avg — в
        переданных битах на выделенный PRB. Отчёт также включает CQI, SINR
        и число выделенных PRB. До первого завершённого TTI или без
        Scheduler возвращаются нулевые агрегаты и пустые карты.
        """
        users = getattr(self.scheduler, '_last_users', None)
        if users is None:
            return {
                "dl_capacity_bits_sum_tti": 0,
                "dl_transmitted_bits_sum_tti": 0,
                "dl_throughput_sum_kbps": 0.0,
                "dl_bits_per_rb_avg": 0.0,
                "dl_cqi_wb_avg_idx": 0.0,
                "dl_sinr_avg": 0.0,
                "dl_ue_throughputs": {},
                "ue_cqi": {},
                "ue_cqi_sbb": {},
                "ue_sinr": {},
                "ue_rb_allocated": {},
            }

        allocation = self.scheduler._last_allocation
        cap_map = getattr(self.scheduler, '_last_ue_capacity_bits', {})
        batch = getattr(self.scheduler, "last_dl_batch", None)
        if batch is not None and batch.tti != self.scheduler._last_tti:
            batch = None

        total_throughput_bps    = 0.0
        total_capacity_bits     = batch.capacity_bits if batch is not None else 0
        total_transmitted_bits  = 0
        total_allocated_rbs     = 0

        ue_throughputs = {user.get('UE_ID'): 0 for user in users}

        ue_cqi = {}
        ue_cqi_sbb = {}
        ue_sinr = {}
        ue_rb_allocated = {}
        cqi_values = []
        sinr_values = []

        for user in users:
            ue = user.get('ue')
            ue_id = user.get('UE_ID')

            if ue is None or ue_id is None:
                continue

            if ue_id in self.scheduler.cqi_map:
                cqi_entry = self.scheduler.cqi_map[ue_id]

                cqi = cqi_entry.wb_cqi
                ue_cqi[ue_id] = cqi

                if cqi_entry.sb_cqi and len(cqi_entry.sb_cqi) > 0:
                    ue_cqi_sbb[ue_id] = cqi_entry.sb_cqi.copy()
            else:
                # Fallback
                cqi = 0

            #TODO: вынести cqi из цикла

            throughput_bps        = ue.current_dl_throughput
            ue_throughputs[ue_id] = throughput_bps
            total_throughput_bps += throughput_bps

            allocated_rbs = len(allocation.get(ue_id, []))
            ue_rb_allocated[ue_id] = allocated_rbs
            
            if batch is None and allocated_rbs > 0:
                if ue_id in cap_map:
                    total_capacity_bits += cap_map[ue_id]
                elif is_valid_cqi(cqi):
                    total_capacity_bits += self.GET_BITS_PER_RB(cqi) * allocated_rbs

            transmitted_bits        = int(ue.last_transmitted_bits)
            total_transmitted_bits += transmitted_bits
            total_allocated_rbs    += allocated_rbs

            cqi_values.append(cqi)

            if hasattr(ue, 'SINR'):
                sinr_values.append(ue.SINR)
                ue_sinr[ue_id] = ue.SINR

        # Avg bits per RB (на основе actual)
        if total_allocated_rbs > 0:
            avg_bits_per_rb = total_transmitted_bits / (total_allocated_rbs)
        else:
            avg_bits_per_rb = 0.0

        if cqi_values:
            cqi_avg = sum(cqi_values) / len(cqi_values)
        else: cqi_avg = 0

        if sinr_values:
            sinr_avg = sum(sinr_values) / len(sinr_values)
        else: sinr_avg = 0

        stats = {
            "dl_capacity_bits_sum_tti": total_capacity_bits,
            "dl_transmitted_bits_sum_tti": total_transmitted_bits,
            "dl_throughput_sum_kbps": round(total_throughput_bps/1000, 2),
            "dl_bits_per_rb_avg": round(avg_bits_per_rb, 2),
            "dl_cqi_wb_avg_idx": round(cqi_avg, 2),
            "dl_sinr_avg": round(sinr_avg, 2),
            "dl_ue_throughputs": ue_throughputs,
            "ue_cqi": ue_cqi,
            "ue_cqi_sbb": ue_cqi_sbb,
            "ue_sinr": ue_sinr,
            "ue_rb_allocated": ue_rb_allocated,}

        return stats

