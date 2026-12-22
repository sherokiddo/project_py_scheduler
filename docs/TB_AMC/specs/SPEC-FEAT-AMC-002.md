# Спецификация модуля AMC

> Ответственный: Влад.
> Состояние: AMC выделен, табличный TBS используется при обработке буферов по варианту Б.
> Обновлено: 2026-12-13.
> Идентификатор документа: `SPEC-FEAT-AMC-002` (в ранних материалах — `FEAT-AMC-004`).

## Модуль адаптивной модуляции и кодирования

[AMC.py](../../../PyScheduler/AMC.py) предоставляет политику выбора MCS и расчёты ёмкости. До ранжирования Scheduler вызывает `select_mcs()` для каждого UE активного окна. Для оценки ресурсов и распределения PRB сохраняется `GET_BITS_PER_RB()`. После PDSCH обработчик вызывает `get_tbs_bits()` по зафиксированному MCS и числу назначенных PRB, затем переводит размер блока в байтовый бюджет.

AMC определяет MCS и TBS. Scheduler определяет назначение, а выбор LC и извлечение данных описаны в [спецификации TB](SPEC-FEAT-TB-002.md). Публичные вызовы, импорт класса из SCHEDULER и формат статистики сохраняются.

## 1. Термины и единицы

| Обозначение | Смысл в проекте |
|---|---|
| CQI | Входная оценка качества канала; WB относится к пользователю в целом, SB — к поддиапазонам |
| MCS | Целочисленный индекс схемы модуляции и кодирования; поддерживаемый диапазон для TBS — 0–28 |
| Qm, code rate | Порядок модуляции и кодовая скорость для формульной оценки; пара этих значений не является индексом MCS |
| PRB | Частотный ресурсный блок; аргумент `rb` табличного расчёта — количество PRB, не индекс и не число RBG |
| RBG | Группа PRB, которой оперирует алгоритм распределения ресурсов |
| TTI | Шаг планирования; существующий пайплайн использует 1 мс |
| TBS | Номинальный размер транспортного блока в битах |
| Payload | Фактический объём извлечённых данных; не обязан заполнять весь TBS |

`GET_BITS_PER_RB()` возвращает оценку бит на один частотный PRB за TTI с учётом двух слотов формулы. Табличный TBS также относится ко всему назначению. Дополнительно умножать эти результаты на число слотов не нужно. При передаче бюджета BufferManager биты переводятся в целые байты; сам AMC очередями не управляет.

## 2. Состав модуля и зависимости

| Компонент | Назначение |
|---|---|
| `SPECTRAL_EFFICIENCY_FOR_CQI` | Эффективность для CQI 0–15. Используется стандартной политикой выбора MCS при формировании TB и совместимым вызовом `get_mcs_from_cqi()` |
| `SPECTRAL_EFFICIENCY_FOR_MCS` | Значения эффективности для MCS; выбор ограничен индексами 0–28 |
| `legacy_mcs_selection(cqi)` | Выбор MCS по двум таблицам эффективности |
| `AmcConfig` | Конфигурация числа управляющих OFDM-символов |
| `McsSelectionInput` | Снимок входных значений для политики MCS |
| `McsSelectionPolicy` | `typing.Protocol` с методом `select_mcs(context)` |
| `LegacyWbMcsPolicy` | Стандартная политика только по WB-CQI |
| `AdaptiveModulationAndCoding` | Совместимый фасад вычислений и legacy-статистики |
| `get_tbs_bits(mcs, rb)` | Проверка аргументов и табличный расчёт размера TB |

Прямые зависимости `AMC.py`: `dataclasses`, `typing`, `GLOBALS.py`. Прямого импорта SCHEDULER в AMC нет, но переданный объект Scheduler используется в legacy-формуле и `get_stats()`. Отсутствие циклического импорта не означает полной независимости от состояния планировщика.

### Конфигурация AmcConfig

```python
@dataclass(frozen=True)
class AmcConfig:
    control_symbols: int = 2
```

`AmcConfig` принимает целые числа Python и NumPy в диапазоне 1–4, включая границы. `True`, `2.0` и `14` вызывают `ValueError` при создании конфигурации, даже без Scheduler. Передача объекта другого типа в `AdaptiveModulationAndCoding(config=...)` вызывает `TypeError`.

`GET_BITS_PER_RB()` берёт число управляющих символов из явного `config`, иначе читает текущий `scheduler.pdcch_manager.pcfich`. Для автономного AMC без конфигурации используется 2. Табличный TBS от этого параметра не зависит.

`PDCCHManager` проверяет диапазон для полосы: 2–4 символа при 1,4 МГц и 1–3 при остальных поддерживаемых полосах. Setter AMC сейчас не сравнивает явный config ни с этим диапазоном, ни со значением активного PDCCH. Например, при 10 МГц и активном PDCCH с двумя символами явный config с тремя символами меняет формульную оценку CQI 10 с 530 до 483 бит/PRB. Четыре символа дают 436 бит/PRB, хотя PDCCH такую конфигурацию при 10 МГц отклоняет. Проверка равенства при установке — отдельное изменение контракта.

### Вход политики McsSelectionInput

После обновления CQI и формирования активного окна Scheduler вызывает `select_mcs()` один раз для каждого UE окна. В этот момент доступны WB-CQI и SB-CQI. Поля `allocated_prbs` и `prb_to_subband` пусты. Ранжирование получает индекс через `user["mcs"]` в рабочей копии данных UE. Выбранные значения сохраняются только до следующего TTI.

| Поле | Тип | Смысл |
|---|---|---|
| `wb_cqi` | `int` | Широкополосный CQI |
| `sb_cqi` | `tuple[int, ...]`, по умолчанию `()` | Значения CQI поддиапазонов |
| `allocated_prbs` | `tuple[int, ...]`, по умолчанию `()` | Частотные индексы назначенных PRB |
| `prb_to_subband` | `tuple[tuple[int, int], ...]`, по умолчанию `()` | Пары «индекс PRB → индекс поддиапазона» |

Это `frozen` dataclass. По контракту в него передаются числовые значения и tuple, а не живые объекты UE или карты Scheduler. Аннотации типов сами по себе не проверяют входные коллекции и не преобразуют list в tuple. Стандартная политика использует только `wb_cqi`; остальные поля подготовлены для расширения.

## 3. Публичные интерфейсы

```text
AdaptiveModulationAndCoding(
    scheduler=None,
    *,
    config: AmcConfig | None = None,
    mcs_policy: McsSelectionPolicy | None = None,
)
```

| Интерфейс | Результат | Статус и особенности |
|---|---|---|
| `get_mcs_from_cqi(cqi)` | Индекс MCS | Старый интерфейс; всегда делегирует `legacy_mcs_selection`, независимо от подставленной новой политики |
| `select_mcs(context)` | Индекс MCS 0–28 | Вызывает `mcs_policy.select_mcs`; проверяет, что результат является целым числом Python или NumPy и находится в диапазоне; иначе `ValueError` |
| `select_mcs_and_tbs(context)` | Пара (индекс MCS, TBS в битах) | Требует WB-CQI 1–15 и непустое назначение в пределах таблицы. Сохранён для автономных вызовов |
| `GET_BITS_PER_RB(cqi, n_ports=1)` | Целое число бит | Прежняя формульная оценка; используется рабочим пайплайном Scheduler |
| `get_stats()` | Словарь метрик или `None` | Сохранённый legacy-интерфейс статистики, читает состояние переданного Scheduler |
| `get_tbs_bits(mcs, rb)` | Целое число бит | Функция уровня модуля AMC, а не метод экземпляра; используется TransportBlock |

`mcs_policy=None` означает `LegacyWbMcsPolicy()`. Пользовательская политика реализует тот же метод; наследование от Protocol не обязательно. Текущий `select_mcs()` проверяет результат политики, но не заменяет её собственную проверку входного контекста.

### Сохранение legacy-интерфейсов

Сохраняются позиционный аргумент `scheduler`, вызовы `GET_BITS_PER_RB()`, `get_mcs_from_cqi()`, `get_stats()` и импорт `AdaptiveModulationAndCoding` через `SCHEDULER.py`. Новые `config` и `mcs_policy` передаются только по имени, поэтому не меняют смысл старого позиционного вызова.

Удаление `scheduler.amc.get_stats()` или старого конструктора не входит в план этого документа. При будущем отделении статистики прежний путь должен оставаться доступным через согласованный совместимый фасад/адаптер. Сохранять legacy-интерфейс и отделять внутреннюю реализацию — совместимые задачи.

## 4. Выбор MCS

`legacy_mcs_selection()` читает эффективность входного CQI и выбирает наибольший MCS из диапазона 0–28, эффективность которого не превышает входную. Поиск начинается с MCS=0. Для CQI=0 поэтому возвращается MCS=0, хотя это не разрешение на новую передачу: нулевой WB-CQI фильтруется в Scheduler и пропускается при формировании плана TB.

Это существующее правило проекта. Оно не объявляется универсальным правилом CQI→MCS или физически откалиброванной адаптацией по целевой вероятности ошибки.

| CQI | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Legacy MCS | 0 | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 |

`LegacyWbMcsPolicy.select_mcs()` использует это же правило. Передача SB-CQI в контекст не включает SB-политику автоматически. Для отдельной SB-aware политики предстоит определить агрегацию по назначенным PRB, соответствие PRB поддиапазонам и поведение при отсутствующих/устаревших отчётах.

Для CQI, MCS, числа PRB и управляющих символов допускаются целые числа Python и NumPy. Логические и дробные типы отклоняются. При прямом вызове `legacy_mcs_selection()` недопустимый тип CQI теперь вызывает `ValueError`. Сопоставление CQI 0 с MCS 0 сохранено.

## 5. Формульная оценка вместимости

`GET_BITS_PER_RB()` использует словарь `CQI_TO_MCS`, в котором по CQI выбираются **Qm и code rate**, а не индекс MCS. Этот словарь и таблицы эффективности раздела 4 выполняют разные задачи.

Расчёт повторяет текущую реализацию:

```text
rs_per_slot = n_ports × 4
re_slot0 = (7 − control_symbols) × 12 − rs_per_slot
re_slot1 = 7 × 12 − rs_per_slot
bits_per_rb = int((re_slot0 + re_slot1) × Qm × code_rate)
```

Формула учитывает принятую в модели управляющую область и вычет CRS в зависимости от числа портов. Она использует 7 OFDM-символов на слот; настройка CP не реализована. Это приблизительная вместимость, а не lookup TBS.

CQI проверяется через `is_valid_cqi()`: допустимо целое значение от 1 до 15, за исключением `bool`. Метод не валидирует `n_ports`. Явный `control_symbols` уже проверен при создании `AmcConfig`.

Контрольные значения при `n_ports=1`: CQI=10 и `control_symbols=1/2/3` дают соответственно `577/530/483` бита на PRB за TTI. При `control_symbols=2` значения для CQI=1/10/15 — `41/530/798` бит.

## 6. Табличный TBS и транспортный блок

`get_tbs_bits(mcs, rb)` выполняет отдельную цепочку:

```text
MCS → GLOBALS.mcs_to_itbs[mcs] → I_TBS
TBS = GLOBALS.TBS_TABLE[I_TBS][rb − 1]
```

| Аргумент | Проверка |
|---|---|
| `mcs` | Целое число Python или NumPy, диапазон 0–28 |
| `rb` | Целое число Python или NumPy, диапазон 1–длина выбранной строки; в текущей таблице до 110 |
| Неверный тип или диапазон | `ValueError`, включая `bool` и `float` |

Функция возвращает биты и не зависит от `AmcConfig`, числа портов или Scheduler. Она не проверяет доступную полосу конкретной станции: ограничение назначения ресурсами станции остаётся у планировщика. При 0 PRB ёмкость назначения считается нулевой снаружи, без вызова таблицы с `rb=0`.

Таблица в GLOBALS содержит 39 строк по 110 значений; текущая mapping MCS 0–28 обращается к I_TBS 0–26. В коде явно принято проектное значение `TBS_TABLE[6][0]=88`;  ошибочное значение 328 из документации 3GPP не применяется. Полная проверка таблицы по первоисточнику не заменяется проверкой размерности.

TBS всего назначения нельзя получать суммированием независимых TBS отдельных RBG или умножением TBS одного PRB на количество PRB. Например, для MCS=0 значения при 1/2/3 PRB — `16/32/56` бит. Для будущей оценки прироста при фиксированном MCS используется разность TBS нового и прежнего общего назначения, с внешним определением ёмкости нулевого назначения.

### Связь с TransportBlock

`DlBufferProcessor` вызывает `get_tbs_bits(mcs, len(prbs))` и создаёт `TbPlan` на итоговые PRB. После извлечения полезной нагрузки `TbPlan.build()` создаёт `TransportBlock`. Конструктор вычисляет `tbs` через ту же функцию таблицы, а `build()` сверяет результат с планом. Повторного выбора MCS при этом нет. Правила снимка сегментов и совместимость конструктора описаны в [спецификации TB](SPEC-FEAT-TB-002.md).

## 7. Работа с планировщиком

| Этап | Контракт | Потребитель |
|---|---|---|
| Выбор MCS для активного окна | `select_mcs(context)` | Scheduler |
| Оценка PDSCH и распределение ресурсов | `AmcView.bits_per_rb()` делегирует `GET_BITS_PER_RB()` | Prefilter и allocator |
| Подготовка к извлечению | `get_tbs_bits(mcs, len(prbs))` | DlBufferProcessor |
| Сбор метрик | `scheduler.amc.get_stats()` | StatsManager |

При `scheduler.amc = value` экземпляр `AdaptiveModulationAndCoding`, созданный без Scheduler, привязывается к текущему планировщику. Если он уже привязан к другому Scheduler, setter выбрасывает `ValueError` до замены. Setter создаёт один `LegacyAmcView` и присваивает его `_amc_view` и `amc_view`. Ссылка `DlBufferProcessor.amc` также обновляется. Тестовые подмены должны предоставлять методы, которые вызывают используемые ими пути.

FD-алгоритмы могут использовать SB-CQI при назначении RBG. Стандартная политика TB выбирает один MCS по WB-CQI для всех назначенных PRB. Формульная оценка может выделить больше или меньше PRB, чем требовалось бы при использовании TBS в самом allocator. Численные результаты payload и последующих PF-решений могут измениться после включения табличного бюджета извлечения.

## 8. Legacy статистика

`get_stats()` остаётся методом AMC. Он читает у переданного Scheduler `_last_users`, `_last_allocation`, `cqi_map`, а у UE — `current_dl_throughput`, `last_transmitted_bits` и при наличии `SINR`. Выделенные PRB берутся из последнего allocation. Ёмкость берётся из суммы TBS планов `last_dl_batch`, если TTI совпадает с `_last_tti`. При отсутствии актуального batch используется `_last_ue_capacity_bits`, затем оценка по WB-CQI. В batch учитываются планы с нулевым payload.

До успешного возврата результата `schedule()` начатый TTI не имеет готового снимка. Если обработка прервана, `get_stats()` возвращает `None`. В `STATS_MANAGER.py` коллектор `LegacyAmcCollector` пропускает агрегаты и детализацию AMC. Успешный пустой TTI даёт ноль переданных бит. Отклонённый повтор TTI сохраняет предыдущий снимок.

| Ключ | Смысл и единицы |
|---|---|
| `dl_capacity_bits_sum_tti` | Суммарная ёмкость назначений за TTI, биты |
| `dl_transmitted_bits_sum_tti` | Сумма учтённых `int(ue.last_transmitted_bits)`, биты; не подтверждённая ACK доставка |
| `dl_throughput_sum_kbps` | Сумма текущих скоростей UE / 1000, округление до 2 знаков |
| `dl_bits_per_rb_avg` | Учтённые переданные биты / число выделенных PRB, до 2 знаков; при 0 PRB — 0 |
| `dl_cqi_wb_avg_idx` | Средний WB-CQI обработанных UE, до 2 знаков |
| `dl_sinr_avg` | Средний SINR UE, у которых есть это поле, до 2 знаков |
| `dl_ue_throughputs` | UE ID → текущий throughput в бит/с |
| `ue_cqi` | UE ID → WB-CQI из имеющихся записей CQI map |
| `ue_cqi_sbb` | UE ID → копия непустого SB-отчёта |
| `ue_sinr` | UE ID → SINR при наличии поля |
| `ue_rb_allocated` | UE ID → число выделенных PRB |

Без Scheduler и до первого начатого TTI действуют нулевые агрегаты и пустые карты. UE с идентификатором 0 учитывается. При отсутствии записи CQI ноль участвует в среднем, отдельная запись в `ue_cqi` не добавляется.

Для отделения статистики потребуется согласовать источник снимка для StatsManager, сохранив вызов `scheduler.amc.get_stats()`.

## 9. Примеры использования

Примеры выполняются из каталога `PyScheduler` либо при добавлении его в путь импорта.

### Расчёт без Scheduler

```python
from AMC import AdaptiveModulationAndCoding, AmcConfig, McsSelectionInput

amc = AdaptiveModulationAndCoding(config=AmcConfig(control_symbols=2))
context = McsSelectionInput(wb_cqi=10, allocated_prbs=tuple(range(10)))
mcs, tbs_bits = amc.select_mcs_and_tbs(context)
estimated_bits_per_rb = amc.GET_BITS_PER_RB(10)

# mcs = 18; tbs_bits = 3240 (405 байт); estimated_bits_per_rb = 530.
# Формульные 530 × 10 и табличные 3240 — разные оценки.
```

### Создание транспортного блока

```python
from TRANSPORT_BLOCK import TransportBlock

tb = TransportBlock(ue_id=1, mcs=18, rb=10)
assert tb.tbs == 3240
assert tb.buffer == []
# TBS рассчитан автоматически; извлечения из очередей не произошло.
```

### Старый способ вызова

```python
from SCHEDULER import AdaptiveModulationAndCoding

# scheduler — уже существующий экземпляр планировщика.
amc = AdaptiveModulationAndCoding(scheduler)
capacity = amc.GET_BITS_PER_RB(10)
# После завершённого шага и заполнения caches Scheduler:
stats = amc.get_stats()
```

### Подстановка собственной политики

```python
class FixedMcsPolicy:
    def select_mcs(self, context):
        return 10

custom = AdaptiveModulationAndCoding(mcs_policy=FixedMcsPolicy())
assert custom.select_mcs(McsSelectionInput(wb_cqi=15)) == 10
assert custom.get_mcs_from_cqi(15) == 28  # старый метод сохраняет свою политику
```

Фиксированная политика демонстрирует интерфейс расширения, а не готовый алгоритм адаптации к каналу.

## 10. Схема текущих зависимостей

```mermaid
classDiagram
    class Scheduler {
        +amc
        +amc_view
        +_amc_view
    }
    class LegacyAmcView {
        +bits_per_rb(cqi, n_ports)
    }
    class AdaptiveModulationAndCoding {
        +get_mcs_from_cqi(cqi)
        +select_mcs(context)
        +select_mcs_and_tbs(context)
        +GET_BITS_PER_RB(cqi, n_ports)
        +get_stats()
    }
    class McsSelectionPolicy {
        <<Protocol>>
        +select_mcs(context)
    }
    class LegacyWbMcsPolicy
    class AmcConfig
    class McsSelectionInput
    class GlobalTables
    class TransportBlock
    class DlBufferProcessor
    class AmcTbsFunction {
        +get_tbs_bits(mcs, rb)
    }
    class SimulationManager

    Scheduler --> AdaptiveModulationAndCoding : создаёт
    Scheduler --> DlBufferProcessor : вызывает после PDSCH
    Scheduler --> AdaptiveModulationAndCoding : выбирает MCS до ранжирования
    DlBufferProcessor --> AmcTbsFunction : рассчитывает TBS
    DlBufferProcessor --> TransportBlock : формирует через TbPlan
    Scheduler --> LegacyAmcView : использует
    LegacyAmcView --> AdaptiveModulationAndCoding : делегирует
    AdaptiveModulationAndCoding --> Scheduler : legacy config и stats
    AdaptiveModulationAndCoding --> AmcConfig : необязательная конфигурация
    AdaptiveModulationAndCoding --> McsSelectionPolicy : выбирает MCS
    LegacyWbMcsPolicy ..|> McsSelectionPolicy
    McsSelectionPolicy --> McsSelectionInput : получает значения
    TransportBlock --> AmcTbsFunction : рассчитывает tbs при создании
    AmcTbsFunction --> GlobalTables : lookup
    SimulationManager --> AdaptiveModulationAndCoding : get_stats
```

`AmcTbsFunction` на схеме обозначает функцию `AMC.get_tbs_bits`, а не отдельный реализованный класс. Обратная связь AMC→Scheduler показана намеренно: в текущем legacy-пути она сохранена.

## 11. Проверки и дальнейшие изменения

| Проверка | Контрольное значение или условие |
|---|---|
| CQI → MCS | CQI 0/1/10/15 дают MCS 0/0/18/28 |
| Формула | При двух управляющих символах и одном порте CQI 1/10/15 дают 41/530/798 бит на PRB |
| Конфигурация AMC | `1` и `4` принимаются. `14`, `True` и дробный тип отклоняются при создании |
| Подстановка AMC | Оба view и обработчик используют подставленный экземпляр. После передачи ненулевой payload виден в статистике и CSV |
| TBS | MCS 0 и 1/2/3 PRB дают 16/32/56 бит. MCS 18 и 10 PRB дают 3240 бит |
| Неверные аргументы TBS | Выход MCS или числа PRB за диапазон, `bool` и `float` вызывают `ValueError` |
| Смена политики | `select_mcs_and_tbs()` использует установленную политику. `get_mcs_from_cqi()` сохраняет прежний выбор |
| Учёт передачи | Capacity идёт из планов, transmitted из UE, формат CSV сохраняется |

Согласование явной конфигурации AMC с PDCCH, оценка TBS в prefilter и allocator, SB-aware выбор MCS и отделение статистики остаются отдельными задачами. Владелец Scheduler определяет правила оценки и совместимую процедуру подстановки AMC. Владелец AMC задаёт политику MCS и табличный контракт. Владелец статистики сверяет CSV после изменения источника метрик.
