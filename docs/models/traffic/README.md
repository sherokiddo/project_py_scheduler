# TRAFFIC_MODEL

## 1. Назначение

Модуль `PyScheduler/TRAFFIC_MODEL.py` генерирует пакеты и ведёт статистику трафика. `TrafficModelFactory` поддерживает Poisson, OnOff, MMPP, Periodic и ConstBitrate.

## 2. Входы и результаты

`generate_packets(ue_id, current_time, update_interval)` получает идентификатор UE, конец окна и длительность окна в миллисекундах. Возвращаются объекты `Packet` с размерами в байтах. Случайные времена создания могут быть дробными. `SimpleGenerator` хранит одну модель на UE. `PacketManager` поддерживает несколько bearer и выставляет QoS для пакетов.

## 3. RNG

Фабрика передаёт `rng` и `rng_scope` в стохастические модели. Готовый `RandomProvider` используется с его текущим состоянием. При `rng=None` модель при первом запросе RNG создаёт `StreamAllocator(seed=GLOBALS.SEED)`, если seed задан, или `StreamAllocator()` с параметрами по умолчанию.

При работе с аллокатором провайдеры выделяются по UE и назначению и сохраняются между вызовами. Poisson использует `INTERVAL` и `SIZE`, а OnOff и MMPP используют `STATE` и `PACKET`. Periodic и ConstBitrate работают без RNG. `SimpleGenerator` и `PacketManager` добавляют к `rng_scope` номер создания модели, а `PacketManager` также добавляет QCI.

## 4. Как проверить работу

Тесты Traffic из `test_models_rng.py` запускаются из корня проекта.

```bash
PYTHONPATH=PyScheduler python3 -m unittest discover \
  -s PyScheduler/tests/mobility_module_tests -p test_models_rng.py \
  -k Traffic -v
```

Минимальный пример с RNG 2.0.2 запускается из каталога `PyScheduler`.

```python
from RNG import StreamAllocator
from TRAFFIC_MODEL import PacketManager

manager = PacketManager()
manager.set_model(ue_id=1, model_type="Poisson", qci=9, packet_rate=100,
                  rng=StreamAllocator(seed=42))
packets = manager.generate_packets(ue_id=1, current_time=100, update_interval=100)
assert all(packet.ue_id == 1 and 0 <= packet.creation_time <= 100 for packet in packets)
print(len(packets), manager.get_statistics()["total_bytes"])
```

## 5. Основные компоненты

| Класс | Для чего нужен |
|---|---|
| [`QCI`](#qci) | Класс обслуживания с таблицами допустимой задержки и приоритета. |
| [`Packet`](#packet) | Объект сетевого пакета: размер, UE, время создания, QCI, срок жизни и bearer. |
| [`ITrafficModel`](#itrafficmodel) | Базовый контракт для статистических генераторов пакетов. |
| [`PoissonModel`](#poissonmodel) | Независимые поступления пакетов с экспоненциальными интервалами. |
| [`OnOffModel`](#onoffmodel) | Поток с чередованием активности (ON) и молчания (OFF) для каждого UE. |
| [`MMPPModel`](#mmppmodel) | Пуассоновская генерация с интенсивностью, зависящей от состояния марковской цепи. |
| [`PeriodicModel`](#periodicmodel) | Пакеты с фиксированным интервалом. |
| [`ConstBitrateModel`](#constbitratemodel) | Пакеты для заданного битрейта. |
| [`TrafficModelFactory`](#trafficmodelfactory) | Фабрика выбора модели трафика. |
| [`ITrafficGeneratorInterface`](#itrafficgeneratorinterface) | Общий интерфейс управления генерацией трафика для UE. |
| [`SimpleGenerator`](#simplegenerator) | Облегчённый генератор: одна статистическая модель на UE, без нескольких bearer. |
| [`BearerInfo`](#bearerinfo) | Структура для выдачи свойств одного bearer. |
| [`Bearer`](#bearer) | Один логический поток трафика с моделью генерации и классом QoS. |
| [`UeBearersInfo`](#uebearersinfo) | Структура для выдачи сводки bearer одного UE. |
| [`UeTrafficProfile`](#uetrafficprofile) | Набор bearer конкретного UE, генерация и управление каждым потоком. |
| [`TrafficStatistics`](#trafficstatistics) | Счётчики пакетов и байтов по UE, QCI, bearer и всей симуляции. |
| [`PacketManager`](#packetmanager) | Основной фасад генерации трафика с профилями UE и накоплением статистики. |

### 5.1. Классы, методы, аргументы и результаты

#### QCI

Класс обслуживания с таблицами допустимой задержки и приоритета.

##### `get_delay_budget()`

`get_delay_budget(self) -> int`

**Роль:** Вспомогательная операция.

**Как работает:** По значению QCI выбирает максимальную задержку пакета из словаря профилей.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Бюджет задержки в миллисекундах (`int`).

##### `get_priority()`

`get_priority(self) -> int`

**Роль:** Вспомогательная операция.

**Как работает:** По значению QCI выбирает приоритет обслуживания из таблицы.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Приоритет (`int`): меньшее число означает более высокий приоритет.

#### Packet

Объект сетевого пакета: размер, UE, время создания, QCI, срок жизни и bearer.

##### `__post_init__()`

`__post_init__(self)`

**Роль:** Внутренний метод.

**Как работает:** Сохраняет явно заданный абсолютный `deadline`. При `deadline=None` рассчитывает срок отправки как `creation_time + ttl_ms`.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `None`.

##### `age()`

`age(self, current_time: int) -> int`

**Роль:** Вспомогательная операция.

**Как работает:** Вычитает время создания пакета из переданного текущего времени.

**Принимает:** `current_time` — Текущее время, мс (int).

**Возвращает:** Возраст пакета в миллисекундах.

##### `split_packet()`

`split_packet(self, fragment_size: int) -> 'Packet'`

**Роль:** Вспомогательная операция.

**Как работает:** Проверяет допустимость длины фрагмента, уменьшает размер исходного пакета и создаёт отдельный `Packet` с тем же абсолютным `deadline`.

**Принимает:** `fragment_size` — Размер отделяемого фрагмента, байт (int).

**Возвращает:** Новый объект `Packet` размером `fragment_size`; размер исходного уменьшается.

##### `to_dict()`

`to_dict(self) -> Dict`

**Роль:** Совместимость / упрощённый интерфейс.

**Как работает:** Копирует основные поля пакета в обычный словарь для старого интерфейса.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `dict` с размером, идентификаторами, временем создания, `ttl_ms`, `deadline`, приоритетом, QCI и признаком фрагмента.

##### `from_dict()`

`from_dict(data: Dict, ue_id: int) -> 'Packet'`

**Роль:** Совместимость / упрощённый интерфейс.

**Как работает:** Создаёт пакет с переданным `ue_id` и восстанавливает `deadline` из словаря. Если поле отсутствует или равно `None`, дедлайн рассчитывается по TTL.

**Принимает:** `data` — Словарь полей пакета (Dict); `ue_id` — Идентификатор UE (int).

**Возвращает:** Объект `Packet`.

#### ITrafficModel

Базовый контракт для статистических генераторов пакетов.

##### `__init__()`

`__init__(self, min_packet_size: int=150, max_packet_size: int=1500)`

**Роль:** Инициализация.

**Как работает:** Проверяет порядок границ размера пакета. При равных границах Poisson, OnOff и MMPP используют фиксированный размер. При разных границах размер выбирается из целых значений в `[min_packet_size, max_packet_size)`.

**Принимает:** `min_packet_size` — Минимальный размер пакета, байт (int); по умолчанию `150`; `max_packet_size` — Максимальный размер пакета, байт (int); по умолчанию `1500`.

**Возвращает:** `None`; подготавливает параметры генерации.

##### `generate_traffic()`

`generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

**Роль:** Интерфейсный метод.

**Как работает:** Определяет обязательный метод для всех статистических моделей; конкретный расчёт находится в наследниках.

**Принимает:**

- `ue_id` — Идентификатор UE (int).
- `current_time` — Текущее время, мс (int).
- `update_interval` — Длительность интервала генерации трафика, мс (int).

**Возвращает:** Список `Packet` из реализации модели.

##### `get_model_name()`

`get_model_name(self) -> str`

**Роль:** Интерфейсный метод.

**Как работает:** Определяет обязательный метод выдачи имени конкретной модели.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Строка с именем модели из реализации.

##### `get_model_info()`

`get_model_info(self) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Собирает имя модели и границы размера пакета.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Словарь `name`, `min_packet_size`, `max_packet_size`.

#### PoissonModel

Пуассоновские поступления пакетов с экспоненциальными интервалами.

##### `__init__()`

`__init__(self, packet_rate: float, min_packet_size: int=150, max_packet_size: int=1500, rng_scope: str='', rng: Optional[RandomProvider | StreamAllocator]=None)`

##### `generate_traffic()`

`generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

Генерирует `Packet` в окне до `current_time` включительно. Среднее экспоненциального интервала равно `1000 / packet_rate` мс. Размер выбирается по правилам `ITrafficModel`. При нулевой интенсивности или неположительном шаге возвращает пустой список.

##### `get_model_name()`

`get_model_name(self) -> str`

**Роль:** Вспомогательная операция.

**Как работает:** Возвращает фиксированное название используемой статистической модели.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `"Poisson"`.

##### `get_model_info()`

`get_model_info(self) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Дополняет общие сведения величиной `packet_rate`.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Словарь параметров модели.

#### OnOffModel

Поток с чередованием активности (ON) и молчания (OFF) для каждого UE.

##### `__init__()`

`__init__(self, duration_on: float, duration_off: float, packet_rate: float, min_packet_size: int=150, max_packet_size: int=1500, rng_scope: str='', rng: Optional[RandomProvider | StreamAllocator]=None)`

Средние длительности фаз `duration_on` и `duration_off` задаются в секундах. Конструктор принимает конечные положительные значения.

##### `generate_traffic()`

`generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

Продвигает фазы UE в пределах окна. В ON-фазе при положительной интенсивности использует экспоненциальные интервалы со средним `1000 / packet_rate` мс. Размер выбирается по правилам `ITrafficModel`. При `packet_rate=0` фазы продолжают переключаться, список пакетов остаётся пустым.

##### `_rng_for_ue()`

`_rng_for_ue(self, ue_id: int, purpose: str) -> RandomProvider`

Возвращает готовый провайдер или получает провайдер аллокатора для UE и назначения. `STATE` обслуживает выбор начальной фазы и длительности фаз. `PACKET` обслуживает интервалы и размеры пакетов.

##### `_initialize_state()`

`_initialize_state(self, ue_id: int, current_time: int, update_interval: int)`

Выбирает начальную фазу и её экспоненциальную длительность. Хранит конец фазы в миллисекундах симуляции.

##### `_switch_to_off()`

`_switch_to_off(self, ue_id: int)`

Переключение в OFF состояние

##### `_switch_to_on()`

`_switch_to_on(self, ue_id: int)`

Переключение в ON состояние

##### `clear_state()`

`clear_state(self, ue_id: int)`

**Роль:** Вспомогательная операция.

**Как работает:** Удаляет историю фаз конкретного UE из внутреннего словаря.

**Принимает:** `ue_id` — Идентификатор UE (int).

**Возвращает:** `None`; освобождает состояние UE.

##### `get_model_name()`

`get_model_name(self) -> str`

**Роль:** Вспомогательная операция.

**Как работает:** Возвращает имя реализации.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `"OnOff"`.

##### `get_model_info()`

`get_model_info(self) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Выдаёт длительности фаз, интенсивность и число UE с сохранённым состоянием.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Словарь параметров и `active_devices`.

#### MMPPModel

Пуассоновская генерация с интенсивностью, зависящей от состояния марковской цепи.

##### `__init__()`

`__init__(self, packet_rates: List[float], transition_matrix: Optional[np.ndarray]=None, min_packet_size: int=150, max_packet_size: int=1500, rng_scope: str='', rng: Optional[RandomProvider | StreamAllocator]=None)`

Сохраняет интенсивности пакетов, матрицу интенсивностей переходов и параметры RNG. Размерность матрицы должна соответствовать числу состояний. При `transition_matrix=None` конструктор подставляет матрицу по умолчанию для одного или трёх состояний.

##### `_rng_for_ue()`

`_rng_for_ue(self, ue_id: int, purpose: str) -> RandomProvider`

При первом обращении выбирает источник RNG и получает провайдер по UE и назначению `STATE` или `PACKET`.

##### `_get_next_state()`

`_get_next_state(self, current_state: int, ue_id: int=0) -> Tuple[int, float]`

Нормирует строку матрицы на сумму интенсивностей для выбора следующего состояния и возвращает задержку в миллисекундах. При нулевой сумме строка задаёт поглощающее состояние.

##### `generate_traffic()`

`generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

Генерирует пакеты в сегментах между переходами. Для состояния используется провайдер `STATE`, для интервалов и размеров пакетов — `PACKET`. Возвращает список объектов `Packet`.

##### `clear_state()`

`clear_state(self, ue_id: int)`

**Роль:** Вспомогательная операция.

**Как работает:** Удаляет состояние марковской цепи для выбранного UE.

**Принимает:** `ue_id` — Идентификатор UE (int).

**Возвращает:** `None`; запись UE удаляется.

##### `get_model_name()`

`get_model_name(self) -> str`

**Роль:** Вспомогательная операция.

**Как работает:** Возвращает имя статистической модели.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `"MMPP"`.

##### `get_model_info()`

`get_model_info(self) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Добавляет список интенсивностей, число состояний, матрицу переходов и число активных UE.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Словарь с параметрами MMPP.

#### PeriodicModel

Генерирует пакеты фиксированного размера с заданным интервалом в миллисекундах.

##### `__init__()`

`__init__(self, packet_interval: int=1, packet_size: int=1500)`

Инициализация переодической модели генерации трафика.

##### `generate_traffic()`

`generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

Генерация трафика для конкретного устройства за указанный интервал времени.

##### `clear_state()`

`clear_state(self, ue_id: int)`

Очистка состояния модели для указанного UE.

##### `get_model_name()`

`get_model_name(self) -> str`

Получение названия модели трафика.

##### `get_model_info()`

`get_model_info(self) -> Dict`

Получение информации о параметрах модели.

#### ConstBitrateModel

Генерирует пакеты фиксированного размера с заданным битрейтом.

##### `__init__()`

`__init__(self, bitrate: str='1 Mbps', packet_size: int=1500)`

Инициализация модели генерации трафика с постоянным битрейтом.

##### `_parse_bitrate()`

`_parse_bitrate(self, bitrate: str) -> float`

Преобразование строки с битрейтом в значение бит/с.

##### `generate_traffic()`

`generate_traffic(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

Генерация трафика для конкретного устройства за указанный интервал времени.

##### `clear_state()`

`clear_state(self, ue_id: int)`

Очистка состояния модели для указанного UE.

##### `get_model_name()`

`get_model_name(self) -> str`

Получение названия модели трафика.

##### `get_model_info()`

`get_model_info(self) -> Dict`

Получение информации о параметрах модели.

#### TrafficModelFactory

Фабрика случайных и детерминированных моделей трафика.

##### `create_model()`

`create_model(model_type: str, rng: Optional[RandomProvider | StreamAllocator]=None, rng_scope: str='', **kwargs) -> ITrafficModel`

Создаёт модели `Poisson`, `OnOff`, `MMPP`, `Periodic`, `ConstBitrate`. Передаёт `rng` и `rng_scope` в стохастические модели. Матрицу переходов MMPP по умолчанию задаёт конструктор модели.

##### `get_available_models()`

`get_available_models() -> List[str]`

Возвращает имена Poisson, OnOff, MMPP, Periodic и ConstBitrate.

##### `create_poisson_model()`

`create_poisson_model(packet_rate: float, **kwargs) -> PoissonModel`

**Роль:** Вспомогательная операция.

**Как работает:** Оборачивает вызов конструктора `PoissonModel`.

**Принимает:** `packet_rate` — Интенсивность пакетов, пакетов/сек (float); `**kwargs` — дополнительные параметры конкретной модели.

**Возвращает:** Экземпляр `PoissonModel`.

##### `create_onoff_model()`

`create_onoff_model(duration_on: float, duration_off: float, packet_rate: float, **kwargs) -> OnOffModel`

**Роль:** Вспомогательная операция.

**Как работает:** Оборачивает вызов конструктора `OnOffModel`.

**Принимает:**

- `duration_on` — Средняя длительность фазы ON, с (float).
- `duration_off` — Средняя длительность фазы OFF, с (float).
- `packet_rate` — Интенсивность пакетов, пакетов/сек (float).
- `**kwargs` — дополнительные параметры конкретной модели.

**Возвращает:** Экземпляр `OnOffModel`.

##### `create_mmpp_model()`

`create_mmpp_model(packet_rates: List[float], transition_matrix: Optional[np.ndarray]=None, **kwargs) -> MMPPModel`

Делегирует создание основной фабрике. При `transition_matrix=None` действуют правила конструктора MMPP.

##### `create_periodic_model()`

`create_periodic_model(packet_interval: int, packet_size: int) -> PeriodicModel`

Удобный метод для создания Periodic модели

##### `create_const_bitrate_model()`

`create_const_bitrate_model(bitrate: str, packet_size: int) -> ConstBitrateModel`

Удобный метод для создания ConstBitrate модели

#### ITrafficGeneratorInterface

Общий интерфейс управления генерацией трафика для UE.

##### `generate_packets()`

`generate_packets(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

**Роль:** Интерфейсный метод.

**Как работает:** Задаёт метод выдачи пакетов UE через единый интерфейс генератора.

**Принимает:**

- `ue_id` — Идентификатор UE (int).
- `current_time` — Текущее время, мс (int).
- `update_interval` — Длительность интервала генерации трафика, мс (int).

**Возвращает:** Список `Packet` конкретной реализации.

##### `set_model()`

`set_model(self, ue_id: int, model_type: str, qci: Optional[QCI | int]=None, **params)`

**Роль:** Интерфейсный метод.

**Как работает:** Задаёт операцию назначения генератора трафика пользователю.

**Принимает:**

- `ue_id` — Идентификатор UE (int).
- `model_type` — Имя модели (str).
- `qci` — Класс качества обслуживания (Optional[QCI | int]); по умолчанию `None`.
- `**params` — дополнительные параметры конкретной модели.

**Возвращает:** Результат не определён контрактом; реализации изменяют настройки UE.

##### `get_statistics()`

`get_statistics(self, ue_id: Optional[int]=None) -> Dict`

**Роль:** Интерфейсный метод.

**Как работает:** Задаёт операцию получения статистики генератора.

**Принимает:** `ue_id` — Идентификатор UE (Optional[int]); по умолчанию `None`.

**Возвращает:** Словарь метрик.

##### `reset_ue()`

`reset_ue(self, ue_id: int)`

**Роль:** Интерфейсный метод.

**Как работает:** Задаёт операцию удаления контекста генератора конкретного UE.

**Принимает:** `ue_id` — Идентификатор UE (int).

**Возвращает:** Реализации изменяют внутренние словари; возвращаемое значение не задано.

#### SimpleGenerator

Облегчённый генератор: одна статистическая модель на UE, без нескольких bearer.

##### `__init__()`

`__init__(self)`

##### `generate_packets()`

`generate_packets(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

**Роль:** Совместимость / упрощённый интерфейс.

**Как работает:** Вызывает `generate_traffic` назначенной модели UE и увеличивает счётчики. Без модели возвращает пустой список.

**Принимает:**

- `ue_id` — Идентификатор UE (int).
- `current_time` — Текущее время, мс (int).
- `update_interval` — Длительность интервала генерации трафика, мс (int).

**Возвращает:** Список `Packet`.

##### `set_model()`

`set_model(self, ue_id: int, model_type: str, qci: Optional[QCI | int]=None, **params)`

Создаёт модель для UE и дополняет `rng_scope` номером создания модели в `SimpleGenerator`. При переданном QCI выводит предупреждение.

##### `get_statistics()`

`get_statistics(self, ue_id: Optional[int]=None) -> Dict`

**Роль:** Совместимость / упрощённый интерфейс.

**Как работает:** Возвращает глобальные счётчики или статистику одного UE.

**Принимает:** `ue_id` — Идентификатор UE (Optional[int]); по умолчанию `None`.

**Возвращает:** Словарь с количеством пакетов и информацией о модели.

##### `reset_ue()`

`reset_ue(self, ue_id: int)`

**Роль:** Совместимость / упрощённый интерфейс.

**Как работает:** Очищает состояние модели UE, удаляет назначение и его индивидуальный счётчик.

**Принимает:** `ue_id` — Идентификатор UE (int).

**Возвращает:** `None`; удаляет контекст UE.

#### BearerInfo

Структура для выдачи свойств одного bearer.

Это структура данных: поля описаны в объявлении `dataclass`, отдельных методов у неё нет.

#### Bearer

Один логический поток трафика с моделью генерации и классом QoS.

##### `__post_init__()`

`__post_init__(self)`

**Роль:** Внутренний метод.

**Как работает:** Преобразует числовой QCI в enum, применяет параметры GBR/MBR из профиля и отвергает неположительные ограничения скорости.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `None`; нормализует поля bearer.

##### `get_info()`

`get_info(self) -> BearerInfo`

**Роль:** Вспомогательная операция.

**Как работает:** Преобразует bearer в структуру данных без внутреннего объекта генератора.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Объект `BearerInfo`.

#### UeBearersInfo

Структура для выдачи сводки bearer одного UE.

Это структура данных: поля описаны в объявлении `dataclass`, отдельных методов у неё нет.

#### UeTrafficProfile

Набор bearer конкретного UE, генерация и управление каждым потоком.

##### `__init__()`

`__init__(self, ue_id: int)`

**Роль:** Инициализация.

**Как работает:** Создаёт пустой набор bearer UE и счётчик для их идентификаторов.

**Принимает:** `ue_id` — Идентификатор UE (int).

**Возвращает:** `None`; сохраняет `ue_id` и словарь bearer.

##### `add_bearer()`

`add_bearer(self, model: ITrafficModel, qci: QCI | int, bearer_id: Optional[int]=None) -> int`

**Роль:** Вспомогательная операция.

**Как работает:** Контролирует лимит bearer, уникальность QCI и ID, создаёт `Bearer` и добавляет в профиль.

**Принимает:**

- `model` — Экземпляр статистической модели, генерирующей пакеты этого bearer (ITrafficModel).
- `qci` — Класс качества обслуживания (QCI | int).
- `bearer_id` — Идентификатор логического потока (bearer) (Optional[int]); по умолчанию `None`.

**Возвращает:** Числовой идентификатор созданного bearer.

**Особенность:** Повторный QCI запрещён, а число bearer ограничено восемью.

##### `remove_bearer()`

`remove_bearer(self, bearer_id: int)`

**Роль:** Вспомогательная операция.

**Как работает:** Удаляет bearer по ID, предварительно очищая сохранённое состояние статистической модели этого UE.

**Принимает:** `bearer_id` — Идентификатор логического потока (bearer) (int).

**Возвращает:** `None`; указанный bearer удаляется.

##### `generate_all_traffic()`

`generate_all_traffic(self, current_time: int, update_interval: int) -> List[Packet]`

**Роль:** Вспомогательная операция.

**Как работает:** Запрашивает пакеты у каждой активной модели bearer; каждому пакету назначает bearer ID, QCI, приоритет и deadline с учётом бюджета задержки.

**Принимает:** `current_time` — Текущее время, мс (int); `update_interval` — Длительность интервала генерации трафика, мс (int).

**Возвращает:** Общий список `Packet` всех активных bearer.

##### `get_active_bearers()`

`get_active_bearers(self) -> List[Bearer]`

**Роль:** Вспомогательная операция.

**Как работает:** Отбирает bearer с флагом `enabled=True`.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Список объектов `Bearer`.

##### `set_bearer_enabled()`

`set_bearer_enabled(self, bearer_id: int, enabled: bool)`

**Роль:** Вспомогательная операция.

**Как работает:** Меняет флаг активности указанного bearer; неизвестный ID вызывает `ValueError`.

**Принимает:** `bearer_id` — Идентификатор логического потока (bearer) (int); `enabled` — Флаг активности bearer (bool).

**Возвращает:** `None`; меняет `enabled`.

##### `get_bearers_info()`

`get_bearers_info(self) -> UeBearersInfo`

**Роль:** Вспомогательная операция.

**Как работает:** Создаёт сводку профиля: число bearer, число активных и описание каждого.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Объект `UeBearersInfo`.

##### `clear_all()`

`clear_all(self)`

**Роль:** Вспомогательная операция.

**Как работает:** Последовательно вызывает удаление для всех bearer UE.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `None`; профиль становится пустым.

#### TrafficStatistics

Счётчики пакетов и байтов по UE, QCI, bearer и всей симуляции.

##### `__init__()`

`__init__(self, window_ms: int=1000)`

**Роль:** Инициализация.

**Как работает:** Создаёт словари-счётчики пакетов и байтов отдельно по UE, QCI и bearer, а также глобальные счётчики.

**Принимает:** `window_ms` — Настройка окна статистики, мс (int); по умолчанию `1000`.

**Возвращает:** `None`; создаёт накопители метрик.

##### `update()`

`update(self, packets: List[Packet])`

**Роль:** Основная операция.

**Как работает:** Для каждого пакета увеличивает глобальные и индивидуальные счётчики, запоминает первое и последнее время генерации UE.

**Принимает:** `packets` — Список сформированных пакетов (List[Packet]).

**Возвращает:** `None`; обновляет статистику.

##### `get_ue_stats()`

`get_ue_stats(self, ue_id: int) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Вычисляет число пакетов/байтов, средний размер, длительность генерации и bitrate пользователя.

**Принимает:** `ue_id` — Идентификатор UE (int).

**Возвращает:** Словарь `packets`, `bytes`, `avg_packet_size`, `bitrate_bps`, `bitrate_mbps`, `duration_ms`.

##### `get_qci_stats()`

`get_qci_stats(self, qci: int) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Выбирает накопленные счётчики конкретного QCI и средний размер пакета.

**Принимает:** `qci` — Класс качества обслуживания (int).

**Возвращает:** Словарь `qci`, `packets`, `bytes`, `avg_packet_size`.

##### `get_bearer_stats()`

`get_bearer_stats(self, ue_id: int, bearer_id: int) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Выбирает счётчики по паре `(ue_id, bearer_id)` и средний размер пакета.

**Принимает:** `ue_id` — Идентификатор UE (int); `bearer_id` — Идентификатор логического потока (bearer) (int).

**Возвращает:** Словарь `ue_id`, `bearer_id`, `packets`, `bytes`, `avg_packet_size`.

##### `get_global_stats()`

`get_global_stats(self) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Собирает общие количества пакетов, байтов, мегабитов, UE, QCI и средний размер.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Словарь глобальных метрик.

##### `get_qci_distribution()`

`get_qci_distribution(self) -> Dict[int, float]`

**Роль:** Вспомогательная операция.

**Как работает:** Делит количество байтов каждого QCI на общий объём трафика, переводит в проценты.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Словарь `{qci: процент байтов}`.

##### `reset()`

`reset(self)`

**Роль:** Вспомогательная операция.

**Как работает:** Очищает все счётчики и начальный момент времени.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `None`; обнуляет статистику.

#### PacketManager

Основной фасад генерации трафика с профилями UE и накоплением статистики.

##### `__init__()`

`__init__(self, bitrate_window_ms: int=1000)`

Инициализация advanced генератора трафика.

##### `generate_packets()`

`generate_packets(self, ue_id: int, current_time: int, update_interval: int) -> List[Packet]`

**Роль:** Основная операция.

**Как работает:** Находит профиль UE, вызывает его генерацию по bearer и передаёт пакеты в `TrafficStatistics.update`.

**Принимает:**

- `ue_id` — Идентификатор UE (int).
- `current_time` — Текущее время, мс (int).
- `update_interval` — Длительность интервала генерации трафика, мс (int).

**Возвращает:** Список `Packet`; для UE без профиля — `[]`.

##### `set_model()`

`set_model(self, ue_id: int, model_type: str, qci: Optional[QCI | int]=None, **params)`

Определяет итоговый `rng_scope`, затем один раз вызывает фабрику и добавляет созданную модель в профиль UE. Область включает исходный `rng_scope`, QCI и номер создания модели для пары UE и QCI.

##### `remove_bearer()`

`remove_bearer(self, ue_id: int, bearer_id: int)`

**Роль:** Вспомогательная операция.

**Как работает:** Находит профиль UE и передаёт удаление bearer в `UeTrafficProfile`.

**Принимает:** `ue_id` — Идентификатор UE (int); `bearer_id` — Идентификатор логического потока (bearer) (int).

**Возвращает:** `None`; отсутствующий UE или bearer вызывает `ValueError`.

##### `get_statistics()`

`get_statistics(self, ue_id: Optional[int]=None) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** Возвращает общую статистику либо сводку по переданному UE.

**Принимает:** `ue_id` — Идентификатор UE (Optional[int]); по умолчанию `None`.

**Возвращает:** Словарь метрик.

##### `get_qos_statistics()`

`get_qos_statistics(self, ue_id: int, qci: Optional[int]=None) -> Dict`

**Роль:** Вспомогательная операция.

**Как работает:** При наличии QCI возвращает сводку этого QCI; иначе совмещает статистику UE с общим распределением байтов по QCI.

**Принимает:** `ue_id` — Идентификатор UE (int); `qci` — Класс качества обслуживания (Optional[int]); по умолчанию `None`.

**Возвращает:** Словарь с QoS-метриками.

**Особенность:** Значение `ue_id` не ограничивает выборку в ветви с заданным `qci`: `get_qci_stats(qci)` агрегирует все UE. `qci_distribution` при `qci=None` также глобальное.

##### `reset_ue()`

`reset_ue(self, ue_id: int)`

**Роль:** Вспомогательная операция.

**Как работает:** Очищает все bearer профиля UE и удаляет сам профиль.

**Принимает:** `ue_id` — Идентификатор UE (int).

**Возвращает:** `None`; назначенные генераторы UE удаляются.

**Особенность:** Удаляются профили и bearer, но накопленные в `TrafficStatistics` исторические счётчики UE остаются.

##### `get_bearers_info()`

`get_bearers_info(self, ue_id: int) -> Optional[UeBearersInfo]`

**Роль:** Вспомогательная операция.

**Как работает:** Читает сводку bearer UE из профиля.

**Принимает:** `ue_id` — Идентификатор UE (int).

**Возвращает:** `UeBearersInfo` или `None`, если UE отсутствует.


### Связь с другими частями симулятора

`SimulationManager.set_base_station()` создаёт `SimpleGenerator` для простого буфера БС или `PacketManager` для многоуровневого. Сгенерированные объекты `Packet` поступают в буфер БС.

## 6. Выполнение шага

`SimulationManager.run_tti()` вызывает `generate_packets` для UE с назначенной моделью в `SimpleGenerator` или профилем в `PacketManager`. `PacketManager` делегирует генерацию активным bearer, обновляет накопительную статистику и возвращает пакеты. Менеджер симуляции складывает их в буфер БС перед запуском планировщика.

## 7. Ограничения

Для MMPP с числом состояний, отличным от одного и трёх, матрицу переходов нужно передать явно.

В OnOff и MMPP интервал и размер пакета используют общий поток `PACKET`. При равных границах размера выборка RNG пропускается. Поэтому изменение режима размера может изменить времена следующих поступлений даже при том же `seed` и `run_idx`.

## 8. Связанные материалы

- [Диаграммы](diagrams.md)
- [Аудит](audit.md)
- [План развития](features.md)
- [Интеграция RNG](../specs/SPEC-FEAT-INT-001.md)
- [Подключение коллекторов](../specs/COLLECTOR_INTEGRATION.md)
