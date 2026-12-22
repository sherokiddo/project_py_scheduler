# MOBILITY_MODEL

## 1. Назначение

Модуль `PyScheduler/MOBILITY_MODEL.py` рассчитывает движение UE. Фабрика `MobilityInterface.create(model, **kwargs)` поддерживает RandomWalk, RandomWaypoint, RandomDirection, GaussMarkov и DiagonalWalk.

## 2. Входы и результаты

До создания модели настройте `MapBorders(x_min, x_max, y_min, y_max)`. Модель получает UE с `UE_ID`, координатами и диапазоном скоростей. Для DiagonalWalk нужны БС и `pause_time`. `update(time_ms)` возвращает `(position, velocity, direction)`, где координаты в метрах, скорость в м/с, направление в радианах. `UserEquipment.UPD_POSITION` применяет результат.

## 3. RNG

`MobilityInterface` принимает `rng` и `rng_scope`. При передаче `StreamAllocator` один провайдер выделяется на экземпляр движения UE по ключу `(MOBILITY, тип модели и rng_scope, UE_ID)`. Если ключ уже занят, к назначению добавляется первый свободный суффикс `INSTANCE=N`. При `rng=None` создаётся локальный аллокатор с `GLOBALS.SEED`, если он задан. Готовый `RandomProvider` используется с его текущим состоянием. Для независимых случайных последовательностей вызывающая сторона передаёт отдельный провайдер каждому потребителю.

## 4. Как проверить работу

Тесты из репозитория запускаются из корня проекта.

```bash
PYTHONPATH=PyScheduler python3 -m unittest discover \
  -s PyScheduler/tests/mobility_module_tests -q
```

Минимальный пример с RNG 2.0.2 запускается из каталога `PyScheduler`.

```python
from types import SimpleNamespace
from MOBILITY_MODEL import MapBorders, MobilityInterface
from RNG import StreamAllocator

MapBorders.reset()
MapBorders(0, 100, 0, 100)
ue = SimpleNamespace(
    UE_ID=1, position=(10.0, 10.0), velocity=1.0, direction=0.0,
    velocity_min=1.0, velocity_max=1.0,
)
model = MobilityInterface.create("RandomWalk", ue=ue, rng=StreamAllocator(seed=42))
position, speed, direction = model.update(1000)
print(position, speed, direction)
```

## 5. Основные компоненты

| Класс | Для чего нужен |
|---|---|
| [`MapBorders`](#mapborders) | Единые границы координатной области для всех моделей движения. |
| [`MobilityInterface`](#mobilityinterface) | Общая основа моделей движения: хранит ссылку на UE, начальные скорость и направление, предоставляет фабрику и отражение от границ. |
| [`RandomWalkModel`](#randomwalkmodel) | Случайное блуждание: очередной шаг по текущим скорости и направлению, затем выбор новых значений. |
| [`RandomWaypointModel`](#randomwaypointmodel) | Движение от одной случайной цели к другой с остановками. |
| [`RandomDirectionModel`](#randomdirectionmodel) | Движение в случайном направлении до границы карты с последующей паузой. |
| [`GaussMarkovModel`](#gaussmarkovmodel) | Связанное по времени движение: скорость и направление зависят от предыдущих значений. |
| [`DiagonalWalkModel`](#diagonalwalkmodel) | Перемещение к точке, симметричной начальной позиции относительно базовой станции. |

### 5.1. Классы, методы, аргументы и результаты

#### MapBorders

Единые границы координатной области для всех моделей движения.

##### `__new__()`

`__new__(cls, x_min=None, x_max=None, y_min=None, y_max=None)`

При первом вызове ожидает четыре границы. Последующие вызовы возвращают тот же объект. Для создания новой карты используется `MapBorders.reset()`.

##### `get_borders()`

`get_borders(self)`

**Роль:** Вспомогательная операция.

**Как работает:** Читает четыре границы, сохранённые синглтоном.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Кортеж `(x_min, x_max, y_min, y_max)`.

##### `reset()`

`reset(cls)`

**Роль:** Вспомогательная операция.

**Как работает:** Обнуляет ссылку на общий экземпляр для следующей инициализации карты.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `None`; меняет внутреннюю переменную `_instance`.

#### MobilityInterface

Общая основа моделей движения: хранит ссылку на UE, начальные скорость и направление, предоставляет фабрику и отражение от границ.

##### `__init__()`

`__init__(self, ue: UserEquipment, rng: Optional[RandomProvider | StreamAllocator]=None, *, rng_scope: str='', **kwargs)`

Читает границы карты, сохраняет UE и подготавливает начальную скорость и направление. При работе с аллокатором базовый ключ имеет вид `("MOBILITY", f"{type(self).__name__}:{rng_scope}", int(ue.UE_ID))`. Суффикс `INSTANCE=N` отличает повторные экземпляры с тем же ключом.

##### `validate_params()`

`validate_params(cls, kwargs)`

**Роль:** Вспомогательная операция.

**Как работает:** Сравнивает переданные `kwargs` с обязательными аргументами конструктора создаваемой модели через `inspect.signature`.

**Принимает:** `cls` — класс создаваемой модели; `kwargs` — словарь аргументов, переданных фабрике.

**Возвращает:** `None`; при недостающем аргументе — `ValueError`.

##### `update()`

`update(self, time_ms: int, **kwargs) -> tuple`

**Роль:** Интерфейсный метод.

**Как работает:** Задаёт единый контракт обновления траектории; в базовом классе расчёт не реализован.

**Принимает:** `time_ms` — Длительность шага, мс (int); `**kwargs` — дополнительные параметры конкретной модели.

**Возвращает:** Возбуждает `NotImplementedError`; результат возвращает реализация потомка.

##### `_apply_boundary_reflection()`

`_apply_boundary_reflection(self, x: float, y: float) -> Tuple[float, float]`

**Роль:** Внутренний метод.

**Как работает:** Сворачивает координаты по периоду удвоенного размера карты, чтобы отразить даже многократные выходы за границы за один шаг.

**Принимает:** `x` — Координата X (float); `y` — Координата Y (float).

**Возвращает:** Пара координат `(x, y)` внутри карты.

##### `get_models()`

`get_models()`

**Роль:** Вспомогательная операция.

**Как работает:** Собирает соответствие имён моделей и их классов.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Словарь `{имя: класс}` для пяти моделей движения.

##### `create()`

`create(model: str, **kwargs)`

**Роль:** Основная операция.

**Как работает:** Находит класс по имени, сверяет обязательные параметры и вызывает его конструктор.

**Принимает:** `model` — Название модели: `RandomWalk`, `RandomWaypoint`, `RandomDirection`, `GaussMarkov` или `DiagonalWalk` (str); `**kwargs` — дополнительные параметры конкретной модели.

**Возвращает:** Экземпляр выбранной модели; неизвестное имя вызывает `ValueError`.

##### `get_available_models()`

`get_available_models()`

**Роль:** Вспомогательная операция.

**Как работает:** Выводит названия доступных моделей с помощью `print`.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `None`; результат выводится в консоль.

#### RandomWalkModel

Случайное блуждание: очередной шаг по текущим скорости и направлению, затем выбор новых значений.

##### `__init__()`

`__init__(self, ue: UserEquipment, rng: Optional[RandomProvider | StreamAllocator]=None, **kwargs)`

Инициализация модели случайного блуждания.

##### `update()`

`update(self, time_ms: int, **kwargs) -> Tuple[Tuple[float, float], float, float]`

Вычисляет координаты за `time_ms`, отражает шаг на границе карты и выбирает параметры следующего шага через `self.rng`.

#### RandomWaypointModel

Движение от одной случайной цели к другой с остановками.

##### `__init__()`

`__init__(self, ue: UserEquipment, rng: Optional[RandomProvider | StreamAllocator]=None, **kwargs)`

Инициализация модели Random Waypoint.

##### `_choose_new_destination()`

`_choose_new_destination(self, current_position: Tuple[float, float], velocity_min: float, velocity_max: float) -> Tuple[Tuple[float, float], float, float, bool]`

Выбирает координаты цели и скорость через равномерное распределение `self.rng`.

##### `update()`

`update(self, time_ms: int, **kwargs) -> Tuple[Tuple[float, float], float, float]`

**Роль:** Основная операция.

**Как работает:** Во время паузы удерживает координаты. После паузы выбирает новую цель; в движении либо доходит до цели за текущий шаг и останавливается, либо проходит часть пути.

**Принимает:** `time_ms` — Длительность шага, мс (int); `**kwargs` — дополнительные параметры конкретной модели.

**Возвращает:** `(координаты, скорость, направление)`; изменяет таймер и текущую цель.

#### RandomDirectionModel

Движение в случайном направлении до границы карты с последующей паузой.

##### `__init__()`

`__init__(self, ue: UserEquipment, pause_time=5.0, rng: Optional[RandomProvider | StreamAllocator]=None, **kwargs)`

Инициализация модели Random Waypoint.

##### `_choose_new_direction()`

`_choose_new_direction(self, current_position: Tuple[float, float], velocity_min: float, velocity_max: float, is_first_move: bool) -> Tuple[Tuple[float, float], float, float, bool, bool]`

Выбирает направление и скорость через `self.rng`. Для первого шага использует полный круг, для первой попытки на следующих шагах — угол из `[0, π)`.

##### `_calculate_boundary_point()`

`_calculate_boundary_point(self, current_position: Tuple[float, float], direction: float) -> Tuple[float, float]`

**Роль:** Внутренний метод.

**Как работает:** Считает положительные расстояния от текущих координат до всех пересекаемых лучом границ и выбирает ближайшую точку.

**Принимает:** `current_position` — Координаты UE на плоскости (Tuple[float, float]); `direction` — Направление движения, рад (float).

**Возвращает:** `(x, y)` точки пересечения; при отсутствии подходящего пересечения — исходную позицию.

##### `update()`

`update(self, time_ms: int, **kwargs) -> Tuple[Tuple[float, float], float, float]`

**Роль:** Основная операция.

**Как работает:** Удерживает UE во время паузы; после её окончания выбирает новую границу. По дороге перемещает UE по лучу, на границе останавливает.

**Принимает:** `time_ms` — Длительность шага, мс (int); `**kwargs` — дополнительные параметры конкретной модели.

**Возвращает:** `(координаты, скорость, направление)`; обновляет паузу и цель.

#### GaussMarkovModel

Связанное по времени движение: скорость и направление зависят от предыдущих значений.

##### `__init__()`

`__init__(self, ue: UserEquipment, alpha: float=0.75, boundary_threshold: float=5.0, rng: Optional[RandomProvider | StreamAllocator]=None, **kwargs)`

Инициализация модели Gauss-Markov.

##### `update()`

`update(self, time_ms: int, **kwargs) -> Tuple[Tuple[float, float], float, float]`

Обновляет скорость и направление с нормальным шумом через `self.rng`. Скорость ограничивается снизу нулём.

#### DiagonalWalkModel

Перемещение к точке, симметричной начальной позиции относительно базовой станции.

##### `__init__()`

`__init__(self, ue: UserEquipment, bs: BaseStation, pause_time: int, rng: Optional[RandomProvider | StreamAllocator]=None, **kwargs)`

Инициализация модели DiagonalWalk.

##### `_choose_new_destination()`

`_choose_new_destination(self, current_position: Tuple[float, float], velocity_min: float, velocity_max: float, is_first_move: bool)`

**Роль:** Внутренний метод.

**Как работает:** Строит центрально-симметричную точку `(2·bs_x − x, 2·bs_y − y)`, запоминает её и выбирает максимальную скорость UE.

**Принимает:**

- `current_position` — Координаты UE на плоскости (Tuple[float, float]).
- `velocity_min` — Нижняя граница скорости, м/с (float).
- `velocity_max` — Верхняя граница скорости, м/с (float).
- `is_first_move` — Признак первого движения (bool).

**Возвращает:** `(цель, максимальная скорость, 0.0, False, 0.0, 0.0)`.

**Особенность:** При совпадении UE и BS рассчитанная цель остаётся в центре; `velocity_min` не участвует в выборе скорости.

##### `update()`

`update(self, time_ms: int, **kwargs) -> Tuple[Tuple[float, float], float, float]`

**Роль:** Основная операция.

**Как работает:** При необходимости строит симметричную цель, направляется к ней по `arctan2`; после прибытия включает паузу, затем обновляет цель.

**Принимает:** `time_ms` — Длительность шага, мс (int); `**kwargs` — дополнительные параметры конкретной модели.

**Возвращает:** `(координаты, скорость, направление)`; обновляет паузу и цель.


### Связь с другими частями симулятора

`UE_MODULE.py` хранит текущее положение UE; конкретная модель использует это состояние и вычисляет значения следующего шага. Настройки границ находятся в `MapBorders`.

## 6. Выполнение шага

`UECollection.UPDATE_ALL_USERS` проверяет интервал обновления, затем `UserEquipment.UPD_POSITION` вызывает `mobility_model.update()`. UE применяет позицию, скорость и направление, добавляет позицию в историю и пересчитывает расстояния до БС.

## 7. Ограничения

Границы карты общие для процесса. При повторном создании модели для того же UE на общем аллокаторе новый экземпляр получает отдельный поток. Чтобы продолжить уже начатую последовательность, вызвавший код может передать исходный провайдер повторно.

## 8. Связанные материалы

- [Диаграммы](diagrams.md)
- [Аудит](audit.md)
- [План развития](features.md)
- [Интеграция RNG](../specs/SPEC-FEAT-INT-001.md)
- [Подключение коллекторов](../specs/COLLECTOR_INTEGRATION.md)
