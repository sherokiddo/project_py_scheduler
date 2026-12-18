# CHANNEL_MODEL

## 1. Назначение

Модуль `PyScheduler/CHANNEL_MODEL.py` рассчитывает потери и качество канала для RMa, UMa, UMi и пространственно согласованных вариантов. TDL рассчитывает частотно-селективные замирания.

## 2. Входы и результаты

`ChannelInterface(bs, rng=None, tdl_rng=None).create(cond, ...)` создаёт модель для БС. `calculate_SINR` получает `UE_ID`, перемещение и расстояния в метрах, высоту UE и класс `outdoor`, `indoor` или `car`. Для SC передаётся `current_position=[x, y]`. Без TDL результатом служит скаляр SINR в дБ, с TDL возвращается массив по ресурсным блокам.

## 3. RNG

При использовании `StreamAllocator` домен `CHANNEL` содержит раздельные назначения `LARGE_SCALE` и `TDL`. Ключ учитывает тип модели, `BS_ID` и `UE_ID`. При отсутствии `BS_ID` используется пара из позиции и частоты БС. Для повторных экземпляров с той же областью на общем аллокаторе канал резервирует номер экземпляра в `CHANNEL_INSTANCE` и добавляет `INSTANCE=N` к назначению потока UE. Порядок создания определяет, какой экземпляр получает каждый номер.

Канал сохраняет провайдеры между вычислениями. При `rng=None` и отсутствии отдельного источника для TDL компоненты создают локальные аллокаторы при первом запросе RNG. Они используют `GLOBALS.SEED`, если он задан. При явной передаче готового провайдера компонент использует его текущее состояние. Для TDL можно передать отдельный `tdl_rng`.

## 4. Как проверить работу

Тесты Channel из `test_models_rng.py` запускаются из корня проекта.

```bash
PYTHONPATH=PyScheduler python3 -m unittest discover \
  -s PyScheduler/tests/mobility_module_tests -p test_models_rng.py \
  -k Channel -v
```

Минимальный пример с RNG 2.0.2 запускается из каталога `PyScheduler`.

```python
from math import isfinite
from types import SimpleNamespace
from CHANNEL_MODEL import ChannelInterface
from RNG import StreamAllocator

bs = SimpleNamespace(
    frequency_Hz=3.5e9, frequency_GHz=3.5, bandwidth=5,
    rb_per_slot=25, height=25.0, enable_tdl=False, antenna_gain=15.0,
    MACROCELL_TX_POWER={5: 43.0}, registered_ues={},
)
model = ChannelInterface(bs=bs, rng=StreamAllocator(seed=42)).create("UMa")
sinr = model.calculate_SINR(1, 1.0, 100.0, 0.0, 103.0, 1.5, "outdoor")
assert isfinite(sinr)
print(sinr)
```

## 5. Основные компоненты

| Класс | Для чего нужен |
|---|---|
| [`ChannelInterface`](#channelinterface) | Выбирает радиосценарий и создаёт его экземпляр для базовой станции. |
| [`ChannelState`](#channelstate) | Хранит предыдущее положение, LOS/NLOS, shadow fading и O2I для пространственно-согласованного режима. |
| [`ChannelModel`](#channelmodel) | Общие расчёты крупномасштабного радиоканала: условия распространения, затухание, затенение, проникновение и SINR. |
| [`RMaModel`](#rmamodel) | Формулы сценария Rural Macro: сельская макросота. |
| [`UMaModel`](#umamodel) | Формулы сценария Urban Macro: городская макросота. |
| [`UMiModel`](#umimodel) | Формулы сценария Urban Micro: городская микросота. |
| [`TDLModel`](#tdlmodel) | Частотно-селективные замирания по профилям TDL на ресурсных блоках. |
| [`RMaModel_SC`](#rmamodel_sc) | Вариант Rural Macro с дополнительными методами пространственной согласованности. |
| [`UMaModel_SC`](#umamodel_sc) | Вариант Urban Macro с дополнительными методами пространственной согласованности. |
| [`UMiModel_SC`](#umimodel_sc) | Вариант Urban Micro с дополнительными методами пространственной согласованности. |

### 5.1. Классы, методы, аргументы и результаты

#### ChannelInterface

Выбирает радиосценарий и создаёт его экземпляр для базовой станции.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator | None=None, tdl_rng: RandomProvider | StreamAllocator | None=None)`

Сохраняет базовую станцию и переданные источники RNG. При `tdl_rng=None` для TDL используется значение `rng`.

##### `get_conditions()`

`get_conditions()`

Возвращает реестр сценариев `RMa`, `UMa`, `UMi`, `RMa-SC`, `UMa-SC`, `UMi-SC`.

##### `validate_parameters()`

`validate_parameters(model: str, cond_update_period: float, freq_fad_nlos_model: str, freq_fad_los_model: str, ds_profile: str, los_arrival_angle: float) -> None`

Проверяет имя сценария, типы и диапазоны периода и угла LOS, профили задержек и профили TDL для LOS/NLOS.

##### `create()`

`create(self, cond: str, cond_update_period: float=0.0, freq_fad_nlos_model: str='TDL-A', freq_fad_los_model: str='TDL-D', ds_profile: str='normal', los_arrival_angle: float=np.pi / 4, o2i_model: str='low', W: float=20.0, h: float=5.0)`

Валидирует параметры и создаёт модель выбранного сценария с провайдерами `rng` и `tdl_rng`. Для RMa передаёт `W` и `h`.

##### `get_available_conds()`

`get_available_conds()`

**Роль:** Вспомогательная операция.

**Как работает:** Выводит список сценариев, доступных в фабрике.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `None`; печатает список.

#### ChannelState

Хранит предыдущее положение, LOS/NLOS, shadow fading и O2I для пространственно-согласованного режима.

##### `__init__()`

`__init__(self)`

Инициализация состояния канала.

##### `reset()`

`reset(self)`

**Роль:** Вспомогательная операция.

**Как работает:** Повторно вызывает инициализацию, стирая предыдущую историю канала.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** `None`; состояние очищено.

#### ChannelModel

Общие расчёты крупномасштабного радиоканала: условия распространения, затухание, затенение, проникновение и SINR.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator, cond_update_period: float=0.0, freq_fad_nlos_model: str='TDL-A', freq_fad_los_model: str='TDL-D', ds_profile: str='normal', los_arrival_angle: float=np.pi / 4, spatial_consistency=False, tdl_rng: Optional[RandomProvider]=None)`

Создаёт независимые кэши экземпляра и `TDLModel`. Ключ области RNG использует класс модели и `BS_ID`, при его отсутствии — позицию и частоту БС.

##### `_rng_for_ue()`

`_rng_for_ue(self, ue_id: int) -> RandomProvider`

Возвращает провайдер `LARGE_SCALE` для UE. Провайдер, выделенный аллокатором, повторно используется в расчётах.

##### `_get_sigma_sf()`

`_get_sigma_sf(self, channel_condition: str, d_2D: float=None, UE_height: float=None) -> float`

**Роль:** Внутренний метод.

**Как работает:** Выбирает `sigma_SF_LOS` или `sigma_SF_NLOS` по режиму видимости.

**Принимает:**

- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float); по умолчанию `None`.
- `UE_height` — Высота UE над землёй, м (float); по умолчанию `None`.

**Возвращает:** Стандартное отклонение SF в дБ либо `None` для неизвестного состояния.

##### `_calculate_path_loss()`

`_calculate_path_loss(self, UE_ID: int, displacement: float, d_2D: float, d_2D_in: float, d_3D: float, UE_height: float, ue_class: str) -> float`

Расчёт значения затухания сигнала между базовой станцией (BS) и пользовательским оборудованием (UE) с учётом условий канала (LOS/NLOS), теневого затенения (shadow fading) и проникновения сигнала внутрь здания или автомобиля (O2I).

##### `_calculate_channel_condition()`

`_calculate_channel_condition(self, UE_ID: int, cond_update_period: float, UE_height: float, d_2D: float) -> str`

Расчёт состояния радоканала (LOS/NLOS).

##### `_calculate_shadow_fading()`

`_calculate_shadow_fading(self, UE_ID: int, displacement: float, channel_condition: str, sigma_SF: float, correlation_dist: float) -> float`

Использует нормальное распределение с дисперсией `sigma_sf**2`. Предыдущее затенение хранится в кэше экземпляра по UE.

##### `_calculate_o2i_building_loss()`

`_calculate_o2i_building_loss(self, UE_ID: int, channel_condition: str, model_type: str, d_2D_in: float, fc_GHz: float) -> float`

Вычисляет потери проникновения в здание для профиля `low` или `high` и использует RNG с соответствующей дисперсией. Кэш относится к экземпляру канала и UE.

##### `_calculate_o2i_car_loss()`

`_calculate_o2i_car_loss(self, UE_ID: int) -> float`

Получает нормальную случайную величину со средним 9 дБ и дисперсией 25 дБ² и сохраняет её в кэше UE.

##### `calculate_SINR()`

`calculate_SINR(self, UE_ID: int, displacement: float, d_2D: float, d_2D_in: float, d_3D: float, UE_height: float, ue_class: str, current_position: Optional[np.ndarray]=None) -> float`

Проверяет геометрию, класс и идентификатор UE. Для SC требует две конечные координаты `current_position` и вызывает `_calculate_path_loss_sc`. Без TDL возвращает скаляр SINR в дБ, с TDL — массив SINR по ресурсным блокам.

##### `_get_channel_state()`

`_get_channel_state(self, UE_ID: int) -> ChannelState`

Возвращает или создаёт состояние SC для указанного UE.

##### `_calculate_correlated_shadow_fading_sc()`

`_calculate_correlated_shadow_fading_sc(self, current_position: np.ndarray, sigma_sf: float, is_los: bool, UE_ID: int=0) -> float`

Использует сохранённое затенение и позицию его последнего обновления. При смещении менее 0.01 м сохраняет прежний результат.

##### `_calculate_path_loss_sc()`

`_calculate_path_loss_sc(self, d_2D: float, d_2D_in: float, d_3D: float, UE_height: float, ue_class: str, current_position: np.ndarray, UE_ID: int=0) -> float`

Расчёт LOS-потерь для UMi в SC-режиме.

##### `_calculate_spatially_consistent_los()`

`_calculate_spatially_consistent_los(self, current_position: np.ndarray, base_los_prob: float, UE_ID: int=0) -> bool`

Хранит LOS/NLOS отдельно для каждого UE и обновляет его на основе вероятности LOS, последней позиции и коэффициента пространственной корреляции.

##### `_calculate_o2i_building_loss_sc()`

`_calculate_o2i_building_loss_sc(self, model_type: str, d_2D_in: float, fc_GHz: float, UE_ID: int=0) -> float`

Расчёт O2I потерь для зданий (SC режим).

##### `_calculate_o2i_car_loss_sc()`

`_calculate_o2i_car_loss_sc(self, UE_ID: int=0) -> float`

Расчёт O2I потерь для автомобилей (SC режим).

##### `_calculate_los_path_loss_sc()`

`_calculate_los_path_loss_sc(self, d_2D: float, d_3D: float, UE_height: float, current_position: np.ndarray, UE_ID: int=0) -> float`

SC LOS path loss. Должен быть переопределен в дочерних классах.

##### `_calculate_nlos_path_loss_sc()`

`_calculate_nlos_path_loss_sc(self, d_2D: float, d_3D: float, UE_height: float, current_position: np.ndarray, UE_ID: int=0) -> float`

SC NLOS path loss. Должен быть переопределен в дочерних классах.

#### RMaModel

Формулы сценария Rural Macro: сельская макросота.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator, W: float=20.0, h: float=5.0, cond_update_period: float=0.0, freq_fad_nlos_model: str='TDL-A', freq_fad_los_model: str='TDL-D', ds_profile: str='normal', los_arrival_angle: float=np.pi / 4, tdl_rng: Optional[RandomProvider]=None)`

Инициализация модели RMa.

##### `_get_sigma_sf()`

`_get_sigma_sf(self, channel_condition: str, d_2D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Возвращает стандартное отклонение shadow fading, выбранное по состоянию канала и параметрам сценария.

**Принимает:**

- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Стандартное отклонение в дБ.

##### `_calculate_breakpoint_distance()`

`_calculate_breakpoint_distance(self, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает расстояние излома, отделяющее участки формулы распространения LOS.

**Принимает:** `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Расстояние breakpoint в метрах.

##### `_calculate_los_probability()`

`_calculate_los_probability(self, UE_height: float, d_2D: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** По расстоянию BS–UE и параметрам сценария вычисляет вероятность прямой видимости.

**Принимает:** `UE_height` — Высота UE над землёй, м (float); `d_2D` — Горизонтальное расстояние BS–UE, м (float).

**Возвращает:** Вероятность LOS от 0 до 1.

##### `_calculate_los_path_loss()`

`_calculate_los_path_loss(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Подставляет расстояния, частоту и высоты в выражение затухания для прямой видимости данного сценария.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание LOS в дБ.

##### `_calculate_nlos_path_loss()`

`_calculate_nlos_path_loss(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает затухание для непрямой видимости с учётом формулы LOS и условий сценария.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание NLOS в дБ.

#### UMaModel

Формулы сценария Urban Macro: городская макросота.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator, cond_update_period: float=0.0, o2i_model: str='low', freq_fad_nlos_model: str='TDL-A', freq_fad_los_model: str='TDL-D', ds_profile: str='normal', los_arrival_angle: float=np.pi / 4, tdl_rng: Optional[RandomProvider]=None)`

Инициализация модели UMa.

##### `_calculate_breakpoint_distance()`

`_calculate_breakpoint_distance(self, UE_ID: int, UE_height: float, d_2D: float) -> float`

Расчет дистанции излома (breakpoint distance).

##### `_calculate_los_probability()`

`_calculate_los_probability(self, UE_height: float, d_2D: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** По расстоянию BS–UE и параметрам сценария вычисляет вероятность прямой видимости.

**Принимает:** `UE_height` — Высота UE над землёй, м (float); `d_2D` — Горизонтальное расстояние BS–UE, м (float).

**Возвращает:** Вероятность LOS от 0 до 1.

##### `_calculate_los_path_loss()`

`_calculate_los_path_loss(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

Расчет затухания сигнала для LOS условий.

##### `_calculate_nlos_path_loss()`

`_calculate_nlos_path_loss(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает затухание для непрямой видимости с учётом формулы LOS и условий сценария.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание NLOS в дБ.

#### UMiModel

Формулы сценария Urban Micro: городская микросота.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator, cond_update_period: float=0.0, o2i_model: str='low', freq_fad_nlos_model: str='TDL-A', freq_fad_los_model: str='TDL-D', ds_profile: str='normal', los_arrival_angle: float=np.pi / 4, tdl_rng: Optional[RandomProvider]=None)`

Инициализация модели UMi.

##### `_calculate_breakpoint_distance()`

`_calculate_breakpoint_distance(self, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает расстояние излома, отделяющее участки формулы распространения LOS.

**Принимает:** `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Расстояние breakpoint в метрах.

##### `_calculate_los_probability()`

`_calculate_los_probability(self, UE_height: float, d_2D: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** По расстоянию BS–UE и параметрам сценария вычисляет вероятность прямой видимости.

**Принимает:** `UE_height` — Высота UE над землёй, м (float); `d_2D` — Горизонтальное расстояние BS–UE, м (float).

**Возвращает:** Вероятность LOS от 0 до 1.

##### `_calculate_los_path_loss()`

`_calculate_los_path_loss(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Подставляет расстояния, частоту и высоты в выражение затухания для прямой видимости данного сценария.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание LOS в дБ.

##### `_calculate_nlos_path_loss()`

`_calculate_nlos_path_loss(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает затухание для непрямой видимости с учётом формулы LOS и условий сценария.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание NLOS в дБ.

#### TDLModel

Частотно-селективные замирания по профилям TDL на ресурсных блоках.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator, nlos_model: str='TDL-A', los_model: str='TDL-D', delay_spread_profile: str='normal', los_arrival_angle: float=np.pi / 4, rng_scope: str='TDL')`

Инициализация модели TDL.

##### `_validate_parameters()`

`_validate_parameters(self, nlos_model: str, los_model: str, delay_spread_profile: str, los_arrival_angle: float) -> None`

**Роль:** Внутренний метод.

**Как работает:** Проверяет совместимость LOS/NLOS TDL-профилей, имя профиля задержек и диапазон угла.

**Принимает:**

- `nlos_model` — TDL-профиль для NLOS (str).
- `los_model` — TDL-профиль для LOS (str).
- `delay_spread_profile` — Профиль задержек (str).
- `los_arrival_angle` — Угол прихода прямой компоненты, рад (float).

**Возвращает:** `None`; при ошибке — исключение.

##### `_get_params_value()`

`_get_params_value(self, model: str, key: str)`

**Роль:** Внутренний метод.

**Как работает:** Берёт параметр по ключу из таблицы модели TDL.

**Принимает:** `model` — Имя модели, класс модели или объект генератора — по сигнатуре метода (str); `key` — Имя поля в таблице (str).

**Возвращает:** Значение `params_table[model].get(key)`.

##### `_get_delay_spread()`

`_get_delay_spread(self, channel_model: str, ue_class: str) -> float`

**Роль:** Внутренний метод.

**Как работает:** Выбирает таблицу разброса задержек по сценарию, типу UE и профилю short/normal/long.

**Принимает:** `channel_model` — Название крупномасштабного сценария (str); `ue_class` — Тип размещения UE (например, indoor/car) (str).

**Возвращает:** Разброс задержек в наносекундах.

##### `_get_rb_frequencies()`

`_get_rb_frequencies(self) -> np.ndarray`

**Роль:** Внутренний метод.

**Как работает:** Строит относительные частоты RB с шагом `RB_BANDWIDTH` вокруг центральной частоты.

**Принимает:** дополнительных аргументов нет.

**Возвращает:** Массив `numpy.ndarray` частот в Гц.

##### `_jakes_sum_of_sinusoids()`

`_jakes_sum_of_sinusoids(self, f_doppler: float, alpha: np.ndarray, phi: np.ndarray) -> np.ndarray`

**Роль:** Внутренний метод.

**Как работает:** Суммирует комплексные гармоники Джейкса по фазам, направлениям и доплеровской частоте; время берёт из `GLOBALS.CURRENT_TIME`.

**Принимает:**

- `f_doppler` — Доплеровская частота, Гц (float).
- `alpha` — Углы гармоник, рад (np.ndarray).
- `phi` — Начальные фазы гармоник, рад (np.ndarray).

**Возвращает:** Комплексные коэффициенты каждого луча.

**Особенность:** Время берётся из глобальной переменной `GLOBALS.CURRENT_TIME`, а не из аргумента.

##### `_calculate_freq_response()`

`_calculate_freq_response(self, UE_ID: int, channel_cond: str, channel_model: str, ue_class: str) -> np.ndarray`

Инициализирует случайные углы и фазы из потока `TDL` и кэширует параметры по UE и условию канала. Использует `GLOBALS.CURRENT_TIME` для текущего временного отклика.

##### `calculate_channel_gain()`

`calculate_channel_gain(self, UE_ID: int, channel_cond: str, channel_model: str, ue_class: str) -> np.ndarray`

Возвращает относительный частотный выигрыш в дБ по ресурсным блокам. Линейная мощность нормируется на её среднее.

#### RMaModel_SC

Вариант Rural Macro с дополнительными методами пространственной согласованности.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator, W: float=20.0, h: float=5.0, cond_update_period: float=0.0, spatial_consistency: bool=True, freq_fad_nlos_model: str='TDL-A', freq_fad_los_model: str='TDL-D', ds_profile: str='normal', los_arrival_angle: float=np.pi / 4, tdl_rng: Optional[RandomProvider]=None)`

Инициализация модели RMa с пространственной согласованностью.

##### `_get_sigma_sf()`

`_get_sigma_sf(self, channel_condition: str, d_2D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Возвращает стандартное отклонение shadow fading, выбранное по состоянию канала и параметрам сценария.

**Принимает:**

- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Стандартное отклонение в дБ.

##### `_calculate_breakpoint_distance()`

`_calculate_breakpoint_distance(self, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает расстояние излома, отделяющее участки формулы распространения LOS.

**Принимает:** `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Расстояние breakpoint в метрах.

##### `_calculate_los_probability()`

`_calculate_los_probability(self, UE_height: float, d_2D: float) -> float`

Расчет вероятности прямой видимости (LOS) между UE и базовой станцией.

##### `_calculate_los_path_loss_time_based()`

`_calculate_los_path_loss_time_based(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает потери LOS в варианте обновления, зависящем от времени и сохранённых характеристик канала.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание LOS в дБ.

##### `_calculate_nlos_path_loss_time_based()`

`_calculate_nlos_path_loss_time_based(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает потери NLOS по временной ветви сценария.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание NLOS в дБ.

##### `_calculate_los_path_loss_sc()`

`_calculate_los_path_loss_sc(self, d_2D: float, d_3D: float, UE_height: float, current_position: np.ndarray, UE_ID: int=0) -> float`

Расчет затухания сигнала для LOS условий (SC).

##### `_calculate_nlos_path_loss_sc()`

`_calculate_nlos_path_loss_sc(self, d_2D: float, d_3D: float, UE_height: float, current_position: np.ndarray, UE_ID: int=0) -> float`

Расчет затухания сигнала для NLOS условий (SC).

##### `_calculate_los_path_loss_base()`

`_calculate_los_path_loss_base(self, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Считает базовый путь распространения LOS без случайного затенения.

**Принимает:**

- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Детерминированные потери LOS в дБ.

#### UMaModel_SC

Вариант Urban Macro с дополнительными методами пространственной согласованности.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator, cond_update_period: float=0.0, o2i_model: str='low', spatial_consistency: bool=True, UE_height: float=1.5, freq_fad_nlos_model: str='TDL-A', freq_fad_los_model: str='TDL-D', ds_profile: str='normal', los_arrival_angle: float=np.pi / 4, tdl_rng: Optional[RandomProvider]=None)`

##### `_calculate_breakpoint_distance()`

`_calculate_breakpoint_distance(self, UE_ID: int, UE_height: float, d_2D: float) -> float`

Расчет дистанции излома (breakpoint distance).

##### `_calculate_los_probability()`

`_calculate_los_probability(self, UE_height: float, d_2D: float) -> float`

Расчет вероятности прямой видимости (LOS) между UE и базовой станцией.

##### `_calculate_los_path_loss_time_based()`

`_calculate_los_path_loss_time_based(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

Расчет затухания сигнала для LOS условий.

##### `_calculate_nlos_path_loss_time_based()`

`_calculate_nlos_path_loss_time_based(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает потери NLOS по временной ветви сценария.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание NLOS в дБ.

##### `_calculate_los_path_loss_sc()`

`_calculate_los_path_loss_sc(self, d_2D: float, d_3D: float, UE_height: float, current_position: np.ndarray, UE_ID: int=0) -> float`

Расчёт LOS-потерь для UMa в SC-режиме.

##### `_calculate_nlos_path_loss_sc()`

`_calculate_nlos_path_loss_sc(self, d_2D: float, d_3D: float, UE_height: float, current_position: np.ndarray, UE_ID: int=0) -> float`

Расчёт NLOS-потерь для UMa в SC-режиме.

#### UMiModel_SC

Вариант Urban Micro с дополнительными методами пространственной согласованности.

##### `__init__()`

`__init__(self, bs: BaseStation, rng: RandomProvider | StreamAllocator, cond_update_period: float=0.0, o2i_model: str='low', spatial_consistency: bool=True, UE_height: float=1.5, freq_fad_nlos_model: str='TDL-A', freq_fad_los_model: str='TDL-D', ds_profile: str='normal', los_arrival_angle: float=np.pi / 4, tdl_rng: Optional[RandomProvider]=None)`

Инициализация модели UMi с пространственной согласованностью.

##### `_calculate_breakpoint_distance()`

`_calculate_breakpoint_distance(self, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает расстояние излома, отделяющее участки формулы распространения LOS.

**Принимает:** `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Расстояние breakpoint в метрах.

##### `_calculate_los_probability()`

`_calculate_los_probability(self, UE_height: float, d_2D: float) -> float`

Расчет вероятности прямой видимости (LOS) между UE и базовой станцией.

##### `_calculate_los_path_loss_time_based()`

`_calculate_los_path_loss_time_based(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает потери LOS в варианте обновления, зависящем от времени и сохранённых характеристик канала.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание LOS в дБ.

##### `_calculate_nlos_path_loss_time_based()`

`_calculate_nlos_path_loss_time_based(self, UE_ID: int, displacement: float, channel_condition: str, d_2D: float, d_3D: float, UE_height: float) -> float`

**Роль:** Внутренний метод.

**Как работает:** Рассчитывает потери NLOS по временной ветви сценария.

**Принимает:**

- `UE_ID` — Идентификатор UE (int).
- `displacement` — Смещение UE между обновлениями, м (float).
- `channel_condition` — Состояние LOS/NLOS (str).
- `d_2D` — Горизонтальное расстояние BS–UE, м (float).
- `d_3D` — Трёхмерное расстояние BS–UE, м (float).
- `UE_height` — Высота UE над землёй, м (float).

**Возвращает:** Затухание NLOS в дБ.

##### `_calculate_los_path_loss_sc()`

`_calculate_los_path_loss_sc(self, d_2D: float, d_3D: float, UE_height: float, current_position: np.ndarray, UE_ID: int=0) -> float`

Интерфейс расчёта LOS-потерь в SC-режиме.

##### `_calculate_nlos_path_loss_sc()`

`_calculate_nlos_path_loss_sc(self, d_2D: float, d_3D: float, UE_height: float, current_position: np.ndarray, UE_ID: int=0) -> float`

SC NLOS path loss для UMi.

## 6. Выполнение шага

При прямом вызове модель проверяет аргументы, выбирает обычный или SC-путь и рассчитывает потери, затем SINR. Если включён TDL, к SINR добавляется выигрыш по каждому ресурсному блоку. SC-ветка хранит отдельные позиции обновления LOS/NLOS и shadow fading.

`BaseStation._init_channel_model()` вызывает `ChannelInterface(bs=self)`. Обычные сценарии рассчитывают качество связи через `UserEquipment.UPD_CH_QUALITY()` с локальными источниками RNG. Для SC требуется передать `current_position`. Штатный метод `UPD_CH_QUALITY()` этот аргумент пока пропускает, а прямой вызов `calculate_SINR()` с координатами выполняется.

## 7. Ограничения

Помеха в расчёте SINR задана константой −95 дБм. TDL использует `GLOBALS.CURRENT_TIME`. Подключение BS и передача позиции в SC описаны в [аудите](audit.md).

## 8. Связанные материалы

- [Диаграммы](diagrams.md)
- [Аудит](audit.md)
- [План развития](features.md)
- [Интеграция RNG](../specs/SPEC-FEAT-INT-001.md)
- [Подключение коллекторов](../specs/COLLECTOR_INTEGRATION.md)
