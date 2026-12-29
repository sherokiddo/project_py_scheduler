# SPEC-FEAT-RNG-001 — Модуль генерации случайных последовательностей (RNG v2.1.0)

> Ответственный: Шаимов Богдан  
> Ветка: `fix/rng-issues` (на базе `dev`) | Обновлено: `2026-12-28`  
> Статус: Реализовано в `RNG.py` (v2.1.0, закрыты issues `#54`, `#55`, `#56`), проверено локальными модульными тестами.  
> Связанные документы: [README.md](../README.md) | [diagrams.md](../diagrams.md) | [audit.md](../audit.md) | [features.md](../features.md)

---

## 1. Назначение

В текущей версии симулятора модели используют локальные вызовы `np.random` и `random`, которые не позволяют централизованно управлять потоками случайных чисел.

Модуль `RNG.py` (v2.1.0) решает четыре задачи:
1. Предоставляет два детерминированных математических ядра с поддержкой независимых потоков (`stream_idx`) и прогонов (`run_idx`): `RngStream` (алгоритм `MRG32k3a` по спецификации P. L'Ecuyer, 1999/2002) и `PhiloxStream` (`Philox4x64`).
2. Задаёт статические контракты `typing.Protocol` (`UniformEngine` и `RandomProvider`) без жёсткой привязки моделей к конкретному классу генератора.
3. Предоставляет фасад распределений `RandomGenerator` (`uniform`, `normal`, `exponential`, `get_integer`) с защитой граничных случаев `float64` и выбором движка через реестр стратегий `_ENGINES`.
4. Предоставляет централизованный реестр `StreamAllocator`, закрепляющий изолированные потоки за логическими ключами `(domain, purpose, entity_id)` независимо от порядка регистрации модулей.

---

## 2. Границы текущего модуля (Этап M1 + v2.1.0)

**Входит в `RNG.py` (v2.1.0):**
- Автономный модуль `RNG.py` с контрактами `UniformEngine` и `RandomProvider`, clean-room ядром `RngStream`, ядром `PhiloxStream`, фасадом `RandomGenerator` и реестром `StreamAllocator`.
- Устранение дефектов `BUG-RNG-001..009`, рефакторинга `REFACTOR-RNG-001` (`#56`) и оптимизации `OPT-RNG-001` (см. `docs/rng/audit.md`).
- Документация модуля в `docs/rng/`, фиксирующая чистую реализацию `MRG32k3a` по открытым публикациям P. L'Ecuyer (1999, 2002) без заимствований GPLv2 (с использованием `ns3::RngStream` исключительно как внешнего эталонного оракула для побитовых тестов).

**Не входит (следующие этапы):**
- Изменение кода `SIMULATION_MANAGER.py` и моделей (`MOBILITY_MODEL.py`, `CHANNEL_MODEL.py`, `TRAFFIC_MODEL.py`, `UE_MODULE.py`) — задача `#57` (Этап M2).
- Чтение предзаписанных трасс из файлов (`DataStream`) — отдельная будущая задача `FEAT-RNG-003` (`#58`).

---

## 3. Архитектура и контракты (`RNG.py`)

| Компонент | Роль | Реализация |
|---|---|---|
| `UniformEngine` | Внутренний `Protocol` ядра ПСЧ | Метод `rand_u01() -> float` на полуинтервале `[0.0, 1.0)`. |
| `RandomProvider` | Внешний `Protocol` для моделей | Методы `uniform`, `normal`, `exponential`, `get_integer` (без доступа к числовым смещениям потоков). |
| `RngStream` | Clean-room стратегия `MRG32k3a` | Точная целочисленная арифметика в $\mathbb{Z}_{m_1} \times \mathbb{Z}_{m_2}$, потокобезопасный кэш степеней матриц перехода (`threading.Lock` + `tuple`), сдвиг `_jump_steps()` на `((1 << 63) + stream_idx) * 2^127 + (run_idx - 1) * 2^76`, предел `MAX_RUN_IDX = 2^51`. |
| `PhiloxStream` | Стратегия `Philox4x64` | 10 раундов, буфер на 4 числа, нормализация `(val >> 11) * (2.0 ** -53)`. |
| `RandomGenerator` | Фасад распределений | Реализует `RandomProvider`. Хранит словарь стратегий `_ENGINES`, изолированный поток `_stream` и кэш Бокса — Мюллера `_normal_cache`. |
| `StreamAllocator` | Реестр и аллокатор потоков | Вычисляет индекс потока в `[0, 2^63 - 1]` через `blake2b` от `(domain, purpose, entity_id)` и контролирует единственного владельца каждого ключа. |

### 3.1. Обоснование пределов и граничных случаев

1. **Точки отсчёта, выравнивание `run_idx` (`#55`) и предел `MAX_RUN_IDX = 2**51` (`1 << 51`):**
   - **Точка отсчёта `stream_idx` (0-based):** базовое 6-компонентное целочисленное состояние после инициализации `seed`. Сдвиг по потоку составляет `((1 << 63) + stream_idx) * 2**127` шагов от базового состояния `seed` (каждый следующий `stream_idx` отстоит ровно на $2^{127}$ шагов).
   - **Точка отсчёта `run_idx` (1-based):** в `RngStream.__init__` суммарное число шагов вычисляется как `(((1 << 63) + self.stream_idx) << 127) + ((self.run_idx - 1) << 76)` и применяется через `_jump_steps()`. Таким образом, прогон `run_idx = 1` строго соответствует началу выбранного потока (`0 * 2**76`), а каждый следующий прогон сдвигается на $2^{76}$ шагов.
   - **Совместимость с `v2.0.2`:** в `v2.0.2` (до исправления `#55`) в `RngStream` использовалось смещение `self.run_idx << 76` без вычитания единицы, поэтому для воспроизведения последовательностей `MRG32k3a` из `v2.0.2` необходимо увеличить старый `run_idx` на единицу (`run_idx_new = run_idx_old + 1`).
   - Внутри одного потока размером $2^{127}$ шагов помещается ровно $2^{127} / 2^{76} = 2^{51}$ непересекающихся прогонов:
     - при `stream_idx = 0, run_idx = 2**51` прогон имеет смещение `(2**51 - 1) * 2**76` и целиком остаётся внутри своего потока (до границы `stream_idx = 1, run_idx = 1` остаётся ровно один блок $2^{76}$ шагов — коллизии границ больше нет);
     - при `run_idx = 2**51 + 1` конструктор выбрасывает `ValueError`, так как такой прогон совпал бы со стартом потока `(stream_idx = 1, run_idx = 1)`.
2. **Границы `uniform(min_val, max_val)`:** при переполнении разности `max_val - min_val` (например, `[-1e308, 1e308]`) используется масштабирование через половины интервала. Если при сложении на соседних представимых `float` округление дотягивает результат до `max_val`, значение сдвигается на один шаг назад через `math.nextafter(max_val, min_val)`, сохраняя строгий полуинтервал `[min_val, max_val)`.
3. **Завершение и пределы точности `exponential()` и `normal()` при малых `bound` (`#54`):**
   - В `exponential()` при `bound > 0` проверяется отношение `ratio = bound / mean`. При `ratio < sys.float_info.min` ($2^{-1022} \approx 2.225 \times 10^{-308}$) величина `neg_expm1 = -math.expm1(-ratio)` попадает в субнормальные числа `float64`, а при `ratio < 2^{-1022} / 2^{-53} = 2^{-969} \approx 2.004 \times 10^{-292}` в субнормальную область проваливается уже произведение `u * neg_expm1` для малых `u`, теряя биты мантиссы (при `mean=1e308, bound=5e-16` выход вырождается в два значения `{0.0, 4.94e-16}`). По формуле Тейлора относительная ошибка равномерного приближения `u * bound` не превышает `ratio / 2`, поэтому при `ratio <= 2^-53` (`0.5 * sys.float_info.epsilon ≈ 1.11e-16`) погрешность меньше $0.5\text{ ulp}(1)$ в `float64`, а все субнормальные вычисления полностью обходятся прямым возвратом `u * bound`.
   - В `normal()` при `bound > 0` порог отсечения `_MIN_NORMAL_BOUND_RATIO` установлен в **`1e-3`** (`bound / std >= 1e-3`), что гарантирует стабильное завершение полярного метода Бокса — Мюллера в пределах лимита `100_000` попыток без лотереи по `seed`. При `bound / std < 1e-3` сразу выбрасывается `ValueError`.
4. **Точность `get_integer(min_val, max_val)`:** отбор строится из реального числа дискретных исходов каждого движка за шаг (`B = MRG_M1 = 4294967087` со сдвигом `-1` для включения `0` в `MRG32k3a` и `B = 2**53` в `Philox`) с целочисленным накоплением нескольких шагов и отбраковкой хвоста без приведения границ (`> 2^53`) к `float64`. Это гарантирует точность выше $2^{53}$ и достижимость всех значений (включая `0` и `1` на `[0, 2**32 - 1]`) на обоих движках.

> **Примечание по докстрингам:** пометка `optional` в секциях `Args:` означает только наличие у параметра значения по умолчанию и не подразумевает передачу `None` (`typing.Optional`).

---

## 4. Контракт интеграции для смежных модулей (Этап M2)

### 4.1. Для `SimulationManager` (Александр С.) — Выделение потоков через `StreamAllocator`
Фиксированные числовые смещения (`1000`, `2000`, `3000`) и аргумент `stream_offset` не используются. `SimulationManager` создаёт один экземпляр `StreamAllocator` на прогон и запрашивает отдельный `RandomProvider` под каждый случайный процесс по ключу `(domain, purpose, entity_id)`:

```python
from RNG import RandomProvider, StreamAllocator

allocator = StreamAllocator(
    seed=self.sim_config.rng_seed,
    run_idx=self.sim_config.rng_run_idx,
    engine=self.sim_config.rng_engine,
)

# Выделение генератора для модели мобильности
mobility_rng: RandomProvider = allocator.get_provider(
    domain="MOBILITY",
    purpose="WAYPOINT",
    entity_id=ue_id,
)

# Пример модели с двумя независимыми случайными процессами (канал UE):
# каждый процесс получает собственный изолированный генератор и не может
# обратиться к чужому потоку по числовому смещению
channel_sf_rng: RandomProvider = allocator.get_provider(
    domain="CHANNEL",
    purpose="SHADOW_FADING",
    entity_id=ue_id,
)
channel_los_rng: RandomProvider = allocator.get_provider(
    domain="CHANNEL",
    purpose="LOS_STATE",
    entity_id=ue_id,
)
```

**Гарантии `StreamAllocator` для этапа M2:**
- **Независимость от порядка регистрации:** индекс потока вычисляется через хеш `blake2b` от нормализованного ключа `(domain, purpose, entity_id)`. Если поменять порядок инициализации моделей или добавить новый случайный процесс (например, логирование) перед `MOBILITY`, последовательности всех существующих процессов останутся прежними.
- **Один ключ — один владелец:** повторный вызов `allocator.get_provider(...)` с тем же ключом выбрасывает `ValueError`, чтобы два потребителя не делили один поток и не сбрасывали его состояние.

### 4.2. Для моделей `Mobility, Channel, Traffic` (Андрей К.) — Явная инъекция зависимости
Модели принимают `rng: RandomProvider` (или набор генераторов под каждый процесс) через конструктор как явную обязательную зависимость. Немой `fallback` вида `rng if rng is not None else RandomGenerator()` запрещён, так как при пропущенном аргументе разные модели молча создадут генераторы с одинаковыми (`seed=12345, base_stream_idx=0, run_idx=1`) и начнут выдавать искусственно скоррелированные последовательности:

```python
from RNG import RandomProvider

class MobilityInterface:
    def __init__(self, ue: UserEquipment, rng: RandomProvider, **kwargs):
        if rng is None:
            raise ValueError(
                "Parameter 'rng' (RandomProvider) must be explicitly provided via Dependency Injection."
            )
        self.ue = ue
        self.rng: RandomProvider = rng
```

### 4.3. Правила миграции вызовов `np.random` на `RandomProvider` (Этап M2)
При переводе `CHANNEL_MODEL.py`, `TRAFFIC_MODEL.py`, `MOBILITY_MODEL.py` и `UE_MODULE.py` с `np.random` на `RandomProvider` необходимо учитывать различия в семантике параметров:

#### Таблица перевода вызовов `np.random` → `RandomProvider` (`RNG.py`)

| Вызов в существующем коде (`np.random`) | Семантика в `np.random` | Корректный вызов `RandomProvider` (`RNG.py`) | Важное правило перевода |
|---|---|---|---|
| `np.random.uniform(a, b)` | Полуинтервал `[a, b)` | `rng.uniform(a, b)` | Семантика границ совпадает: `[a, b)`. |
| `np.random.normal(loc=mu, scale=sigma)` | `scale` — это СКО ($\sigma$, stddev) | `rng.normal(mean=mu, variance=sigma ** 2)` | Метод `normal()` принимает **дисперсию** ($\sigma^2$), а не $\sigma$. Обязательно возводить `sigma` в квадрат. |
| `np.random.exponential(scale=beta)` | Математическое ожидание $\beta > 0$ | `rng.exponential(mean=beta)` | Семантика параметра совпадает (`mean = beta`). |
| `np.random.randint(low, high)` | Целое из `[low, high)` (верхняя граница exclusive) | `rng.get_integer(low, high - 1)` | В `get_integer(min_val, max_val)` **обе границы inclusive** (`[min_val, max_val]`). Верхнюю границу нужно уменьшать на `1`. |
| `rng.choice(seq)` (равновероятный выбор, например `h_E` в `CHANNEL_MODEL`) | Выбор случайного элемента без весов | `seq[rng.get_integer(0, len(seq) - 1)]` | Равновероятный выбор индекса через `get_integer(0, len(seq) - 1)`. |
| `np.random.choice(states, p=weights)` (взвешенный выбор, например MMPP в `TRAFFIC_MODEL.py:512`) | Выбор с вероятностями / весами `weights` | `weighted_choice(rng, states, weights)` | Равномерный индекс не подходит. Используется выбор через `rng.uniform(0.0, sum(weights))` со строгим сравнением `u < cumulative` и пропуском нулевых весов (см. пример ниже). |
| Векторные генерации `size=N` (в `CHANNEL_MODEL`, `TRAFFIC_MODEL`) | Массив из `N` случайных чисел | `np.array([rng.normal(...) for _ in range(N)])` | Последовательный вызов в генераторе списков сохраняет детерминированный порядок чтения из потока. |

#### Взвешенный выбор состояния для модели трафика (`TRAFFIC_MODEL.py:512`)
Для переходов MMPP по вектору вероятностей/весов `weights` используется накопление суммы весов поверх `rng.uniform(0.0, total)`:

```python
import math
from typing import Sequence, TypeVar
from RNG import RandomProvider

T = TypeVar("T")

def weighted_choice(rng: RandomProvider, items: Sequence[T], weights: Sequence[float]) -> T:
    if len(items) == 0 or len(items) != len(weights):
        raise ValueError("items and weights must be non-empty and of equal length.")
    total = 0.0
    for w in weights:
        if math.isnan(w) or math.isinf(w) or w < 0.0:
            raise ValueError(f"Invalid weight value: {w}")
        total += w
    if total <= 0.0:
        raise ValueError("Total weight must be > 0.")

    u = rng.uniform(0.0, total)  # строго 0.0 <= u < total
    cumulative = 0.0
    last_positive_idx = -1
    for i, w in enumerate(weights):
        if w == 0.0:
            continue
        last_positive_idx = i
        cumulative += w
        if u < cumulative:  # строгое '<' гарантирует, что вес 0.0 никогда не сработает
            return items[i]
    return items[last_positive_idx]
```

**Пример с нулевым весом (`weights = [0.0, 1.0]`) и проверка на этапе M2:**
- При `items = [0, 1]` и `weights = [0.0, 1.0]` элемент с индексом `0` пропускается (`w == 0.0`), для индекса `1` выполняется `cumulative = 1.0`, а так как `rng.uniform(0.0, 1.0)` всегда возвращает число строго меньше `1.0`, всегда выбирается состояние `1`.
- В тестах этапа M2 для `TRAFFIC_MODEL` проверяются векторы весов `[0.0, 1.0]` и `[1.0, 0.0]`: как на граничных значениях (`u = 0.0` и `u = math.nextafter(1.0, 0.0)`), так и на серии из 10 000 выборок подтверждается, что переход в состояние с нулевым весом не происходит ни разу.

---

## 5. Проверка (Definition of Done)

1. Добавление и обновление `RNG.py` (v2.1.0) не изменяет существующие файлы симулятора и не нарушает работу Legacy-кода.
2. Локальными модульными тестами (`pytest`, `363/363 passed` на ревизии v2.1.0) подтверждены:
   - побитовая эквивалентность IEEE-754 `double` clean-room ядра `RngStream` (`MRG32k3a`) с живым `ns3::RngStream` на 38 960 значениях (сетка `5 × 8 × 7` и длинные трассы по 10 000 шагов);
   - математическое выравнивание `run_idx` на `(run_idx - 1) * 2^76` и отсутствие коллизии на границе `run_idx = 2^51` со следующим потоком;
   - суженная отсечка `bound / std >= 1e-3` в `normal()`, равномерное приближение `u * bound` при `bound / mean <= 2^-53` в `exponential()` (с учётом субнормальной зоны `float64`, включая `mean=1e308, bound=5e-16`), границы `Philox4x64`, защита от переполнения `uniform()` и точность `get_integer()` выше $2^{53}$;
   - защита от `NaN`/`Inf` и бесконечного цикла при `bound = 0.0`, потокобезопасность кэша матриц, а также независимость `StreamAllocator` от порядка регистрации и правило единственного владельца.