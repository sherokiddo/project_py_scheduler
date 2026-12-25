# Диаграммы модуля RNG

> Ответственный: Шаимов Богдан | Проверено по коду: `RNG.py` (v2.1.0)

## 1. Структура классов и контрактов модуля (`RNG.py` v2.1.0)

Фасад `RandomGenerator` реализует внешний контракт `RandomProvider` и лениво инициализирует единственный изолированный поток `_stream` через внутренний контракт `UniformEngine` по выбранной стратегии из словаря `_ENGINES`. Реестр `StreamAllocator` управляет бесколлизионной выдачей потоков по ключу `(domain, purpose, entity_id)` через хеширование `blake2b`.

```mermaid
classDiagram
    class UniformEngine {
        <<Protocol>>
        +rand_u01() float
    }

    class RandomProvider {
        <<Protocol>>
        +uniform(min_val, max_val) float
        +normal(mean, variance, bound) float
        +exponential(mean, bound) float
        +get_integer(min_val, max_val) int
    }

    class RngStream {
        +int seed
        +int stream_idx
        +int run_idx
        +list~int~ state
        -_build_cache()$ None
        -_jump_steps(state, steps)$ list~int~
        +rand_u01() float
    }

    class PhiloxStream {
        +int seed
        +int stream_idx
        +int run_idx
        +list~int~ key
        +list~int~ counter
        +rand_u01() float
    }

    class RandomGenerator {
        +int seed
        +int base_stream_idx
        +int run_idx
        +str engine
        -UniformEngine _stream
        -tuple _normal_cache
        -_get_stream() UniformEngine
        +uniform(min_val, max_val) float
        +normal(mean, variance, bound) float
        +exponential(mean, bound) float
        +get_integer(min_val, max_val) int
    }

    class StreamAllocator {
        +int seed
        +int run_idx
        +str engine
        -dict _registry
        -dict _idx_to_key
        -set _allocated_keys
        +allocate_stream_idx(domain, purpose, entity_id) int
        +get_provider(domain, purpose, entity_id) RandomGenerator
        +get_registered_streams() dict
    }

    RngStream ..|> UniformEngine : реализует
    PhiloxStream ..|> UniformEngine : реализует
    RandomGenerator ..|> RandomProvider : реализует
    RandomGenerator "1" *-- "0..1" UniformEngine : лениво создаёт _stream
    StreamAllocator ..> RandomGenerator : создаёт с уникальным base_stream_idx
```


## 2. Сценарий вызова `RandomGenerator.normal()`

Показаны строгая валидация параметров (`NaN`/`Inf`, `variance`, `bound`, порог `bound / std >= 1e-3`), ленивая инициализация изолированного потока `_stream` и работа кэша пары чисел Бокса — Мюллера `_normal_cache`.

```mermaid
sequenceDiagram
    autonumber
    participant Caller as Модель (Потребитель)
    participant RG as RandomGenerator
    participant Engine as RngStream / PhiloxStream

    Note over Caller,RG: Вызов №1 (изолированный поток _stream ещё не создан)
    Caller->>RG: normal(mean=0.0, variance=1.0, bound=3.0)
    RG->>RG: Валидация float (не NaN/Inf), variance >= 0, bound > 0, bound / std >= 1e-3
    RG->>RG: _get_stream()
    alt _stream is None
        RG->>Engine: __init__(seed, base_stream_idx, run_idx)
        Engine-->>RG: экземпляр UniformEngine
    end
    loop Пока не выполнено 0 < w <= 1.0 и |x - mean| <= bound
        RG->>Engine: rand_u01()
        Engine-->>RG: u1
        RG->>Engine: rand_u01()
        Engine-->>RG: u2
        RG->>RG: Расчёт (x1, x2) по методу Бокса — Мюллера
    end
    RG->>RG: Сохранить (y, v2) в _normal_cache
    RG-->>Caller: Возврат x1 (float)

    Note over Caller,RG: Вызов №2 (используется второе число из _normal_cache)
    Caller->>RG: normal(mean=0.0, variance=1.0, bound=3.0)
    RG->>RG: Извлечь (y, v2) из _normal_cache и вычислить x2
    alt |x2 - mean| <= bound
        RG-->>Caller: Возврат x2 (float)
    else |x2 - mean| > bound
        RG->>Engine: Генерация новой пары через rand_u01()
        RG-->>Caller: Возврат нового значения (float)
    end
```

## 3. Схема целевой интеграции через StreamAllocator (TO-BE, Этап M2 / `#57`)

```mermaid
flowchart LR
    SM["SimulationManager"] -->|"Инициализирует"| SA["StreamAllocator\n(seed, run_idx, engine)"]
    SA -->|"get_provider('MOBILITY', 'WAYPOINT', ue_id)"| MOB["MobilityModel\n(rng: RandomProvider)"]
    SA -->|"get_provider('CHANNEL', 'SHADOW_FADING', ue_id)"| CH["ChannelModel\n(rng: RandomProvider)"]
    SA -->|"get_provider('TRAFFIC', 'INTERARRIVAL', ue_id)"| TR["TrafficModel\n(rng: RandomProvider)"]
```

## 4. Ссылки на исходники

- `RNG.py::UniformEngine`, `RNG.py::RandomProvider` — протоколы модуля.
- `RNG.py::RngStream` — clean-room ядро `MRG32k3a` (`_build_cache`, `_jump_steps`, `_mul_matrix_mod`, `_apply_matrix_mod`, `rand_u01`).
- `RNG.py::PhiloxStream` — ядро `Philox4x64` (`_philox_round`, `_mulhilo`, `rand_u01`).
- `RNG.py::RandomGenerator` — фасад распределений (`_get_stream`, `uniform`, `normal`, `exponential`, `get_integer`).
- `RNG.py::StreamAllocator` — централизованный реестр и аллокатор потоков (`allocate_stream_idx`, `get_provider`, `get_registered_streams`).
