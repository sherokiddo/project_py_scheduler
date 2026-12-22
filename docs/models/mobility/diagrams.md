# Диаграммы MOBILITY_MODEL

## Создание модели и шаг движения

```mermaid
sequenceDiagram
    participant UE as UserEquipment
    participant F as MobilityInterface
    participant R as StreamAllocator
    participant M as Модель движения
    UE->>F: create(model, ue, rng)
    F->>M: Конструктор с UE и rng
    opt Получен или создан StreamAllocator
        M->>R: get_provider(MOBILITY, purpose, UE_ID)
        opt Ключ уже занят
            M->>R: Повторить с суффиксом INSTANCE=N
        end
        R-->>M: Провайдер для UE
    end
    M->>M: Начальная скорость и направление
    UE->>M: update(time_ms)
    M-->>UE: position, velocity, direction
    UE->>UE: Применить положение и обновить расстояния
```

Случайные величины при инициализации и на последующих шагах берутся из сохранённого провайдера модели. Если `rng` не передан, базовый конструктор создаёт свой аллокатор.

### Классы моделей

```mermaid
classDiagram
    direction TB

    MobilityInterface ..> MapBorders : границы карты
    MobilityInterface ..> StreamAllocator : выделение RNG для UE
    MobilityInterface <|-- RandomWalkModel
    MobilityInterface <|-- RandomWaypointModel
    MobilityInterface <|-- RandomDirectionModel
    MobilityInterface <|-- GaussMarkovModel
    MobilityInterface <|-- DiagonalWalkModel
```

## Пауза в RandomDirection и DiagonalWalk

```mermaid
stateDiagram-v2
    [*] --> MOVING
    MOVING : Обновление позиции
    PAUSED : Скорость равна нулю
    MOVING --> PAUSED : Достигнута цель
    PAUSED --> MOVING : Время паузы истекло
```

- [Интерфейс модуля](README.md)
