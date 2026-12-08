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
    opt rng — StreamAllocator
        M->>R: get_provider(MOBILITY, purpose, UE_ID)
        R-->>M: Провайдер для UE
    end
    M->>M: Начальная скорость и направление
    UE->>M: update(time_ms)
    M-->>UE: position, velocity, direction
    UE->>UE: Применить положение и обновить расстояния
```

Случайные величины при инициализации и на последующих шагах берутся из сохранённого провайдера модели. Если `rng` не передан, базовый конструктор создаёт свой аллокатор.

## Классы и состояния

![Классы Mobility](assets/mobil.svg)

![Пауза движения](assets/mobility_states.svg)

- [Интерфейс модуля](README.md)
- [Архитектура model/file](../specs/INT-MF-001.md)
