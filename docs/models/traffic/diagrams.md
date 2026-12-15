# Диаграммы TRAFFIC_MODEL

## Генерация трафика по TTI

```mermaid
sequenceDiagram
    participant SM as SimulationManager
    participant G as Генератор трафика
    participant M as Модель UE или bearer
    participant B as Буфер БС
    SM->>G: generate_packets(ue_id, current_time, update_interval)
    G->>M: generate_traffic(ue_id, current_time, update_interval)
    M-->>G: list[Packet]
    G->>G: Обновить статистику
    G-->>SM: list[Packet]
    SM->>B: add_packet(ue_id, packet)
```

У Poisson аллокатор выделяет потоки `INTERVAL` и `SIZE`. OnOff и MMPP используют `STATE` для переходов и `PACKET` для генерации пакетов. Periodic и ConstBitrate работают без случайной генерации.

## Модели трафика

```mermaid
classDiagram
    direction LR

    class TrafficModelFactory {
        +create_model()
    }

    class ITrafficModel {
        +generate_traffic()
    }

    TrafficModelFactory ..> ITrafficModel : создаёт модель
    ITrafficModel <|-- PoissonModel
    ITrafficModel <|-- OnOffModel
    ITrafficModel <|-- MMPPModel
    ITrafficModel <|-- PeriodicModel
    ITrafficModel <|-- ConstBitrateModel
```

## Генераторы и профили UE

```mermaid
classDiagram
    direction LR

    SimpleGenerator --> ITrafficModel : одна модель на UE
    PacketManager --> TrafficStatistics : обновляет
    PacketManager --> UeTrafficProfile : хранит профиль UE
    UeTrafficProfile --> Bearer : хранит потоки трафика UE
    Bearer --> ITrafficModel : использует модель
```

## Фазы OnOff

```mermaid
stateDiagram-v2
    state InitialPhase <<choice>>
    [*] --> InitialPhase
    InitialPhase --> ON : выбрана фаза ON
    InitialPhase --> OFF : выбрана фаза OFF
    ON : Генерация пакетов при положительной интенсивности
    OFF : Пакеты не генерируются
    ON --> OFF : истекло время ON
    OFF --> ON : истекло время OFF
```

- [Интерфейс модуля](README.md)
