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

У Poisson аллокатор выделяет потоки `INTERVAL` и `SIZE`. У OnOff используется `STATE`, у MMPP — `STATE` и `PACKET`. Periodic и ConstBitrate работают без случайной генерации.

## Классы и состояния

![Классы Traffic](assets/traf.svg)

![Фазы OnOff](assets/traffic_states.svg)

- [Интерфейс модуля](README.md)
- [Архитектура model/file](../specs/INT-MF-001.md)
