# Диаграммы CHANNEL_MODEL

## Расчёт SINR при прямом вызове

```mermaid
flowchart TD
    C["ChannelInterface (rng по желанию)"] --> M["Модель RMa, UMa или UMi"]
    M --> SC{"SC включён?"}
    SC -->|Нет| A["Обычные потери канала"]
    SC -->|Да, с current_position| B["Потери с пространственной корреляцией"]
    A --> S["Скалярный SINR"]
    B --> S
    S --> T{"TDL включён?"}
    T -->|Нет| X["Скаляр в дБ"]
    T -->|Да| Y["SINR по RB с выигрышем TDL"]
```

При использовании аллокатора `LARGE_SCALE` обслуживает потери, LOS/NLOS и затенение. `TDL` использует отдельное назначение для углов и фаз. Оба потока выделяются по UE и области модели БС.

Штатный вызов из `BaseStation` использует `ChannelInterface(bs=self)`. Для прямого расчёта SC передаются координаты UE через `current_position`. Подробности в [аудите](audit.md).

## Классы

```mermaid
classDiagram
    direction LR

    class ChannelInterface {
        +create()
    }

    class ChannelModel {
        +calculate_SINR()
    }

    class ChannelState {
        last_los_position
        last_sf_position
    }

    class TDLModel {
        +calculate_channel_gain()
    }

    ChannelInterface ..> ChannelModel : создаёт
    ChannelModel --> "0..*" ChannelState : состояние SC по UE
    ChannelModel --> TDLModel : частотные замирания
    ChannelModel <|-- RMaModel
    ChannelModel <|-- UMaModel
    ChannelModel <|-- UMiModel
    ChannelModel <|-- RMaModel_SC
    ChannelModel <|-- UMaModel_SC
    ChannelModel <|-- UMiModel_SC
```

- [Интерфейс модуля](README.md)
