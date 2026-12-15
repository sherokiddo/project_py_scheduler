# Аудит CHANNEL_MODEL

| ID | Объект | Состояние | Поведение |
| --- | --- | --- | --- |
| `AUD-CHN-001` | `ChannelInterface.get_conditions` | Исправлено | Фабрика содержит все шесть сценариев RMa, UMa, UMi и их SC-варианты. |
| `AUD-CHN-002` | `ChannelInterface.create` | Исправлено | Все шесть моделей создаются через `BaseStation` без явного `rng`. При первом случайном расчёте компонент использует переданный источник или создаёт свой аллокатор. |
| `AUD-CHN-003` | `ChannelInterface.get_available_conds` | Ограничение API | `get_available_conds()` выводит список в консоль и вызывается через класс. |
| `AUD-CHN-004` | `ChannelState.reset` | Ограничение жизненного цикла | `ChannelState.reset()` очищает отдельное состояние. Маршрут удаления UE в симуляторе его не вызывает. |
| `AUD-CHN-005` | `ChannelModel.__init__` | Исправлено | Обычные кэши LOS/SF/O2I принадлежат экземпляру Channel. SC разделяет состояния по `UE_ID`. |
| `AUD-CHN-006` | `ChannelModel._get_sigma_sf` | Ограничение API | В базовом вычислении используется условие `LOS` или `NLOS`. Внешние вызовы проходят через `calculate_SINR`. |
| `AUD-CHN-007` | `ChannelModel._calculate_path_loss` | Поведение модели | Итоговое затухание вычисляется при каждом вызове. Состояния LOS/NLOS, затенения и проникновения кэшируются по UE внутри экземпляра канала. |
| `AUD-CHN-008` | `ChannelModel._calculate_channel_condition` | Частично исправлено | LOS/NLOS хранится в кэше экземпляра. Периодическое обновление использует `GLOBALS.CURRENT_TIME`. |
| `AUD-CHN-009` | `ChannelModel._calculate_shadow_fading` | Исправлено | Shadow fading хранится у экземпляра модели и разделён по UE. |
| `AUD-CHN-010` | `ChannelModel._calculate_o2i_building_loss` | Исправлено на публичном входе | Фабрика отклоняет неизвестный O2I-профиль. Внутреннему методу передаются `low` или `high`. |
| `AUD-CHN-011` | `ChannelModel._calculate_o2i_car_loss` | Ограничение кэша | `O2I_INFO` обычной модели использует общее поле потерь для здания и автомобиля одного UE. В SC эти значения хранятся отдельно. |
| `AUD-CHN-012` | `ChannelModel.calculate_SINR` | Ограничение модели | Помеха задана как −95 дБм, дополнительный запас — 2 дБ. Ветвь SC в `calculate_SINR` работает при переданных координатах. |
| `AUD-CHN-013` | `ChannelModel._calculate_correlated_shadow_fading_sc` | Особенность модели | При смещении менее 0.01 м SC возвращает сохранённое затенение. |
| `AUD-CHN-014` | `ChannelModel._calculate_path_loss_sc` | Исправлено в модели | `calculate_SINR` выбирает `_calculate_path_loss_sc` при активной SC и конечных координатах `[x, y]`. |
| `AUD-CHN-015` | `ChannelModel._calculate_spatially_consistent_los` | Исправлено | После первого выбора LOS/NLOS состояние UE переходит к коррелированному обновлению. |
| `AUD-CHN-016` | `ChannelModel._calculate_o2i_building_loss_sc` | Доступно в SC | При `ue_class="indoor"` SC вызывает расчёт потерь здания. |
| `AUD-CHN-017` | `ChannelModel._calculate_o2i_car_loss_sc` | Доступно в SC | При `ue_class="car"` SC вызывает расчёт потерь автомобиля. |
| `AUD-CHN-018` | `TDLModel._jakes_sum_of_sinusoids` | Ограничение модели | Для временного отклика TDL использует `GLOBALS.CURRENT_TIME`. |
| `AUD-CHN-019` | `TDLModel._calculate_freq_response` | Ограничение жизненного цикла | TDL кэширует параметры по UE и условию канала. Отдельного публичного удаления состояния UE из TDL нет. |
| `AUD-CHN-020` | `TDLModel.calculate_channel_gain` | Особенность модели | TDL нормирует линейную мощность на среднюю и возвращает относительные замирания по RB. |
| `AUD-CHN-021` | `RMaModel_SC.__init__` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-022` | `RMaModel_SC._get_sigma_sf` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-023` | `RMaModel_SC._calculate_breakpoint_distance` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-024` | `RMaModel_SC._calculate_los_probability` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-025` | `RMaModel_SC._calculate_los_path_loss_time_based` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-026` | `RMaModel_SC._calculate_nlos_path_loss_time_based` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-027` | `RMaModel_SC._calculate_los_path_loss_sc` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-028` | `RMaModel_SC._calculate_nlos_path_loss_sc` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-029` | `RMaModel_SC._calculate_los_path_loss_base` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-030` | `UMaModel_SC.__init__` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-031` | `UMaModel_SC._calculate_breakpoint_distance` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-032` | `UMaModel_SC._calculate_los_probability` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-033` | `UMaModel_SC._calculate_los_path_loss_time_based` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-034` | `UMaModel_SC._calculate_nlos_path_loss_time_based` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-035` | `UMaModel_SC._calculate_los_path_loss_sc` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-036` | `UMaModel_SC._calculate_nlos_path_loss_sc` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-037` | `UMiModel_SC.__init__` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-038` | `UMiModel_SC._calculate_breakpoint_distance` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-039` | `UMiModel_SC._calculate_los_probability` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-040` | `UMiModel_SC._calculate_los_path_loss_time_based` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-041` | `UMiModel_SC._calculate_nlos_path_loss_time_based` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-042` | `UMiModel_SC._calculate_los_path_loss_sc` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |
| `AUD-CHN-043` | `UMiModel_SC._calculate_nlos_path_loss_sc` | Доступно в SC | Соответствующий SC-сценарий создаётся фабрикой. Расчёт с координатами выполняется через `calculate_SINR`. |

## Подключение к симуляции

- `BaseStation._init_channel_model()` вызывает `ChannelInterface(bs=self)`. В обычных сценариях канал рассчитывается с локальными источниками RNG.
- `UserEquipment.UPD_CH_QUALITY()` передаёт геометрию, но пропускает `current_position`, обязательную для SC. Этот метод также содержит собственные случайные ветви для высоты UE.
- При прямом создании модели с `StreamAllocator` тесты проверяют независимость UE, раздельные потоки Channel и TDL и работу всех шести режимов.
- При одинаковой области канала на общем аллокаторе используется номер экземпляра. Он предотвращает повторную выдачу ключа, но привязка номеров к БС с совпадающими координатами и частотой зависит от порядка создания. Для сохранения потока конкретной БС при перестановке нужен стабильный `BS_ID`.

[Интерфейс и способы проверки](README.md)
