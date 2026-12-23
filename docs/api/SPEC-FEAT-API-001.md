# SPEC-FEAT-API-001 — API-модуль: контракт и интерфейсы

**Ответственный:** Александр К. (ziggy-ak)
**Статус:** Актуально (архитектура v2)
**Обновлено:** 20-12-2026
**Связано:** планёрки (24.10, 29.10, 12.11, 19.11), Code Review (07.11), интеграция с `SIMULATION_MANAGER` (20.12)

---

## История версий

| Версия | Дата | Автор | Описание изменений |
|--------|------|-------|--------------------|
| 0.1 | 08-11-2026 | Александр К. | Первоначальная спецификация. Архитектура v2, DI через `runner_factory`, контракты `ISimulationAPI` и `ISimulationRunner`, DTO `SimulationSpec` с полями `scenario`, `traffic`, `mobility_model`. Валидация разделена на инварианты (`__post_init__`) и совместимость (`API.validate()`). |
| 0.2 | 15-12-2026 | Александр К. | Круг 1.2: добавлены `get_default_spec(scenario)` и `get_qos_preset()` в `ISimulationAPI`. В Runner реализован QoS-пресет (`_QOS_PRESET`, три bearer'а: QCI 1/5/9, доли 20/20/60). В `StatsConfig` добавлено поле `qos_level`. Runner выводит `use_simple_buffer` из сценария для `qos`. |
| 0.3 | 20-12-2026 | Александр К. | Круг 2: добавлены DTO `BearerProfile` и `UEProfile` (оба `frozen=True`). В `SimulationSpec` добавлено поле `traffic_profiles: Optional[List[UEProfile]]`. В Runner реализована трёхуровневая логика `_setup_traffic` (кастомные профили > пресет > одна модель). Метод `_collect_model_params` собирает только заданные параметры модели. Обновлены интеграционные тесты после мерджа `SIMULATION_MANAGER`. |

---

## 1. Назначение и архитектурная цепочка

API-модуль — прослойка между внешними интерфейсами (CLI, FastAPI) и ядром симулятора. Он принимает `SimulationSpec`, валидирует его, передаёт в `SimulationRunner` и возвращает `SimulationResult`.

**Ключевое требование (архитектура v2):**
API не занимается созданием объектов ядра. Сборка сценария вынесена в `SimulationRunner`. `SimulationManager` остаётся оркестратором TTI-цикла.

### Целевая цепочка вызовов

```mermaid
flowchart TB
    CLI["CLI / Web"]
    API["SimulationAPI<br/>(ISimulationAPI)"]
    Runner["SimulationRunner<br/>(ISimulationRunner)"]
    SM["SimulationManager<br/>(ISimulationManager)"]
    CORE["Ядро<br/>(BS, UE, Scheduler, Grid, Stats)"]

    CLI -->|"SimulationSpec"| API
    API -->|"runner.run(spec)"| Runner
    Runner -->|"создаёт объекты и передаёт"| SM
    Runner -->|"импортирует напрямую"| CORE
    SM -->|"крутит TTI-цикл"| CORE
    API -.->|"читает CSV"| CORE
```

---

## 2. Архитектура и разделение ответственности

### 2.1. Роли модулей

```mermaid
classDiagram
    class SimulationAPI {
        -runner_factory: Callable
        +run(spec) SimulationResult
        +validate(spec) List~str~
        +get_default_spec(scenario) SimulationSpec
        +get_qos_preset() List~Dict~
        +list_scenarios() List~str~
        +list_algorithms() List~str~
        +list_channel_models() List~str~
        +list_traffic_models() List~str~
        +list_mobility_models() List~str~
    }

    class ISimulationRunner {
        <<interface>>
        +run(spec) str
        +list_algorithms() List~str~
        +get_qos_preset() List~Dict~
    }

    class SimulationRunner {
        +run(spec) str
        -_build_bs(spec) BaseStation
        -_build_ues(spec, bs) UECollection
        -_build_grid(spec, bs) RES_GRID_LTE
        -_build_scheduler(spec, grid, bs) Scheduler
        -_build_stats(spec, scheduler) StatsManager
        -_setup_traffic(sm, ues, spec) None
        -_collect_model_params(bearer) dict
    }

    class SimulationManager {
        +set_base_station(bs)
        +set_ue_collection(ues)
        +set_lte_grid(grid)
        +set_scheduler(scheduler)
        +set_stats_manager(stats)
        +start_simulation()
    }

    SimulationAPI --> ISimulationRunner : создаёт через фабрику
    ISimulationRunner <|.. SimulationRunner
    SimulationRunner --> SimulationManager : передаёт готовые объекты
    SimulationRunner --> Core : импортирует напрямую
    SimulationManager --> Core : вызывает методы в TTI-цикле
```

| Модуль | Роль | Зона ответственности |
|--------|------|---------------------|
| `SimulationAPI` | Фасад | Валидация, парсинг результатов, делегирование в Runner. Не знает про ядро. |
| `SimulationRunner` | Composition Root | Создаёт объекты ядра (BS, UE, Grid, Scheduler, Stats), настраивает модели, передаёт в SM. |
| `SimulationManager` | Оркестратор | Получает готовые объекты через сеттеры. Крутит цикл `for tti in range(duration)`. |
| Ядро | Исполнение | `BS_MODULE`, `UE_MODULE`, `SCHEDULER`, `RES_GRID`, `TRAFFIC_MODEL`, `MOBILITY_MODEL`, `CHANNEL_MODEL`. |

### 2.2. Принципы

1. **API не создаёт объекты ядра.** Сборка вынесена в Runner.
2. **Runner не валидирует.** Он считает `spec` уже проверенным. Валидация — зона API.
3. **Единый источник истины.** Списки алгоритмов, моделей, сценариев берутся из фабрик ядра через `list_*()`. Хардкод запрещён.
4. **Обратная совместимость.** Новые поля в `SimulationSpec` опциональны и по умолчанию `None`. Старый код работает без изменений.

---

## 3. Публичные интерфейсы

### 3.1. `ISimulationAPI` (ABC)

Единственный контракт, который видит внешний потребитель (CLI, FastAPI).

```python
class ISimulationAPI(ABC):
    @abstractmethod
    def run(self, spec: SimulationSpec) -> SimulationResult: ...

    @abstractmethod
    def validate(self, spec: SimulationSpec) -> List[str]: ...

    @abstractmethod
    def get_default_spec(self, scenario: str = "simple") -> SimulationSpec: ...

    @abstractmethod
    def get_qos_preset(self) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def list_scenarios(self) -> List[str]: ...

    @abstractmethod
    def list_algorithms(self) -> List[str]: ...

    @abstractmethod
    def list_channel_models(self) -> List[str]: ...

    @abstractmethod
    def list_traffic_models(self) -> List[str]: ...

    @abstractmethod
    def list_mobility_models(self) -> List[str]: ...
```

### 3.2. `ISimulationRunner` (ABC)

Контракт для API. Скрывает сборку сценария.

```python
class ISimulationRunner(ABC):
    @abstractmethod
    def run(self, spec: SimulationSpec) -> str:
        """Собирает сценарий, запускает SM, возвращает file_prefix."""
        ...

    @abstractmethod
    def list_algorithms(self) -> List[str]: ...

    @abstractmethod
    def get_qos_preset(self) -> List[Dict]: ...
```

### 3.3. Dependency Injection

`SimulationAPI` принимает фабрику, а не готовый объект.

```python
class SimulationAPI(ISimulationAPI):
    def __init__(self, runner_factory: Callable[[], ISimulationRunner]):
        self._runner_factory = runner_factory
```

Bootstrap происходит во внешней точке сборки (в CLI или в тесте):

```python
api = SimulationAPI(runner_factory=lambda: SimulationRunner())
```

---

## 4. Конфигурация `SimulationSpec`

### 4.1. Явная граница сценариев

| Сценарий | Буфер | Трафик | Назначение |
|----------|-------|--------|------------|
| `simple` | `SimpleBufferManager` | Одна модель на всех | Базовая проверка планировщика |
| `qos` | `LayeredBufferManager` | Пресет или кастомные профили | Многопоточный трафик, QoS |

### 4.2. Поля `SimulationSpec`

**Общие параметры:**

| Поле | Тип | По умолчанию | Описание |
|------|-----|-------------|----------|
| `duration` | `int` | `5000` | Длительность симуляции (TTI) |
| `update_interval` | `int` | `1` | Интервал обновления позиций UE |
| `mobility_interval` | `int` | `500` | Интервал обновления мобильности |
| `channel_interval` | `int` | `1` | Интервал обновления SINR |
| `seed` | `Optional[int]` | `None` | Сид для детерминизма |
| `verbose` | `bool` | `False` | Флаг логирования |
| `scenario` | `str` | `"simple"` | Сценарий (`simple` или `qos`) |
| `mobility_model` | `str` | `"RandomWaypoint"` | Модель движения |

**Вложенные конфиги:**

| Поле | Тип | Описание |
|------|-----|----------|
| `bs` | `BSConfig` | Параметры базовой станции |
| `ues` | `UEConfig` | Параметры пользователей |
| `scheduler` | `SchedulerConfig` | Параметры планировщика |
| `stats` | `StatsConfig` | Параметры сбора статистики |
| `traffic` | `TrafficConfig` | Глобальные параметры трафика |
| `traffic_profiles` | `Optional[List[UEProfile]]` | Кастомные профили (круг 2) |

### 4.3. Эволюция управления трафиком: три уровня

```mermaid
flowchart TD
    subgraph L1["Уровень 1 - Пресет (круг 1.2)"]
        A1["_QOS_PRESET в Runner"]
        A2["Одинаковый набор для всех UE"]
    end

    subgraph L2["Уровень 2 - Дефолт + переопределение (круг 2.1)"]
        B1["get_default_spec возвращает пресет"]
        B2["traffic_profiles в SimulationSpec"]
        B3["profiles не задан - пресет. Задан - кастом"]
    end

    subgraph L3["Уровень 3 - Полный контроль (круг 2.2)"]
        C1["BearerProfile с параметрами модели"]
        C2["Интерактив или файл собирает профиль"]
    end

    L1 --> L2
    L2 --> L3
```

| Уровень | Круг | Где живёт конфигурация | Что доступно пользователю | Статус |
|---------|------|----------------------|---------------------------|--------|
| 1. Пресет | 1.2 | `_QOS_PRESET` в Runner | Только выбор сценария | Готово |
| 2. Дефолт + переопределение | 2.1 | `get_default_spec` + `traffic_profiles` | Свои наборы на UE, интенсивности | Готово |
| 3. Полный контроль | 2.2 | Полностью в DTO | Любые модели с параметрами | В процессе |

### 4.4. Приоритет конфигурации трафика в Runner

```
Если  traffic_profiles задан   ->  используем кастомные профили
Иначе если  scenario == "qos"  ->  используем _QOS_PRESET
Иначе                          ->  одна модель из TrafficConfig для всех
```

### 4.5. Новые DTO (круг 2)

**`BearerProfile`** — профиль одного потока трафика. Неизменяемый.

| Поле | Тип | Обязательное | Описание |
|------|-----|-------------|----------|
| `qci` | `int` | Да | QoS Class Identifier (1-9) |
| `model_type` | `str` | Да | Тип модели трафика |
| `packet_rate` | `Optional[float]` | Нет | Для `Poisson` |
| `duration_on` | `Optional[float]` | Нет | Для `OnOff` |
| `duration_off` | `Optional[float]` | Нет | Для `OnOff` |
| `packet_interval` | `Optional[float]` | Нет | Для `Periodic` (мс) |
| `packet_size` | `Optional[int]` | Нет | Для `Periodic` / `ConstBitrate` (байты) |
| `bitrate` | `Optional[str]` | Нет | Для `ConstBitrate` |

**`UEProfile`** — профиль одного UE. Неизменяемый.

| Поле | Тип | Обязательное | Описание |
|------|-----|-------------|----------|
| `ue_id` | `int` | Да | Идентификатор пользователя |
| `bearers` | `Tuple[BearerProfile, ...]` | Да | Набор потоков |

**Причины `frozen=True`:**
- Профили проходят через несколько слоёв (API, Runner, SM, PacketManager). Мутация на любом из них привела бы к рассинхрону.
- Упрощает отладку: созданный профиль гарантированно не изменится.

---

## 5. Валидация (разделение контракта)

### 5.1. Уровни валидации

| Уровень | Где | Что проверяет | Результат |
|---------|-----|--------------|-----------|
| Инварианты | `__post_init__` DTO | Типизация, диапазоны, обязательные поля | `ValueError` при создании объекта |
| Совместимость | `API.validate()` | Существует ли алгоритм, валидна ли модель, совместим ли сценарий | `List[str]` с диагностикой |
| Запуск | `API.run()` | Если `validate()` вернул ошибки | Исключение до передачи в Runner |

### 5.2. Инварианты профилей (круг 2)

- `traffic_profiles` допустим только при `scenario == "qos"`
- Количество профилей совпадает с `ues.count`
- `ue_id` уникальны и в диапазоне `[1, ues.count]`
- В каждом `UEProfile`: не более 8 `bearers` (лимит LTE на DRB)
- В каждом `UEProfile`: `qci` уникальны (один QCI = один bearer на UE)

### 5.3. Ограничения ядра, зашитые в валидацию

Из цепочки `setup_traffic_profiles -> PacketManager.set_model -> UeTrafficProfile.add_bearer`:

- Максимум 8 DRB на UE (больше — `ValueError` из `add_bearer`)
- Один QCI = один bearer на UE, дубли недопустимы
- Для QCI 1-4 (GBR) профили `gbr/mbr` подтягиваются автоматически из `GLOBALS.QCI_PROFILES`
- `deadline` пакета ставится из Packet Delay Budget соответствующего QCI, а не из `ttl`

---

## 6. Результат `SimulationResult`

API формирует результат только из файлов (CSV/JSON). Парсинг осуществляется приватным методом `_parse_stats_files`.

| Поле | Тип | Описание |
|------|-----|----------|
| `duration_tti` | `int` | Длительность прогона |
| `algorithm` | `str` | Алгоритм планирования |
| `num_ues` | `int` | Количество пользователей |
| `jain_fairness` | `Optional[float]` | Индекс Jain (может быть `None` при `stats.enabled=False`) |
| `avg_cell_throughput_kbps` | `float` | Средний throughput |
| `avg_spectral_efficiency` | `float` | Спектральная эффективность |
| `avg_prb_utilization_pct` | `float` | Загрузка PRB |
| `csv_path` | `Optional[str]` | Путь к основному CSV |
| `detailed_csv_path` | `Optional[str]` | Путь к детальному CSV |

---

## 7. Требования к интеграции

### 7.1. `SimulationManager` (зона Саши)

| Требование | Статус |
|-----------|--------|
| Сеттер `set_lte_grid(grid)` для передачи готовой ресурсной сетки | Выполнено (20.12) |
| Сеттер `set_scheduler(scheduler)` принимает готовый объект планировщика | Выполнено (20.12) |
| Сеттер `set_stats_manager(stats)` принимает готовый объект статистики | Выполнено (20.12) |
| Удаление создания `RES_GRID` и `Scheduler` из `start_simulation()` | Выполнено (20.12) |
| `_check_required_parameters` проверяет `self.scheduler is None`, а не `sched_config.algorithm` | Выполнено (20.12) |

### 7.2. `SCHEDULER` (зона Тимура)

| Требование | Статус |
|-----------|--------|
| `available_algorithms()` возвращает все имена, которые реально создаёт фабрика `create()` | Выполнено (ноябрь) |

### 7.3. `BS_MODULE` и `UE_MODULE`

Требований нет. Runner использует существующие конструкторы и методы.

### 7.4. Глобальное состояние

`SimulationRunner` сбрасывает глобальное состояние перед каждым запуском:

| Что сбрасывается | Зачем |
|-----------------|-------|
| `GLOBALS.SEED` | Фиксируется или обнуляется для изоляции прогонов |
| `GLOBALS.CURRENT_TIME` | Начинается с 0 |
| `ChannelModel.SHADOW_FADING_INFO` | Классовый словарь, живёт между прогонами |
| `ChannelModel.CHANNEL_COND_INFO` | Классовый словарь, живёт между прогонами |
| `ChannelModel.O2I_INFO` | Классовый словарь, живёт между прогонами |
| `MapBorders._instance` | Синглтон, нужен сброс перед новым запуском |

---

## 8. Единый источник истины

В `API_MODULE.py` запрещено хардкодить списки алгоритмов или моделей.

- `API.list_algorithms()` делегирует в `Runner.list_algorithms()`
- `Runner.list_algorithms()` делегирует в `SchedulerInterface.available_algorithms()`
- Аналогично для `list_channel_models`, `list_traffic_models`, `list_mobility_models`

---

## 9. Структура файлов

```
PyScheduler/
  API_MODULE.py           # API, DTO (Spec/Result), валидация
  ISimulationRunner.py    # ABC для Runner
  SIMULATION_RUNNER.py    # Сборщик (Composition Root)
  ISimulationManager.py   # ABC для SimulationManager
  SIMULATION_MANAGER.py   # Оркестратор TTI
docs/
    api/
      SPEC-FEAT-API-001.md   # Настоящий документ
```

---

## 10. Этапы реализации

| Этап | Описание | Статус |
|------|----------|--------|
| 1 | Переработка `SimulationSpec`: добавить `scenario`, `traffic`, `mobility_model` | Готово |
| 2 | Написание `ISimulationRunner` и `SIMULATION_RUNNER`: перенос логики из `TEST_MODULES` в методы `_build_*` | Готово |
| 3 | Рефакторинг `API_MODULE.py`: внедрение DI, удаление хардкода списков, делегирование в Runner | Готово |
| 4 | Синхронизация с `SIMULATION_MANAGER`: сеттеры для готовых объектов | Готово (20.12) |
| 5 | Исправление `available_algorithms()` в `SCHEDULER.py` | Готово |
| 6 | Круг 1.2: QoS-пресет, `get_default_spec(scenario)`, `get_qos_preset()`, `qos_level` | Готово |
| 7 | Круг 2.1: `BearerProfile`, `UEProfile`, `traffic_profiles`, три ветки в `_setup_traffic` | Готово |
| 8 | Интеграционные тесты на реальном `SimulationManager` | Готово (20.12) |
| 9 | Круг 3: пакетный запуск `run_batch`, формат файла сценариев | В проектировании |

---

## 11. Критерии готовности

- `API_MODULE.py` не импортирует ничего, кроме `ISimulationRunner` и стандартной библиотеки
- `SIMULATION_RUNNER.py` умеет собирать сценарии `simple` и `qos` (пресет и кастомные профили)
- `pytest` проходит (валидация, тесты с `FakeRunner`, тесты профилей)
- Схемы в документации отражают цепочку вызовов без вызовов через ABC
- Каждый прогон изолирован: глобальное состояние сбрасывается перед каждым запуском

### Ограничения изоляции и направление развития

Изоляция рассчитана на последовательные прогоны в одном процессе: `GLOBALS.SEED`,
`GLOBALS.CURRENT_TIME` и состояние `numpy.random` сбрасываются перед каждым запуском.
Параллельные batch-прогоны в одном процессе не поддерживаются — они разделяют
глобальное состояние и RNG. Направление развития: перенос состояния прогона в явный
run context, передаваемый в ядро и RNG-провайдеры; до этого параллельные прогоны
выполняются в отдельных процессах.

### Перспектива multi-cell

Текущий `SimulationSpec` описывает одну соту (`bs`, `ues`, `scheduler`). Перспективная
структура — `cells: List[CellConfig]`, где `CellConfig` объединяет БС, планировщик,
модели и буферы соты. Одиночная конфигурация интерпретируется как список из одной
соты, что сохраняет обратную совместимость публичного контракта.

### Контракт возврата результатов

`ISimulationRunner.run()` возвращает префикс файлов, а состав результатов восстанавливает
API. При расширении StatsManager и появлении realtime-телеметрии источник состава
результатов должен быть один (StatsManager/Runner), а не восстановление на стороне API.
Решение согласуется с владельцем статистики в рамках E1.