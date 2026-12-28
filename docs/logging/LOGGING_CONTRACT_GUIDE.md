# Контракт логирования модулей симулятора (`LOGGING_CONTRACT_GUIDE.md`)
## Методичка для разработчиков модулей, владельцев точек запуска и авторов тестов

> **Цель документа:** Дать готовые шаблоны и правила подключения логирования для владельцев доменных модулей (`SCHEDULER`, `AMC`, `PDCCH`, `BS_MODULE`, `CHANNEL_MODEL`, `MOBILITY_MODEL`, `TRAFFIC_MODEL`, `STATS_MANAGER`, `HARQ` и др.) и точек сборки (`SIMULATION_MANAGER`, `SIMULATION_RUNNER`, `CLI`, `API_MODULE`).
>
> **Главный принцип (нулевая связность):** Рабочие модули симулятора **НЕ импортируют** `LOGGING_MANAGER.py` и не принимают кастомный `ILogger` в конструкторы. Они используют **только стандартный `import logging`** из Python stdlib. Управление сессией, файлами, фильтрами и `tqdm` целиком инкапсулировано на уровне точки запуска через `PyScheduler/LOGGING_MANAGER.py`.

---

## 1. Быстрый старт: кто и что импортирует

| Ваша роль | Импортируете `LOGGING_MANAGER`? | Что используете |
| :--- | :---: | :--- |
| **Владелец рабочего модуля** (`SCHEDULER`, `CHANNEL_MODEL`, `TRAFFIC_MODEL`, `BS_MODULE`, `MOBILITY_MODEL`, `AMC`, `STATS_MANAGER` и др.) | **НЕТ** | Только `import logging` и `logging.getLogger("pyscheduler.<module>")` |
| **Владелец точки запуска / оркестратора** (`SIMULATION_MANAGER`, `SIMULATION_RUNNER`, `CLI`) | **ДА** | `LoggingConfig`, `RunContext`, `configure_run_logging(...)` через `with` или `try/finally` |
| **Автор unit-тестов доменного модуля** | **НЕТ** | Стандартную фикстуру `caplog` из `pytest` |

```mermaid
flowchart LR
    subgraph CORE["Рабочие модули (stdlib logging only)"]
        M1["SCHEDULER.py\npyscheduler.scheduler"]
        M2["CHANNEL_MODEL.py\npyscheduler.channel"]
        M3["BS_MODULE.py\npyscheduler.buffer"]
    end

    subgraph ENTRY["Точка запуска (LOGGING_MANAGER.py)"]
        CFG["configure_run_logging(config, ctx)"]
        ROOT["Логгер 'pyscheduler'\npropagate = False"]
        FH["FileHandler (UTF-8)\nRunIdFilter"]
        CH["Console / tqdm Handler\nRunIdFilter"]
    end

    M1 --> ROOT
    M2 --> ROOT
    M3 --> ROOT
    CFG -.->|"настраивает и закрывает"| ROOT
    ROOT --> FH --> FILE["output_dir/simulation.log"]
    ROOT --> CH --> TERM["stderr / tqdm.write()"]
```

---

## 2. Инструкция для владельцев рабочих модулей

### 2.1. Таблица официальных имён логгеров

Объявляйте логгер один раз на уровне модуля со строгим именем из иерархии `pyscheduler.*`:

| Модуль / подсистема | Имя логгера | Короткий ключ для `module_levels` |
| :--- | :--- | :--- |
| Оркестрация цикла (`SIMULATION_MANAGER`) | `"pyscheduler.sim"` | `"sim"` |
| Сбор статистики (`STATS_MANAGER`) | `"pyscheduler.stats"` | `"stats"` |
| Планировщик ресурсов (`SCHEDULER`) | `"pyscheduler.scheduler"` | `"scheduler"` |
| Адаптивная модуляция и кодирование (`AMC`) | `"pyscheduler.amc"` | `"amc"` |
| Канал управления (`PDCCHManager`) | `"pyscheduler.pdcch"` | `"pdcch"` |
| Буферы БС (`SimpleBuffer` / `LayeredBuffer`) | `"pyscheduler.buffer"` | `"buffer"` |
| Радиоканал (`CHANNEL_MODEL`) | `"pyscheduler.channel"` | `"channel"` |
| Мобильность (`MOBILITY_MODEL`, `UE_MODULE`) | `"pyscheduler.mobility"` | `"mobility"` |
| Генерация трафика (`TRAFFIC_MODEL`) | `"pyscheduler.traffic"` | `"traffic"` |
| Окружение и геометрия (`ENVIRONMENT`) | `"pyscheduler.env"` | `"env"` |
| Гибридный ARQ (`HARQ`) | `"pyscheduler.harq"` | `"harq"` |

*(Допускаются вложенные подлоггеры, например `"pyscheduler.scheduler.pdcch"` — они автоматически наследуют порог родителя `"scheduler"`, если для них не задан собственный уровень.)*

---

### 2.2. Шаблон подключения в рабочем модуле (copy-paste)

```python
import logging

# 1. Один модульный логгер в шапке файла (никаких if logger is None)
logger = logging.getLogger("pyscheduler.scheduler")


class ProportionalFairScheduler:
    def schedule_tti(self, tti: int, ues: list, run_id: str | None = None) -> dict:
        # 2. Горячий путь (5 000 - 50 000 TTI): ТОЛЬКО ленивое %-форматирование (БЕЗ f-строк!)
        for ue in ues:
            logger.debug(
                "Candidate UE=%d metric=%.4f cqi=%d",
                ue.UE_ID,
                ue.pf_metric,
                ue.cqi,
                extra={"run_id": run_id, "tti": tti, "ue_id": ue.UE_ID},
            )

        # 3. Тяжёлая отладочная сводка — строго под защитой isEnabledFor()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "RBG allocation dump: %s",
                self._build_compact_rbg_summary(),
                extra={"run_id": run_id, "tti": tti},
            )

        return {}
```

> **Примечание про `extra`:** Если на этапе миграции модуль ещё не знает `run_id` / `tti`, допустим прямой вызов `logger.debug("UE=%d CQI=%d", ue_id, cqi)` — при одиночном прогоне запись штатно попадёт в лог с полями `run=- | tti=-`. Для важных диагностических событий (`WARNING` и выше) и для конкурентных прогонов контекст передаётся явно через `extra` (или через `session.get_adapter(...)`).

---

### 2.3. Стандартные поля `extra` (контракт записи)

Форматтер `LOGGING_MANAGER` автоматически распознаёт и выводит в структурированные колонки следующие ключи `extra`:

| Ключ в `extra` | Тип | Назначение | Пример в логе |
| :--- | :--- | :--- | :--- |
| `"run_id"` | `str \| None` | Идентификатор прогона (изолирует параллельные прогоны) | `run=exp_01` (или `run=-`) |
| `"tti"` | `int \| None` | Номер текущего TTI (`None` до старта / после цикла) | `tti=0042` (или `tti=-`) |
| `"event_code"` | `str` | Стабильный машинный код события в `UPPER_SNAKE_CASE` | `event=STATS_TTI_MISMATCH` |
| `"ue_id"` | `int \| str` | Идентификатор абонента (опционально) | `ue_id=7` |
| `"bs_id"` | `int \| str` | Идентификатор базовой станции (опционально) | `bs_id=1` |
| `"bearer_id"` | `int \| str` | Идентификатор радиоканала DRB (опционально) | `bearer_id=2` |

Пример итоговой строки в `simulation.log`:
```text
2026-12-23 22:10:15.104 | WARNING  | run=exp_01 | tti=0042 | pyscheduler.stats | event=STATS_TTI_MISMATCH | ue_id=7 | Stale snapshot ignored: got_tti=41
```

---

### 2.4. Правила выбора уровня и разграничение со `StatsManager`

Уровень лога отражает **здоровье программы-симулятора**, а **не** радиоусловия моделируемой LTE-сети:

| Уровень | Когда использовать | Что сюда писать ЗАПРЕЩЕНО |
| :--- | :--- | :--- |
| **`DEBUG`** | Пошаговая трассировка TTI: расчёт приоритетов, выбор MCS/PRB, отказ по CCE, drop/expire пакета. | Неограниченные дампы полных матриц `RBG × UE`. |
| **`INFO`** | Редкие вехи жизненного цикла: старт прогона, параметры сценария, завершение, пути экспорта. | **Любые сообщения, повторяющиеся на каждом TTI.** |
| **`WARNING`** | Аномалия симулятора, при которой расчёт продолжим: устаревший снимок, сбой необязательного коллектора, fallback режима. | Штатные явления LTE под нагрузкой (`CQI=0`, нехватка CCE, переполнение буфера абонента) — это метрики `StatsManager` или `DEBUG`. |
| **`ERROR`** | Сбой операции, нарушение контракта модуля, ошибка I/O, невалидные данные. | `logger.error(str(exc))` без traceback или тихое проглатывание ошибки. |
| **`CRITICAL`** | Поломка инварианта ядра, делающая численные результаты недостоверными (двойная аллокация одного PRB, отрицательный размер буфера). | Обычные ошибки пользовательского конфига (`ValueError` валидации). |

---

### 2.5. Как правильно логировать исключения

Внутри блока `except` **всегда** используйте `logger.exception(...)` (сохраняет полный `Traceback`), после чего пробрасывайте невосстановимую ошибку через `raise`:

```python
try:
    packets, n_bytes = buffer_manager.get_packets(grants)
except Exception:
    logger.exception(
        "Buffer extraction failed: ue_id=%s grants=%s",
        ue_id,
        grants,
        extra={
            "event_code": "BUFFER_EXTRACT_FAILED",
            "run_id": run_id,
            "tti": tti,
            "ue_id": ue_id,
        },
    )
    raise
```

*(Если объект исключения `exc` логируется вне блока `except`, передавайте `exc_info=exc`.)*

---

## 3. Инструкция для владельцев точек запуска (`Runner`, `CLI`, автономные скрипты)

Точка сборки прогона — **единственный** владелец лог-сессии. Она создаёт сессию **до** инициализации/валидации моделей ядра и гарантированно закрывает её через контекстный менеджер `with` (или в `finally`).

### 3.1. Сквозной сценарий `CLI → SimulationAPI → SimulationRunner → SimulationManager`

В целевой архитектуре симулятора (в связке с единым контекстом прогона `#87`) роли распределены строго по слоям:

```mermaid
sequenceDiagram
    participant CLI as CLI / FastAPI / Batch
    participant API as SimulationAPI
    participant RUN as SimulationRunner (Composition Root)
    participant LOG as LOGGING_MANAGER
    participant SM as SimulationManager + Core + StatsManager

    CLI->>API: run(spec)
    API->>API: validate(spec)
    API->>RUN: runner.run(spec)
    Note over RUN: Формирует/принимает единый<br/>run_id и output_dir прогона (#87)
    RUN->>LOG: with configure_run_logging(log_cfg, RunContext(run_id, output_dir))
    activate LOG
    RUN->>SM: Сборка BS, UE, Grid, Scheduler,<br/>StatsManager(output_dir), set_sim_config(...)
    RUN->>SM: sm.start_simulation() (передаёт run_id)
    SM-->>LOG: logging.getLogger("pyscheduler.*") с extra={"run_id": run_id, "tti": tti}
    SM-->>RUN: Экспорт CSV/JSON в тот же output_dir
    RUN->>LOG: Выход из `with` -> session.close()
    deactivate LOG
    RUN-->>API: Артефакты прогона (run_id, output_dir, файлы)
    API-->>CLI: SimulationResult
```

| Вопрос контракта | Правило |
| :--- | :--- |
| **Кто открывает и закрывает сессию?** | **`SimulationRunner`** внутри `runner.run(spec)` оборачивает сборку графа объектов ядра и `sm.start_simulation()` в `with configure_run_logging(...):` *(при прямом запуске `SimulationManager` из standalone-скрипта без API/Runner сессию открывает сам скрипт)*. Ни `SimulationAPI`, ни `SimulationManager`, ни доменные модели handlers не навешивают и не закрывают. |
| **Откуда берутся `run_id` и `output_dir`?** | Передаются извне (от CLI / batch-оркестратора через конфиг/контекст прогона `#87`) либо генерируются в `SimulationRunner`, если не заданы явно. Один и тот же `(run_id, output_dir)` передаётся в `RunContext` логирования и в `StatisticsConfig(output_dir=...)` `StatsManager`, чтобы `simulation.log` и таблицы `*.csv`/`*.json` однозначно ссылались на один прогон. |
| **Кто гарантирует уникальность путей в batch-запуске?** | **Оркестратор / `Runner`** обязан выделять каждому прогону собственный `output_dir` (например, `results/<run_id>/`) или уникальный `log_filename`. На уровне процесса `LOGGING_MANAGER` дополнительно блокирует коллизии путей между активными сессиями (см. §3.3). |

```python
from pathlib import Path
from LOGGING_MANAGER import LoggingConfig, RunContext, configure_run_logging


class SimulationRunner:
    def run(self, spec, *, run_id: str = "run_001", output_dir: Path | None = None):
        target_dir = output_dir or (Path("results") / run_id)
        run_ctx = RunContext(run_id=run_id, output_dir=target_dir)
        log_cfg = LoggingConfig(
            console_level="INFO",
            file_level="DEBUG",
            module_levels={"scheduler": "DEBUG", "channel": "WARNING"},
        )

        # Сессия открывается ДО сборки БС/UE/Планировщика и закрывается автоматически
        with configure_run_logging(log_cfg, run_ctx) as log_session:
            sim_log = log_session.get_adapter("sim", tti=None)
            sim_log.info("Assembling simulation graph", extra={"event_code": "SIM_INIT"})

            # StatsManager получает тот же target_dir, что и RunContext логирования
            sm = self._assemble_simulation_manager(spec, output_dir=target_dir, run_id=run_id)
            sm.start_simulation()

            sim_log.info("Simulation completed", extra={"event_code": "SIM_DONE"})
```

### 3.2. Автономный запуск (без `API` / `Runner`)

```python
from pathlib import Path
from LOGGING_MANAGER import LoggingConfig, RunContext, configure_run_logging

log_cfg = LoggingConfig(
    console_enabled=True,
    console_level="INFO",          # В консоль — только вехи и проблемы
    file_enabled=True,
    file_level="DEBUG",            # В файл — детальная трассировка
    base_level="INFO",             # Порог по умолчанию для всех pyscheduler.*
    module_levels={
        "scheduler": "DEBUG",      # Включаем DEBUG только для планировщика
        "channel": "WARNING",      # Заглушаем радиоканал до WARNING
    },
    log_filename="simulation.log",
    file_mode="create_new",        # Защита от случайной перезаписи старого лога
    on_file_error="fail_start",    # Или "console_only" для мягкой деградации
    use_tqdm_console=True,         # Безопасный вывод поверх прогресс-бара tqdm в TTY
)

run_ctx = RunContext(
    run_id="exp_pf_10mhz_seed42",
    output_dir=Path("results/exp_pf_10mhz_seed42"),
)

with configure_run_logging(log_cfg, run_ctx) as log_session:
    sim_log = log_session.get_adapter("sim", tti=None)
    sim_log.info("Simulation initialized", extra={"event_code": "SIM_START"})

    # Внутри TTI-цикла можно обновлять tti через extra без пересоздания адаптера:
    for tti in range(duration):
        sim_log.debug("Tick start", extra={"tti": tti})
        run_single_tti(tti, run_id=run_ctx.run_id)

    sim_log.info("Simulation finished", extra={"tti": None, "event_code": "SIM_DONE"})
# На выходе из `with` handlers сессии автоматически делают flush(), закрываются и снимаются.
```

### 3.3. Гарантии конкурентных сессий и контракт `file_mode` (`create_new` / `overwrite` / `append`)

* **Изоляция конкурентных сессий в одном процессе:** допускается одновременная работа нескольких сессий с **разными `run_id`** и **разными целевыми лог-файлами**. Снятие handlers при `session_A.close()` выполняется атомарно через замену списка (copy-on-write), поэтому параллельная запись в `session_B` не теряет сообщения в момент закрытия `session_A`.
* **Запрет разделения одного лог-файла между активными прогонами:** один открытый лог-файл принадлежит ровно одной активной сессии. Если при живой сессии `A` запускается сессия `B` (даже с другим `run_id`), указывающая на тот же канонический путь файла, `configure_run_logging` немедленно выбрасывает `ValueError` **до** открытия файла на диске:
  * `file_mode="overwrite"` **не затрёт** лог ещё идущего прогона `A`;
  * `file_mode="append"` **не смешает** строки двух параллельных прогонов в один файл;
  * после вызова `session_A.close()` путь освобождается, и следующий **последовательный** прогон может штатно использовать `overwrite` (перезаписать файл) или `append` (дописать в конец), тогда как `create_new` по-прежнему защитит существующий файл через `FileExistsError`.

### 3.4. Полезные свойства `RunLoggingSession`

* `log_session.file_logging_active: bool` — `True`, если запись в файл активна; становится `False` при выключенном файле, стартовой деградации (`on_file_error="console_only"`) или при ошибке диска посреди прогона.
* `log_session.log_file_path: Path | None` — путь к открытому лог-файлу (`None`, если `file_enabled=False` или файл не удалось открыть на старте; при деградации записи **посреди прогона** путь к уже созданному файлу сохраняется для диагностики, а активность проверяется по `file_logging_active`).
* `log_session.last_file_error: Exception | None` — сохранённое исключение I/O при деградации файлового вывода.
* `log_session.get_adapter(logger_name, *, tti=None)` — возвращает `LoggerAdapter`, автоматически подставляющий `run_id` этой сессии и `tti` (принимает как короткое имя `"scheduler"`, так и полное `"pyscheduler.scheduler"`).

---

## 4. Как тестировать логирование в своём модуле (`pytest`)

Для unit-тестов вашего модуля **не нужно** вызывать `configure_run_logging` — используйте стандартную фикстуру `caplog`:

```python
import logging


def test_scheduler_logs_warning_on_stale_cqi(caplog):
    with caplog.at_level(logging.WARNING, logger="pyscheduler.scheduler"):
        run_my_scheduler_step()

    records = [r for r in caplog.records if getattr(r, "event_code", None) == "CQI_STALE"]
    assert len(records) == 1
    assert records[0].ue_id == 3
```

> **Важно для интеграционных тестов поверх `configure_run_logging`:** активная сессия выставляет `pyscheduler.propagate = False` (чтобы изолировать симулятор от root logger), поэтому стандартный `caplog` (подключённый к root logger) во время активной сессии записи не увидит. В интеграционных тестах с `configure_run_logging` проверяйте вывод через `console_stream=io.StringIO()` или чтение файла `output_dir / config.log_filename` (после выхода из `with`, `propagate` восстанавливается автоматически).

---

## 5. Запрещённые антипаттерны (чек-лист для Code Review)

При переводе модуля на логирование (этапы L3–L4) убедитесь, что в PR **нет** следующих конструкций:

- ❌ **`print(...)` и перехват `sys.stdout` / `sys.stderr`** в рабочем коде симулятора.
- ❌ **f-строки в вызовах логгера** (`logger.debug(f"UE={ue_id} metric={calc()}")`) — строка и `calc()` будут вычисляться на каждом TTI даже при выключенном `DEBUG`. Используйте `logger.debug("UE=%d metric=%.3f", ue_id, val)` и `logger.isEnabledFor(logging.DEBUG)`.
- ❌ **`from LOGGING_MANAGER import ...` внутри рабочих модулей ядра** — ядро знает только `import logging`.
- ❌ **`logging.basicConfig(...)`, `logging.shutdown()` или навешивание своих handlers на root logger** — этим управляет исключительно `configure_run_logging`.
- ❌ **`logger.error(f"Error: {e}")` вместо `logger.exception(...)`** — теряет стек вызовов (`Traceback`).
- ❌ **Уровень логирования влияет на генератор случайных чисел (RNG) или математику** — включение `DEBUG` не должно вызывать методы, потребляющие случайные числа или меняющие состояние моделей.
