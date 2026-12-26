"""
Модуль: LOGGING_MANAGER — тонкий конфигуратор стандартного logging
и менеджер жизненного цикла лог-сессии конкретного прогона симуляции.

Руководство по контракту: docs/logging/LOGGING_CONTRACT_GUIDE.md
Ключевые принципы:
- Не вводит самописный ILogger и собственный реестр логгеров.
- Рабочие модули используют только стандартный `import logging` и
  `logging.getLogger("pyscheduler.<module>")`.
- Обеспечивает независимые пороги (module_levels, console_level, file_level),
  изоляцию прогонов по run_id, tqdm-совместимый консольный вывод и
  явную политику обработки ошибок I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import sys
import threading
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, TextIO

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover - tqdm опционален
    _tqdm = None

ROOT_LOGGER_NAME = "pyscheduler"

_VALID_LEVELS: Mapping[str, int] = MappingProxyType(
    {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
)

_FILE_MODES: Mapping[str, str] = MappingProxyType(
    {
        "create_new": "x",
        "overwrite": "w",
        "append": "a",
    }
)

_ON_FILE_ERROR_POLICIES = ("fail_start", "console_only")
_OPTIONAL_EXTRA_KEYS = ("ue_id", "bs_id", "bearer_id")

_SESSION_LOCK = threading.RLock()
_ACTIVE_SESSIONS: list["RunLoggingSession"] = []
_BASELINE_LEVELS: dict[logging.Logger, int] = {}
_BASELINE_PROPAGATE: bool | None = None


def _require_bool(value: Any, field_name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name}: ожидался bool, получено {value!r}")


def _parse_level(level_name: Any, field_name: str) -> tuple[str, int]:
    """Проверить имя уровня и вернуть пару (нормализованное_имя, числовой_уровень)."""
    if not isinstance(level_name, str):
        raise ValueError(
            f"{field_name}: ожидалось строковое имя уровня, получено {level_name!r}"
        )
    normalized = level_name.strip().upper()
    numeric = _VALID_LEVELS.get(normalized)
    if numeric is None:
        allowed = ", ".join(_VALID_LEVELS.keys())
        raise ValueError(
            f"{field_name}: неизвестный уровень логирования {level_name!r}. "
            f"Допустимые: {allowed}"
        )
    return normalized, numeric


def _normalize_logger_name(name: str) -> str:
    """Привести имя модуля к валидному пространству имён pyscheduler.*."""
    if not isinstance(name, str):
        raise ValueError(f"Имя логгера/модуля должно быть строкой, получено {name!r}")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Имя логгера/модуля не может быть пустым")
    if cleaned == ROOT_LOGGER_NAME or cleaned.startswith(f"{ROOT_LOGGER_NAME}."):
        full_name = cleaned
    else:
        full_name = f"{ROOT_LOGGER_NAME}.{cleaned}"

    segments = full_name.split(".")
    if any(not seg for seg in segments):
        raise ValueError(f"Некорректное имя логгера/модуля: {name!r}")
    return full_name


def _validate_tti(tti: int | None) -> None:
    if tti is None:
        return
    if isinstance(tti, bool) or not isinstance(tti, int) or tti < 0:
        raise ValueError(f"tti должен быть None или целым числом >= 0, получено {tti!r}")


def _safe_stderr_write(message: str) -> None:
    """Безопасно записать диагностику в sys.stderr (устойчиво к stderr=None и закрытому pipe)."""
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(message)
        stream.flush()
    except Exception:
        pass


def _canonical_file_key(path: Path) -> str:
    """Канонический ключ пути лог-файла с учётом регистра ОС и симлинков."""
    return os.path.normcase(os.fspath(path.resolve()))


def _attach_handlers_cow(
    logger: logging.Logger,
    new_handlers: list[logging.Handler],
) -> None:
    """
    Атомарно добавить handlers через copy-on-write списка `logger.handlers`.

    Не мутирует существующий список на месте, чтобы не ломать конкурентный
    обход `for hdlr in c.handlers` в `logging.Logger.callHandlers()`.
    """
    logging._acquireLock()
    try:
        updated = list(logger.handlers)
        for h in new_handlers:
            if h not in updated:
                updated.append(h)
        logger.handlers = updated
    finally:
        logging._releaseLock()


def _detach_handlers_cow(
    logger: logging.Logger,
    to_remove: list[logging.Handler],
) -> None:
    """
    Атомарно снять handlers через copy-on-write списка `logger.handlers`.

    В stdlib `Logger.removeHandler()` делает `self.handlers.remove(hdlr)` на месте,
    из-за чего параллельный поток внутри `Logger.callHandlers()` сдвигает индекс
    итератора и может пропустить следующий handler активной соседней сессии.
    Замена ссылки на новый список полностью устраняет потерю записи.
    """
    remove_set = set(to_remove)
    logging._acquireLock()
    try:
        logger.handlers = [h for h in logger.handlers if h not in remove_set]
    finally:
        logging._releaseLock()


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    """Неизменяемая конфигурация логирования прогона."""

    console_enabled: bool = True
    console_level: str = "INFO"
    file_enabled: bool = True
    file_level: str = "DEBUG"
    base_level: str = "INFO"
    module_levels: Mapping[str, str] = field(default_factory=dict)
    log_filename: str = "simulation.log"
    file_mode: Literal["create_new", "overwrite", "append"] = "create_new"
    on_file_error: Literal["fail_start", "console_only"] = "fail_start"
    use_tqdm_console: bool = True

    def __post_init__(self) -> None:
        _require_bool(self.console_enabled, "console_enabled")
        _require_bool(self.file_enabled, "file_enabled")
        _require_bool(self.use_tqdm_console, "use_tqdm_console")

        console_norm, _ = _parse_level(self.console_level, "console_level")
        file_norm, _ = _parse_level(self.file_level, "file_level")
        base_norm, _ = _parse_level(self.base_level, "base_level")

        object.__setattr__(self, "console_level", console_norm)
        object.__setattr__(self, "file_level", file_norm)
        object.__setattr__(self, "base_level", base_norm)

        if not isinstance(self.module_levels, Mapping):
            raise ValueError("module_levels должен быть отображением (Mapping[str, str])")

        normalized_modules: dict[str, str] = {}
        seen_targets: dict[str, str] = {}
        for mod_name, lvl_name in self.module_levels.items():
            full_target = _normalize_logger_name(mod_name)
            if full_target == ROOT_LOGGER_NAME:
                raise ValueError(
                    "Для корневого логгера pyscheduler используйте base_level, "
                    "а не module_levels"
                )
            lvl_norm, _ = _parse_level(lvl_name, f"module_levels[{mod_name!r}]")
            prev_lvl = seen_targets.get(full_target)
            if prev_lvl is not None and prev_lvl != lvl_norm:
                raise ValueError(
                    f"Конфликтующие уровни для логгера '{full_target}' в module_levels: "
                    f"{prev_lvl} vs {lvl_norm}"
                )
            seen_targets[full_target] = lvl_norm
            normalized_modules[mod_name.strip()] = lvl_norm
        object.__setattr__(self, "module_levels", MappingProxyType(normalized_modules))

        if not isinstance(self.log_filename, str) or not self.log_filename.strip():
            raise ValueError("log_filename должен быть непустой строкой")
        cleaned_filename = self.log_filename.strip()
        fname_path = Path(cleaned_filename)
        if (
            fname_path.is_absolute()
            or bool(fname_path.anchor)
            or fname_path.name in ("", ".", "..")
            or ".." in fname_path.parts
            or ":" in cleaned_filename
            or cleaned_filename.endswith(("/", "\\"))
        ):
            raise ValueError(
                f"log_filename должен быть относительным именем файла внутри output_dir, "
                f"получено {self.log_filename!r}"
            )
        object.__setattr__(self, "log_filename", cleaned_filename)

        if self.file_mode not in _FILE_MODES:
            raise ValueError(
                f"file_mode: недопустимое значение {self.file_mode!r}. "
                f"Допустимые: {', '.join(_FILE_MODES)}"
            )

        if self.on_file_error not in _ON_FILE_ERROR_POLICIES:
            raise ValueError(
                f"on_file_error: недопустимое значение {self.on_file_error!r}. "
                f"Допустимые: {', '.join(_ON_FILE_ERROR_POLICIES)}"
            )


@dataclass(frozen=True, slots=True)
class RunContext:
    """Контекст конкретного прогона симуляции."""

    run_id: str
    output_dir: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id должен быть непустой строкой")
        object.__setattr__(self, "run_id", self.run_id.strip())
        if self.output_dir is not None:
            if not isinstance(self.output_dir, (str, Path)):
                raise ValueError(
                    f"output_dir должен быть Path, str или None, получено {self.output_dir!r}"
                )
            if isinstance(self.output_dir, str) and not self.output_dir.strip():
                raise ValueError("output_dir не может быть пустой строкой")
            if not isinstance(self.output_dir, Path):
                object.__setattr__(self, "output_dir", Path(self.output_dir))


class RunIdFilter(logging.Filter):
    """
    Отсекает события чужих прогонов по run_id и проверяет пороги модулей сессии.

    Записи с явным чужим run_id всегда отклоняются. Записи без run_id
    допускаются (отображаются как `run=-`), что позволяет рабочим
    модулям вызывать `logging.getLogger("pyscheduler.<module>").debug(...)`
    напрямую без обязательного `extra`.
    """

    def __init__(
        self,
        run_id: str,
        *,
        effective_levels: Mapping[str, int | str] | None = None,
        base_level: int = logging.NOTSET,
    ) -> None:
        super().__init__()
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id должен быть непустой строкой")
        self.run_id = run_id.strip()

        normalized_levels: dict[str, int] = {}
        if effective_levels:
            for mod_name, lvl_val in effective_levels.items():
                full_target = _normalize_logger_name(mod_name)
                if isinstance(lvl_val, str):
                    _, numeric_lvl = _parse_level(
                        lvl_val, f"effective_levels[{mod_name!r}]"
                    )
                elif not isinstance(lvl_val, bool) and isinstance(lvl_val, int):
                    numeric_lvl = lvl_val
                else:
                    raise ValueError(
                        f"effective_levels[{mod_name!r}]: ожидался int или имя уровня, "
                        f"получено {lvl_val!r}"
                    )
                prev_lvl = normalized_levels.get(full_target)
                if prev_lvl is not None and prev_lvl != numeric_lvl:
                    raise ValueError(
                        f"Конфликтующие уровни для логгера '{full_target}' "
                        f"в effective_levels: {prev_lvl} vs {numeric_lvl}"
                    )
                normalized_levels[full_target] = numeric_lvl

        self._effective_levels = normalized_levels
        self._base_level = base_level
        self._active = True

    def deactivate(self) -> None:
        """Отключить приём новых записей при закрытии сессии."""
        self._active = False

    def _required_level_for(self, logger_name: str) -> int:
        if not self._effective_levels:
            return self._base_level
        current = logger_name
        while True:
            lvl = self._effective_levels.get(current)
            if lvl is not None:
                return lvl
            if "." not in current or current == ROOT_LOGGER_NAME:
                break
            current = current.rsplit(".", 1)[0]
        return self._base_level

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._active:
            return False
        rec_run_id = getattr(record, "run_id", None)
        if rec_run_id in (None, ""):
            if len(_ACTIVE_SESSIONS) > 1:
                return False
        elif rec_run_id != self.run_id:
            return False
        return record.levelno >= self._required_level_for(record.name)


class _SimulationFormatter(logging.Formatter):
    """Форматирование записей (время с мс, уровень, run_id, tti, источник, поля)."""

    default_time_format = "%Y-%m-%d %H:%M:%S"
    default_msec_format = "%s.%03d"

    def __init__(self) -> None:
        super().__init__(datefmt=None)

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record)
        run_id = getattr(record, "run_id", None)
        run_str = str(run_id) if run_id not in (None, "") else "-"

        tti = getattr(record, "tti", None)
        if isinstance(tti, bool) or tti in (None, ""):
            tti_str = "-"
        elif isinstance(tti, int):
            tti_str = f"{tti:04d}"
        else:
            tti_str = str(tti)

        parts = [
            timestamp,
            f"{record.levelname:<8}",
            f"run={run_str}",
            f"tti={tti_str}",
            record.name,
        ]

        event_code = getattr(record, "event_code", None)
        if event_code is not None:
            event_str = str(event_code).strip()
            if event_str:
                parts.append(f"event={event_str}")

        for key in _OPTIONAL_EXTRA_KEYS:
            val = getattr(record, key, None)
            if val is not None:
                parts.append(f"{key}={val}")

        message = record.getMessage()
        line = " | ".join(parts) + f" | {message}"

        exc_text = record.exc_text
        if not exc_text and record.exc_info:
            exc_text = self.formatException(record.exc_info)
        if exc_text:
            line = f"{line}\n{exc_text}"
        if record.stack_info:
            line = f"{line}\n{self.formatStack(record.stack_info)}"
        return line


class _TqdmStreamHandler(logging.StreamHandler):
    """Консольный handler: использует tqdm.write() только при активном TTY."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        use_tqdm: bool = True,
    ) -> None:
        super().__init__(stream if stream is not None else sys.stderr)
        self._use_tqdm = use_tqdm
        self._closed_by_session = False

    def _should_use_tqdm(self) -> bool:
        if not self._use_tqdm or _tqdm is None or self.stream is None:
            return False
        isatty = getattr(self.stream, "isatty", None)
        return bool(callable(isatty) and isatty())

    def emit(self, record: logging.LogRecord) -> None:
        if self._closed_by_session:
            return
        if self._should_use_tqdm():
            try:
                msg = self.format(record)
                _tqdm.write(msg, file=self.stream)
                self.flush()
            except RecursionError:
                raise
            except Exception:
                self.handleError(record)
            return
        super().emit(record)

    def close(self) -> None:
        self.acquire()
        try:
            self._closed_by_session = True
            super().close()
        finally:
            self.release()


class _RunFileHandler(logging.FileHandler):
    """Файловый handler с фиксацией деградации при ошибке записи посреди прогона."""

    def __init__(
        self,
        filename: Path,
        mode: str,
        *,
        on_write_error: Callable[[Exception | None], None],
    ) -> None:
        super().__init__(filename, mode=mode, encoding="utf-8")
        self._on_write_error = on_write_error
        self._degraded = False
        self._closed_by_session = False

    def emit(self, record: logging.LogRecord) -> None:
        if self._degraded or self._closed_by_session:
            return
        super().emit(record)

    def close(self) -> None:
        self.acquire()
        try:
            self._closed_by_session = True
            super().close()
        finally:
            self.release()

    def handleError(self, record: logging.LogRecord) -> None:
        _, exc, _ = sys.exc_info()
        first_failure = not self._degraded
        self._degraded = True
        self._on_write_error(exc if isinstance(exc, Exception) else None)
        if first_failure:
            _safe_stderr_write(
                f"[LOGGING_MANAGER] File write error for {self.baseFilename}: {exc}\n"
            )


class _RunLoggerAdapter(logging.LoggerAdapter):
    """LoggerAdapter, закрепляющий run_id и tti в момент создания LogRecord."""

    def process(
        self,
        msg: Any,
        kwargs: Mapping[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        merged_kwargs = dict(kwargs)
        caller_extra = merged_kwargs.get("extra")
        session_run_id = self.extra.get("run_id")
        combined_extra: dict[str, Any] = dict(self.extra)
        if caller_extra is not None:
            if not isinstance(caller_extra, Mapping):
                raise TypeError(
                    f"extra должен быть отображением (Mapping), получено {type(caller_extra).__name__}"
                )
            if "run_id" in caller_extra:
                incoming_run_id = caller_extra["run_id"]
                if incoming_run_id is not None and incoming_run_id != session_run_id:
                    raise ValueError(
                        f"Нельзя переопределить run_id адаптера сессии "
                        f"({session_run_id!r} -> {incoming_run_id!r})"
                    )
            combined_extra.update(caller_extra)
            if combined_extra.get("run_id") is None and session_run_id is not None:
                combined_extra["run_id"] = session_run_id
        _validate_tti(combined_extra.get("tti"))
        merged_kwargs["extra"] = combined_extra
        return msg, merged_kwargs


def _normalized_module_levels(config: LoggingConfig) -> dict[str, int]:
    return {
        _normalize_logger_name(mod_name): _VALID_LEVELS[lvl_name]
        for mod_name, lvl_name in config.module_levels.items()
    }


def _effective_session_level_for(config: LoggingConfig, logger_name: str) -> int:
    mod_map = _normalized_module_levels(config)
    current = logger_name
    while True:
        if current in mod_map:
            return mod_map[current]
        if "." not in current or current == ROOT_LOGGER_NAME:
            break
        current = current.rsplit(".", 1)[0]
    return _VALID_LEVELS[config.base_level]


def _recompute_logger_levels_locked() -> None:
    """
    Пересчитать уровни иерархии `pyscheduler.*` по всем активным сессиям.

    При одном активном прогоне устанавливает точные пороги модулей (отсечение на
    горячем пути через `isEnabledFor`). При нескольких конкурентных сессиях
    берёт минимум по активным сессиям, чтобы одна сессия не подавляла другую.
    """
    if not _ACTIVE_SESSIONS:
        return

    root_logger = logging.getLogger(ROOT_LOGGER_NAME)
    root_level = min(_VALID_LEVELS[s.config.base_level] for s in _ACTIVE_SESSIONS)
    root_logger.setLevel(root_level)

    for logger in _BASELINE_LEVELS:
        if logger is root_logger:
            continue
        has_explicit = any(
            logger.name in _normalized_module_levels(s.config) for s in _ACTIVE_SESSIONS
        )
        if not has_explicit:
            logger.setLevel(logging.NOTSET)
        else:
            min_lvl = min(
                _effective_session_level_for(s.config, logger.name)
                for s in _ACTIVE_SESSIONS
            )
            logger.setLevel(min_lvl)


class RunLoggingSession:
    """
    Владеет handlers конкретного прогона; поддерживает context manager.

    Атрибут `log_file_path` содержит путь к открытому лог-файлу сессии (`None`,
    если файловый вывод выключен или файл не удалось открыть на старте). При
    деградации записи посреди прогона `file_logging_active` становится `False`,
    а `log_file_path` сохраняет путь к уже созданному файлу для диагностики.
    """

    def __init__(
        self,
        *,
        run_context: RunContext,
        config: LoggingConfig,
        root_logger: logging.Logger,
        handlers: list[logging.Handler],
        run_filter: RunIdFilter,
        file_logging_active: bool,
        log_file_path: Path | None,
        active_file_key: str | None = None,
    ) -> None:
        self.run_context = run_context
        self.config = config
        self.file_logging_active: bool = file_logging_active
        self.log_file_path: Path | None = log_file_path
        self.last_file_error: Exception | None = None
        self._root_logger = root_logger
        self._handlers = list(handlers)
        self._run_filter = run_filter
        self._active_file_key: str | None = active_file_key
        self._closed = False

    def _mark_file_degraded(self, exc: Exception | None = None) -> None:
        # log_file_path намеренно сохраняется для диагностики частично записанного файла.
        self.file_logging_active = False
        if exc is not None:
            self.last_file_error = exc

    def get_adapter(
        self,
        logger_name: str,
        *,
        tti: int | None = None,
    ) -> logging.LoggerAdapter:
        """Вернуть LoggerAdapter, привязанный к run_id сессии и заданному tti."""
        _validate_tti(tti)
        full_name = _normalize_logger_name(logger_name)
        logger = logging.getLogger(full_name)
        return _RunLoggerAdapter(
            logger,
            {"run_id": self.run_context.run_id, "tti": tti},
        )

    def close(self) -> None:
        """Сбросить буферы, закрыть и снять только handlers этой сессии."""
        with _SESSION_LOCK:
            if self._closed:
                return
            self._closed = True
            self._run_filter.deactivate()

            handlers_to_close = list(self._handlers)
            self._handlers.clear()
            self._active_file_key = None

            _detach_handlers_cow(self._root_logger, handlers_to_close)

            if self in _ACTIVE_SESSIONS:
                _ACTIVE_SESSIONS.remove(self)

            if not _ACTIVE_SESSIONS:
                global _BASELINE_PROPAGATE
                for logger, prev_level in _BASELINE_LEVELS.items():
                    logger.setLevel(prev_level)
                _BASELINE_LEVELS.clear()
                if _BASELINE_PROPAGATE is not None:
                    self._root_logger.propagate = _BASELINE_PROPAGATE
                    _BASELINE_PROPAGATE = None
            else:
                _recompute_logger_levels_locked()

            for handler in handlers_to_close:
                try:
                    handler.flush()
                except Exception:
                    pass
                try:
                    handler.close()
                except Exception:
                    pass

    def __enter__(self) -> "RunLoggingSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def configure_run_logging(
    config: LoggingConfig,
    run_context: RunContext,
    *,
    console_stream: TextIO | None = None,
) -> RunLoggingSession:
    """
    Настроить логирование для конкретного прогона на иерархии `pyscheduler.*`.

    Не вызывает `logging.basicConfig()` и не модифицирует root logger.
    """
    if not isinstance(config, LoggingConfig):
        raise TypeError(f"config: ожидался LoggingConfig, получено {type(config).__name__}")
    if not isinstance(run_context, RunContext):
        raise TypeError(
            f"run_context: ожидался RunContext, получено {type(run_context).__name__}"
        )

    formatter = _SimulationFormatter()
    session_mod_levels = _normalized_module_levels(config)
    run_filter = RunIdFilter(
        run_context.run_id,
        effective_levels=session_mod_levels,
        base_level=_VALID_LEVELS[config.base_level],
    )
    handlers: list[logging.Handler] = []
    console_handler: logging.Handler | None = None
    file_logging_active = False
    log_file_path: Path | None = None

    with _SESSION_LOCK:
        global _BASELINE_PROPAGATE
        if any(s.run_context.run_id == run_context.run_id for s in _ACTIVE_SESSIONS):
            raise ValueError(
                f"Активная сессия логирования с run_id={run_context.run_id!r} уже запущена. "
                f"Закройте предыдущую сессию или используйте уникальный run_id."
            )

        root_logger = logging.getLogger(ROOT_LOGGER_NAME)

        if config.console_enabled:
            console_handler = _TqdmStreamHandler(
                stream=console_stream,
                use_tqdm=config.use_tqdm_console,
            )
            console_handler.setLevel(_VALID_LEVELS[config.console_level])
            console_handler.setFormatter(formatter)
            console_handler.addFilter(run_filter)
            handlers.append(console_handler)

        session = RunLoggingSession(
            run_context=run_context,
            config=config,
            root_logger=root_logger,
            handlers=handlers,
            run_filter=run_filter,
            file_logging_active=False,
            log_file_path=None,
        )

        file_open_error: Exception | None = None
        active_file_key: str | None = None
        if config.file_enabled:
            if run_context.output_dir is not None:
                candidate_path = run_context.output_dir / config.log_filename
                candidate_key = _canonical_file_key(candidate_path)
                conflict = next(
                    (
                        s
                        for s in _ACTIVE_SESSIONS
                        if s._active_file_key is not None
                        and s._active_file_key == candidate_key
                    ),
                    None,
                )
                if conflict is not None:
                    for h in handlers:
                        try:
                            h.close()
                        except Exception:
                            pass
                    raise ValueError(
                        f"Конфликт пути лог-файла: '{candidate_path}' уже открыт "
                        f"активной сессией run_id={conflict.run_context.run_id!r}. "
                        f"Каждый активный прогон должен использовать уникальный "
                        f"output_dir или log_filename."
                    )

            try:
                if run_context.output_dir is None:
                    raise ValueError(
                        "file_enabled=True требует указания run_context.output_dir"
                    )
                log_file_path = run_context.output_dir / config.log_filename
                log_file_path.parent.mkdir(parents=True, exist_ok=True)
                resolved_key = _canonical_file_key(log_file_path)
                conflict_after_mkdir = next(
                    (
                        s
                        for s in _ACTIVE_SESSIONS
                        if s._active_file_key is not None
                        and s._active_file_key == resolved_key
                    ),
                    None,
                )
                if conflict_after_mkdir is not None:
                    for h in handlers:
                        try:
                            h.close()
                        except Exception:
                            pass
                    raise ValueError(
                        f"Конфликт пути лог-файла: '{log_file_path}' уже открыт "
                        f"активной сессией run_id={conflict_after_mkdir.run_context.run_id!r}."
                    )
                file_handler = _RunFileHandler(
                    log_file_path,
                    mode=_FILE_MODES[config.file_mode],
                    on_write_error=session._mark_file_degraded,
                )
                file_handler.setLevel(_VALID_LEVELS[config.file_level])
                file_handler.setFormatter(formatter)
                file_handler.addFilter(run_filter)
                handlers.append(file_handler)
                file_logging_active = True
                active_file_key = resolved_key
            except ValueError as exc:
                if "Конфликт пути лог-файла" in str(exc):
                    raise
                file_open_error = exc
                session.last_file_error = exc
                if config.on_file_error == "fail_start":
                    for h in handlers:
                        try:
                            h.close()
                        except Exception:
                            pass
                    raise
            except Exception as exc:
                file_open_error = exc
                session.last_file_error = exc
                if config.on_file_error == "fail_start":
                    for h in handlers:
                        try:
                            h.close()
                        except Exception:
                            pass
                    raise

        # Если оба выхода выключены (или файл деградировал при console_enabled=False)
        # вешаем NullHandler сессии, чтобы stdlib logging не вызывал lastResort в stderr
        if not handlers:
            handlers.append(logging.NullHandler())

        session._handlers = list(handlers)
        session.file_logging_active = file_logging_active
        session.log_file_path = log_file_path if file_logging_active else None
        session._active_file_key = active_file_key

        if _BASELINE_PROPAGATE is None:
            _BASELINE_PROPAGATE = root_logger.propagate
        _BASELINE_LEVELS.setdefault(root_logger, root_logger.level)
        root_logger.propagate = False

        # Сохраняем уровни уже существующих дочерних логгеров pyscheduler*,
        # чтобы сторонний ненулевой уровень не блокировал base_level сессии
        prefix = f"{ROOT_LOGGER_NAME}."
        for existing_name, existing_obj in list(
            logging.Logger.manager.loggerDict.items()
        ):
            if isinstance(existing_obj, logging.Logger) and existing_name.startswith(
                prefix
            ):
                if existing_obj.level != logging.NOTSET:
                    _BASELINE_LEVELS.setdefault(existing_obj, existing_obj.level)

        for full_mod_name in session_mod_levels:
            child_logger = logging.getLogger(full_mod_name)
            _BASELINE_LEVELS.setdefault(child_logger, child_logger.level)

        _ACTIVE_SESSIONS.append(session)
        _recompute_logger_levels_locked()
        _attach_handlers_cow(root_logger, handlers)

    if file_open_error is not None and config.on_file_error == "console_only":
        if console_handler is not None:
            diag_record = logging.getLogger(f"{ROOT_LOGGER_NAME}.sim").makeRecord(
                f"{ROOT_LOGGER_NAME}.sim",
                logging.ERROR,
                __file__,
                0,
                "File logging disabled (console_only fallback): %s",
                (file_open_error,),
                None,
                extra={
                    "run_id": run_context.run_id,
                    "tti": None,
                    "event_code": "LOG_FILE_OPEN_FAILED",
                },
            )
            console_handler.acquire()
            try:
                console_handler.emit(diag_record)
            finally:
                console_handler.release()
        else:
            _safe_stderr_write(
                f"[LOGGING_MANAGER] File logging disabled (console_only fallback): "
                f"{file_open_error}\n"
            )

    return session


__all__ = [
    "ROOT_LOGGER_NAME",
    "LoggingConfig",
    "RunContext",
    "RunIdFilter",
    "RunLoggingSession",
    "configure_run_logging",
]
