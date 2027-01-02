# Устройство devtools и порядок поиска

Автор и ответственный — @sherokiddo · [Паспорт модуля](../README.md) · [Спецификация](../specs/SPEC-FEAT-AI-001.md)

## 1. Текущая структура

На [96a0d28](https://github.com/sherokiddo/project_py_scheduler/tree/96a0d2859ec2a39264ca07ff9978e8f670e87aae) модуль отсутствует. В разделе 2 показан пример из исходников. В разделах 3 и 4 приведён проект будущего поиска [FEAT-AI-001](features.md#feat-ai-001). Для первой поставки достаточно [сценария проверки изменений](#5-проверка-изменений-до-отправки).

## 2. Как сейчас проверить пример

Пока связь между классами прослеживаем по исходникам. В [реестре](../../PyScheduler/scheduler/registry.py) находим `SCHEDULER_REGISTRY["FD_RR"]`. Далее в [rankers.py](../../PyScheduler/scheduler/rankers.py) сверяем базовый класс `FDRoundRobinRanker` и объявление `RoundRobinRanker.rank`. [Разбор примера](audit.md#aud-ai-001) привязан к конкретной версии.

## 3. Предлагаемые зависимости

```mermaid
classDiagram
    direction TB
    class assist {
        <<module>>
        +main(argv) int
    }
    class service {
        <<module>>
        +doctor(request) Response
        +context(request) Response
    }
    class workspace {
        <<module>>
        +inspect(repo, path) Workspace
        +capture(workspace, path) Snapshot
        +matches(snapshot) bool
    }
    class indexing {
        <<module>>
        +parse(source, registry) Facts
    }
    class retrieval {
        <<module>>
        +search(query, facts) Result
    }
    class Registry {
        +resolve(suffix) Parser
    }
    class Parser {
        <<interface>>
        +parse(source) Facts
    }
    class PythonParser
    class MarkdownParser
    Parser <|.. PythonParser
    Parser <|.. MarkdownParser
    indexing ..> Registry : resolve
    indexing ..> Parser : parse
    assist ..> service
    service ..> workspace
    service ..> indexing
    service ..> retrieval
```

Стрелки зависимости ведут к используемому интерфейсу. `service` управляет запросом. Функция сборки в `assist` передаёт ему уже проверенный реестр. Индексатор выбирает обработчик по расширению. Для подключения ещё одного формата достаточно добавить реализацию и запись в месте сборки. Область чтения определяется отдельно. Регистрация обработчика не даёт ему права обходить каталог.

## 4. Повтор при изменении файлов

```mermaid
sequenceDiagram
    actor D as Разработчик или агент
    participant S as service
    participant W as workspace
    participant I as indexing
    participant R as retrieval
    D->>S: context через assist.py
    loop Не более двух попыток
        S->>W: inspect(repo, path), проверить корень и путь
        break Недопустимая цель или путь
            S-->>D: blocked, причина отказа
        end
        S->>W: capture(workspace, path)
        W-->>S: Снимок и причины пропусков
        S->>I: parse(source, registry) для каждого файла
        I-->>S: Сведения и диагностика
        S->>R: search(query, facts)
        R-->>S: Совпадения и ограничения
        S->>W: matches(snapshot)
        W-->>S: Результат сверки
        break Расхождений нет
            S-->>D: Завершить запрос с результатом или причиной отказа
        end
        S->>S: Отбросить ответ при расхождении
    end
    opt Обе попытки обнаружили расхождение
        S-->>D: blocked, snapshot_changed, без совпадений
    end
```

Неверный путь останавливает запрос до чтения содержимого. Повтор допускается только при расхождении входов. Например, синтаксическая ошибка в сохранённом файле даёт частичный ответ без повторного запуска. Если первая попытка обнаружила изменение, а вторая прошла сверку, возвращаем только второй результат. Сериализацию и ограничение длины выполняет `assist` после решения сервиса. Для `doctor` достаточно `inspect`. Сведения о составе ответа приведены в [контракте](../specs/SPEC-FEAT-AI-001.md#ответ).

## 5. Проверка изменений до отправки

Предлагаемый сценарий [E1–E5](../specs/SPEC-FEAT-AI-001.md#первая-поставка). Его можно пройти самостоятельно или с агентом. Черновик остаётся локальным.

```mermaid
sequenceDiagram
    actor D as Разработчик
    participant R as Проверяющий
    participant S as Исходники и контракты
    participant C as change_notes.py
    D->>R: Цель правки, база и неизменяемое поведение
    R->>S: Сопоставить вызов, получателя и параметры
    S-->>R: Места объявлений и использования
    alt Есть воспроизводимое нарушение
        R-->>D: Вход, последствие и точка исправления
        D->>R: Исправление и повтор на том же входе
    else Не хватает данных
        R-->>D: Риск, вопрос или способ проверки
    else Проверенные условия выполнены
        R-->>D: Проверенные условия и границы проверки
    end
    D->>C: Черновик коммита или PR
    C-->>D: Код завершения и замечания к оформлению
```

Решение о передаче изменений на ревью принимает разработчик. Замечание по существу нельзя закрыть успешной проверкой формата.
