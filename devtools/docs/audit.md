# Ревизия исходников для проектирования devtools

Автор и ответственный — @sherokiddo · [Исходники на 96a0d28](https://github.com/sherokiddo/project_py_scheduler/tree/96a0d2859ec2a39264ca07ff9978e8f670e87aae) · [Паспорт](../README.md)

## 1. Реестр наблюдений

Ревизия касается задач, которые должен решать поиск. На указанной версии инструмента ещё нет. Обнаруженные особенности сами по себе не свидетельствуют об ошибках симулятора.

| ID | Объект | Категория | Состояние |
|---|---|---|---|
| [AUD-AI-001](#aud-ai-001) | `RoundRobinRanker.rank` | Зависимость двух алгоритмов | Подтверждена по коду |
| [AUD-AI-002](#aud-ai-002) | `Packet.age` и `SchedulerInterface.amc` | Неоднозначность поиска | Подтверждена по коду |
| [AUD-AI-003](#aud-ai-003) | `register_collector` | Различие интерфейсов и версий документации | Подтверждено по исходникам |

## 2. Карточки наблюдений

### AUD-AI-001

**Семь объявлений и общий метод.** В [`scheduler/registry.py::SCHEDULER_REGISTRY`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/scheduler/registry.py#L26-L36) для RoundRobin и FD_RR зарегистрированы разные классы. [`FDRoundRobinRanker`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/scheduler/rankers.py#L263-L268) наследует метод [`RoundRobinRanker.rank`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/scheduler/rankers.py#L101-L127). При изменении базовой реализации нужно проверить оба алгоритма.

Повторите [поиск из корня проекта](../README.md#4-как-проверить-работу). Из семи объявлений одно относится к [`contracts.py::UserRanker.rank`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/scheduler/contracts.py#L501). Число найденных объявлений не даёт числа работающих стратегий. Связано с [FEAT-AI-001](features.md#feat-ai-001) и [FEAT-AI-002](features.md#feat-ai-002).

### AUD-AI-002

**Чем уточнить запрос?** Среди 50 отслеживаемых файлов Python под `PyScheduler/` есть 17 сочетаний «класс и метод», встречающихся несколько раз. Для повторной проверки разберите файлы через `ast.parse`, соберите `FunctionDef` и `AsyncFunctionDef` непосредственно в классах верхнего уровня и сгруппируйте по паре имён. Декораторы при подсчёте не объединяйте.

Сравните [`TRAFFIC_MODEL.py::Packet.age`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/TRAFFIC_MODEL.py#L136-L146) с [`UE_MODULE.py::Packet.age`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/UE_MODULE.py#L98-L101). Здесь поможет путь. У [`scheduler/core.py::SchedulerInterface.amc`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/scheduler/core.py#L176-L181) путь общий, а чтение и запись свойства объявлены отдельно. Автоматический выбор первой позиции может привести к правке другого объявления. См. R6 в [спецификации](../specs/SPEC-FEAT-AI-001.md#7-по-каким-примерам-проверим-требования).

### AUD-AI-003

**Какой аргумент передан при регистрации?** У [`SimulationManager.register_collector`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/SIMULATION_MANAGER.py#L259-L272) после коллектора идёт `level`. У [`StatsManager.register_collector`](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/STATS_MANAGER.py#L1410-L1423) на том же месте `name`. Проверьте сигнатуры и передачу `level=level` при делегировании. По одному имени метода смысл второго позиционного аргумента установить нельзя.

[Руководство подключения коллекторов](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/docs/models/specs/COLLECTOR_INTEGRATION.md#L3-L7) помещает StatsManager в SIMULATION_MANAGER.py. В рассматриваемой версии виден [импорт из STATS_MANAGER.py](https://github.com/sherokiddo/project_py_scheduler/blob/96a0d2859ec2a39264ca07ff9978e8f670e87aae/PyScheduler/SIMULATION_MANAGER.py#L57-L67). В ответе важно различать текст документа и объявление в коде. Для [FEAT-AI-003](features.md#feat-ai-003) потребуется проверить владельца вызова. Изменения смежных модулей здесь не предлагаются.

## 3. Что пока не проверено

Сколько времени занимает поиск на рабочих машинах, как часто встречаются неполные ответы и сколько ошибочных правок удастся предупредить, предстоит измерить. Статические наблюдения этих результатов не дают.
