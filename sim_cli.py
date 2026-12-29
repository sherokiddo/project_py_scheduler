import argparse
import sys
import json
import io
from contextlib import redirect_stdout
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.syntax import Syntax
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich import box

try:
    from API_MODULE import (
        SimulationAPI,
        SimulationSpec,
        BSConfig,
        UEConfig,
        SchedulerConfig,
        StatsConfig
    )
except ImportError:
    from API_stub_2 import (
        SimulationAPI,
        SimulationSpec,
        BSConfig,
        UEConfig,
        SchedulerConfig,
        StatsConfig
    )

console = Console()


def positive_int(value):
    try:
        ivalue = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' не является целым числом.")
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f"Значение должно быть больше 0. Передано: {ivalue}")
    return ivalue


def main():
    parser = argparse.ArgumentParser(
        description="CLI для управления модулем PyScheduler",
        add_help=False,
        formatter_class=lambda prog: argparse.HelpFormatter(prog, max_help_position=40, width=100)
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        'run',
        help='Запуск симуляции',
        add_help=False,
        formatter_class=lambda prog: argparse.HelpFormatter(prog, max_help_position=40, width=100)
    )

    run_parser.add_argument(
        '-h', '--help',
        action='help',
        help='Показать это сообщение и выйти'
    )

    run_parser.add_argument(
        '-d', '--duration',
        type=positive_int,
        default=50000,
        help='Длительность симуляции в TTI (мс) [дефолт: 50000]'
    )

    run_parser.add_argument(
        '-n', '--ue-count',
        type=positive_int,
        default=5,
        help='Количество пользователей (UE) [дефолт: 5]'
    )

    run_parser.add_argument(
        '-s', '--scheduler',
        type=str,
        choices=['RoundRobin', 'ProportionalFair'],
        default='RoundRobin',
        help='Алгоритм планировщика (RoundRobin / ProportionalFair)'
    )

    run_parser.add_argument(
        '--qos',
        action='store_true',
        help='Запустить симуляцию в режиме QoS-трафика'
    )

    try:
        args = parser.parse_args()
    except SystemExit as e:
        if e.code == 0:
            sys.exit(0)
        else:
            console.print("[bold red]✖ Ошибка валидации параметров консоли.[/bold red]")
            sys.exit(2)

    if args.command == 'run':
        console.print(Panel.fit(
            "[bold cyan]PyScheduler CLI[/bold cyan] • [dim]Модуль симуляции сети[/dim]",
            border_style="cyan"
        ))

        selected_scenario = "qos" if args.qos else "simple"
        selected_algorithm = args.scheduler

        if args.qos:
            if selected_algorithm == "RoundRobin":
                selected_algorithm = "BasicQosAware"
            elif selected_algorithm == "ProportionalFair":
                selected_algorithm = "QosAware"
            console.print(f"[yellow]⚡ Активирован QoS-режим.[/yellow] Алгоритм адаптирован на: [bold magenta]{selected_algorithm}[/bold magenta]\n")

        config_table = Table(title="Параметры запуска", box=box.ROUNDED, border_style="blue", show_header=False)
        config_table.add_column("Параметр", style="bold cyan")
        config_table.add_column("Значение", style="white")

        config_table.add_row("Сценарий", f"[bold green]{selected_scenario.upper()}[/bold green]" if args.qos else selected_scenario)
        config_table.add_row("Длительность", f"{args.duration:,} TTI".replace(",", " "))
        config_table.add_row("Планировщик", f"[bold magenta]{selected_algorithm}[/bold magenta]")
        config_table.add_row("Пользователей (UE)", str(args.ue_count))

        console.print(config_table)
        console.print()

        try:
            bs_cfg = BSConfig()
            ue_cfg = UEConfig(count=args.ue_count)
            sched_cfg = SchedulerConfig(algorithm=selected_algorithm)
            stats_cfg = StatsConfig(file_prefix="sim_stats")

            spec = SimulationSpec(
                duration=args.duration,
                scenario=selected_scenario,
                bs=bs_cfg,
                ues=ue_cfg,
                scheduler=sched_cfg,
                stats=stats_cfg
            )
        except ValueError as e:
            console.print(f"[bold red]✖ Ошибка инициализации параметров API:[/bold red] {e}")
            sys.exit(1)

        api = SimulationAPI()

        with console.status("[bold cyan]Валидация параметров симуляции...[/bold cyan]", spinner="dots"):
            errors = api.validate(spec)

        if errors:
            console.print("[bold red]✖ Ошибка валидации параметров:[/bold red]")
            for err in errors:
                console.print(f"  [red]•[/red] {err}")
            sys.exit(1)

        console.print("[bold green]✔ Конфигурация успешно прошла проверку.[/bold green]\n")

        stub_output = io.StringIO()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=40, complete_style="green", finished_style="bold green"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            task = progress.add_task("[cyan]Симуляция ядра (TTI)...", total=spec.duration)

            with redirect_stdout(stub_output):
                result = api.run(spec)

            progress.update(task, completed=spec.duration)

        raw_lines = [line for line in stub_output.getvalue().splitlines() if not line.startswith("===")]
        if raw_lines:
            cleaned_text = "\n".join(raw_lines)
            console.print()
            console.print(Panel(
                f"[cyan]{cleaned_text}[/cyan]",
                title="[bold yellow]Лог ядра / Stub Runner[/bold yellow]",
                border_style="yellow",
                expand=False
            ))

        console.print("\n[bold green]🎉 Симуляция успешно завершена![/bold green]\n")

        json_str = json.dumps(result.to_json(), indent=4, ensure_ascii=False)
        syntax = Syntax(json_str, "json", theme="monokai", line_numbers=False)

        console.print(Panel(
            syntax,
            title="[bold white]Результаты симуляции (JSON)[/bold white]",
            border_style="green",
            expand=False
        ))


if __name__ == '__main__':
    main()
