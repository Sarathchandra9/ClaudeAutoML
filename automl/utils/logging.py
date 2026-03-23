"""Rich-based logging utilities for pipeline output."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

console = Console()


def log_info(message: str) -> None:
    """Print an info message."""
    console.print(f"[bold blue]ℹ[/bold blue] {message}")


def log_success(message: str) -> None:
    """Print a success message."""
    console.print(f"[bold green]✓[/bold green] {message}")


def log_warning(message: str) -> None:
    """Print a warning message."""
    console.print(f"[bold yellow]⚠[/bold yellow] {message}")


def log_error(message: str) -> None:
    """Print an error message."""
    console.print(f"[bold red]✗[/bold red] {message}")


def log_agent_start(agent_name: str) -> None:
    """Log the start of an agent."""
    console.print(f"\n[bold cyan]{'─' * 60}[/bold cyan]")
    console.print(f"[bold cyan]Agent: {agent_name}[/bold cyan]")
    console.print(f"[bold cyan]{'─' * 60}[/bold cyan]")


def log_agent_complete(agent_name: str) -> None:
    """Log the completion of an agent."""
    console.print(f"[bold green]✓ {agent_name} completed[/bold green]")


def create_progress() -> Progress:
    """Create a Rich progress bar for training."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    )


def print_table(title: str, columns: list[str], rows: list[list[str]]) -> None:
    """Print a formatted table."""
    table = Table(title=title, show_lines=True)
    for col in columns:
        table.add_column(col, justify="center")
    for row in rows:
        table.add_row(*row)
    console.print(table)


def print_panel(title: str, content: str) -> None:
    """Print a formatted panel."""
    console.print(Panel(content, title=title, border_style="cyan"))
