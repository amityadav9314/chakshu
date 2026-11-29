"""Report which inference backends work on this machine and which one `--backend auto` would pick."""

import platform
import sys

from rich.console import Console
from rich.table import Table

from src.detectors.factory import EDGETPU_MODEL, INT8_MODEL, default_ultralytics_model, resolve_backend
from src.detectors.tflite_backend import EDGETPU_LIBRARY, edgetpu_available, load_edgetpu_delegate, load_tflite_runtime
from src.detectors.ultralytics_backend import configure_rocm_env

console = Console()


def check_torch() -> str:
    configure_rocm_env()
    try:
        import torch
    except ImportError:
        return "[yellow]not installed (make setup)[/yellow]"
    if torch.cuda.is_available():
        kind = f"ROCm {torch.version.hip}" if getattr(torch.version, "hip", None) else f"CUDA {torch.version.cuda}"
        return f"[green]{kind}: {torch.cuda.get_device_name(0)}[/green]"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "[green]Apple MPS[/green]"
    return f"[yellow]torch {torch.__version__}, CPU only[/yellow]"


def check_tflite() -> str:
    try:
        interpreter, _ = load_tflite_runtime()
    except ImportError:
        return "[yellow]not installed (make setup-edge)[/yellow]"
    return f"[green]{interpreter.__module__}[/green]"


def check_edgetpu() -> str:
    if edgetpu_available():
        return "[green]Coral Edge TPU found[/green]"
    try:
        load_edgetpu_delegate()
    except Exception as e:  # noqa: BLE001 - surface the driver's own message
        return f"[yellow]not available ({EDGETPU_LIBRARY}): {e}[/yellow]"
    return "[yellow]not available[/yellow]"


def model_status(path) -> str:
    return f"[green]{path}[/green]" if path.exists() else f"[yellow]missing: {path}[/yellow]"


def main(argv: list[str] | None = None) -> None:
    table = Table(title="Chakshu hardware check", show_header=False)
    table.add_row("Python / OS", f"{sys.version.split()[0]} / {platform.system()} {platform.machine()}")
    table.add_row("PyTorch GPU", check_torch())
    table.add_row("TFLite runtime", check_tflite())
    table.add_row("Edge TPU", check_edgetpu())
    table.add_row("Ultralytics model", model_status(default_ultralytics_model()))
    table.add_row("TFLite CPU model", model_status(INT8_MODEL))
    table.add_row("Edge TPU model", model_status(EDGETPU_MODEL))
    try:
        backend, model = resolve_backend(None)
        table.add_row("--backend auto", f"[bold green]{backend} ({model.name})[/bold green]")
    except RuntimeError as e:
        table.add_row("--backend auto", f"[bold red]{e}[/bold red]")
    console.print(table)


if __name__ == "__main__":
    main()
