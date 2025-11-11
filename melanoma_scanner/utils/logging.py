
from rich.console import Console
from rich.logging import RichHandler
import logging

_console = Console()
_log = logging.getLogger("melanoma_scanner")
if not _log.handlers:
    handler = RichHandler(console=_console, markup=True, rich_tracebacks=True, show_path=False)
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[handler])
log = _log
