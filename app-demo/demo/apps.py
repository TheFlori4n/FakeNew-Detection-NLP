import os
import sys
import logging

from django.apps import AppConfig
from django.conf import settings

from .services.llama_inference import preload_model

logger = logging.getLogger(__name__)


class DemoConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "demo"

    def ready(self) -> None:
        should_preload = os.getenv("LLAMA_PRELOAD", "1").lower() in {"1", "true", "yes"}
        running_server = "runserver" in sys.argv
        is_main_process = os.environ.get("RUN_MAIN") == "true"
        if not should_preload:
            logger.info("LLAMA_PRELOAD=0 -> skip model preload.")
            return

        if (running_server and is_main_process) or not settings.DEBUG:
            preload_model()
