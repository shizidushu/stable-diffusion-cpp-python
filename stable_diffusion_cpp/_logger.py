import sys
import ctypes
import logging

import stable_diffusion_cpp

# enum sd_log_level_t {
#     SD_LOG_DEBUG = 0,
#     SD_LOG_VERBOSE = 1,
#     SD_LOG_INFO = 2,
#     SD_LOG_WARN = 3,
#     SD_LOG_ERROR = 4
# };
SD_LOG_LEVEL_TO_LOGGING_LEVEL = {
    0: logging.DEBUG,
    1: logging.DEBUG,
    2: logging.INFO,
    3: logging.WARNING,
    4: logging.ERROR,
}

logger = logging.getLogger("stable-diffusion-cpp-python")


@stable_diffusion_cpp.sd_log_callback
def sd_log_callback(
    level: int,
    text: bytes,
    data: ctypes.c_void_p,
):
    # An unknown level must not raise: a callback that throws would swallow the
    # message it was supposed to deliver.
    threshold = SD_LOG_LEVEL_TO_LOGGING_LEVEL.get(level, logging.INFO)
    if logger.level <= threshold:
        print(text.decode("utf-8", errors="replace"), end="", flush=True, file=sys.stderr)


stable_diffusion_cpp.sd_set_log_callback(sd_log_callback, ctypes.c_void_p(0))


def set_verbose(verbose: bool):
    logger.setLevel(logging.DEBUG if verbose else logging.ERROR)


def log_event(level: int, message: str):
    if logger.level <= SD_LOG_LEVEL_TO_LOGGING_LEVEL[level]:
        print(message)
