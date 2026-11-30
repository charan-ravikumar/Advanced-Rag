# ============================================
# IMPORTS
# ============================================

import logging

# ============================================
# LOGGER CONFIG
# ============================================

# httpx logs every request URL at INFO, and a Snowflake URL contains the account identifier: warnings only
logging.getLogger("httpx").setLevel(logging.WARNING)

logging.basicConfig(

    level=logging.INFO,

    format=(

        "%(asctime)s | "

        "%(levelname)s | "

        "%(name)s | "

        "%(message)s"
    )
)


# ============================================
# LOGGER FACTORY
# ============================================

def get_logger(
    name
):

    return logging.getLogger(name)

logging.getLogger(
    "opentelemetry"
).setLevel(logging.ERROR)
