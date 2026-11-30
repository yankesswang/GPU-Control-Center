"""Process-wide feature flags read from the environment."""
import os


def demo_enabled() -> bool:
    """Simulated demo nodes/models are shown only when ENABLE_DEMO=true (default off, matching compose)."""
    return os.getenv('ENABLE_DEMO', 'false').strip().lower() == 'true'
