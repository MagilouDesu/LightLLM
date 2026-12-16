from functools import lru_cache

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def _get_metax_ops():
    try:
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    except ImportError:
        logger.info("MetaX causal_conv1d kernels are unavailable. Using the default implementation.")
        return None, None

    return causal_conv1d_fn, causal_conv1d_update
