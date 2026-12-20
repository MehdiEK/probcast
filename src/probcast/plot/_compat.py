try:
    import matplotlib.pyplot as plt
except ImportError as e:
    raise ImportError(
        "probcast.plot requires matplotlib. "
        "Install it with: pip install 'probcast[plot]'"
    ) from e

__all__ = ["plt"]
