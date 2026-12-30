"""Local live inference display."""

__all__ = ["WatchDisplay"]


# __getattr__()
# Loads the display the first time it is asked for.
# Inputs: the name. Output: the class.
# The worker itself only writes which mode a job should show, and should not pay for
# OpenCV and a web server to do that.
def __getattr__(name: str):

    if name == "WatchDisplay":
        from .display import WatchDisplay

        return WatchDisplay
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
