"""Scheduler dispatch rules shared by the route and combat runtimes."""


def dispatch_scheduler(scheduler, base_cls: type, owner_attr: str, owner, label: str):
    """Return a fresh scheduler bound to ``owner``, refusing reuse across runs.

    Args:
        scheduler: what the user's factory returned.
        base_cls: the scheduler base class for this runtime.
        owner_attr: attribute the scheduler must set to its owner.
        owner: the object the factory was handed.
        label: runtime name used in error messages.
    """
    if not isinstance(scheduler, base_cls):
        raise TypeError(f"{label} scheduler factory must return a {base_cls.__name__}")
    if getattr(scheduler, owner_attr, None) is not owner:
        raise ValueError(f"{label} scheduler must be bound to the {label} passed to the factory")
    if scheduler._dispatched:
        raise ValueError(f"{label} scheduler factory must return a new instance for each run")
    scheduler._dispatched = True
    return scheduler
