"""A do-nothing `modal`, so docker/modal-*/app.py can be imported without Modal.

Its decorators return what they decorate; every other call just chains.
"""
import inspect
import types


class _Anything:
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs and (inspect.isclass(args[0]) or inspect.isfunction(args[0])):
            return args[0]
        return self


def module() -> types.ModuleType:
    stub = types.ModuleType("modal")
    anything = _Anything()
    for name in ("App", "Image", "Secret", "Volume", "cls", "enter", "method",
                 "concurrent", "fastapi_endpoint"):
        setattr(stub, name, anything)
    return stub
