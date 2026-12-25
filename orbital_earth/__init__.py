"""The name of orbital_worlds until 2.0.0: `orbital_earth` and its modules are those of
`orbital_worlds`, the same objects, and importing it warns."""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

import orbital_worlds
from orbital_worlds import __all__, __version__  # noqa: F401

warnings.warn("orbital_earth is now orbital_worlds: import that; the old name will be removed",
              FutureWarning, stacklevel=2)  # fmt: skip


class _Renamed(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """`orbital_earth.x` is the module `orbital_worlds.x`, not a second copy of it."""

    def find_spec(self, name, path=None, target=None):
        if not name.startswith("orbital_earth.") or name == "orbital_earth.__main__":
            return None
        new = "orbital_worlds" + name[len("orbital_earth"):]
        if importlib.util.find_spec(new) is None:
            return None
        return importlib.util.spec_from_loader(name, self)

    def create_module(self, spec):
        module = importlib.import_module("orbital_worlds" + spec.name[len("orbital_earth"):])
        spec.loader_state = module.__spec__  # (the import puts its own in the module)
        return module

    def exec_module(self, module):
        module.__spec__ = module.__spec__.loader_state


sys.meta_path.insert(0, _Renamed())


def __getattr__(name):
    return getattr(orbital_worlds, name)
