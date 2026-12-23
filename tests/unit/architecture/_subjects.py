"""Finds what the checks look at by walking the package, so new code needs no entry."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from types import ModuleType

import pinecone


def package_modules() -> list[ModuleType]:
    """Every Python module of the installed ``pinecone`` package, imported."""
    names = [
        info.name
        for info in pkgutil.walk_packages(pinecone.__path__, "pinecone.")
        if info.name != "pinecone._grpc"
    ]
    return [importlib.import_module(name) for name in ("pinecone", *names)]


def classes_defined_in(modules: list[ModuleType]) -> list[type]:
    """Each class defined in *modules*, once, in definition order."""
    return [
        member
        for module in modules
        for name, member in vars(module).items()
        if inspect.isclass(member)
        and member.__module__ == module.__name__
        and member.__name__ == name
    ]
