"""Finds what the checks look at by walking the package, so new code needs no entry."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from types import FunctionType, ModuleType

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


def client_classes() -> list[type]:
    """Every public class callers reach a method on: the clients and their resources."""
    packages = ("client", "async_client", "admin", "grpc", "index", "_client")
    modules = [
        module
        for module in package_modules()
        if (parts := module.__name__.split("."))[1:]
        and parts[1] in packages
        and not any(part.startswith("_") for part in parts[2:])
    ]
    return [cls for cls in classes_defined_in(modules) if not cls.__name__.startswith("_")]


def public_methods(cls: type) -> dict[str, FunctionType]:
    """The public methods of *cls*, inherited ones included, without its properties."""
    members = {name: inspect.getattr_static(cls, name) for name in dir(cls)}
    functions = {name: getattr(member, "__func__", member) for name, member in members.items()}
    return {
        name: function
        for name, function in functions.items()
        if not name.startswith("_") and inspect.isfunction(function)
    }


def family_name(function: FunctionType) -> str:
    """``Backups.create`` for that method on ``Backups``, ``AsyncBackups`` or a gRPC twin."""
    owner, _, name = function.__qualname__.rpartition(".")
    return f"{owner.removeprefix('Async').removeprefix('Grpc')}.{name}"
