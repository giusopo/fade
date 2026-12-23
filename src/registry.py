"""Registry of FADE's interchangeable components.

A registry lists, by name, the components of one kind: mutation operators or
bias symptoms. A component is a class that implements the interface of its
kind and registers itself with the ``register`` decorator. The registry finds
the components by importing every module of the package that contains them, so
adding a component only means adding a file to that package.
"""
import importlib
import inspect
import math
import pkgutil
from abc import ABC


class Component(ABC):
    """
    Base of everything a registry can contain.

    Attributes:
        name (str): Unique name among the components of the same kind, written
            in the results.
        order (float): Position in the execution order. It matters because the
            components share the random generators. Components that do not set
            it come last, sorted by name.
    """

    name = ''
    order = math.inf


class Registry:
    """Components of one kind, by name."""

    def __init__(self, kind, interface, package):
        """
        Args:
            kind (str): What the components are, used in error messages.
            interface (type): Abstract subclass of Component that they implement.
            package (str): Package whose modules define the components.
        """
        self._kind = kind
        self._interface = interface
        self._package = package
        self._components = {}
        self._discovered = False

    def register(self, component):
        """
        Class decorator: add a component to the registry.

        Raises:
            TypeError: If the class does not fully implement the interface.
            ValueError: If the component has no name or the name is already taken.
        """
        if (not inspect.isclass(component) or not issubclass(component, self._interface)
                or inspect.isabstract(component)):
            raise TypeError(f"{component!r} does not implement {self._interface.__name__}.")
        if not component.name:
            raise ValueError(f"{component.__name__} has no name.")
        if component.name in self._components:
            raise ValueError(f"A {self._kind} named '{component.name}' is already registered.")
        self._components[component.name] = component
        return component

    def discover(self):
        """Import the modules of the package, so that their components register themselves."""
        if self._discovered:
            return
        package = importlib.import_module(self._package)
        for module in pkgutil.iter_modules(package.__path__):
            importlib.import_module(f"{self._package}.{module.name}")
        self._discovered = True

    def names(self):
        """Names of all the components, in execution order (``order``, then name)."""
        self.discover()
        return sorted(self._components, key=lambda name: (self._components[name].order, name))

    def create(self, names=None, params=None):
        """
        Create the selected components.

        Args:
            names (Iterable[str] | None): Components to create; None means all of them.
            params (dict[str, dict] | None): Parameters by component name. Those
                that are missing keep their default value.

        Returns:
            list: One instance per component, always in execution order, whatever
            the order of ``names``.

        Raises:
            ValueError: If a name is unknown, the selection is empty or a
                parameter is not valid.
        """
        available = self.names()
        selected = set(available if names is None else names)
        params = params or {}
        unknown = sorted((selected | set(params)) - set(available))
        if unknown:
            raise ValueError(f"Unknown {self._kind}: {', '.join(unknown)}. "
                             f"Available: {', '.join(available)}.")
        if not selected:
            raise ValueError(f"Select at least one {self._kind}.")
        return [self._components[name](**params.get(name, {})) for name in available if name in selected]
