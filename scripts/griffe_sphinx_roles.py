"""Griffe extension: Sphinx markup in tttrkit docstrings to Markdown.

The docstrings use Sphinx roles (``:func:`name```, ``:mod:`.module```) and
reST literal-block markers (``text::``); mkdocstrings renders Markdown. This
extension rewrites them before rendering:

- A role becomes a cross-reference link, ``[`name`][canonical.path]``. The
  name is resolved like Python would in the docstring's scope (class, module,
  enclosing packages; a leading dot is relative to the package). A name that
  does not resolve becomes inline code, with a warning.
- ``text::`` before an indented block becomes ``text:``.

Used by the mkdocstrings handler in mkdocs.yml; not part of the package.
"""

import logging
import re

import griffe

_logger = logging.getLogger(f"mkdocs.plugins.{__name__}")

_ROLE = re.compile(r":(?:func|meth|class|mod|attr|data|exc|obj):`(~?)([^`]+)`")
_LITERAL_MARKER = re.compile(r"(\S)::[ \t]*\n")


def _target_path(member: griffe.Object | griffe.Alias) -> str | None:
    try:
        return member.final_target.path if member.is_alias else member.path
    except (griffe.AliasResolutionError, griffe.CyclicAliasError):
        return None


def _lookup(scope: griffe.Object, dotted: str) -> str | None:
    try:
        return _target_path(scope[dotted])
    except (KeyError, ValueError, griffe.AliasResolutionError, griffe.CyclicAliasError):
        return None


def _scopes(obj: griffe.Object) -> list[griffe.Object]:
    """The object (if a class), its module, then each enclosing package."""
    scopes = [obj] if obj.is_class else []
    module = obj if obj.is_module else obj.module
    while module is not None:
        scopes.append(module)
        module = module.parent
    return scopes


def _resolve(obj: griffe.Object, root: griffe.Module, name: str) -> str | None:
    if name.startswith("."):
        module = obj if obj.is_module else obj.module
        package = module if module.is_package else module.parent
        return _lookup(package, name.lstrip(".")) if package else None
    if name == root.name:
        return root.path
    if name.startswith(root.name + "."):
        return _lookup(root, name[len(root.name) + 1 :])
    for scope in _scopes(obj):
        path = _lookup(scope, name)
        if path:
            return path
    return None


def _convert(obj: griffe.Object, root: griffe.Module, text: str) -> str:
    def role(match: re.Match) -> str:
        tilde, name = match.groups()
        shown = name.rsplit(".", 1)[-1] if tilde else name.lstrip(".")
        path = _resolve(obj, root, name)
        if path is None:
            _logger.warning("%s: cannot resolve %r in docstring", obj.path, name)
            return f"`{shown}`"
        return f"[`{shown}`][{path}]"

    text = _ROLE.sub(role, text)
    return _LITERAL_MARKER.sub(r"\1:\n", text)


def _walk(obj: griffe.Object):
    yield obj
    for member in obj.members.values():
        if not member.is_alias:
            yield from _walk(member)


class SphinxRoles(griffe.Extension):
    def on_package(self, *, pkg: griffe.Module, **kwargs) -> None:
        for obj in _walk(pkg):
            if obj.docstring is not None:
                obj.docstring.value = _convert(obj, pkg, obj.docstring.value)
