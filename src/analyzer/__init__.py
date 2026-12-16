"""Static analysis of Python repositories."""

from .ast_parser import ASTParser, parse_project
from .dependency_graph import DependencyGraph

__all__ = ["ASTParser", "DependencyGraph", "parse_project"]
