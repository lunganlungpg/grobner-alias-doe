"""Exact aliasing of any factorial design: ideals, words, projectivity and models."""

from .designs import (
    column_classes,
    fraction,
    full_factorial,
    half_hadamard,
    l9,
    l18,
    plackett_burman,
)
from .ideal import Ideal, exact, grevlex, grlex, is_hierarchical, lex, vanishing_ideal, weighted
from .models import fan, hierarchical_models, identifiable
from .words import (
    alias_table,
    es2,
    es2_bound,
    generalized_resolution,
    indicator,
    less_aberration,
    projectivity,
    spark,
    strength,
    wordlength_pattern,
    words,
)

__all__ = [
    "Ideal",
    "alias_table",
    "column_classes",
    "es2",
    "es2_bound",
    "exact",
    "fan",
    "fraction",
    "full_factorial",
    "generalized_resolution",
    "grevlex",
    "grlex",
    "half_hadamard",
    "hierarchical_models",
    "identifiable",
    "indicator",
    "is_hierarchical",
    "l18",
    "l9",
    "less_aberration",
    "lex",
    "plackett_burman",
    "projectivity",
    "spark",
    "strength",
    "vanishing_ideal",
    "weighted",
    "wordlength_pattern",
    "words",
]
__version__ = "0.1.0"
