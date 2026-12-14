"""Discover trusted public Python kits. Registry construction requires no database."""
from copy import deepcopy
from importlib import import_module
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from combat_declarations import compile_skill
from combat_effects import UNIT_KINDS
from combat_sim import Unit
from shikigami._levels import leveled_rows


class Registry:
    def __init__(self, directory=None):
        self.bundled = directory is None and getattr(sys, "frozen", False)
        self.directory = Path(directory) if directory is not None else Path(__file__).with_name("shikigami")
        self.reload()

    def reload(self):
        kits = {}
        max_kits = {}
        unit_kinds = {}
        public_panels = {}
        if self.bundled:
            names = Path(__file__).with_name("kits.txt").read_text("utf-8").splitlines()
            paths = [self.directory / (name+".py") for name in names]
        else:
            paths = sorted(self.directory.glob("*.py"))
        for path in paths:
            if path.stem.startswith("_"):
                continue
            if self.bundled:
                module = import_module("shikigami." + path.stem)
            else:
                spec = spec_from_file_location("shikigami." + path.stem, path)
                module = module_from_spec(spec)
                spec.loader.exec_module(module)
            owner = getattr(module, "UNIT_NAME", None)
            if owner != path.stem or owner in kits:
                raise ValueError(f"{path.name}: UNIT_NAME must equal the unique filename")
            unit_kind = getattr(module, "UNIT_KIND", "shikigami")
            if unit_kind not in UNIT_KINDS:
                raise ValueError(f"{path.name}: invalid UNIT_KIND")
            unit_kinds[owner] = unit_kind
            if hasattr(module, 'PUBLIC_PANEL'):
                public_panels[owner] = tuple(module.PUBLIC_PANEL)
            rows = getattr(module, "SKILLS", None)
            if not isinstance(rows, (list, tuple)) or not rows:
                raise ValueError(f"{owner}: expected a nonempty SKILLS list")
            unique = getattr(module, "UNIQUE_EFFECTS", {})
            if unique.keys() - {r["name"] for r in rows if isinstance(r,dict) and "name" in r}:
                raise ValueError(f"{owner}: unknown unique skill")
            rows = [dict(r, unique_effect=unique[r["name"]]) if isinstance(r,dict) and r.get("name") in unique
                    else r for r in rows]
            names = set()
            for row in rows:
                try:
                    skill = compile_skill(row)
                    if skill.name in names:
                        raise ValueError("Duplicate skill name")
                    names.add(skill.name)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path.name} {row.get('name','?') if isinstance(row,dict) else '?'}: {exc}") from exc
            kits[owner] = deepcopy(rows)
            max_kits[owner] = leveled_rows(owner, rows, getattr(module, "MAX_LEVEL", {}))
            for row in max_kits[owner]:
                compile_skill(row)
        if not kits:
            raise ValueError(f"No public kits in {self.directory}")
        self._kits = kits
        self._max_kits = max_kits
        self._unit_kinds = unit_kinds
        self.public_panels = public_panels

    @property
    def names(self):
        return tuple(self._kits)

    def kind_of(self, name):
        return self._unit_kinds[name]

    def skills_of(self, name, *, skill_level=1):
        if skill_level not in (1, "max"):
            raise ValueError("skill_level must be 1 or 'max'")
        return deepcopy((self._max_kits if skill_level == "max" else self._kits)[name])

    def build_unit(self, name, *, key=None, side, skill_level=1, **panel):
        skills = tuple(compile_skill(row) for row in self.skills_of(name, skill_level=skill_level))
        return Unit(key=key or name, side=side, species=name, unit_kind=self._unit_kinds[name],
                    skills=skills, **panel)


registry = Registry()
skills_of = registry.skills_of
build_unit = registry.build_unit

