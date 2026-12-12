"""Parser for the SNDlib native ASCII format (networks and demand matrices)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_SECTION = re.compile(r"^(META|NODES|LINKS|DEMANDS|ADMISSIBLE_PATHS)\s*\(\s*$")


@dataclass
class SndlibNetwork:
    """Parsed content of one SNDlib native file."""

    name: str
    meta: dict[str, str] = field(default_factory=dict)
    nodes: list[str] = field(default_factory=list)
    coords: dict[str, tuple[float, float]] = field(default_factory=dict)  # node -> (lon, lat)
    # link_id -> (source, target, pre_installed_capacity, module_capacities)
    links: dict[str, tuple[str, str, float, list[float]]] = field(default_factory=dict)
    # demand_id -> (source, target, value)
    demands: dict[str, tuple[str, str, float]] = field(default_factory=dict)


def parse_native(path: Path) -> SndlibNetwork:
    """Parse an SNDlib native-format file.

    Only the sections used in this project are read (META, NODES, LINKS, DEMANDS).
    """
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    name = Path(path).stem
    for ln in lines[:3]:
        if ln.startswith("# network"):
            name = ln.split("# network", 1)[1].strip()
    net = SndlibNetwork(name=name)
    section = None
    for raw in lines:
        ln = raw.strip()
        if not ln or ln.startswith("#") or ln.startswith("?"):
            continue
        m = _SECTION.match(ln)
        if m:
            section = m.group(1)
            continue
        if ln == ")":
            section = None
            continue
        if section == "META":
            k, _, v = ln.partition("=")
            net.meta[k.strip()] = v.strip()
        elif section == "NODES":
            tok = ln.replace("(", " ").replace(")", " ").split()
            net.nodes.append(tok[0])
            if len(tok) >= 3:
                net.coords[tok[0]] = (float(tok[1]), float(tok[2]))
        elif section == "LINKS":
            # <id> ( <src> <tgt> ) <cap> <cap_cost> <routing_cost> <setup_cost> ( {<mod_cap> <mod_cost>}* )
            head, _, rest = ln.partition(")")
            lid, _, ends = head.partition("(")
            src, tgt = ends.split()
            nums_part, _, mods = rest.partition("(")
            nums = [float(x) for x in nums_part.split()]
            mod_vals = [float(x) for x in mods.replace(")", " ").split()]
            module_caps = mod_vals[0::2]
            net.links[lid.strip()] = (src, tgt, nums[0] if nums else 0.0, module_caps)
        elif section == "DEMANDS":
            # <id> ( <src> <tgt> ) <routing_unit> <value> <max_path_length>
            head, _, rest = ln.partition(")")
            did, _, ends = head.partition("(")
            src, tgt = ends.split()
            vals = rest.split()
            net.demands[did.strip()] = (src, tgt, float(vals[1]))
    return net
