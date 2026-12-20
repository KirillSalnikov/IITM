"""Refractive index shared by the solver, checkpoint readers and size series."""

import math


def passive_index(text):
    """Keep legacy real values numeric and store absorbing indices as canonical text in JSON."""
    n = complex(str(text).replace("i", "j"))
    if not (math.isfinite(n.real) and math.isfinite(n.imag) and n.real > 0 and n.imag >= 0):
        raise ValueError("the refractive index requires Re(n)>0 and Im(n)>=0")
    return n.real if n.imag == 0 else f"{n.real}+{n.imag}i"


def is_absorbing(index):
    return isinstance(passive_index(index), str)


def layer_flags(parser):
    parser.add_argument("--layer-rule", choices=("radial", "face-normal"), default="radial",
                        help="material interface rule; face-normal uses FP64 on absorbing regular hexagonal prisms")


def check_layer_rule(parser, args, geometry):
    if args.layer_rule == "face-normal":
        if geometry and (geometry[2].get("bore") or geometry[2].get("cavity_mu")):
            parser.error("a hollow prism requires --layer-rule radial")
        if not is_absorbing(args.index):
            parser.error("--layer-rule face-normal requires an absorbing index")
        if geometry and geometry[2]["backend"] != "analytic_hex":
            parser.error("--layer-rule face-normal requires a regular prism using analytic hexagonal symmetry")
