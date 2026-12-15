"""Evaluate saved IITM blocks for fixed ZYZ Euler angles or a uniform orientation sample."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from average import blocks


def waves(directions, order):
    """Transverse vector spherical waves in the local (theta, phi) basis."""
    x, y, z = directions.T
    sine = np.hypot(x, y)
    pole = sine < 1e-14
    phi = np.where(pole, 0., np.arctan2(y, x))
    sine = np.where(pole, 0., sine)
    cosine, az_sine = np.cos(phi), np.sin(phi)
    frame = np.stack((np.column_stack((z*cosine, z*az_sine, -sine)),
                      np.column_stack((-az_sine, cosine, 0*z))), axis=1)
    sine, z = sine[:, None], z[:, None]
    divisor = np.where(pole[:, None], 1., sine)
    values = np.empty((len(x), 2*order*(order+2), 2), complex)
    m_all = np.arange(order+1)
    phase = np.exp(1j*phi[:, None]*m_all) * (-1.)**m_all
    prev = np.zeros((len(x), order+1))
    curr = np.zeros_like(prev)
    curr[:, 0] = 1.
    for l in range(1, order+1):
        m = m_all[:l]
        nxt = np.zeros_like(curr)
        nxt[:, :l] = ((2*l-1)*z*curr[:, :l] - np.sqrt((l-1)**2-m*m)*prev[:, :l]) / np.sqrt(l*l-m*m)
        nxt[:, l] = sine[:, 0]*np.sqrt((2*l-1)/(2*l))*curr[:, l-1]
        m = m_all[:l+1]
        p = m*nxt[:, :l+1]/divisor
        t = (l*z*nxt[:, :l+1] - np.sqrt(l*l-m*m)*curr[:, :l+1])/divisor
        p[pole] = 0.
        t[pole] = 0.
        if pole.any():
            zp = z[pole, 0]
            p[pole, 1] = .5*np.sqrt(l*(l+1))*zp**(l-1)
            t[pole, 1] = zp*p[pole, 1]
        center = 2*(l*(l+1)-1)
        factor = (1j)**(-l)*np.sqrt((2*l+1)/(l*(l+1)))
        for sign in (1, -1):
            start = int(sign < 0)
            ids = center + sign*2*m[start:]
            ph = phase[:, start:l+1]
            if sign < 0:
                ph = ph.conj()*(-1.)**m[start:]
            pp, tt = sign*factor*ph*p[:, start:], factor*ph*t[:, start:]
            values[:, ids, 0], values[:, ids, 1] = pp, 1j*tt
            values[:, ids+1, 0], values[:, ids+1, 1] = tt, 1j*pp
        prev, curr = curr, nxt
    return values, frame


def scattered(folder, incident, tile):
    nr = len(incident)
    out = np.zeros_like(incident)  # modes outside a restricted basis have zero scattered field
    # A physical block and its mirror have the same coefficients. Apply both
    # sets of incident waves while each column tile is resident.
    for _, group in groupby(blocks(folder), key=lambda entry: getattr(entry[2], 'filename', id(entry[2]))):
        partners = []
        sources = []
        for _, modes, matrix, mirrored in group:
            l, m, pol = modes.T
            ids = 2*(l*(l+1)+m-1)+pol
            sign = np.where(mirrored & ((pol+m) % 2 == 1), -1, 1)
            rhs = incident[:, ids, :].transpose(1, 0, 2).reshape(len(ids), 2*nr)
            sources.append(rhs*sign[:, None])
            partners.append((ids, sign))
        rhs = np.concatenate(sources, axis=1) if len(sources) > 1 else sources[0]
        del sources
        response = np.zeros_like(rhs)
        for first in range(0, len(matrix), tile):
            sl = slice(first, first+tile)
            response += matrix[:, sl] @ rhs[sl]
        for j, (ids, sign) in enumerate(partners):
            panel = response[:, 2*nr*j:2*nr*(j+1)] * sign[:, None]
            out[:, ids, :] = panel.reshape(len(ids), nr, 2).transpose(1, 0, 2)
    return out


def shape_metadata(folder):
    for path in (folder/"mesh.json", folder.parent/"input.json"):
        if path.is_file():
            return json.loads(path.read_text()).get("shape")
    return None


def evaluate(folder, rotations, angles, wavelength, batch=64, tile=256):
    rotations = np.asarray(rotations).reshape(-1, 3, 3)
    if (folder/"mesh.json").exists():
        order = json.loads((folder/"mesh.json").read_text())["grid"][0]
    else:
        with (folder / "s0p0.bin").open("rb") as f:
            order = int(f.readline().split()[4])
    shape = shape_metadata(folder)
    if shape:
        rotations = rotations @ np.array(shape["body_axes_in_obj"]).T
    theta = np.deg2rad(angles)
    rays = np.column_stack((np.sin(theta), 0*theta, np.cos(theta)))
    tangent = np.stack((np.column_stack((np.cos(theta), 0*theta, -np.sin(theta))),
                        np.tile([0., 1., 0.], (len(theta), 1))), axis=1)
    pauli = np.array([[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]]])
    total = np.zeros((len(theta), 4, 4))
    # Limit temporary outgoing wave tables to roughly 128 MiB.
    directions = max(1, (128 << 20)//(64*order*(order+2)))
    batch = min(batch, max(1, (768 << 20)//(128*order*(order+2))))
    for first in range(0, len(rotations), batch):
        rot = rotations[first:first+batch]
        inc = np.empty((len(rot), 2*order*(order+2), 2), complex)
        for start in range(0, len(rot), directions):
            view = rot[start:start+directions]
            wi, ei = waves(view[:, 2, :], order)
            inc[start:start+len(view)] = np.einsum("rqi,rib,rjb->rqj", wi.conj(), ei, view[:, :2, :])
            del wi
        out = scattered(folder, inc, tile)
        del inc
        for start in range(0, len(rot), directions):
            view = rot[start:start+directions]
            width = max(1, directions//len(view))
            for j in range(0, len(theta), width):
                sl = slice(j, j+width)
                dirs = np.einsum("aj,rjb->rab", rays[sl], view)
                wo, eo = waves(dirs.reshape(-1, 3), order)
                amp = np.einsum("raqi,rqj->raij", wo.reshape(*dirs.shape[:2], -1, 2), out[start:start+len(view)])
                del wo
                transform = np.einsum("aij,rjk,rabk->raib", tangent[sl], view, eo.reshape(*dirs.shape[:2], 2, 3))
                jones = (transform @ amp)*(-1j*wavelength/(2*np.pi))
                total[sl] += .5*np.einsum("pij,rajk,qkl,rail->apq", pauli, jones, pauli, jones.conj()).real
    return total/len(rotations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--euler", nargs=3, type=float, metavar=("ALPHA", "BETA", "GAMMA"), help="active ZYZ rotation, degrees")
    group.add_argument("--orientations", type=int, help="scrambled Sobol sample size, a power of two")
    parser.add_argument("--seed", type=int, default=773)
    parser.add_argument("--wavelength", type=float, default=.532, help="vacuum wavelength in micrometres")
    parser.add_argument("--angles", nargs="+", type=float, default=list(range(181)))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--tile", type=int, default=256)
    args = parser.parse_args()
    if min(args.batch, args.tile, args.wavelength) <= 0 or not np.isfinite(args.angles).all() or not all(0 <= a <= 180 for a in args.angles):
        parser.error("invalid wavelength, angles or batch sizes")
    if args.euler is not None:
        rot = Rotation.from_euler("ZYZ", [args.euler], degrees=True).as_matrix()
    else:
        n = args.orientations
        if n <= 0 or n & (n-1):
            parser.error("--orientations must be a positive power of two")
        u = qmc.Sobol(3, scramble=True, seed=args.seed).random_base2(n.bit_length()-1)
        period = 2*np.pi if shape_metadata(args.folder) else np.pi/3
        euler = np.column_stack((2*np.pi*u[:, 0], np.arccos(2*u[:, 1]-1), period*u[:, 2]))
        rot = Rotation.from_euler("ZYZ", euler).as_matrix()
    result = evaluate(args.folder, rot, args.angles, args.wavelength, args.batch, args.tile)
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite Mueller matrix")
    names = ["theta_deg"] + [f"M{i+1}{j+1}" for i in range(4) for j in range(4)]
    np.savetxt(args.output, np.column_stack((args.angles, result.reshape(-1, 16))),
               delimiter=",", comments="", header=",".join(names))


if __name__ == "__main__":
    main()
