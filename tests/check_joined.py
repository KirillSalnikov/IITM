"""Joined-shell geometry, D2h reduction, radial scaling and CUDA equivalence."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import ConvexHull

from check_obj import obj, rel, run
from mesh_run import measured_mesh_change
from obj_geometry import inspect_obj


def joined(path, centers=(1., -1.), radii=(1., 1.)):
    vertices, faces, lookup = [], [], {}
    for center, radius in zip(centers, radii):
        points = np.array([[center+radius, 0, 0], [center-radius, 0, 0],
                           [center, .6, 0], [center, -.6, 0],
                           [center, 0, .4], [center, 0, -.4]])
        ids = []
        for point in points:
            key = tuple(point)
            if key not in lookup:
                lookup[key] = len(vertices)
                vertices.append(point)
            ids.append(lookup[key])
        faces.extend([[ids[i] for i in face] for face in ConvexHull(points).simplices])
    obj(path, vertices, faces)


def solve(path, folder, symmetry='auto', scaled=True, device='cpu'):
    args = ['--shape', str(path), '--point-joined', '--symmetry', symmetry,
            '-k', '1.3', '--case', '4', '16', '32', '--fp64', '-j', '1',
            '-d', device, '--checkpoint-every', '8', '-o', str(folder)]
    if scaled:
        args += ['--scaled-waves']
    assert run.main(args) in (None, 0)
    grid = folder/'L4-r16-t32'
    return grid, np.load(grid/'mueller.npz')['mueller_um2_per_sr']


def rejected(path, **options):
    try:
        inspect_obj(path, **options)
    except ValueError:
        return
    raise AssertionError(f'unsupported geometry accepted: {path}')


def checkpoint(path):
    with path.open('rb') as stream:
        header = stream.readline()
        done = int(stream.readline())
        values = np.frombuffer(stream.read(), dtype=np.complex128)
    return header, done, values


def main():
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        shape = root/'joined.obj'
        joined(shape)
        rejected(shape)
        meta = inspect_obj(shape, point_joined=True)[2]
        assert meta['isometries'] == 8 and meta['rotation_order'] == 2
        assert meta['vertical_mirror'] and meta['horizontal_mirror']
        # Both shells share a tip, but their material overlaps: reject this too.
        bad = root/'overlap.obj'
        joined(bad, (1., .8), (1., .8))
        rejected(bad, point_joined=True)
        joined(bad, (1., -1.2))
        rejected(bad, point_joined=True)

        grid, scaled = solve(shape, root/'scaled')
        _, plain = solve(shape, root/'plain', scaled=False)
        _, full = solve(shape, root/'full', symmetry='none')
        assert rel(scaled, plain) < 1e-10
        assert rel(scaled, full) < 1e-10
        info = json.loads((grid/'mesh.json').read_text())
        assert info['shape']['self_vertical']
        assert len(list(grid.glob('obj-*.bin'))) == 8

        # Resume an internal scaled checkpoint, then verify the final physical T.
        reference = next(grid.glob('obj-*.bin'))
        header, done, expected = checkpoint(reference)
        assert done == 16
        fields = header.decode().split()
        _, digest, ka, index, L, nr, nt, cyclic, sector, parity, _, vertical = fields
        resumed = root/'resumed.bin'
        command = [str(run.bin_dir/'iitm_mesh_cpu'), str(root/'scaled/body.mesh'),
                   ka, index, L, nr, nt, cyclic, sector, parity, 'cpu', str(resumed), '8', digest]
        env = dict(os.environ, IITM_MESH_WAVE_SCALE='1', IITM_MESH_VERTICAL_PARITY=vertical,
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        subprocess.run(command, env=dict(env, IITM_MESH_STOP_AFTER='8'), check=True)
        assert checkpoint(resumed)[1] == 8
        subprocess.run(command, env=env, check=True)
        actual_header, done, actual = checkpoint(resumed)
        assert actual_header == header and done == 16
        assert np.linalg.norm(actual-expected) < 1e-12*np.linalg.norm(expected)
        _, reused = solve(shape, root/'scaled')
        assert np.array_equal(reused, scaled)

        # An element outside the usual six must participate in convergence.
        policy = dict(percent=1., ldr_percent=1., convergence_quantity='mueller')
        changed = scaled.copy()
        changed[:, 0, 2] += .02*scaled[:, 0, 0]
        assert not measured_mesh_change(changed, scaled, None, policy)['passed']
        assert measured_mesh_change(scaled, scaled, None, policy)['passed']
        policy['convergence_quantity'] = 'mueller-and-ldr'
        assert not measured_mesh_change(scaled, scaled, None, policy)['passed']
        assert not measured_mesh_change(scaled, scaled, .02, policy)['passed']
        assert measured_mesh_change(scaled, scaled, .001, policy)['passed']

        if '--cuda' in sys.argv:
            # No CPU fallback: this comparison must actually exercise CUDA.
            os.environ.update(IITM_MESH_GPU_ASSEMBLY='1', IITM_MESH_PERSISTENT='1',
                              IITM_MESH_BATCH_LAYERS='1', IITM_MESH_SINGLE_LU='1',
                              IITM_CUDA_IRS='1', IITM_MESH_CUDA_MIN_MODES='0',
                              IITM_MESH_GPU_CPU_FALLBACK='0')
            _, accelerated = solve(shape, root/'cuda', device='cuda')
            assert rel(accelerated, scaled) < 1e-8
            execution = [json.loads(row) for row in (root/'cuda/solver_execution.jsonl').read_text().splitlines()]
            assert len(execution) == 8 and all(row['device'] == 'cuda' for row in execution)
        print('Point contact, overlap rejection, D2h, scaled restart and all-16 convergence passed.')


if __name__ == '__main__':
    main()
