"""Check the sign of the normal derivative with diagnostics enabled."""

import unittest

import numpy as np

import jax
import main
import main_new
import bim_mfs_original


class NeumannDiagnosticsTest(unittest.TestCase):
    def test_verbose_keeps_signed_matrix(self):
        points = np.random.default_rng(1).standard_normal((64, 3))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        sources = 2 * points
        # On the unit sphere the outward normal equals the position.
        delta = points[:, None, :] - sources[None, :, :]
        expected = -np.einsum("ik,ijk->ij", points, delta) / (
            4 * np.pi * np.linalg.norm(delta, axis=2) ** 3
        )
        original = bim_mfs_original.build_mfs_neumann_matrix
        for build in (original, jax.jit(original)):
            matrix = build(points, points, sources)
            np.testing.assert_allclose(matrix, expected, rtol=1e-12, atol=1e-14)
        for module in (main, main_new):
            for verbose in (False, True):
                for outer_jit in (False, True):
                    build = module.build_mfs_neumann_matrix
                    if outer_jit:
                        build = jax.jit(build, static_argnames=("verbose",))
                    with self.subTest(module=module.__name__, verbose=verbose, outer_jit=outer_jit):
                        matrix = build(points, points, sources, verbose=verbose)
                        np.testing.assert_allclose(matrix, expected, rtol=1e-12, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
