import numpy as np

from pfs.ga.pfsspec.core.obsmod.resampling.resampler import Resampler

from ...test_base import TestBase

class TestResampler(TestBase):
    def test_find_edges(self):
        res = Resampler()

        wave_edges = np.linspace(3000, 9000, 6001)
        wave = 0.5 * (wave_edges[1:] + wave_edges[:-1])
        we = res.find_wave_edges(wave)

        self.assertEqual(we.shape, wave_edges.shape)

    def test_resample_mask(self):
        res = Resampler()

        wave_edges = np.linspace(3000, 9000, 6001)
        wave = 0.5 * (wave_edges[1:] + wave_edges[:-1])

        nwave_edges = np.linspace(3000, 9000, 601)
        nwave = 0.5 * (nwave_edges[1:] + nwave_edges[:-1])

        res.init(nwave, nwave_edges)

        # Boolean mask
        mask = (np.random.uniform(size=wave.shape) < 0.5)
        nmask = res.resample_mask(wave, wave_edges, mask)
        self.assertTrue(nmask.dtype == bool)

        # Integer mask
        mask = np.random.random_integers(0, 256, size=wave.shape)
        nmask = res.resample_mask(wave, wave_edges, mask)
        self.assertTrue(nmask.dtype == mask.dtype)

        res.reset()

    def test_resample_mask_overlap(self):
        # By default, the source pixels are the ones that overlap with the target pixel
        res = Resampler()
        wave_edges = np.arange(0.0, 9.0)
        wave = res.find_wave_centers(wave_edges)
        nwave_edges = np.array([ 0.0, 2.0, 3.5, 4.0, 6.0, 8.0 ])
        nwave = res.find_wave_centers(nwave_edges)

        mask = np.array([ 1, 2, 0, 4, 0, 0, 8, 16 ], dtype=np.uint32)
        nmask = res.resample_mask(wave, wave_edges, mask, target_wave=nwave, target_wave_edges=nwave_edges)
        self.assertEqual(mask.dtype, nmask.dtype)
        np.testing.assert_array_equal(nmask, [ 1 | 2, 4, 4, 0, 8 | 16 ])

        # True means good
        nmask = res.resample_mask(wave, wave_edges, mask == 0, target_wave=nwave, target_wave_edges=nwave_edges)
        np.testing.assert_array_equal(nmask, [ False, False, False, True, False ])

    def test_resample_mask_outside(self):
        # There are no source pixels outside the coverage
        res = Resampler()
        wave_edges = np.arange(0.0, 9.0)
        wave = res.find_wave_centers(wave_edges)
        nwave_edges = np.arange(-4.0, 14.0, 2.0)
        nwave = res.find_wave_centers(nwave_edges)

        nmask = res.resample_mask(wave, wave_edges, np.full(8, 3), target_wave=nwave, target_wave_edges=nwave_edges)
        np.testing.assert_array_equal(nmask, [ 0, 0, 3, 3, 3, 3, 0, 0 ])

    def test_resample_line_mask(self):
        res = Resampler()
        wave = np.arange(6.0)
        line = np.array([ 1.0, 1.0, 1e6, 1.0, 1.0, 1.0 ])
        mask = np.array([ 0, 0, 1, 0, 2, 0 ])
        nwave = np.array([ 0.5, 1.0, 1.5, 2.5, 3.0, 3.5, 4.5 ])

        nline, _, valid = res.resample_line(wave, None, line, mask=mask, mask_bits=1, target_wave=nwave)
        np.testing.assert_array_equal(valid, [ True, True, False, False, True, True, True ])
        np.testing.assert_array_equal(nline, np.where(valid, 1.0, np.nan))
