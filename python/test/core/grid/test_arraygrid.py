import os
import numpy as np
from numpy.testing import assert_array_equal
import h5py

from pfs.ga.pfsspec.core.grid import ArrayGrid
from pfs.ga.pfsspec.core.grid import GridAxis

from ..test_base import TestBase

class TestArrayGrid(TestBase):
    def create_new_grid(self, preload_arrays=True):
        grid = ArrayGrid()
        grid.preload_arrays = preload_arrays

        grid.init_axis('a', np.array([1., 2., 3., 4., 5.]))
        grid.init_axis('b', np.array([10., 20., 30.]))
        grid.build_axis_indexes()

        grid.init_value('U')
        grid.init_value('V')

        return grid

    def init_empty_grid(self, grid):
        grid.init_value('U', (10,))
        grid.init_value('V', (100,))

        return grid

    def init_full_grid(self, grid):
        grid.init_value('U', (10,))
        grid.init_value('V', (100,))

        grid.values['U'] = np.random.rand(*grid.values['U'].shape)
        grid.values['V'] = np.random.rand(*grid.values['V'].shape)
        
        grid.build_value_indexes(rebuild=True)

        return grid

    def init_jagged_grid(self, grid):
        self.init_full_grid(grid)

        grid.values['U'][2:,2:,:] = np.nan
        grid.values['V'][2:,2:,:] = np.nan

        grid.build_value_indexes(rebuild=True)

        return grid

    def create_new_grid_1D(self, preload_arrays=True):
        grid = ArrayGrid()
        grid.preload_arrays = preload_arrays

        grid.init_axis('a', np.array([1., 2., 3., 4., 5.]))
        grid.build_axis_indexes()

        grid.init_value('U')
        grid.init_value('V')

        return grid

    def init_full_grid_1D(self, grid):
        grid.init_value('U', (10,))
        grid.init_value('V', (100,))

        grid.values['U'] = np.random.rand(*grid.values['U'].shape)
        grid.values['V'] = np.random.rand(*grid.values['V'].shape)

        grid.build_value_indexes(rebuild=True)

        return grid

    def test_enumerate_axes(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        self.assertEqual(2, len(list(grid.enumerate_axes())))

    def test_get_valid_value_count(self):
        #    1 2 3 4 5
        # 10 * * * * *
        # 20 * * * * *
        # 30 * * * * *
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        count = grid.get_valid_value_count('U')
        self.assertEqual(15, count)

        #    1 2 3 4 5
        # 10 o o o o o
        # 20 * * * * *
        # 30 * * * * *
        grid.axes['b'].min = 20
        grid.axes['b'].max = 30
        count = grid.get_valid_value_count('U', s=np.s_[:, 1:3])
        self.assertEqual(10, count)

        #    1 2 3 4 5
        # 10 * * * * *
        # 20 * * * * *
        # 30 * * o o o
        grid = self.create_new_grid()
        grid = self.init_jagged_grid(grid)
        count = grid.get_valid_value_count('U')
        self.assertEqual(12, count)

        #    1 2 3 4 5
        # 10 o o o o o
        # 20 * * * * *
        # 30 * * o o o
        grid.axes['b'].min = 20
        grid.axes['b'].max = 30
        count = grid.get_valid_value_count('U', s=np.s_[:, 1:3])
        self.assertEqual(7, count)

    def test_get_index(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        idx = grid.get_index(a=1, b=30)
        self.assertEqual((0, 2), idx)

        idx = grid.get_index(a=1)
        self.assertEqual((0, slice(None)), idx)

        idx = grid.get_index(b=30)
        self.assertEqual((slice(None), 2), idx)

    def test_get_nearest_index(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        idx = grid.get_nearest_index(a=1.7, b=14)
        self.assertEqual((1, 0), idx)

        idx = grid.get_nearest_index(a=5.6, b=14)
        self.assertEqual((4, 0), idx)

        idx = grid.get_nearest_index(a=5.6)
        self.assertEqual((4, slice(None)), idx)

        idx = grid.get_nearest_index(b=14)
        self.assertEqual((slice(None), 0), idx)

    def test_get_nearby_indexes(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        idx = grid.get_nearby_indexes(a=3.7, b=24)
        self.assertEqual(((2, 1), (3, 2)), idx)

        idx = grid.get_nearby_indexes(a=5.6, b=14)
        self.assertEqual(None, idx)

    def test_get_shell_indexes(self):
        grid = self.create_new_grid()
        self.init_jagged_grid(grid)

        idx = grid.get_shell_indexes(1, a=3.7, b=24)
        self.assertEqual((8, 2), idx.shape)

        idx = grid.get_shell_indexes(2, a=3.7, b=24)
        self.assertEqual((11, 2), idx.shape)

        idx = grid.get_shell_indexes(2, exclude_center=False, a=3.7, b=24)
        self.assertEqual((12, 2), idx.shape)

    def test_has_value_at(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        self.assertTrue(grid.has_value_at('U', (0, 0)))
        self.assertTrue(grid.has_value_at('U', (0, 1)))

        grid.values['U'][0, 0, 7] = np.nan
        grid.build_value_index('U', rebuild=True)

        self.assertFalse(grid.has_value_at('U', (0, 0)))
        self.assertTrue(grid.has_value_at('U', (0, 1)))

    def test_set_values(self):
        grid = self.create_new_grid()
        self.init_empty_grid(grid)

        self.assertFalse(grid.has_value_at('U', (1, 1)))

        grid.set_values({'U': np.random.rand(10)}, a=2, b=20)

        self.assertTrue(grid.has_value_at('U', (1, 1)))

    def test_get_value(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        values = grid.get_values(a=1, b=20)
        self.assertEqual(2, len(values))
        self.assertEqual((10,), values['U'].shape)
        self.assertEqual((100,), values['V'].shape)

        values = grid.get_values(a=1)
        self.assertEqual(2, len(values))
        self.assertEqual((3, 10), values['U'].shape)
        self.assertEqual((3, 100), values['V'].shape)

        values = grid.get_values(b=20)
        self.assertEqual(2, len(values))
        self.assertEqual((5, 10), values['U'].shape)
        self.assertEqual((5, 100), values['V'].shape)

    def test_get_nearest_values(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        values = grid.get_nearest_values(a=1.1, b=27)
        self.assertEqual(2, len(values))
        self.assertEqual((10,), values['U'].shape)
        self.assertEqual((100,), values['V'].shape)

    def test_get_values_at(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        values = grid.get_values_at((1, 1))
        self.assertEqual(2, len(values))
        self.assertEqual((10,), values['U'].shape)
        self.assertEqual((100,), values['V'].shape)

    def test_get_value(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        
        value = grid.get_value('U')
        self.assertEqual((5, 3, 10,), value.shape)

        value = grid.get_value('U', a=1)
        self.assertEqual((3, 10,), value.shape)

        value = grid.get_value('U', slice(2, 5), b=20)
        self.assertEqual((5, 3,), value.shape)

        value = grid.get_value('U', slice(2, 5), a=1, b=20)
        self.assertEqual((3,), value.shape)

    def test_get_value_sliced(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        grid.slice = np.s_[0:4, 1:3]
        
        value = grid.get_value('U')
        self.assertEqual((4, 2, 10,), value.shape)

        value = grid.get_value('U', a=1)
        self.assertEqual((2, 10,), value.shape)

        value = grid.get_value('U', slice(2, 5), b=20)
        self.assertEqual((4, 3,), value.shape)

        value = grid.get_value('U', slice(2, 5), a=1, b=20)
        self.assertEqual((3,), value.shape)

    def test_get_nearest_value(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        value = grid.get_nearest_value('U', a=1.1, b=27)
        self.assertEqual((10,), value.shape)

        value = grid.get_nearest_value('U', slice(2, 5), a=1.1, b=27)
        self.assertEqual((3,), value.shape)

    def test_get_value_at(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        value = grid.get_value_at('U', (1, 1))
        self.assertEqual((10,), value.shape)

        value = grid.get_value_at('U', ([1,1], [2,2]))
        self.assertEqual((2, 10,), value.shape)

    def test_interpolate_value_linear1d(self):
        grid = self.create_new_grid_1D()
        self.init_full_grid_1D(grid)

        value = grid.interpolate_value_linear1d('U', a=2.7)
        self.assertIsNotNone(value)
        value = grid.interpolate_value_linear1d('U', a=2.0)
        self.assertIsNotNone(value)

    def test_interpolate_value_linearNd(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        value = grid.interpolate_value_linearNd('U', a=2.7, b=18)
        self.assertIsNotNone(value)

    def init_function_grid(self, grid, fun):
        # Set the values of the grid from a function of the two parameters
        self.init_full_grid(grid)
        a, b = np.meshgrid(grid.axes['a'].values, grid.axes['b'].values, indexing='ij')
        grid.values['U'] = fun(a, b)[..., None] * np.arange(1, 11)
        grid.build_value_indexes(rebuild=True)

        return grid

    def test_interpolate_value_cubic(self):
        # Quadratic along the axes, including the cross-term, is reproduced exactly,
        # also at the edges of the grid
        fun = lambda a, b: 1 + 2 * a - 0.3 * a**2 + 0.1 * b - 0.02 * b**2 + 0.05 * a * b
        grid = self.create_new_grid()
        self.init_function_grid(grid, fun)

        for a, b in [(2.7, 18.0), (1.2, 11.0), (4.9, 29.0), (3.0, 18.0), (2.7, 20.0), (3.0, 20.0), (1.0, 10.0), (5.0, 30.0)]:
            value, params = grid.interpolate_value_cubic('U', a=a, b=b)
            np.testing.assert_allclose(value, fun(a, b) * np.arange(1, 11))
            self.assertEqual({'a': a, 'b': b}, params)

        # Outside the grid
        self.assertIsNone(grid.interpolate_value_cubic('U', a=5.1, b=18.0))

    def test_interpolate_value_cubic_params(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)

        # Without cubic axes it is the linear interpolation
        linear, _ = grid.interpolate_value_linearNd('U', a=2.7, b=18.0)
        value, _ = grid.interpolate_value_cubic('U', cubic_params=[], a=2.7, b=18.0)
        np.testing.assert_allclose(value, linear)

        # Cubic along `a` only: exact in a**2 but linear in b**2
        fun = lambda a, b: a**2 + b**2
        self.init_function_grid(grid, fun)
        value, _ = grid.interpolate_value_cubic('U', cubic_params=['a'], a=2.7, b=18.0)
        np.testing.assert_allclose(value[0], 2.7**2 + 0.2 * 10**2 + 0.8 * 20**2)

        with self.assertRaises(ValueError):
            grid.interpolate_value_cubic('U', cubic_params=['c'], a=2.7, b=18.0)

    def test_interpolate_value_cubic_smooth(self):
        # The value and the first derivative along `a` are continuous at the grid points, also when
        # the grid is not uniform. The derivative of the linear interpolation is not.
        grid = self.create_new_grid()
        grid.set_axes({ 'a': GridAxis('a', np.array([1., 2., 3., 5., 7.]), order=0),
                        'b': GridAxis('b', np.array([10., 20., 30.]), order=1) })

        def jump(fun, a, eps=1e-5, **kwargs):
            m, o, p = [ fun('U', a=x, **kwargs)[0] for x in (a - eps, a, a + eps) ]
            np.testing.assert_allclose(m, p, atol=1e-3)
            return np.max(np.abs((p - o) - (o - m)) / eps)

        # The derivative is exactly continuous when only `a` is cubic or `b` is at a grid point,
        # even for random values
        self.init_full_grid(grid)
        for a in [2.0, 3.0, 5.0]:
            self.assertLess(jump(grid.interpolate_value_cubic, a, b=18.0, cubic_params=['a']), 1e-3)
            self.assertLess(jump(grid.interpolate_value_cubic, a, b=20.0), 1e-3)
            self.assertGreater(jump(grid.interpolate_value_linearNd, a, b=18.0), 1e-2)

        # When both are cubic, the jump is only much smaller than in the linear case
        self.init_function_grid(grid, lambda a, b: np.sin(a / 3) * np.sin(b / 15))
        for a in [2.0, 3.0, 5.0]:
            self.assertLess(
                jump(grid.interpolate_value_cubic, a, b=18.0),
                0.1 * jump(grid.interpolate_value_linearNd, a, b=18.0))

    def test_interpolate_value_cubic_jagged(self):
        #    1 2 3 4 5
        # 10 * * * * *
        # 20 * * * * *
        # 30 * * o o o
        fun = lambda a, b: 1 + 2 * a - 0.3 * a**2 + 0.1 * b - 0.02 * b**2
        grid = self.create_new_grid()
        self.init_function_grid(grid, fun)
        grid.values['U'][2:, 2:, :] = np.nan
        grid.build_value_indexes(rebuild=True)

        # A corner is missing
        self.assertIsNone(grid.interpolate_value_cubic('U', a=2.5, b=25.0))

        # The corners are available but there are not enough points for the second derivative
        # at a = 3 along `b`, nor at b = 30 along `a`
        value, _ = grid.interpolate_value_cubic('U', a=3.0, b=15.0)
        np.testing.assert_allclose(value[0], 0.5 * (fun(3.0, 10.0) + fun(3.0, 20.0)))
        value, _ = grid.interpolate_value_cubic('U', a=1.5, b=30.0)
        np.testing.assert_allclose(value[0], 0.5 * (fun(1.0, 30.0) + fun(2.0, 30.0)))

        # The missing points are not necessary
        value, _ = grid.interpolate_value_cubic('U', a=3.5, b=20.0)
        np.testing.assert_allclose(value[0], fun(3.5, 20.0))

    def test_interpolate_value_cubic_1D(self):
        grid = self.create_new_grid_1D()
        self.init_full_grid_1D(grid)
        grid.values['U'] = (grid.axes['a'].values**2)[:, None] * np.arange(1, 11)
        value, _ = grid.interpolate_value_cubic('U', a=2.7)
        np.testing.assert_allclose(value, 2.7**2 * np.arange(1, 11))

    def test_interpolate_value_cubic_lazy(self):
        # Values are read from the file and cached. The cached values must not change.
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        filename = self.get_test_filename(filename='test_interpolate_value_cubic_lazy', ext='.h5')
        if os.path.isfile(filename):
            os.remove(filename)
        grid.save(filename, format='h5')
        expected, _ = grid.interpolate_value_cubic('U', a=2.7, b=18.0)

        lazy = self.create_new_grid(preload_arrays=False)
        lazy.load(filename, format='h5')
        for i in range(2):
            value, _ = lazy.interpolate_value_cubic('U', a=2.7, b=18.0)
            np.testing.assert_allclose(value, expected)

    def test_interpolate_value_spline(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        value, params = grid.interpolate_value_spline('U', 'a', a=2.7, b=18)
        self.assertIsNotNone(value)
        self.assertEqual({'a': 2.7, 'b': 20.0}, params)

    def test_save(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        grid.save(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

    def test_save_lazy_whole(self):
        grid = self.create_new_grid(preload_arrays=False)
        grid.save(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

        self.init_empty_grid(grid)

        grid.set_value('U', np.random.rand(*grid.value_shapes['U']), a=3, b=20)
        grid.set_value('V', np.random.rand(*grid.value_shapes['V']), a=3, b=20)

    def test_save_lazy_slice(self):
        grid = self.create_new_grid(preload_arrays=False)
        grid.save(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

        self.init_empty_grid(grid)

        grid.set_value('U', np.random.rand(*grid.value_shapes['U']), s=slice(None), a=3, b=20)
        grid.set_value('V', np.random.rand(*grid.value_shapes['V']), s=slice(None), a=3, b=20)
        grid.set_value('U', np.random.rand(3), s=slice(4, 7), a=3, b=20)
        grid.set_value('V', np.random.rand(2), s=slice(0, 2), a=3, b=20)

    def test_load(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        grid.save(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

        grid = self.create_new_grid()
        grid.load(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

    def test_load_lazy_whole(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        grid.save(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

        grid = self.create_new_grid(preload_arrays=False)

        self.assertIsNone(grid.values['U'])
        self.assertIsNone(grid.values['V'])

        grid.load(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

        value = grid.get_value('U', a=2, b=20)
        self.assertEqual((10,), value.shape)

        value = grid.get_value('U', slice(2, 5), a=2, b=20)
        self.assertEqual((3,), value.shape)

    def test_load_lazy_slice(self):
        grid = self.create_new_grid()
        self.init_full_grid(grid)
        grid.save(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

        grid = self.create_new_grid()

        self.assertIsNone(grid.values['U'])
        self.assertIsNone(grid.values['V'])

        grid.load(os.path.join(self.PFSSPEC_TEST_PATH, self.get_filename('.h5')), format='h5')

        value = grid.get_value('U', s=slice(None), a=2, b=20)
        self.assertEqual((10,), value.shape)
        value = grid.get_value('U', s=slice(2, 5), a=2, b=20)
        self.assertEqual((3,), value.shape)

    def test_open_for_writing(self):
        filename = self.get_test_filename(filename='test_open_for_writing', ext='.h5')
        if os.path.isfile(filename):
            os.remove(filename)

        grid = self.create_new_grid(preload_arrays=False)
        grid.save(filename, format='h5')
        self.init_empty_grid(grid)

        def get_stored_index():
            with h5py.File(filename, 'r') as f:
                return f['grid/arrays/U/index'][()]

        u = np.random.rand(3, 10)
        with grid.open_for_writing():
            grid.set_value_at('U', (0, 0), u[0])
            file = grid._hdf5_file
            grid.set_value_at('U', (0, 1), u[1])

            # The same file handle is used for every write and read
            self.assertIsNotNone(file)
            self.assertIs(file, grid._hdf5_file)
            assert_array_equal(u[1], grid.get_value_at('U', (0, 1)))
            self.assertTrue(grid.has_value_at('U', (0, 1)))

            # Progress is saved and the file is closed, so it can be opened again
            grid.flush_values()
            self.assertIsNone(grid._hdf5_file)
            self.assertEqual(2, get_stored_index().sum())

            # The file is reopened automatically
            grid.set_value_at('U', (4, 2), u[2])

        self.assertIsNone(grid._hdf5_file)

        index = get_stored_index()
        self.assertEqual(3, index.sum())
        self.assertTrue(index[0, 0] and index[0, 1] and index[4, 2])
        with h5py.File(filename, 'r') as f:
            for i, idx in enumerate([(0, 0), (0, 1), (4, 2)]):
                assert_array_equal(u[i], f['grid/arrays/U/value'][idx])
            self.assertEqual(0, f['grid/arrays/V/index'][()].sum())

    def test_keep_open(self):
        filename = self.get_test_filename(filename='test_keep_open', ext='.h5')
        if os.path.isfile(filename):
            os.remove(filename)

        grid = self.create_new_grid(preload_arrays=False)
        grid.save(filename, format='h5')
        self.init_empty_grid(grid)

        # The file is opened read-only until the first write
        grid.keep_open = True
        grid.get_value_at('U', (0, 0))
        self.assertEqual('r', grid._hdf5_file.mode)
        self.assertFalse(grid.has_value_at('U', (0, 0)))

        grid.set_value_at('U', (0, 0), np.ones(10))
        file = grid._hdf5_file
        self.assertEqual('r+', file.mode)
        self.assertTrue(grid.has_value_at('U', (0, 0)))
        self.assertFalse(grid.has_value_at('U', (0, 1)))

        # Reads use the same handle
        assert_array_equal(np.ones(10), grid.get_value_at('U', (0, 0)))
        self.assertIs(file, grid._hdf5_file)

        grid.keep_open = False
        self.assertIsNone(grid._hdf5_file)

    def test_open_for_writing_error(self):
        # Values written before an error must be saved
        filename = self.get_test_filename(filename='test_open_for_writing_error', ext='.h5')
        if os.path.isfile(filename):
            os.remove(filename)

        grid = self.create_new_grid(preload_arrays=False)
        grid.save(filename, format='h5')
        self.init_empty_grid(grid)

        with self.assertRaises(KeyError):
            with grid.open_for_writing():
                grid.set_value_at('U', (1, 1), np.ones(10))
                raise KeyError()

        self.assertIsNone(grid._hdf5_file)
        with h5py.File(filename, 'r') as f:
            self.assertTrue(f['grid/arrays/U/index'][1, 1])
            assert_array_equal(np.ones(10), f['grid/arrays/U/value'][1, 1])

    def test_open_for_writing_preload(self):
        # Nothing to do when the arrays are in memory
        grid = self.init_empty_grid(self.create_new_grid())
        with grid.open_for_writing():
            grid.set_value_at('U', (1, 1), np.ones(10))
            grid.flush_values()
        self.assertEqual(1, grid.value_indexes['U'].sum())
