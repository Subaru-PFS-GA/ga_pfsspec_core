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

        grid.set_value_at('U', (0, 0), np.ones(10))
        file = grid._hdf5_file
        self.assertEqual('r+', file.mode)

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
