import os
import numpy as np
import itertools
from collections.abc import Iterable
from contextlib import contextmanager
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator, CubicSpline
from scipy.interpolate import interp1d, interpn

from ..setup_logger import logger
from ..util.array import *
from .grid import Grid
from .gridaxis import GridAxis

# TODO: add support for value dtype as in Dataset
class ArrayGrid(Grid):
    """Implements a generic grid class to store and interpolate data.

    This class implements a generic grid class with an arbitrary number of axes
    and multiple value arrays in each grid point. Value arrays must have the same
    leading dimensions as the size of the axes. An index is build on every
    value array which indicated valid/invalid data in a particular grid point.
    """

    POSTFIX_VALUE = 'value'
    POSTFIX_INDEX = 'index'

    CACHE_NEARBY_VALUES = True          # Whether to cache corners of grid cells

    def __init__(self, config=None, orig=None):
        super().__init__(orig=orig)

        if not isinstance(orig, ArrayGrid):
            self.config = config        # Grid configuration class
            self.preload_arrays = False # Preload arrays into memory
            self.mmap_arrays = False    # MMap arrays into memory from HDF5
            self.values = {}            # Dictionary of value arrays
            self.value_shapes = {}      # Dictionary of value array shapes (excl. grid shape)
            self.value_indexes = {}     # Dictionary of index array indicating existing grid points
            self.slice = None           # Global mask defined as a slice

            self.value_cache = None

            self.init_values()
        else:
            self.config = config if config is not None else orig.config
            self.preload_arrays = orig.preload_arrays
            self.mmap_arrays = orig.mmap_arrays
            self.values = orig.values
            self.value_shapes = orig.value_shapes
            self.value_indexes = orig.value_indexes
            self.slice = orig.slice

            self.value_cache = orig.value_cache

    @property
    def array_grid(self):
        return self

    @property
    def rbf_grid(self):
        return None

    @property
    def pca_grid(self):
        return None

#region Support slicing via command-line arguments

    def init_from_args(self, args, slice_from_args=True):
        super().init_from_args(args)
        if slice_from_args:
            self.slice = self.get_slice_from_args(args)

    def get_slice_from_args(self, args):
        # If a limit is specified on any of the parameters on the command-line,
        # try to slice the grid while loading from HDF5
        s = []
        for i, k, ax in self.enumerate_axes():
            if k in args and args[k] is not None:
                values = args[k]
                if not isinstance(values, Iterable):
                    values = [ values ]

                if len(values) == 2:
                    idx = np.digitize([values[0], values[1]], ax.values)
                    s.append(slice(max(0, idx[0] - 1), idx[1], None))
                elif len(values) == 1:
                    idx = np.digitize([values[0]], ax.values)
                    s.append(max(0, idx[0] - 1))
                else:
                    raise Exception('Only two or one values are allowed for parameter {}'.format(k))
            else:
                s.append(slice(None))

        return tuple(s)

    def ensure_lazy_load(self):
        # This works with HDF5 format only!
        if not (self.preload_arrays or self.mmap_arrays) and self.fileformat != 'h5':
            raise NotImplementedError()

    def get_slice(self):
        """
        Returns the slicing of the grid.
        """
        return self.slice

    def get_shape(self, s=None, squeeze=False):
        shape = tuple(axis.values.shape[0] for i, p, axis in self.enumerate_axes(s=s, squeeze=squeeze))
        return shape
        
    def get_value_path(self, name):
        return '/'.join([self.PREFIX_GRID, self.PREFIX_ARRAYS, name, self.POSTFIX_VALUE])

    def get_index_path(self, name):
        return '/'.join([self.PREFIX_GRID, self.PREFIX_ARRAYS, name, self.POSTFIX_INDEX])

#endregion

    def get_value_shape(self, name, s=None):
        # Gets the full shape of the grid. It assumes different last
        # dimensions for each data array.

        if s is not None:
            # Allow slicing of values, this requires some calculations
            raise NotImplementedError()
        else:
            shape = self.get_shape(s=self.slice, squeeze=False) + self.value_shapes[name]

        return shape

    # TODO: add support for dtype
    def init_value(self, name, shape=None, dtype=None, **kwargs):
        
        dtype = dtype if dtype is not None else float
        
        if shape is None:
            self.values[name] = None
            self.value_shapes[name] = None
            self.value_indexes[name] = None
        else:
            if len(shape) != 1:
                raise NotImplementedError()

            grid_shape = self.get_shape(s=self.slice, squeeze=False)
            value_shape = grid_shape + tuple(shape)

            self.value_shapes[name] = shape

            if self.preload_arrays:
                logger.info('Initializing memory for grid "{}" of size {}...'.format(name, value_shape))
                self.values[name] = np.full(value_shape, np.nan, dtype=dtype)
                self.value_indexes[name] = np.full(grid_shape, False, dtype=bool)
                logger.info('Initialized memory for grid "{}" of size {}.'.format(name, value_shape))
            elif self.mmap_arrays:
                # TODO: allocate HDF5 dataset then mmap it
                raise NotImplementedError()
            else:
                path = self.get_value_path(name)
                self.values[name] = None
                self.value_indexes[name] = None
                logger.info('Initializing data file for grid "{}" of size {}...'.format(name, value_shape))
                if not self.has_item(path=path):
                    self.allocate_item(name, path, value_shape, dtype=dtype)
                    self.allocate_item(f'{name}_index', self.get_index_path(name), grid_shape, dtype=bool)
                logger.info('Skipped memory initialization for grid "{}". Will read random slices from storage.'.format(name))

    def allocate_value(self, name, shape=None, dtype=float):
        if shape is not None:
            self.value_shapes[name] = shape
        self.init_value(name, self.value_shapes[name], dtype=dtype)

    def is_value_valid(self, name, value):
        if self.config is not None:
            return self.config.is_value_valid(self, name, value)
        else:
            return np.logical_not(np.any(np.isnan(value), axis=-1))

    def build_value_indexes(self, rebuild=False):
        for name in self.values:
            self.build_value_index(name, rebuild=rebuild)

    def build_value_index(self, name, rebuild=False):
        if rebuild and not self.preload_arrays:
            raise Exception('Cannot build index on lazy-loaded grid.')
        elif rebuild or name not in self.value_indexes or self.value_indexes[name] is None:
            logger.debug('Building indexes on grid "{}" of size {}'.format(name, self.value_shapes[name]))
            self.value_indexes[name] = self.is_value_valid(name, self.values[name])
        else:
            logger.debug('Skipped building indexes on grid "{}" of size {}'.format(name, self.value_shapes[name]))
        logger.debug('{} valid vectors in grid "{}" found'.format(np.sum(self.value_indexes[name]), name))

    def get_valid_value_count(self, name, s=None):
        return np.sum(self.get_value_index(name, s=s))

    def is_on_grid(self, **kwargs):
        """
        Returns true if the parameters mark a valid grid position. It doesn't
        take the grid mask into account but the grid point must be inside the
        bounds of the grid.
        """

        for i, p, axis in self.enumerate_axes():
            if p in kwargs and kwargs[p] not in axis.values:
                return False

        return True
           
    def get_index(self, **kwargs):
        """Returns the indexes along all axes corresponding to the values specified.

        If an axis name is missing, a whole slice is returned.

        Returns:
            [type]: [description]
        """

        idx = ()
        for i, p, axis in self.enumerate_axes():
            if p in kwargs:
                idx += (axis.index[kwargs[p]],)
            else:
                if self.slice is None:
                    idx += (slice(None),)
                else:
                    idx += (self.slice[i],)

        return idx

    def get_nearest_index(self, **kwargs):
        """
        Returns the nearest indexes along all axes correspondint to the values
        specified in `kwargs`.

        If an axis name is missing, a whole slice is returned.
        """

        idx = ()
        for i, p, axis in self.enumerate_axes():
            if p in kwargs:
                idx += (axis.get_nearest_index(kwargs[p]),)
            else:
                idx += (slice(None),)

        return idx

    def get_nearby_indexes(self, squeeze=False, **kwargs):
        """
        Returns the indices bracketing the values specified. Used for linear interpolation.

        Returns:
            [type]: [description]
        """

        idx1 = ()
        idx2 = ()

        for i, p, ax in self.enumerate_axes(squeeze=squeeze):
            if p not in kwargs:
                idx1 += (slice(None),)
                idx2 += (slice(None),)
            else:
                if kwargs[p] < ax.values[0] or ax.values[-1] < kwargs[p]:
                    # value is outside the grid
                    return None
                
                # right = True  -> bins[i - 1] < x <= bins[i]
                # right = False -> bins[i - 1] <= x < bins[i]
                i2 = np.digitize(kwargs[p], ax.values, right=True)

                # TODO: needs tolerance?
                if ax.values[i2] == kwargs[p]:
                    # i1 is right on the grid we don't interpolate
                    i1 = i2
                else:
                    i1 = i2 - 1
                
                idx1 += (i1,)
                idx2 += (i2,)

        return idx1, idx2

    def get_shell_indexes(self, size, idx=None, exclude_center=True, **kwargs):
        """
        Returns the indices surrounding a gridpoint.
        """

        if idx is None:
            idx = self.get_nearest_index(**kwargs)

        shifts = np.arange(-size, size + 1)
        ii = np.array(tuple(itertools.product(*([shifts] * len(idx)))))
        ii = np.array(idx) + ii

        if exclude_center:
            ii = np.delete(ii, (ii.shape[0] // 2), axis=0)

        # Exclude values that are outside the grid
        for i, k, ax in self.enumerate_axes():
            mask = (0 <= ii[:, i]) & (ii[:, i] < ax.values.size)
            ii = ii[mask]

        return ii

    def has_value_index(self, name):
        return name in self.value_indexes and self.has_item(name=name)

    def get_value_index(self, name, s=None):
        if self.has_value_index(name):
            index = self.value_indexes[name]
            return index[s or ()]
        else:
            return None

    def get_value_index_unsliced(self, name, s=None):
        # Return a boolean index that is limited by the axis bound overrides.
        # The shape will be the same as the original array. Use this index to
        # load a limited subset of the data directly from the disk.
        if s is not None:
            index = np.full(self.value_indexes[name].shape, False)
            index[s] = self.value_indexes[name][s]
            return index
        else:
            return self.value_indexes[name]

    def get_mask_unsliced(self):
        shape = self.get_shape()
        if self.slice is not None:
            mask = np.full(shape, False)
            mask[self.slice] = True
        else:
            mask = np.full(shape, True)

        return mask

    def get_chunk_shape(self, name, shape, s=None):
        if self.config is not None:
            return self.config.get_chunk_shape(self, name, shape, s=s)
        else:
            return super(ArrayGrid, self).get_chunk_shape(name, shape, s=s)

    def get_compression(self, name, shape, s=None):
        if self.config is not None:
            return self.config.get_compression(self, name, shape, s=s)
        else:
            return super(ArrayGrid, self).get_compression(name, shape, s=s)

    def has_value(self, name):
        return name in self.values

    def has_error(self, name):
        return False

    def has_value_at(self, name, idx, mode='any'):
        # Returns true if the specified grid point or points are filled, i.e. the
        # corresponding index values are all set to True
        index = self.value_indexes.get(name)

        # Only access the file if the index is not in memory because this function is called many times
        if index is None and self.has_value_index(name):
            # The grid has been created without loading the arrays, the index is only in the file.
            # Do not keep it in memory because `set_value_at` updates it in the file.
            index = self.load_item(self.get_index_path(name), np.ndarray)

        if index is not None:
            if mode == 'any':
                return np.any(index[tuple(idx)])
            elif mode == 'all':
                return np.all(index[tuple(idx)])
            else:
                raise NotImplementedError()
        else:
            return True

    def set_values(self, values, s=None, **kwargs):
        idx = self.get_index(**kwargs)
        self.set_values_at(idx, values, s)

    def set_values_at(self, idx, values, s=None):
        for name in values:
            self.set_value_at(name, idx, values[name], s)

    def set_value(self, name, value, valid=None, s=None, **kwargs):
        idx = self.get_index(**kwargs)
        self.set_value_at(name, idx, value=value, valid=valid, s=s)

    def set_value_at(self, name, idx, value, valid=None, s=None):
        self.ensure_lazy_load()
        
        # Write the value first and only mark it valid in the index once it is written
        vidx = Grid.rectify_index(Grid.rectify_index(idx), s)
        if self.values[name] is not None:
            self.values[name][vidx] = value
        else:
            self.save_item(self.get_value_path(name), value, vidx)

        idx = Grid.rectify_index(idx)
        if self.has_value_index(name):
            if valid is None:
                valid = self.is_value_valid(name, value)
            if self.value_indexes[name] is not None:
                self.value_indexes[name][idx] = valid
            else:
                self.save_item(self.get_index_path(name), np.array(valid), s=idx)

    @contextmanager
    def open_for_writing(self):
        """
        Context manager to set many values one by one, efficiently. The data file is kept
        open for writing and the indexes are updated in memory. Call `flush_values`
        periodically to save the progress. It is also called at the end of the context.

        It has no effect when the value arrays are in memory.
        """

        if self.preload_arrays or self.mmap_arrays or self.fileformat != 'h5':
            yield
            return

        # Load the indexes to be able to keep track of new values without writing the file
        loaded = [ name for name in self.values if self.value_indexes[name] is None ]
        for name in loaded:
            self.value_indexes[name] = self.load_item(self.get_index_path(name), np.ndarray)

        keep_open = self.keep_open
        self.keep_open = True
        try:
            yield
        finally:
            try:
                self.flush_values()
            finally:
                self.keep_open = keep_open
                for name in loaded:
                    self.value_indexes[name] = None

    def flush_values(self):
        """
        Save the values that have been set so far, inside a `open_for_writing` context.

        The indexes are only written after the values are flushed to the disk. If the process
        is killed, values set since the last flush are lost but no missing value is ever
        marked as valid.
        """

        if self.keep_open and not self.preload_arrays:
            self.flush_hdf5()
            for name in self.values:
                if self.value_indexes[name] is not None and self.has_value_index(name):
                    self.save_item(self.get_index_path(name), self.value_indexes[name], s=())

            # This also flushes the file and frees the memory used by the HDF5 library. The file
            # is reopened automatically by the next write.
            self.close_hdf5()

    def get_values(self, s=None, names=None, **kwargs):
        idx = self.get_index(**kwargs)
        return self.get_values_at(idx, s, names=names)

    def get_nearest_values(self, s=None, names=None, **kwargs):
        idx = self.get_nearest_index(**kwargs)
        return self.get_values_at(idx, s, names=names)

    def get_values_at(self, idx, s=None, names=None, raw=False, pre_process=None, cache_key_prefix=()):
        names = names or self.values.keys()
        return {name: self.get_value_at(name, idx, s=s, raw=raw, pre_process=pre_process, cache_key_prefix=cache_key_prefix) for name in names}

    def get_value(self, name, s=None, squeeze=False, **kwargs):
        idx = self.get_index(**kwargs)
        v = self.get_value_at(name, idx, s=s)
        if squeeze:
            v = np.squeeze(v)
        return v

    def get_error(self, name, s=None, squeeze=False, **kwargs):
        """Return the error associated to the value `name`."""

        idx = self.get_index(**kwargs)
        v = self.get_error_at(name, idx, s)
        if squeeze:
            v = np.squeeze(v)
        return v

    def get_nearest_value(self, name, s=None, **kwargs):
        idx = self.get_nearest_index(**kwargs)
        return self.get_value_at(name, idx, s=s)

    def get_value_at(self, name, idx, s=None, raw=None, pre_process=None, cache_key_prefix=(), squeeze=False):
        """
        Get the value array at the grid point defined by `idx` and apply an optional pre-processing function
        to it. The `raw` parameter has no effect in case of array grids.
        """

        idx = Grid.rectify_index(idx)

        if self.value_cache is not None:
            if isinstance(s, slice) and s == slice(None):
                s = None
            cache_key = cache_key_prefix + (name, idx, s, raw, squeeze)
            if self.value_cache.is_cached(cache_key):
                logger.trace(f'Value at {idx} found in cache.')
                return self.value_cache.get(cache_key)

        if pre_process is not None:
            logger.trace(f'Looking up value for {idx} in cache.')

            # Try to get the non-processed value first, if available in cache
            v = self.get_value_at(name, idx, s=None, raw=raw, squeeze=squeeze)
            if v is not None:
                v = np.array(v[..., s] if s is not None else v, copy=True)
                v = pre_process(v)
            else:
                v = None
        else:
            logger.trace(f'Loading grid value at {idx}.')
            
            if self.has_value_at(name, idx):
                idx = Grid.rectify_index(idx, s)
                if self.values[name] is not None:
                    v = np.array(self.values[name][idx], copy=True)
                else:
                    self.ensure_lazy_load()
                    v = self.load_item(self.get_value_path(name), np.ndarray, idx)
            else:
                v = None

        if squeeze and v is not None:
            v = np.squeeze(v)
        
        if self.value_cache is not None:
            self.value_cache.push(cache_key, v)
            logger.trace(f'Value at {idx} added to cache.')

        return v

    def get_error_at(self, name, idx, s=None, raw=None):
        """Return the error associated to the value `name`."""

        # Pure array grids do not currently support error.
        raise NotImplementedError()

    def load(self, filename, s=None, format=None):
        s = s or self.slice
        super().load(filename, s=s, format=format)

    def enum_values(self):
        # Figure out values from the file, if possible
        values = list(self.enum_items('/'.join([self.PREFIX_GRID, self.PREFIX_ARRAYS])))

        if len(values) == 0:
            values = list(self.values.keys())

        for k in values:
            yield k

    def save_values(self):
        for name in self.enum_values():
            if self.values[name] is not None:
                if self.preload_arrays:
                    logger.debug('Saving grid "{}" of size {}'.format(name, self.values[name].shape))
                    self.save_item(self.get_value_path(name), self.values[name])
                    logger.debug('Saved grid "{}" of size {}'.format(name, self.values[name].shape))
                elif self.mmap_arrays:
                    raise NotImplementedError()
                else:
                    shape = self.get_value_shape(name)
                    logger.debug('Allocating grid "{}" with size {}...'.format(name, shape))
                    self.allocate_item(name, self.get_value_path(name), shape, float)
                    logger.debug('Allocated grid "{}" with size {}. Will write directly to storage.'.format(name, shape))

    def load_values(self, s=None):
        grid_shape = self.get_shape()

        for name in self.enum_values():
            path = self.get_value_path(name)

            # If not running in memory saver mode, load entire array
            if self.preload_arrays:
                
                if s is not None:
                    logger.debug(f'Loading grid `{path}` with slice {s} from file `{self.filename}`.')
                    self.values[name][s] = self.load_item(path, np.ndarray, s=s)
                else:
                    logger.debug(f'Loading grid `{path}` from file `{self.filename}`.')
                    self.values[name] = self.load_item(path, np.ndarray)
                    
                if self.values[name] is not None:
                    self.value_shapes[name] = self.values[name].shape[len(grid_shape):]
                    logger.debug(f'Loaded grid `{path}` of size {self.value_shapes[name]} from file `{self.filename}`.')
            elif self.mmap_arrays:
                # When mmap'ing, we simply ignore the slice. When mmapping is not supported,
                # skip to lazy-loading
                logger.debug(f'Memory mapping grid `{path}` from file `{self.filename}`.')
                self.values[name] = self.load_item(path, np.ndarray, mmap=True, skip_mmap=False)
                if self.values[name] is not None:
                    self.value_shapes[name] = self.values[name].shape[len(grid_shape):]
                    logger.debug(f'Memory mapped grid `{path}` of size {self.value_shapes[name]} from file `{self.filename}`.')
                else:
                    shape = self.get_item_shape(path)    
                    if shape is not None:
                        self.value_shapes[name] = shape[len(grid_shape):]
                    else:
                        self.value_shapes[name] = None

                    logger.debug(f'Skipped loading grid `{path}` from `{self.filename}`. Will read directly from storage.')
            else:
                # When lazy-loading, we simply ignore the slice
                shape = self.get_item_shape(path)
                self.values[name] = None
                if shape is not None:
                    self.value_shapes[name] = shape[len(grid_shape):]
                else:
                    self.value_shapes[name] = None
                
                logger.debug(f'Skipped loading grid `{path}` from `{self.filename}`. Will read directly from storage.')

    def save_value_indexes(self):
        for name in self.values:
            self.save_item(self.get_index_path(name), self.value_indexes[name])

    def load_value_indexes(self):
        for name in self.enum_values():
            self.value_indexes[name] = self.load_item(self.get_index_path(name), np.ndarray, s=None)

    def save_items(self):
        super().save_items()
        self.save_value_indexes()
        self.save_values()

    def load_items(self, s=None):
        super().load_items(s=s)
        self.load_value_indexes()
        self.load_values(s)

    def interpolate_value_linear(self, name, s=None, pre_process=None, cache_key_prefix=(), **kwargs):
        if len(self.axes) == 1:
            return self.interpolate_value_linear1d(name, s=s, pre_process=pre_process, cache_key_prefix=cache_key_prefix, **kwargs)
        else:
            return self.interpolate_value_linearNd(name, s=s, pre_process=pre_process, cache_key_prefix=cache_key_prefix, **kwargs)

    def interpolate_value_linear1d(self, name, s=None, pre_process=None, cache_key_prefix=(), **kwargs):
        idx = self.get_nearby_indexes(**kwargs)
        if idx is None:
            return None
        else:
            idx1, idx2 = idx
            if not self.has_value_at(name, idx1) or not self.has_value_at(name, idx2):
                return None

        # Parameter values to interpolate between
        p = list(kwargs.keys())[0]
        x = kwargs[p]
        xa = self.axes[p].values[idx1[0]]
        xb = self.axes[p].values[idx2[0]]

        if xa == xb:
            value = self.get_value_at(name, idx1, s=s, pre_process=pre_process, cache_key_prefix=cache_key_prefix)
        else:
            a = self.get_value_at(name, idx1, s=s, pre_process=pre_process, cache_key_prefix=cache_key_prefix)
            b = self.get_value_at(name, idx2, s=s, pre_process=pre_process, cache_key_prefix=cache_key_prefix)
            m = (b - a) / (xb - xa)
            value = a + (x - xa) * m

        return value, kwargs

    def get_nearby_value(self, name, **kwargs):
        # TODO: implement multi-value version

        # Find lower and upper neighboring indices around the coordinates
        idx = self.get_nearby_indexes(**kwargs)
        if idx is None:
            return None
        else:
            idx1, idx2 = idx

        # TODO: This verification is not enough, all
        #       indices have to be checked in case of holes
        if not self.has_value_at(name, idx1) or not self.has_value_at(name, idx2):
            return None
            
        return self.get_nearby_value_at(name, idx1, idx2)
    
    def get_nearby_value_at(self, name, idx1, idx2, s=None, raw=None, pre_process=None, cache_key_prefix=(), squeeze=False):
        # TODO: implement multi-value version

        idx1 = Grid.rectify_index(idx1)
        idx2 = Grid.rectify_index(idx2)

        if self.CACHE_NEARBY_VALUES and self.value_cache is not None:
            # TODO: do we want the post process function in the cache key?
            cache_key = cache_key_prefix + (name, idx1, idx2, s, raw, pre_process, squeeze)
            if self.value_cache.is_cached(cache_key):
                logger.trace(f'Nearby values between {idx1} and {idx2} are found in cache.')
                return self.value_cache.get(cache_key)
            
        logger.trace(f'Loading nearby grid values between {idx1} and {idx2}.')

        # Dimensions
        D = len(idx1)

        # Generate the indices of all neighboring gridpoints
        # The shape of ii and kk is (D, 2**D)
        # TODO: what to do with squeezed indices?
        ii = np.array(list(itertools.product(*([[0, 1],] * D))))
        kk = np.array(list(itertools.product(*[[idx1[i], idx2[i]] for i in range(len(idx1))])))
        
        # Store the value arrays in one big array, this seems to be slightly faster
        v = None

        # Look up all surrounding points
        for i in range(ii.shape[0]):
            y = self.get_value_at(name, kk[i], s=s, raw=raw, pre_process=pre_process, cache_key_prefix=cache_key_prefix, squeeze=squeeze)

            # Missing value at gridpoint. This means we cannot interpolate.
            # Not just return None but also cache it.
            if y is None:
                v = None
                break

            # Use this when storing the values in one big array
            if v is None:
                shape = D * (2, ) + y.shape
                v = np.empty(shape)

            v[tuple(ii[i])] = np.squeeze(y)

        if self.CACHE_NEARBY_VALUES and self.value_cache is not None:
            self.value_cache.push(cache_key, v)
            logger.trace(f'Nearby values between {idx1} and {idx2} are written to the cache.')

        return v

    def interpolate_value_linearNd(self, name, s=None, pre_process=None, cache_key_prefix=(), **kwargs):
        """
        Interpolate the value array `name` to the point specified in **kwargs. And optional pre-process
        function is applied to the values before interpolation.

        The linear interpolation is performed by looking up and pre-processing the values at the corners
        of the grid cell surrounding the independent parameters.

        The interpolated value is calculated directly as the weighted sum of the corner values,
        where the weight of each corner is the product of the 1D linear interpolation weights
        along each dimension. Corners with zero weight, e.g. when a parameter is exactly on a grid
        value, are not looked up at all, so a missing grid point only prevents interpolation if it
        would actually contribute to the result.
        """

        # TODO: implement multi-valued version

        # Find lower and upper neighboring indices around the coordinates
        idx = self.get_nearby_indexes(squeeze=True, **kwargs)
        if idx is None:
            return None
        else:
            idx1, idx2 = idx

        # Only keep dimensions where interpolation is necessary, i.e. skip
        # where axis has a single value only

        logger.trace('Finding values to interpolate to {} using linear Nd.'
                          .format({ k: kwargs[k] for _, k, v in self.enumerate_axes(squeeze=True) }))

        dim = len(idx1)
        
        x = []
        xx = []
        for i, p, axis in self.enumerate_axes(squeeze=True): 
            x.append(kwargs[p])
            xx.append((axis.values[idx1[i]], axis.values[idx2[i]]))

        # Relative position within the cell along each dimension. When the lower and upper
        # neighbors coincide (single-valued axis or grid edge), all weight goes to the lower one.
        p = [ (x[d] - xx[d][0]) / (xx[d][1] - xx[d][0]) if xx[d][1] != xx[d][0] else 0.0 for d in range(dim) ]

        logger.trace('Interpolating values to {} using linear Nd.'.format(kwargs))

        # Accumulate the weighted sum of the corner values. The corner values come from the
        # value cache, so they must never be modified in place: the first product creates
        # a new array that is then used as the accumulator.
        v = None
        for bits in itertools.product((0, 1), repeat=dim):
            w = 1.0
            for d, b in enumerate(bits):
                w *= p[d] if b else 1.0 - p[d]

            if w == 0.0:
                continue

            k = tuple(idx2[d] if b else idx1[d] for d, b in enumerate(bits))
            y = self.get_value_at(name, k, s=s, pre_process=pre_process, cache_key_prefix=cache_key_prefix, squeeze=True)

            # Some of the nearby models are missing, interpolation cannot proceed
            if y is None:
                return None

            if v is None:
                v = np.multiply(y, w, dtype=np.float64)
            else:
                v += w * y

        return v, kwargs

    def interpolate_value_cubic(self, name, cubic_params=None, s=None, pre_process=None, cache_key_prefix=(), **kwargs):
        """
        Interpolate the value array `name` to the point specified in **kwargs, using cubic interpolation
        along the axes listed in `cubic_params` and linear interpolation along the rest.

        In one dimension, this is a piecewise cubic function which goes through the grid points and has
        a continuous first derivative, i.e. there are no kinks at the grid points. The slope at each grid
        point is the slope of the parabola that goes through the point and its two neighbors, which is a
        Catmull-Rom spline when the grid is uniform.

        In more dimensions, a correction along each cubic axis is added to the multilinear interpolation:

            f(x) = f_lin(x) - sum_d 1/2 (x_d - a_d) (b_d - x_d) f_lin''_d(x)

        where a_d and b_d are the limits of the grid cell and f_lin''_d is the second derivative along the
        axis d, interpolated linearly between the corners of the cell. Hence, in addition to the corners,
        it only requires the grid points that are next to the corners along each cubic axis but not
        those that are outside the cell along more than one axis. As a consequence, the first derivatives
        are not exactly continuous in more dimensions, but the jumps at the grid points are much smaller than
        in case of the linear interpolation because they only come from the higher order cross-terms.

        If a neighbor is missing because the corner is at the edge of the grid or next to a hole, the second
        derivative is taken from the next grid point in the other direction. If that is not possible
        either, the interpolation is linear. As in case of `interpolate_value_linearNd`, all corners with
        non-zero weight are required.

        Parameters
        ----------
        name : str
            Name of the value array
        cubic_params : list of str
            Name of the axes to use cubic interpolation along. All axes, if None.
        s : slice
            Slice of the value array
        pre_process : callable
            Function to be applied to the values before interpolation
        cache_key_prefix : tuple
            Prefix of the cache key, must identify the pre-processing function
        kwargs : dict
            Parameter values to interpolate to

        Returns
        -------
        tuple
            Interpolated value and the parameters, or None if the interpolation is not possible
        """

        if cubic_params is not None:
            for p in cubic_params:
                if p not in self.axes:
                    raise ValueError(f'Cannot interpolate along `{p}` because the grid has no such axis.')

        # Find lower and upper neighboring indices around the coordinates
        idx = self.get_nearby_indexes(squeeze=True, **kwargs)
        if idx is None:
            return None
        else:
            idx1, idx2 = idx

        logger.trace(f'Interpolating values to {kwargs} using cubic interpolation along {cubic_params}.')

        # Only keep dimensions where interpolation is necessary, i.e. skip
        # where axis has a single value only
        dim = len(idx1)
        values = []     # grid values along each axis
        t = []          # relative position within the cell
        c = []          # factor of the second derivatives, zero for the linear axes and at the grid points
        for i, p, axis in self.enumerate_axes(squeeze=True):
            x, x1, x2 = kwargs[p], axis.values[idx1[i]], axis.values[idx2[i]]
            values.append(axis.values)
            t.append((x - x1) / (x2 - x1) if x2 != x1 else 0.0)
            c.append(-0.5 * (x - x1) * (x2 - x) if cubic_params is None or p in cubic_params else 0.0)

        # The result is linear in the values so collect the weight of each grid point first
        weights = {}
        for bits in itertools.product((0, 1), repeat=dim):
            w = 1.0
            for d, b in enumerate(bits):
                w *= t[d] if b else 1.0 - t[d]

            if w == 0.0:
                continue

            k = tuple(int(idx2[d] if b else idx1[d]) for d, b in enumerate(bits))

            # Corners are always required
            if not self.has_value_at(name, k):
                return None

            weights[k] = weights.get(k, 0.0) + w

            for d in range(dim):
                if c[d] != 0.0:
                    for kk, ww in self.__get_second_derivative_weights(name, k, d, values[d]):
                        weights[kk] = weights.get(kk, 0.0) + c[d] * w * ww

        # Values come from the value cache, so they must never be modified in place
        v = None
        for k, w in weights.items():
            y = self.get_value_at(name, k, s=s, pre_process=pre_process, cache_key_prefix=cache_key_prefix, squeeze=True)

            if y is None:
                return None

            if v is None:
                v = np.multiply(y, w, dtype=np.float64)
            else:
                v += w * y

        return v, kwargs

    def __get_second_derivative_weights(self, name, idx, d, x):
        """
        Return the grid points and their weights to calculate the second derivative along the
        axis `d` at the grid point `idx` from three consecutive points. `x` is the list of grid values
        along the axis. If one of the neighbors is missing, use the second derivative at the next grid point
        on the other side. Return an empty list if the second derivative cannot be calculated.
        """

        for shift in (0, 1, -1):
            i = idx[d] + shift
            if i < 1 or i > len(x) - 2:
                continue

            kk = [ idx[:d] + (j,) + idx[d + 1:] for j in (i - 1, i, i + 1) ]
            if all(self.has_value_at(name, k) for k in kk):
                h1, h2 = x[i] - x[i - 1], x[i + 1] - x[i]
                ww = [ 2.0 / (h1 * (h1 + h2)), -2.0 / (h1 * h2), 2.0 / (h2 * (h1 + h2)) ]
                return list(zip(kk, ww))

        return []

    def interpolate_value_spline(self, name, free_param, s=None, pre_process=None, cache_key_prefix=(), **kwargs):
        # Interpolate a value vector using cubic splines in 1D, along a single dimension.

        # TODO: implement multi-valued version
        # TODO: implement caching

        logger.trace('Finding values to interpolate to {} using cubic splines along {}.'.format(kwargs, free_param))

        # Find the index of the free parameter
        axis_list = list( p for i, p, ax in self.enumerate_axes())
        free_param_idx = axis_list.index(free_param)

        # Find nearest model to requested parameters
        idx = list(self.get_nearest_index(**kwargs))
        if idx is None:
            logger.debug('No nearest model found.')
            return None
        
        # Set all params to nearest value except the one in which we interpolate
        params = {}
        for i, p, ax in self.enumerate_axes():
            if p != free_param:
                params[p] = ax.values[idx[i]]
            else:
                params[p] = kwargs[p]

        # Determine index of models, we need an entire line of models (array of arrays)
        # to perform a cubic spline interpolation
        idx[free_param_idx] = slice(None)
        idx = Grid.rectify_index(idx)

        # Find index of models that actually exists along this line
        valid_value = self.value_indexes[name][idx]
        pars = self.axes[free_param].values[valid_value]

        # If we are at the edge of the grid, it might happen that we try to
        # interpolate over zero valid parameters, in this case return None and
        # the calling code will generate another set of random parameters
        if pars.shape[0] < 2 or kwargs[free_param] < pars.min() or pars.max() < kwargs[free_param]:
            logger.debug('Parameters are at the edge of grid, no interpolation possible.')
            return None

        idx = Grid.rectify_index(idx, s)
        if self.values[name] is not None:
            value = np.array(self.values[name][idx][valid_value], copy=True)
        else:
            self.ensure_lazy_load()
            value = self.load_item(self.get_value_path(name), np.ndarray, idx)
            value = value[valid_value]

        # Apply post processing to each data vector
        # value.shape: (models, wave)
        if pre_process is not None and value is not None:
            value = pre_process(value)

        logger.debug('Interpolating values to {} using cubic splines along {}.'.format(kwargs, free_param))

        # Do as many parallel cubic spline interpolations as many wavelength bins we have
        x, y = pars, value
        fn = CubicSpline(x, y)

        return fn(kwargs[free_param]), params

    @staticmethod
    def get_axis_points(axes, padding=False, squeeze=False, interpolation='ijk'):
        # Return a dictionary of the points along each axis, either by ijk index or xyz coordinates.
        # When squeeze=True, only axes with more than 1 grid point will be included.
        # The result can be used to call np.meshgrid.

        xxi = []
        for i, p, ax in Grid.enumerate_axes_impl(axes):
            xi = None
            if interpolation == 'ijk':
                if ax.values.shape[0] == 1:
                    if not squeeze:
                        xi = np.array([0.0])
                else:
                    xi = np.arange(ax.values.shape[0], dtype=np.float64)
                    if padding:
                        xi -= 1.0
            elif interpolation == 'xyz':
                if ax.values.shape[0] > 1 or not squeeze:
                    xi = ax.values
            else:
                raise NotImplementedError()

            if xi is not None:
                xxi.append(xi)
        
        return xxi

    @staticmethod
    def get_meshgrid_points(axes, padding=False, squeeze=False, interpolation='ijk', indexing='ij'):
        # Returns a mesh grid - as a dictionary indexed by the axis names - that
        # lists all grid points, either as indexes or axis values. Meshgrid can be
        # created with any indexing method supported by numpy.

        points = ArrayGrid.get_axis_points(axes, padding=padding, squeeze=squeeze, interpolation=interpolation)
        points = np.meshgrid(*points, indexing=indexing)
        points = { p: points[i] for i, p, ax in Grid.enumerate_axes_impl(axes, squeeze=squeeze) }

        return points

    @staticmethod
    def pad_axes(orig_axes, size=1):
        padded_axes = {}
        for p in orig_axes:
            # Padded axis with linear extrapolation from the original edge values
            if orig_axes[p].values.shape[0] > 1:
                paxis = np.empty(orig_axes[p].values.shape[0] + 2 * size)
                paxis[size:-size] = orig_axes[p].values
                for i in range(size - 1, -1, -1):
                    paxis[i] = paxis[i + 1] - (paxis[i + 2] - paxis[i + 1])
                    paxis[-1 - i] = paxis[-2 - i] + (paxis[-2 - i] - paxis[-3 - i])
                padded_axes[p] = GridAxis(p, paxis, order=orig_axes[p].order)
            else:
                padded_axes[p] = orig_axes[p]
        return padded_axes