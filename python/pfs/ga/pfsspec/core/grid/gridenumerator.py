import numpy as np

class GridEnumerator():
    # TODO: Fix the following issues before using `resume=True`
    #       - `__next__` never stops when the last point of the grid already exists because
    #         `stop` is only checked when the function is entered.
    #       - `__len__` modifies the value index of the first array in place with `mask |= m`.
    #         The modified index is then written to the file.
    #       - Grid points are skipped when any of the arrays exists instead of all of them, so
    #         models with a missing array are never completed.
    #       - `top` counts the existing grid points too, and one more item is returned than
    #         what `__len__` promises.
    #       - Consider verifying the indexes against the chunks that exist in the HDF5 file.

    def __init__(self, grid=None, s=None, top=None, resume=False):
        self.grid = grid
        self.slice = s
        self.i = 0
        self.top = top
        self.stop = False
        self.resume = resume

        self.limits = None
        self.current = None

    def __iter__(self):
        self.limits = [ a.values.shape[0] for i, p, a in self.grid.enumerate_axes(s=self.slice) ]
        self.current = [ 0 for i, p, a in self.grid.enumerate_axes(s=self.slice) ]
        return self

    def __len__(self):
        if self.resume:
            mask = None
            for name in self.grid.value_indexes:
                m = self.grid.value_indexes[name]
                if mask is None:
                    mask = m
                else:
                    mask |= m
            s = np.sum(~mask)
        else:
            s = 1
            for i, p, axis in self.grid.enumerate_axes(s=self.slice):
                s *= axis.values.shape[0]

        if self.top is not None:
            return min(s, self.top)
        else:
            return s

    def __next__(self):
        if self.stop:
            raise StopIteration()
        else:
            # If in continue mode, we need to skip items that are already in the grid
            while True:
                ci = self.current.copy()
                cr = { p: axis.values[self.current[i]] for i, p, axis in self.grid.enumerate_axes(s=self.slice) }

                k = len(self.limits) - 1
                while k >= 0:
                    self.current[k] += 1
                    if self.current[k] == self.limits[k]:
                        self.current[k] = 0
                        k -= 1
                        continue
                    else:
                        break

                if k == -1 or self.i == self.top:
                    self.stop = True

                self.i += 1

                if self.resume:
                    # Test if item is already in the grid
                    mask = None
                    for name in self.grid.value_indexes:
                        m = self.grid.has_value_at(name, ci)
                        if mask is None:
                            mask = m
                        else:
                            mask |= m

                    if not mask:
                        # Item does not exist
                        break
                else:
                    break

            return ci, cr