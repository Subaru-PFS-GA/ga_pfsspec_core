from datetime import datetime, timedelta
from collections import namedtuple
import numpy as np
import types

CacheItem = namedtuple('CacheItem', ['timestamp', 'value'])

# Types that `sanitize_key` returns unchanged. Matched by exact type, not with
# `isinstance`, so that the check is a single set lookup.
_PLAIN_KEY_TYPES = frozenset([
    str, bytes, int, float, bool, type(None),
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64,
    np.float32, np.float64, np.bool_,
])

class ReadOnlyCache():
    """
    Implements a key-value read-only cache.

    The cache never purges items automatically. Call `flush` explicitly to
    remove items above `max_size` or older than `max_age`. Use the access
    counters (`hits`, `misses`, `accesses`) to decide when to flush.

    Access counting assumes the usual lookup pattern of calling `is_cached`
    first, then `get` on a hit or `push` on a miss:

    * a hit is counted by `get` when the key is found,
    * a miss is counted by `is_cached` when the key is not found, or by `get`
      when it is called with a missing key.

    This way, each lookup is counted exactly once.

    Parameters
    ----------
    max_size : int or None
        Maximum number of items to keep when flushing the cache.
    max_age : float, timedelta or None
        Maximum age of the items to keep when flushing the cache, in seconds
        if a number. The age is measured from the last access, because `get`
        refreshes the timestamp of an item.
    """

    def __init__(self, max_size=100, max_age=None, auto_flush_after=100, orig=None):

        if not isinstance(orig, ReadOnlyCache):
            self.max_size = max_size
            self.max_age = max_age
            self.auto_flush_after = auto_flush_after

            self.dict = {}
        else:
            self.max_size = max_size if max_size is not None else orig.max_size
            self.max_age = max_age if max_age is not None else orig.max_age
            self.auto_flush_after = auto_flush_after if auto_flush_after is not None else orig.auto_flush_after

            self.dict = orig.dict

        # The last key passed to `sanitize_key` and its sanitized form. The usual
        # lookup pattern calls `is_cached`, then `get` or `push` with the same key
        # object, so this saves sanitizing it again.
        self._last_key = None
        self._last_sanitized_key = None

        self.hits = None
        self.misses = None
        self.pushes = None
        self.pushes_since_flush = None
        self.reset_counters()

    def __len__(self):
        return len(self.dict)

    @property
    def accesses(self):
        """Total number of counted lookups, `hits + misses`."""
        return self.hits + self.misses

    def reset(self):
        """Remove all items from the cache. The access counters are not reset."""
        self.dict = {}

    def reset_counters(self):
        """Reset the hit and miss counters to zero."""
        self.hits = 0
        self.misses = 0
        self.pushes = 0
        self.pushes_since_flush = 0

    def sanitize_key(self, key):
        """
        Convert `key` into a hashable form that is used as the dictionary key.

        Lists and numpy arrays become tuples, dicts become tuples of key-value
        pairs, slices become `(start, stop, step)` and functions their qualified
        name, recursively. Other objects are returned unchanged.

        The result for the last key object is remembered, so calling `is_cached`
        and then `get` or `push` with the same key object sanitizes it only once.
        The key must not be mutated between these calls.
        """

        if key is self._last_key:
            return self._last_sanitized_key

        sanitized = self._sanitize_key(key)
        self._last_key = key
        self._last_sanitized_key = sanitized
        return sanitized

    def _sanitize_key(self, key):
        t = type(key)

        # Fast path: plain scalars and tuples of plain scalars, such as grid
        # indexes, need no conversion.
        if t in _PLAIN_KEY_TYPES:
            return key
        if t is tuple:
            for i in key:
                if type(i) not in _PLAIN_KEY_TYPES:
                    return tuple(self._sanitize_key(i) for i in key)
            return key

        return self._sanitize_key_slow(key)

    def _sanitize_key_slow(self, key):
        if isinstance(key, tuple):
            return tuple(self._sanitize_key(i) for i in key)
        if isinstance(key, list):
            return tuple(self._sanitize_key(i) for i in key)
        elif isinstance(key, dict):
            return tuple([ self._sanitize_key((k, v)) for k, v in key.items() ])
        elif isinstance(key, np.ndarray):
            return self._sanitize_key(tuple(key))
        elif isinstance(key, slice):
            return (key.start, key.stop, key.step)
        elif isinstance(key, types.FunctionType):
            return key.__qualname__
        else:
            return key

    def is_cached(self, key):
        key = self.sanitize_key(key)
        cached = key in self.dict
        if not cached:
            self.misses += 1
        return cached

    def push(self, key, value):
        if self.auto_flush_after is not None and self.pushes_since_flush >= self.auto_flush_after:
            self.flush()
            self.pushes_since_flush = 0

        key = self.sanitize_key(key)
        if key not in self.dict:
            self.dict[key] = CacheItem(datetime.now(), value)
            self.pushes += 1
            self.pushes_since_flush += 1
        else:
            raise Exception('Duplicate key in cache.')

    def pop(self, key):
        key = self.sanitize_key(key)
        if key in self.dict:
            value = self.dict[key].value
            del self.dict[key]
            return value
        else:
            raise Exception('Key not in cache.')

    def get(self, key):
        key = self.sanitize_key(key)
        if key in self.dict:
            self.hits += 1
            self._touch(key)
            value = self.dict[key].value
            return value
        else:
            self.misses += 1
            raise Exception('Key not in cache.')

    def _touch(self, key):
        if key in self.dict:
            value = self.dict[key].value
            del self.dict[key]
            self.dict[key] = CacheItem(datetime.now(), value)
        else:
            raise Exception('Key not in cache.')

    def flush(self, now=None):
        """
        Purge items from the cache: first the ones that were not accessed for
        longer than `max_age`, then the least recently used ones above `max_size`.

        Parameters
        ----------
        now : datetime or None
            Reference time to calculate the age of the items. Defaults to the
            current time.
        """

        if self.max_age is not None:
            now = now if now is not None else datetime.now()
            max_age = self.max_age if isinstance(self.max_age, timedelta) else timedelta(seconds=self.max_age)

            for k in [ k for k, item in self.dict.items() if now - item.timestamp > max_age ]:
                del self.dict[k]

        if self.max_size is not None and len(self.dict) > self.max_size:
            # Sort dictionary keys by timestamp, oldest first. The sort is stable and
            # the dict keeps insertion order (`_touch` re-inserts on access), so items
            # with identical timestamps are still ordered from least to most recently used.
            skeys = sorted(self.dict.keys(), key=lambda k: self.dict[k].timestamp)

            # Keep the `max_size` most recently used items, purge the older ones
            for k in skeys[:max(0, len(skeys) - self.max_size)]:
                del self.dict[k]
