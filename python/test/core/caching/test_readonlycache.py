from datetime import datetime, timedelta
import numpy as np

from pfs.ga.pfsspec.core.caching import ReadOnlyCache
from pfs.ga.pfsspec.core.caching.readonlycache import CacheItem

from ..test_base import TestBase

class TestReadOnlyCache(TestBase):
    def test_flush(self):
        c = ReadOnlyCache()

        c.push(2, 2)
        c.push(1, 1)
        

        c.flush()

        # Below max_size, nothing is purged
        self.assertEqual(2, len(c))
        self.assertTrue(c.is_cached(1))
        self.assertTrue(c.is_cached(2))

    def test_flush_purges_oldest(self):
        c = ReadOnlyCache(max_size=2)

        c.push('a', 1)
        c.push('b', 2)
        c.push('c', 3)
        c.push('d', 4)

        c.flush()

        # The two most recently pushed items are kept
        self.assertEqual(2, len(c))
        self.assertFalse(c.is_cached('a'))
        self.assertFalse(c.is_cached('b'))
        self.assertTrue(c.is_cached('c'))
        self.assertTrue(c.is_cached('d'))
        self.assertEqual(3, c.get('c'))
        self.assertEqual(4, c.get('d'))

    def test_flush_keeps_recently_accessed(self):
        c = ReadOnlyCache(max_size=2)

        c.push('a', 1)
        c.push('b', 2)
        c.push('c', 3)

        # Accessing 'a' makes it the most recently used item
        c.get('a')

        c.flush()

        self.assertEqual(2, len(c))
        self.assertTrue(c.is_cached('a'))
        self.assertFalse(c.is_cached('b'))
        self.assertTrue(c.is_cached('c'))

    def test_flush_at_max_size(self):
        c = ReadOnlyCache(max_size=2)

        c.push('a', 1)
        c.push('b', 2)

        c.flush()

        self.assertEqual(2, len(c))
        self.assertTrue(c.is_cached('a'))
        self.assertTrue(c.is_cached('b'))

    def test_flush_max_size_zero(self):
        c = ReadOnlyCache(max_size=0)

        c.push('a', 1)
        c.push('b', 2)

        c.flush()

        self.assertEqual(0, len(c))

    def test_flush_no_limit(self):
        c = ReadOnlyCache(max_size=None)

        for i in range(10):
            c.push(i, i)

        c.flush()

        self.assertEqual(10, len(c))

    def _set_age(self, c, key, now, seconds):
        # Backdate an item so that its age is `seconds` relative to `now`
        k = c.sanitize_key(key)
        c.dict[k] = CacheItem(now - timedelta(seconds=seconds), c.dict[k].value)

    def test_flush_max_age(self):
        c = ReadOnlyCache(max_size=None, max_age=10)

        c.push('old', 1)
        c.push('new', 2)
        c.push('edge', 3)

        now = datetime.now()
        self._set_age(c, 'old', now, 20)
        self._set_age(c, 'new', now, 5)
        self._set_age(c, 'edge', now, 10)

        c.flush(now=now)

        # Items older than max_age are purged, items exactly at max_age are kept
        self.assertEqual(2, len(c))
        self.assertFalse(c.is_cached('old'))
        self.assertTrue(c.is_cached('new'))
        self.assertTrue(c.is_cached('edge'))

    def test_flush_max_age_timedelta(self):
        c = ReadOnlyCache(max_size=None, max_age=timedelta(minutes=1))

        c.push('old', 1)
        c.push('new', 2)

        now = datetime.now()
        self._set_age(c, 'old', now, 120)
        self._set_age(c, 'new', now, 30)

        c.flush(now=now)

        self.assertFalse(c.is_cached('old'))
        self.assertTrue(c.is_cached('new'))

    def test_flush_max_age_default_now(self):
        c = ReadOnlyCache(max_size=None, max_age=10)

        c.push('old', 1)
        c.push('new', 2)
        self._set_age(c, 'old', datetime.now(), 3600)

        c.flush()

        self.assertFalse(c.is_cached('old'))
        self.assertTrue(c.is_cached('new'))

    def test_flush_max_age_get_refreshes(self):
        c = ReadOnlyCache(max_size=None, max_age=10)

        c.push('a', 1)
        self._set_age(c, 'a', datetime.now(), 3600)

        # Accessing the item refreshes its timestamp so it is not purged
        c.get('a')
        c.flush()

        self.assertTrue(c.is_cached('a'))

    def test_flush_max_age_and_max_size(self):
        c = ReadOnlyCache(max_size=2, max_age=10)

        for k in ['a', 'b', 'c', 'd']:
            c.push(k, k)

        now = datetime.now()
        self._set_age(c, 'a', now, 40)
        self._set_age(c, 'b', now, 3)
        self._set_age(c, 'c', now, 2)
        self._set_age(c, 'd', now, 1)

        c.flush(now=now)

        # 'a' is too old, then 'b' is the least recently used above max_size
        self.assertEqual(['c', 'd'], sorted(c.dict.keys()))

    def test_counters(self):
        c = ReadOnlyCache()

        self.assertEqual(0, c.hits)
        self.assertEqual(0, c.misses)
        self.assertEqual(0, c.accesses)

        # Miss, then push
        self.assertFalse(c.is_cached('a'))
        c.push('a', 1)

        # Hit
        self.assertTrue(c.is_cached('a'))
        self.assertEqual(1, c.get('a'))

        # Direct get on a missing key also counts as a miss
        with self.assertRaises(Exception):
            c.get('b')

        self.assertEqual(1, c.hits)
        self.assertEqual(2, c.misses)
        self.assertEqual(3, c.accesses)

        # push and pop do not count as accesses
        c.push('b', 2)
        c.pop('b')
        self.assertEqual(3, c.accesses)

    def test_reset_counters(self):
        c = ReadOnlyCache()

        c.is_cached('a')
        c.push('a', 1)
        c.get('a')

        # Clearing the cache keeps the counters
        c.reset()
        self.assertEqual(0, len(c))
        self.assertEqual(1, c.hits)
        self.assertEqual(1, c.misses)

        c.reset_counters()
        self.assertEqual(0, c.hits)
        self.assertEqual(0, c.misses)
        self.assertEqual(0, c.accesses)

    def test_flush_does_not_change_counters(self):
        c = ReadOnlyCache(max_size=1)

        c.push('a', 1)
        c.push('b', 2)
        c.get('b')

        c.flush()

        self.assertEqual(1, c.hits)
        self.assertEqual(0, c.misses)

    def test_sanitize_key(self):
        c = ReadOnlyCache()

        c.push(np.array([2, 2]), 2)
        c.push(np.array([[2], [2]]), 2)

        c.push({ 'a': np.array([[2], [2]]) }, 2)

        c.push(slice(None), 2)