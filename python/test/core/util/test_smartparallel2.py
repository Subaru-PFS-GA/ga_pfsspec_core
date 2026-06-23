import os, sys
import logging

from pfs.ga.pfsspec.core.util import SmartParallel2

from ..test_base import TestBase

class TestSmartParallel2(TestBase):

    def setUp(self):
        super().setUp()

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)
        root = logging.getLogger()
        root.setLevel(logging.DEBUG)
        root.addHandler(handler)
        
        logging.info('Test parallel logging.')

    # Use a separate class for testing because anything inherited from
    # TestCase is not pickleable.
    class SmartParallel2Helper():
        def bound_method_worker(self, i):
            if i == 30:
                logging.info(f'Forcefully exiting worker with pid {os.getpid()} at iteration {i}.')
                sys.exit(-1)
            else:
                logging.info(f'Logging from worker with pid {os.getpid()} at iteration {i}.')
                return i

        @staticmethod
        def static_method_worker(state, i):
            if i == 30:
                logging.info(f'Forcefully exiting worker with pid {os.getpid()} at iteration {i}.')
                sys.exit(-1)
            else:
                logging.info(f'Logging from worker with pid {os.getpid()} at iteration {i}.')
                return i
            
        def error(self, ex, i):
            return -1

        def map_bound_method_worker(self):
            res = []
            with SmartParallel2(verbose=True, parallel=True, threads=4) as pool:
                for i in pool.map(self.bound_method_worker, self.error, range(100)):
                    res.append(i)
            return res

        def map_static_method_worker(self):
            res = []
            with SmartParallel2(state=self, verbose=True, parallel=True, threads=4) as pool:
                for i in pool.map(TestSmartParallel2.SmartParallel2Helper.static_method_worker, self.error, range(100)):
                    res.append(i)
            return res
    
    def test_map_parallel_bound_method(self):
       
        h = TestSmartParallel2.SmartParallel2Helper()
        res = h.map_bound_method_worker()
        self.assertEqual(100, len(res))
        self.assertTrue(-1 in res)

    def test_map_parallel_static_method(self):

        h = TestSmartParallel2.SmartParallel2Helper()
        res = h.map_static_method_worker()
        self.assertEqual(100, len(res))
        self.assertTrue(-1 in res)