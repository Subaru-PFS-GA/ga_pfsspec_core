import os, sys
import logging
import traceback
import multiprocessing
from multiprocessing import Manager
from .pool import Pool
import numpy as np
from tqdm import tqdm

from .smartparallel import SmartParallelError, IterableQueue

SMARTPARALLEL_LOGNAME = 'smartparallel'
logger = logging.getLogger(SMARTPARALLEL_LOGNAME)

class SmartParallel2():
    """
    Implements a parallel executor that uses multiprocessing. The class can
    copy a state object to each worker process and run an initializer function
    in each before processing items.
    """

    def __init__(
        self,
        state=None,
        verbose=False,
        parallel=True,
        threads=None
    ):
        
        if threads is not None:
            self.cpus = threads
        elif 'SLURM_CPUS_PER_TASK' in os.environ:
            self.cpus = int(os.environ['SLURM_CPUS_PER_TASK'])
        else:
            self.cpus = multiprocessing.cpu_count() // 2
    
        self.manager = None
        self.pool = None
        self.queue_out = None
        self.state = state
        self.verbose = verbose
        self.parallel = parallel

    def __enter__(self):
        if self.parallel:
            logger.debug("Starting parallel execution on {} CPUs.".format(self.cpus))

            # Match logging preferences of the parent process
            log_stdout = False
            log_stderr = False
            for h in logger.handlers:
                log_stdout |= isinstance(h, logging.StreamHandler) and h.stream.name == '<stdout>'
                log_stderr |= isinstance(h, logging.StreamHandler) and h.stream.name == '<stderr>'

            # Generate random seed for each worker
            random_seed = np.random.randint(0, np.iinfo(np.int_).max, size=self.cpus) % 0xFFFFFFFF

            self.manager = Manager()       
            self.pool = Pool(
                processes=self.cpus,
                initializer=SmartParallel2.pool_initializer,
                initargs=(
                    self.state,
                    random_seed
                )
            )

            # Run the seeder in each worker to ensure that each has a different random state
            self.pool.map(SmartParallel2.pool_random_seeder, range(self.cpus))
        else:
            logger.debug("Starting serial execution.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.parallel:
            logger.debug("Joining worker processes.")
            self.pool.close()
            self.pool.join()
            self.manager.shutdown()
            logger.debug("Finished parallel execution.")
        else:
            logger.debug("Finished serial execution.")
        return False

    def __del__(self):
        pass

    def map(self, worker, error, items, *args, **kwargs):
        # This executes in the main process
        
        if self.parallel:
            self.queue_out = self.manager.Queue(1024)

            args = (self.queue_out, worker, error) + args

            logger.info(f'Starting parallel map with {len(items)} items.')
            if self.verbose:
                logger.info(f'Enqueuing {len(items)} items.')
                items = tqdm(items, total=len(items))

            for i in items:
                self.pool.apply_async(
                    SmartParallel2.pool_worker,
                    args=(i,) + args,
                    kwds=kwargs,
                    error_callback=SmartParallel2.pool_error_callback)

            logger.info(f'{len(items)} items added to the work queue.')

            m = IterableQueue(self.queue_out, len(items))
        else:
            if self.state is not None:
                m = map(lambda i: worker(self.state, i, *args, **kwargs), items)
            else:
                m = map(lambda i: worker(i, *args, **kwargs), items)

        if self.verbose:
            m = tqdm(m, total=len(items))

        return m

    @staticmethod
    def pool_initializer(
        state,
        random_seed,
    ):
        global __smartparallel2_pool_state
        __smartparallel2_pool_state = state

        global __smartparallel2_pool_random_seed
        __smartparallel2_pool_random_seed = random_seed

    @staticmethod
    def pool_random_seeder(i):
        if __smartparallel2_pool_random_seed is not None:
            seed = __smartparallel2_pool_random_seed[i]
            np.random.seed(seed)
            logger = logging.getLogger(SMARTPARALLEL_LOGNAME)
            logger.debug("Re-seeded random state on pid {} with seed {}".format(os.getpid(), seed))

    @staticmethod
    def pool_worker(i, queue_out, worker, error, *args, **kwargs):
        # This executes in the worker process
        try:
            if __smartparallel2_pool_state is not None:
                o = worker(__smartparallel2_pool_state, i, *args, **kwargs)
            else:
                o = worker(i, *args, **kwargs)
            queue_out.put(o)
        except Exception as e:
            queue_out.put(SmartParallelError(*sys.exc_info()[:2], traceback.format_exception(*sys.exc_info())))

    @staticmethod
    def pool_error_callback(ex):
        i, queue_out, worker, error = ex.args[0:4]
        args = ex.args[4:]
        kwargs = ex.kwds
        state = kwargs.pop("obj", None)
        try:
            if state is not None:
                o = error(state, i, *args, **kwargs)
            else:
                o = error(ex, i, *args, **kwargs)
            queue_out.put(o)
        except Exception as e:
            queue_out.put(SmartParallelError(*sys.exc_info()[:2], traceback.format_exception(*sys.exc_info())))