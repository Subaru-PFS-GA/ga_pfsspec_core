import os

from pfs.ga.pfsspec.core.scripts import Script

from ..test_base import TestBase

class TestScript(TestBase):
    def test_substitute_env_vars(self):
        data = 1
        data = Script.substitute_env_vars(data)
        self.assertEqual(1, data)

        data = [1, 2]
        data = Script.substitute_env_vars(data)
        self.assertEqual([1, 2], data)

        data = 'string'
        data = Script.substitute_env_vars(data)
        self.assertEqual('string', data)

        data = '--' + os.environ['PFSSPEC_DATA'] + '--'
        data = Script.substitute_env_vars(data)
        self.assertEqual('--${PFSSPEC_DATA}--', data)

        data = ['--' + os.environ['PFSSPEC_ROOT'] + '--', '--' + os.environ['PFSSPEC_DATA'] + '--']
        data = Script.substitute_env_vars(data)
        self.assertEqual(['--${PFSSPEC_ROOT}--', '--${PFSSPEC_DATA}--'], data)

        data = ('--' + os.environ['PFSSPEC_ROOT'] + '--', '--' + os.environ['PFSSPEC_DATA'] + '--')
        data = Script.substitute_env_vars(data)
        self.assertEqual(('--${PFSSPEC_ROOT}--', '--${PFSSPEC_DATA}--'), data)

        data = {'a': '--' + os.environ['PFSSPEC_ROOT'] + '--', 'b': '--' + os.environ['PFSSPEC_DATA'] + '--'}
        data = Script.substitute_env_vars(data)
        self.assertEqual({'a': '--${PFSSPEC_ROOT}--', 'b': '--${PFSSPEC_DATA}--'}, data)

    def test_substitute_env_vars_numbers(self):
        vars = {'PFSSPEC_LSST': '1', 'PFSSPEC_DEBUGPORT': '5683', 'PFSSPEC_EMPTY': '', 'PFSSPEC_DATA': '/data1/pfsspec'}

        data = ['12998.204043544301', '16', '15683.2', '/data1/pfsspec/run1']
        data = Script.substitute_env_vars(data, vars)
        self.assertEqual(['12998.204043544301', '16', '15683.2', '${PFSSPEC_DATA}/run1'], data)

    def test_substitute_env_vars_nested_paths(self):
        # The longest path must be used regardless of the order of the variables
        a = {'PFSSPEC_DATA': '/data/pfsspec', 'PFSSPEC_TEST': '/data/pfsspec/test'}
        b = {'PFSSPEC_TEST': '/data/pfsspec/test', 'PFSSPEC_DATA': '/data/pfsspec'}

        for vars in [a, b]:
            data = ['/data/pfsspec/test/file.h5', '/data/pfsspec/models']
            data = Script.substitute_env_vars(data, vars)
            self.assertEqual(['${PFSSPEC_TEST}/file.h5', '${PFSSPEC_DATA}/models'], data)

    def test_resolve_env_vars(self):
        data = 1
        data = Script.resolve_env_vars(data)
        self.assertEqual(1, data)

        data = [1, 2]
        data = Script.resolve_env_vars(data)
        self.assertEqual([1, 2], data)

        data = 'string'
        data = Script.resolve_env_vars(data)
        self.assertEqual('string', data)

        data = '--${PFSSPEC_DATA}--'
        data = Script.resolve_env_vars(data)
        self.assertEqual('--' + os.environ['PFSSPEC_DATA'] + '--', data)

        data = ['--${PFSSPEC_ROOT}--', '--${PFSSPEC_DATA}--']
        data = Script.resolve_env_vars(data)
        self.assertEqual(['--' + os.environ['PFSSPEC_ROOT'] + '--', '--' + os.environ['PFSSPEC_DATA'] + '--'], data)

        data = ('--${PFSSPEC_ROOT}--', '--${PFSSPEC_DATA}--')
        data = Script.resolve_env_vars(data)
        self.assertEqual(('--' + os.environ['PFSSPEC_ROOT'] + '--', '--' + os.environ['PFSSPEC_DATA'] + '--'), data)

        data = {'a': '--${PFSSPEC_ROOT}--', 'b': '--${PFSSPEC_DATA}--'}
        data = Script.resolve_env_vars(data)
        self.assertEqual({'a': '--' + os.environ['PFSSPEC_ROOT'] + '--', 'b': '--' + os.environ['PFSSPEC_DATA'] + '--'}, data)