"""Linux-only build/packaging/benchmark checks that do not import the native extension."""
from __future__ import annotations
import ast
import importlib.util
import os
from pathlib import Path
import runpy
import tempfile
import tomllib
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
policy=runpy.run_path(str(ROOT/'package/alu_build_policy.py'))
stager=runpy.run_path(str(ROOT/'tools/stage_linux_build.py'))
bench=runpy.run_path(str(ROOT/'lab/bench_e2e.py'))


class LinuxCompilerPolicy(unittest.TestCase):
    def args(self, value=None):
        with patch.dict(os.environ, {}, clear=True):
            return policy['harden_extension_args'](value or {'cxx': [], 'nvcc': []}, str(ROOT/'package/setup.py'))

    def test_both_compilers_receive_the_same_math_policy(self):
        for args in self.args().values():
            for flag in policy['PRECISE_FLAGS']:
                self.assertIn(flag,args)
            self.assertIn('-include',args)
            self.assertIn('-Werror=unknown-pragmas',args)

    def test_every_declared_unsafe_environment_flag_is_rejected(self):
        for name in policy['ENV_FLAGS']:
            for value in policy['UNSAFE']:
                with self.subTest(name=name,value=value), self.assertRaises(RuntimeError):
                    policy['validate_environment']({name:value})

    def test_no_silent_warning_suppression(self):
        for value in ('-w','-Wno-error','-Wno-unused-value'):
            with self.assertRaises(RuntimeError):
                policy['validate_environment']({'CXXFLAGS':value})
            with self.assertRaises(RuntimeError):
                self.args({'cxx':[value],'nvcc':[]})

    def test_overrides_and_malformed_options_fail(self):
        for env in ({'CCC_OVERRIDE_OPTIONS':'x'}, {'CXXFLAGS':'"unclosed'},
                    {'CXXFLAGS':'-std=c++17'}, {'ALU_WARNINGS_AS_ERRORS':'yes'}):
            with self.assertRaises(RuntimeError): policy['validate_environment'](env)

    def test_preserve_include_architecture_and_abi_arguments(self):
        args=self.args({'cxx':['-I/path with space','-DALU_TEST=1'],
                        'nvcc':['--offload-arch=gfx1030','-I/headers']})
        self.assertIn('-I/path with space',args['cxx'])
        self.assertIn('--offload-arch=gfx1030',args['nvcc'])

    def test_wrong_platform_fails_explicitly(self):
        with patch('sys.platform','unsupported'), self.assertRaises(RuntimeError): self.args()

    def test_global_warnings_as_errors(self):
        with patch.dict(os.environ, {'ALU_WARNINGS_AS_ERRORS':'1'}, clear=True):
            value=policy['harden_extension_args']({'cxx':[],'nvcc':[]},str(ROOT/'package/setup.py'))
        self.assertTrue(all('-Werror' in flags for flags in value.values()))

    def test_missing_policy_header_fails(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(RuntimeError):
            policy['harden_extension_args']({'cxx':[], 'nvcc':[]},str(Path(directory)/'setup.py'))

    def test_metadata_version_and_linux_classifier(self):
        for rel in ('package/pyproject.toml','compat/pyproject.toml'):
            meta=tomllib.loads((ROOT/rel).read_text())['project']
            self.assertIn('Operating System :: POSIX :: Linux',meta['classifiers'])
            self.assertIn('0.7.1',meta['version'])
            self.assertEqual(meta['requires-python'],'>=3.11')

    def test_setup_passes_native_sources_through_shared_policy(self):
        import torch
        import torch.utils.cpp_extension as extension
        import setuptools
        captured = {}
        def fake_extension(name, sources, **kwargs):
            captured.update(name=name, sources=sources, **kwargs)
            return object()
        with patch.object(torch.version, 'hip', 'host-test'), \
             patch.object(extension, 'CUDAExtension', fake_extension), \
             patch.object(setuptools, 'setup') as setup, \
             patch.dict(os.environ, {}, clear=True):
            runpy.run_path(str(ROOT/'package/setup.py'))
        self.assertEqual(captured['name'], 'alu_attn._C')
        self.assertEqual(len(captured['sources']), 5)
        self.assertTrue(all((ROOT/'package'/p).is_file() for p in captured['sources']))
        self.assertTrue(all(Path(p).is_file() for p in captured['depends']))
        self.assertIn('-std=c++20', captured['extra_compile_args']['nvcc'])
        self.assertEqual(setup.call_args.kwargs['version'], '0.7.1')

    def test_setup_rejects_non_rocm_torch(self):
        import torch
        with patch.object(torch.version, 'hip', None), self.assertRaises(RuntimeError):
            runpy.run_path(str(ROOT/'package/setup.py'))

    def test_setup_is_linux_rocm_only_and_no_generated_source(self):
        text=(ROOT/'package/setup.py').read_text()
        ast.parse(text)
        self.assertIn('sys.platform.startswith("linux")',text)
        self.assertIn('if not torch.version.hip:',text)
        self.assertIn('policy["harden_extension_args"]',text)
        self.assertFalse((ROOT/'package/csrc/stream.hip').exists())
        self.assertIn('COMPILER_POLICY_ID',(ROOT/'package/csrc/dispatch.cpp').read_text())


class CleanBuildSnapshot(unittest.TestCase):
    def fixture(self, parent):
        source=parent/'src';(source/'package/csrc').mkdir(parents=True)
        (source/'package/setup.py').write_text('pass\n')
        (source/'package/csrc/stream.cu').write_text('// authoritative source\n')
        (source/'README.md').write_text('Linux source\n')
        return source

    def test_snapshot_excludes_native_objects_and_generated_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp);source=self.fixture(parent)
            (source/'package/build').mkdir();(source/'package/build/old.o').write_text('old')
            (source/'package/csrc/stream.hip').write_text('generated')
            (source/'package/stale.so').write_text('old')
            result=stager['stage'](source,parent/'snapshot')
            self.assertEqual(len(result['files_sha256']),3)
            self.assertFalse((parent/'snapshot/package/build').exists())
            self.assertTrue((source/'package/csrc/stream.hip').exists())

    def test_existing_destination_and_recursive_destination_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp);source=self.fixture(parent)
            for dest in (source,source/'package/nested'):
                with self.assertRaises(RuntimeError):stager['stage'](source,dest)

    def test_symlink_input_fails_and_removes_partial_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp);source=self.fixture(parent)
            (source/'package/link.py').symlink_to(source/'package/setup.py')
            with self.assertRaises(RuntimeError):stager['stage'](source,parent/'snapshot')
            self.assertFalse((parent/'snapshot').exists())


class LinuxAllocatorBenchmark(unittest.TestCase):
    def test_every_matrix_case_has_finite_memory_estimate(self):
        import math
        for case in bench['matrix']():
            value=bench['est_gb'](case)
            self.assertTrue(math.isfinite(value) and value>0)

    def test_varlen_estimate_uses_total_tokens(self):
        c={'type':'varlen','lens':[3,7,10],'H':4,'D':128}
        self.assertEqual(bench['est_gb'](c),(4*20*4*128*2+20*4*4)/1e9)

    def test_cap_is_bounded_by_free_memory_and_reserve(self):
        budget,fraction=bench['allocator_budget'](32_000_000_000,8_000_000_000,10.0,1.0)
        self.assertEqual(budget,7_000_000_000)
        self.assertEqual(fraction,7/32)

    def test_invalid_memory_parameters_fail(self):
        for args in ((0,0,1,0),(1,2,1,0),(100,50,float('nan'),0),
                     (100,50,1,-1),(100,50,1,float('inf')),(100,50,1,1)):
            with self.assertRaises((ValueError,RuntimeError)):bench['allocator_budget'](*args)


if __name__=='__main__':
    unittest.main(verbosity=2)
