# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only deployment policy tests; no package install or GPU launch."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import alu_deploy as deploy
from build_vllm_host import validate_lock


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='alu policy ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / 'model with spaces'
        self.model.mkdir()
        (self.model / 'config.json').write_text('{}')

    def args(self, *options):
        return deploy.parser().parse_args(['serve', '--model', str(self.model), *options])

    def command(self, *options, env=None):
        env = {} if env is None else env
        return deploy.serve_command(self.args(*options), env), env

    def test_qualification_defaults(self):
        cmd, env = self.command()
        self.assertEqual(cmd[2], str(self.model))
        self.assertEqual(cmd[cmd.index('--host') + 1], '127.0.0.1')
        self.assertEqual(cmd[cmd.index('--gpu-memory-utilization') + 1], '0.85')
        self.assertEqual(cmd[cmd.index('--max-model-len') + 1], '8192')
        self.assertIn('--enforce-eager', cmd)
        self.assertNotIn('--trust-remote-code', cmd)
        self.assertEqual(cmd[cmd.index('--load-format') + 1], 'safetensors')
        self.assertEqual(env['HF_HUB_OFFLINE'], '1')
        self.assertNotIn('VLLM_API_KEY', env)

    def test_bf16_qualification_preserves_dtype_and_disables_unqualified_routes(self):
        for mode in ("--graphs", "--no-graphs"):
            cmd, env = self.command("--dtype", "bfloat16", mode, env={
                "ALU_FORCE": "1", "ALU_ALLOW_BF16_FP16_ATTENTION": "1",
                "VLLM_TRITON_FORCE_FIRST_CONFIG": "1", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
            self.assertEqual(cmd[cmd.index("--dtype")+1], "bfloat16")
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype")+1], "auto")
            self.assertEqual(cmd.count("--disable-custom-all-reduce"), 1)
            self.assertEqual(env["ALU_ALLOW_BF16_FP16_ATTENTION"], "0")
            self.assertEqual(env["VLLM_TRITON_FORCE_FIRST_CONFIG"], "0")
            self.assertEqual(env["ALU_DISABLE_TRITON_PIN"], "1")
            self.assertEqual(env["ALU_FORCE"], "1")
            self.assertEqual(env["HSA_OVERRIDE_GFX_VERSION"], "10.3.0")
        for options in (("--profile", "tuned"), ("--int4",)):
            with self.assertRaisesRegex(ValueError, "BF16"):
                self.command("--dtype", "bfloat16", *options)
        cmd, env = self.command()
        self.assertEqual(cmd[cmd.index("--dtype")+1], "float16")
        self.assertEqual(cmd[cmd.index("--kv-cache-dtype")+1], "float16")
        self.assertNotIn("ALU_DISABLE_TRITON_PIN", env)

    def test_experimental_qr_managed_launch_is_isolated_local_fp16(self):
        good = {"ALU_QR_ALLOW_PCIE":"1","ALU_CI_ISOLATED_RUNNER":"1",
                "ALU_QR_QUALIFICATION_EVIDENCE":"1","ALU_DISABLE_CUSTOM_AR":"1"}
        cmd, env = self.command("--tp","2",env=dict(good))
        self.assertIn("--disable-custom-all-reduce",cmd)
        self.assertEqual(env["ALU_QR_ALLOW_PCIE"],"1")
        for args in (("--profile","tuned"),("--dtype","bfloat16"),("--tp","1"),
                     ("--reuse-cache",),("--trust-local-code",),("--allow-network",)):
            with self.assertRaisesRegex(ValueError,"experimental QR"):
                self.command(*args,env=dict(good))
        with self.assertRaisesRegex(ValueError,"experimental QR"):
            self.command(env={"ALU_QR_ALLOW_PCIE":"1"})
        cmd, env = self.command("--profile","tuned",env={"ALU_QR_ALLOW_PCIE":"0"})
        self.assertNotIn("ALU_QR_QUALIFICATION_EVIDENCE",env)

    def test_lds_requires_explicit_isolated_matching_precision(self):
        key = "ALU_LDS_DTYPE"
        default_cmd, default_env = self.command(env={key: "bfloat16", "ALU_CI_ISOLATED_RUNNER": "1"})
        self.assertNotIn(key, default_env)
        self.assertNotIn("ALU_DISABLE_BACKEND", default_env)
        self.assertNotIn("--attention-backend", default_cmd)
        self.assertEqual(default_cmd[default_cmd.index("--dtype")+1], "float16")
        for dtype, flag, cache in (("bfloat16","--lds-bf16","auto"),
                                   ("float16","--lds-fp16","float16")):
            options = ("--dtype", dtype, flag)
            cmd, env = self.command(*options, env={"ALU_CI_ISOLATED_RUNNER": "1",
                                                  "ALU_PLATFORM_COMPAT_ONLY": "1"})
            self.assertEqual(env[key], dtype)
            self.assertEqual(cmd[cmd.index("--dtype")+1], dtype)
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype")+1], cache)
            self.assertEqual(cmd[cmd.index("--attention-backend")+1], "TRITON_ATTN")
            self.assertEqual(env["VLLM_TRITON_FORCE_FIRST_CONFIG"],"0")
            self.assertEqual(env["ALU_DISABLE_BACKEND"], "1")
            self.assertIn("--disable-custom-all-reduce", cmd)
            eager, active = self.command(*options, "--no-graphs",
                env={"ALU_CI_ISOLATED_RUNNER": "1"})
            self.assertIn("--enforce-eager", eager)
            self.assertIn("--disable-custom-all-reduce", eager)
            self.assertEqual(active["ALU_DISABLE_BACKEND"], "1")
            for extra in (("--reuse-cache",), ("--host","0.0.0.0"), ("--profile","tuned"),
                          ("--int4",)):
                with self.assertRaises(ValueError):
                    self.command(*options,*extra,env={"ALU_CI_ISOLATED_RUNNER":"1"})
            for bad in ({}, {"ALU_CI_ISOLATED_RUNNER":"1","ALU_DISABLE":"1"}):
                with self.assertRaises(ValueError):
                    self.command(*options,env=bad)
        for options in (("--lds-bf16",),("--dtype","bfloat16","--lds-fp16")):
            with self.assertRaises(ValueError):
                self.command(*options,env={"ALU_CI_ISOLATED_RUNNER":"1"})
        with self.assertRaises(SystemExit):
            self.command("--lds-bf16","--lds-fp16",env={"ALU_CI_ISOLATED_RUNNER":"1"})

    def test_invariant_lds_preserves_host_mode_and_master_disable(self):
        env = {"ALU_CI_ISOLATED_RUNNER":"1","VLLM_BATCH_INVARIANT":"1","ALU_FORCE":"1"}
        cmd, local = self.command("--lds-fp16","--no-graphs",env=env)
        self.assertEqual(local["VLLM_BATCH_INVARIANT"],"1")
        self.assertEqual(local["ALU_LDS_DTYPE"],"float16")
        self.assertEqual(local["ALU_DISABLE_BACKEND"],"1")
        self.assertIn("--disable-custom-all-reduce",cmd)
        self.assertIn("--enforce-eager",cmd)
        for extra in (("--graphs",),("--dtype","bfloat16","--lds-bf16")):
            opts = ("--lds-fp16",)+extra if extra == ("--graphs",) else extra
            with self.assertRaises(ValueError):
                self.command(*opts,env=env)
        with self.assertRaises(ValueError):
            self.command("--lds-fp16",env=dict(env,ALU_DISABLE="1"))

    def test_guard_only_host_does_not_enable_alu_or_lds(self):
        env = {"ALU_CI_ISOLATED_RUNNER":"1","ALU_DISABLE":"1","ALU_FORCE":"1",
               "ALU_LDS_DTYPE":"float16"}
        cmd, local = self.command("--rocm-host-compat","--graphs","--int4",env=env)
        self.assertEqual(local["ALU_DISABLE"],"1")
        self.assertNotIn("ALU_LDS_DTYPE",local)
        self.assertNotIn("--attention-backend",cmd)
        self.assertNotIn("--enforce-eager",cmd)
        self.assertIn("--disable-custom-all-reduce",cmd)
        for extra in (("--profile","tuned"),("--lds-fp16",)):
            with self.assertRaises(ValueError):
                self.command("--rocm-host-compat",*extra,env=env)
        with self.assertRaises(ValueError):
            self.command("--rocm-host-compat",env={})

    def test_qwen_qualification_text_only_flags(self):
        for options in ((), ("--int4",)):
            cmd, env = self.command("--profile", "qualification",
                                    "--language-model-only", "--skip-mm-profiling", *options)
            self.assertEqual(cmd.count("--language-model-only"), 1)
            self.assertEqual(cmd.count("--skip-mm-profiling"), 1)
            self.assertIn("--enforce-eager", cmd)
            self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "8192")
            self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.85")
        generic, _ = self.command()
        self.assertNotIn("--language-model-only", generic)
        self.assertNotIn("--skip-mm-profiling", generic)
        tuned, _ = self.command("--profile", "tuned", "--language-model-only", "--skip-mm-profiling")
        self.assertEqual(tuned.count("--language-model-only"), 1)
        self.assertEqual(tuned.count("--skip-mm-profiling"), 1)

    def test_real_isolated_deployment_entrypoints_from_foreign_cwd(self):
        script = str(ROOT / "scripts/alu_deploy.py")
        # A hostile CWD/PYTHONPATH must not be used for sibling imports.
        (self.root / "lds_host.py").write_text("raise RuntimeError('wrong import')\n")
        for command, expected in ((["--help"], "install"),
                                  (["install", "--help"], "--engine-sha256"),
                                  (["serve", "--help"], "--lds-fp16")):
            result = subprocess.run([sys.executable, "-I", script, *command],
                                    cwd=self.root, env=dict(os.environ, PYTHONPATH=str(self.root)),
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(expected, result.stdout)
            self.assertNotIn("Traceback", result.stderr)

    def test_missing_isolation_fails_before_stack_or_checkout(self):
        env = dict(os.environ)
        env.pop("ALU_CI_ISOLATED_RUNNER",None)
        commands = {
            "run_rocm_ci.py": ["--commit","bad","--output-dir",str(self.root/"build")],
            "run_gpu_qualification.py": ["--commit","bad","--output-dir",str(self.root/"native"),
                "--engine","bad","--engine-sha256","bad","--addon","bad","--addon-sha256","bad",
                "--expected-gpus","4"],
            "run_serving_matrix.py": ["--commit","bad","--output-dir",str(self.root/"serve"),
                "--plan","bad","--plan-sha256","bad","--engine","bad","--engine-sha256","bad",
                "--addon","bad","--addon-sha256","bad","--expected-gpus","4"],
            "run_full_logit_qualification.py": ["--commit","bad","--output-dir",str(self.root/"logits"),
                "--plan","bad","--plan-sha256","bad","--engine","bad","--engine-sha256","bad",
                "--addon","bad","--addon-sha256","bad","--expected-gpus","4","--cell","S01"],
            "run_ci_tests.py":["--mode","gpu","--output-dir",str(self.root/"smoke")],
        }
        for script, args in commands.items():
            result = subprocess.run([sys.executable,"-I",str(ROOT/"scripts"/script),*args],
                                    cwd=self.root,env=env,capture_output=True,text=True,timeout=30)
            self.assertNotEqual(result.returncode,0,script)
            self.assertIn("ALU_CI_ISOLATED_RUNNER=1",result.stderr,script+result.stderr)
        for name in ("build","native","serve","logits","smoke"):
            self.assertFalse((self.root/name).exists())

    def test_isolated_wheel_contract_cli(self):
        result = subprocess.run([sys.executable, "-I", str(ROOT / "alu_wheel_contract.py"), "--help"],
                                cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("engine", result.stdout)

    def test_tuned_original_arguments(self):
        cmd, env = self.command('--profile', 'tuned')
        expected = {'--gpu-memory-utilization': '0.92', '--max-model-len': '262144',
                    '--tensor-parallel-size': '4', '--block-size': '1024',
                    '--max-num-seqs': '3', '--max-num-batched-tokens': '8192',
                    '--dtype': 'float16', '--kv-cache-dtype': 'float16',
                    '--mamba-cache-mode': 'align', '--prefix-match-unit': '64',
                    '--prefix-cache-retention-interval': '1024',
                    '--tool-call-parser': 'qwen3_coder', '--reasoning-parser': 'qwen3',
                    '--generation-config': 'auto', '--served-model-name': 'qwen3.8-27b'}
        for flag, value in expected.items():
            self.assertEqual(cmd[cmd.index(flag) + 1], value, flag)
        for flag in ('--disable-custom-all-reduce', '--enable-prefix-caching',
                     '--enable-mamba-shared-prefix-checkpoint', '--enable-chunked-prefill',
                     '--skip-mm-profiling', '--language-model-only', '--enable-auto-tool-choice',
                     '--enable-per-request-metrics', '--enable-force-include-usage',
                     '--enable-prompt-tokens-details'):
            self.assertIn(flag, cmd)
        graph = json.loads(cmd[cmd.index('--compilation-config') + 1])
        self.assertEqual(graph, {'mode': 3, 'cudagraph_mode': 'FULL_DECODE_ONLY',
                                 'cudagraph_capture_sizes': list(range(1, 10))})
        self.assertNotIn('--enforce-eager', cmd)
        self.assertNotIn('--trust-remote-code', cmd)
        self.assertEqual(env['HIP_FORCE_DEV_KERNARG'], '1')
        self.assertEqual(env['VLLM_SKIP_P2P_CHECK'], '0')
        self.assertNotIn('ALU_QR_SERIALIZED_GRAPH', env)
        self.assertNotIn('HSA_OVERRIDE_GFX_VERSION', env)

    def test_tuned_int4_and_overrides(self):
        cmd, env = self.command('--profile', 'tuned', '--int4', '--no-graphs',
                                '--gmu', '0.8', '--max-len', '16384', '--tp', '2',
                                env={'ALU_FORCE': '1', 'ALU_DISABLE_ACT': '1',
                                     'HSA_OVERRIDE_GFX_VERSION': '10.3.0', 'OMP_NUM_THREADS': '16'})
        self.assertEqual(cmd[cmd.index('--quantization') + 1], 'gptq')
        self.assertEqual(cmd[cmd.index('--served-model-name') + 1], 'qwen3.8-27b-gptq-4bit')
        self.assertEqual(cmd[cmd.index('--max-model-len') + 1], '16384')
        self.assertEqual(cmd[cmd.index('--gpu-memory-utilization') + 1], '0.8')
        self.assertIn('--enforce-eager', cmd)
        self.assertNotIn('--compilation-config', cmd)
        self.assertEqual(env['ALU_FORCE'], '1')
        self.assertEqual(env['ALU_DISABLE_ACT'], '1')
        self.assertEqual(env['HSA_OVERRIDE_GFX_VERSION'], '10.3.0')
        self.assertEqual(env['OMP_NUM_THREADS'], '16')

    def test_custom_ar_graph_guard_all_profiles_and_force(self):
        for profile in ("qualification", "tuned"):
            for tp in ("1", "2", "4", "8"):
                for quant in ((), ("--int4",)):
                    with self.subTest(profile=profile, tp=tp, quant=quant):
                        cmd, env = self.command("--profile", profile, "--graphs", "--tp", tp, *quant,
                            env={"ALU_FORCE": "1", "ALU_FORCE_CUSTOM_AR": "1",
                                 "ALU_QR_SERIALIZED_GRAPH": "1", "ALU_DISABLE_CUSTOM_AR": "0"})
                        self.assertEqual(cmd.count("--disable-custom-all-reduce"), 1)
                        self.assertNotIn("--enable-custom-all-reduce", cmd)
                        self.assertNotIn("--enforce-eager", cmd)
                        self.assertEqual(env["ALU_QR_SERIALIZED_GRAPH"], "1")
                        self.assertEqual(env["ALU_FORCE_CUSTOM_AR"], "1")

    def test_custom_ar_eager_preserves_candidate_and_explicit_disables(self):
        for profile in ("qualification", "tuned"):
            cmd, _ = self.command("--profile", profile, "--no-graphs")
            self.assertIn("--enforce-eager", cmd)
            self.assertNotIn("--disable-custom-all-reduce", cmd)
            self.assertNotIn("--enable-custom-all-reduce", cmd)
            for var in ("ALU_DISABLE_CUSTOM_AR", "ALU_PLATFORM_COMPAT_ONLY", "VLLM_BATCH_INVARIANT"):
                for value in ("1", " YES ", "off"):
                    with self.subTest(profile=profile, var=var, value=value):
                        cmd, _ = self.command("--profile", profile, "--no-graphs",
                                              env={var: value, "ALU_FORCE_CUSTOM_AR": "1"})
                        self.assertEqual("--disable-custom-all-reduce" in cmd, value != "off")

    def test_remote_bind_requires_both_controls(self):
        keyfile = self.root / 'key'
        keyfile.write_text('x' * 40 + '\n')
        keyfile.chmod(0o600)
        for flags in ((), ('--allow-network',), ('--api-key-file', str(keyfile))):
            with self.assertRaisesRegex(ValueError, 'non-loopback'):
                self.command('--host', '0.0.0.0', *flags, env={'VLLM_API_KEY': 'inherited'})
        cmd, env = self.command('--host', '192.0.2.1', '--allow-network', '--api-key-file', str(keyfile))
        self.assertEqual(env['VLLM_API_KEY'], 'x' * 40)
        self.assertNotIn('x' * 40, cmd)
        self.assertEqual(env['VLLM_SERVER_DEV_MODE'], '0')

    def test_key_file_permission_symlink_and_content(self):
        keyfile = self.root / 'key'
        keyfile.write_text('x' * 40)
        keyfile.chmod(0o644)
        with self.assertRaises(ValueError):
            deploy.read_key(keyfile)
        keyfile.chmod(0o600)
        link = self.root / 'symlink'
        link.symlink_to(keyfile)
        with self.assertRaises(OSError):
            deploy.read_key(link)
        keyfile.write_text('short')
        with self.assertRaises(ValueError):
            deploy.read_key(keyfile)

    def test_download_requires_immutable_revision(self):
        for flags in ((), ('--allow-download',), ('--allow-download', '--revision', 'main')):
            with self.assertRaises(ValueError):
                deploy.serve_command(self.args('--model', 'Qwen/Qwen3.8-27B', *flags), {})
        env = {}
        cmd = deploy.serve_command(self.args('--model', 'Qwen/Qwen3.8-27B', '--allow-download',
                                             '--revision', 'a' * 40), env)
        self.assertEqual(cmd[cmd.index('--revision') + 1], 'a' * 40)
        self.assertNotIn('--trust-remote-code', cmd)
        self.assertEqual(env['HF_HUB_OFFLINE'], '0')
        with self.assertRaises(ValueError):
            deploy.serve_command(self.args('--model', 'Qwen/Qwen3.8-27B', '--allow-download',
                                           '--revision', 'a' * 40, '--trust-local-code'), {})

    def test_reviewed_local_code_only(self):
        cmd, env = self.command('--trust-local-code')
        self.assertIn('--trust-remote-code', cmd)
        self.assertEqual(env['HF_HUB_OFFLINE'], '1')

    def test_masks_never_broaden_inherited_scope(self):
        for env, requested in (({'ROCR_VISIBLE_DEVICES': '2,3'}, '0,1'),
                               ({'HIP_VISIBLE_DEVICES': '2,3'}, '2,3'),
                               ({}, '1,1'), ({}, '1'), ({}, '1,-1')):
            with self.assertRaises(ValueError):
                deploy.apply_gpu_mask(env, requested, 2)
        env = {'ROCR_VISIBLE_DEVICES': '2,3'}
        deploy.apply_gpu_mask(env, None, 2)
        self.assertEqual(env['ROCR_VISIBLE_DEVICES'], '2,3')
        deploy.apply_gpu_mask(env, '2,3', 2)

    def test_numeric_and_host_validation(self):
        for flag, value in (('--port', '65536'), ('--port', '0'), ('--tp', '0'),
                            ('--gmu', 'nan'), ('--gmu', '1.1'), ('--max-len', '-1'),
                            ('--host', 'example.org')):
            with self.assertRaises(ValueError):
                self.command(flag, value)

    def test_clean_env(self):
        env = deploy.clean_env({'LD_PRELOAD': '/tmp/inject', 'PIP_INDEX_URL': 'https://example.org',
                                'PYTHONPATH': '/tmp', 'VLLM_API_KEY': 'secret', 'GIT_CONFIG_COUNT': '1',
                                'ALU_FORCE': '1', 'HSA_OVERRIDE_GFX_VERSION': '10.3.0',
                                'ROCR_VISIBLE_DEVICES': '2,3'})
        for name in ('LD_PRELOAD', 'PIP_INDEX_URL', 'PYTHONPATH', 'VLLM_API_KEY', 'GIT_CONFIG_COUNT'):
            self.assertNotIn(name, env)
        self.assertEqual(env['ALU_FORCE'], '1')
        self.assertEqual(env['HSA_OVERRIDE_GFX_VERSION'], '10.3.0')
        self.assertEqual(env['ROCR_VISIBLE_DEVICES'], '2,3')

    def test_wheel_staging_integrity(self):
        wheel = self.root / 'fixture.whl'
        wheel.write_bytes(b'wheel fixture')
        target = self.root / 'stage'
        target.mkdir()
        sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
        copied = deploy.stage_wheel(wheel, sha, target)
        self.assertEqual(deploy.digest(copied), sha)
        wheel.write_bytes(b'changed')
        self.assertEqual(deploy.digest(copied), sha)
        with self.assertRaises(FileExistsError):
            deploy.stage_wheel(wheel, sha, target)
        target2 = self.root / 'stage2'
        target2.mkdir()
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            deploy.stage_wheel(wheel, sha, target2)
        with self.assertRaises(ValueError):
            deploy.stage_wheel(wheel, '', target2)

    def test_exact_host_version(self):
        for good in ('0.34.0', '0.34.0+rocm10.0'):
            self.assertIsNotNone(deploy.HOST_VERSION.fullmatch(good))
        for bad in ('0.34', '0.34.1', '0.34.0rc1', '0.340.0'):
            self.assertIsNone(deploy.HOST_VERSION.fullmatch(bad))

    def test_private_per_run_cache(self):
        root = self.root / 'caches'
        one, two = {}, {}
        a, b = deploy.private_cache(one, root), deploy.private_cache(two, root)
        self.assertNotEqual(a, b)
        self.assertEqual(a.stat().st_mode & 0o777, 0o700)
        for name in ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'VLLM_CACHE_ROOT'):
            self.assertTrue(Path(one[name]).is_relative_to(a))
        root.chmod(0o755)
        with self.assertRaises(ValueError):
            deploy.private_cache({}, root)

    def test_reused_cache_lock_and_configuration_key(self):
        cmd, env = self.command('--profile', 'tuned')
        root = self.root / 'caches'
        fds = []
        def capture_fd(fd, inheritable):
            fds.append(fd)
        with patch.object(deploy.os, 'set_inheritable', side_effect=capture_fd):
            try:
                first = deploy.private_cache(dict(env), root, cmd)
                with self.assertRaisesRegex(RuntimeError, 'cache in use'):
                    deploy.private_cache(dict(env), root, cmd)
                changed = deploy.private_cache(dict(env, ALU_DISABLE_ACT='1'), root, cmd)
                self.assertNotEqual(first, changed)
            finally:
                for fd in fds:
                    os.close(fd)

    def test_check_only_does_not_launch_or_install(self):
        args = self.args('--profile', 'tuned', '--check-only')
        with patch.object(deploy, 'check_target'), patch.object(deploy, 'sdk_env', return_value={}), \
                patch.object(deploy, 'verify_installed') as verify, patch.object(deploy.Path, 'is_file', return_value=True), \
                patch.object(deploy.os, 'access', return_value=True), patch.object(deploy.os, 'execve') as execute, \
                patch.object(deploy, 'private_cache') as cache, patch.object(deploy, 'pip') as pip:
            deploy.serve(args)
        verify.assert_called_once()
        execute.assert_not_called()
        cache.assert_not_called()
        pip.assert_not_called()

    def test_lock_only_exact_hashed_local_requirements(self):
        h = '--hash=sha256:' + 'a' * 64
        self.assertEqual(validate_lock(f'# example\ntorch==2.13.0+rocm10.0.0 {h}\n'),
                         f'torch==2.13.0+rocm10.0.0 {h}\n')
        for line in ('torch', f'torch>=2 {h}', f'torch==2.* {h}', 'torch==2',
                     f'torch@https://example.org/a.whl {h}', f'--extra-index-url=https://example.org {h}',
                     f'vllm==0.34.0 {h}', f'torch==2 {h}\nTorch==2 {h}', ''):
            with self.assertRaises(ValueError):
                validate_lock(line)

    def test_shell_launchers_syntax(self):
        names = ('ALU-v0.14.0a1-Install.sh', 'vLLM-0.34.0-Build.sh',
                 'vLLM-0.34.0-ALU-v0.14.0a1-Qwen3.8-27B-fp16-serve.sh',
                 'vLLM-0.34.0-ALU-v0.14.0a1-Qwen3.8-27B-INT4-serve.sh')
        for name in names:
            subprocess.run(['bash', '-n', str(ROOT / 'scripts' / name)], check=True)

    def test_shell_wrapper_preserves_quoted_model_path(self):
        venv = self.root / 'venv with spaces'
        (venv / 'bin').mkdir(parents=True)
        python = venv / 'bin/python'
        python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        python.chmod(0o700)
        script = ROOT / 'scripts/vLLM-0.34.0-ALU-v0.14.0a1-Qwen3.8-27B-fp16-serve.sh'
        env = {'PATH': os.defpath, 'VENV': str(venv), 'MODEL': str(self.model),
               'GU': '2,3', 'TP': '2'}
        args = subprocess.check_output(['bash', str(script), '--check-only'], env=env, text=True).splitlines()
        self.assertIn(str(self.model), args)
        self.assertIn('2,3', args)
        self.assertIn('tuned', args)
        self.assertIn('--language-model-only', args)
        self.assertIn('--skip-mm-profiling', args)
        self.assertEqual(args[-1], '--check-only')
        for kind in ('fp16', 'INT4'):
            script = ROOT / f'scripts/vLLM-0.34.0-ALU-v0.14.0a1-Qwen3.8-27B-{kind}-serve.sh'
            args = subprocess.check_output(['bash', str(script), '--profile', 'qualification', '--check-only'],
                                           env=env, text=True).splitlines()
            parsed = deploy.parser().parse_args(args[args.index('serve'):])
            command = deploy.serve_command(parsed, {})
            self.assertEqual(parsed.profile, 'qualification')
            self.assertEqual(parsed.int4, kind == 'INT4')
            self.assertEqual(command.count('--language-model-only'), 1)
            self.assertEqual(command.count('--skip-mm-profiling'), 1)
            self.assertIn('--enforce-eager', command)


if __name__ == '__main__':
    unittest.main()
