"""CPU-only argument-routing tests using explicit native/vLLM mocks, not GPU math."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'package'))
FAKE=ModuleType('alu_attn._C')
FAKE.DECODE_ABI_VERSION=3
FAKE.calls=[]
def fake_dec(*args,**kwargs):
    FAKE.calls.append((args,kwargs))
    q=args[0]
    out=kwargs.get('output')
    if out is None:
        out=torch.zeros_like(q)
    else:
        out.zero_()
    return out, torch.zeros(q.shape[:-1],dtype=torch.float32)
FAKE.dec=fake_dec
sys.modules['alu_attn._C']=FAKE
import alu_attn
from alu_attn import paged_attention, flash_attn_with_kvcache


class Routing(unittest.TestCase):
    def setUp(self):
        FAKE.calls.clear()
        self.q=torch.randn(128,6,64)
        self.cache=torch.zeros(64,1,1024,128).transpose(1,2)
        self.bt=torch.arange(64,dtype=torch.int32).view(64,1)
        self.seq=torch.full((64,),20,dtype=torch.int32)
        self.cu=torch.arange(0,129,2,dtype=torch.int32)

    def test_packed_64_requests_one_native_call_no_readback(self):
        with patch.object(torch.Tensor,'cpu',side_effect=AssertionError('CPU readback')):
            paged_attention(self.q,self.cache,self.cache,self.bt,self.seq,self.cu,v_off=64)
        self.assertEqual(len(FAKE.calls),1)
        a,k=FAKE.calls[0]
        self.assertIs(a[1],self.cache)
        self.assertIs(a[3],self.bt)
        self.assertIs(k['query_start_loc'],self.cu)
        self.assertTrue(k['causal'])
        self.assertEqual(a[20],64)

    def test_public_compatibility_packed_path_and_causal_false(self):
        k=self.cache[...,:64];v=self.cache[...,64:]
        with patch.object(torch.Tensor,'cpu',side_effect=AssertionError('CPU readback')):
            out,lse=flash_attn_with_kvcache(self.q,k,v,block_table=self.bt,
                cache_seqlens=self.seq,cu_seqlens_q=self.cu,causal=False,
                window_size=(7,2),return_softmax_lse=True)
        a,kw=FAKE.calls[-1]
        self.assertEqual(tuple(out.shape),(128,6,64))
        self.assertEqual(tuple(lse.shape),(6,128))
        self.assertIs(a[1],k)
        self.assertFalse(kw['causal'])
        self.assertEqual(kw['window_right'],2)
        self.assertEqual(a[11],8)
        self.assertEqual(len(FAKE.calls),1)

    def test_abi_mismatch_fails_before_call(self):
        with patch.object(FAKE,'DECODE_ABI_VERSION',2):
            with self.assertRaisesRegex(RuntimeError,'rebuild'):
                paged_attention(self.q,self.cache,self.cache,self.bt,self.seq,self.cu,v_off=64)
        self.assertFalse(FAKE.calls)

    def test_independent_append_offsets_rejected(self):
        with self.assertRaises(NotImplementedError):
            flash_attn_with_kvcache(self.q,self.cache[...,:64],self.cache[...,64:],
                cu_seqlens_q=self.cu,cu_seqlens_k_new=self.cu.clone(),cache_seqlens=self.seq,
                block_table=self.bt)


class FakeTriton:
    def forward(self,*args,**kwargs):
        self.fallbacks+=1
        return args[6]
    def do_kv_cache_update(self,*args):
        raise AssertionError('cache update must not be duplicated in forward')


class FakeBackend:
    forward_includes_kv_cache_update=False
    @staticmethod
    def get_builder_cls():
        return object


def load_adapter():
    modules={}
    for name in ('vllm','vllm.v1','vllm.v1.attention','vllm.v1.attention.backend',
                 'vllm.v1.attention.backends','vllm.v1.attention.backends.triton_attn'):
        modules[name]=ModuleType(name)
    modules['vllm.v1.attention.backend'].AttentionType=SimpleNamespace(DECODER='decoder')
    triton=modules['vllm.v1.attention.backends.triton_attn']
    triton.TritonAttentionBackend=FakeBackend
    triton.TritonAttentionImpl=FakeTriton
    spec=importlib.util.spec_from_file_location('alu_test_adapter',ROOT/'integrations/vllm/alu_attn.py')
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,modules):
        spec.loader.exec_module(module)
    return module


class AdapterRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter=load_adapter()

    def case(self,tp=4):
        from alu_attn.concurrency import local_head_geometry
        hq,hk=local_head_geometry(24,4,tp)
        impl=object.__new__(self.adapter.AluAttentionImpl)
        attrs=dict(_alu_disabled=False,_alu_strict_decode=True,_alu_max_query_len=16,
                   attn_type='decoder',kv_cache_dtype='auto',_is_per_token_head_quant=False,
                   alibi_slopes=None,sinks=None,use_alibi_sqrt=False,chunk_lookback=-1,
                   head_size=64,num_heads=hq,num_kv_heads=hk,scale=0.125,sliding_window=(-1,-1),
                   logits_soft_cap=0.0,fallbacks=0)
        for k,v in attrs.items():
            setattr(impl,k,v)
        meta=SimpleNamespace(use_cascade=False,causal=True,max_query_len=2,
              query_start_loc=torch.arange(0,129,2,dtype=torch.int32),
              block_table=torch.arange(64,dtype=torch.int32).view(64,1),
              seq_lens=torch.full((64,),20,dtype=torch.int32))
        q=torch.randn(128,hq,64)
        cache=torch.zeros(64,hk,16,128)
        out=torch.empty(128,hq*64)
        return impl,meta,q,cache,out

    def test_tp_geometries_batched_readonly_hnd_cache(self):
        for tp in (1,2,4,8):
            FAKE.calls.clear()
            impl,m,q,c,o=self.case(tp)
            actual=impl.forward(SimpleNamespace(),q,None,None,c,m,o)
            self.assertIs(actual,o)
            self.assertEqual(impl.fallbacks,0)
            self.assertEqual(len(FAKE.calls),1)
            a,kw=FAKE.calls[-1]
            self.assertIs(a[0],q)
            self.assertEqual(a[1].data_ptr(),c.data_ptr())
            self.assertEqual(a[1].stride(),c.transpose(1,2).stride())
            self.assertIsNone(a[5])
            self.assertIsNone(a[6])
            self.assertIs(kw['query_start_loc'],m.query_start_loc)
            self.assertEqual(kw['v_off'],64)

    def test_strict_decode_does_not_silently_fallback(self):
        impl,m,q,c,o=self.case()
        impl.kv_cache_dtype='fp8'
        with self.assertRaisesRegex(RuntimeError,'quantized KV'):
            impl.forward(SimpleNamespace(),q,None,None,c,m,o)

    def test_large_prefill_falls_back_intentionally(self):
        impl,m,q,c,o=self.case()
        m.max_query_len=100
        self.assertIs(impl.forward(SimpleNamespace(),q,None,None,c,m,o),o)
        self.assertEqual(impl.fallbacks,1)

    def test_per_request_causal_flags_fallback_without_readback(self):
        impl,m,q,c,o=self.case()
        m.causal=torch.ones(64,dtype=torch.bool)
        impl._alu_strict_decode=False
        with patch.object(torch.Tensor,'item',side_effect=AssertionError('scalar readback')):
            impl.forward(SimpleNamespace(),q,None,None,c,m,o)
        self.assertEqual(impl.fallbacks,1)

    def test_backend_identity_and_honest_batch_invariance(self):
        cls=self.adapter.AluAttentionBackend
        self.assertEqual(cls.get_name(),'ALU')
        self.assertFalse(cls.supports_batch_invariance())
        self.assertFalse(cls.forward_includes_kv_cache_update)
        self.assertIs(cls.get_builder_cls(),object)


class Installer(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.directory=self.root/'vllm/v1/attention/backends'
        self.directory.mkdir(parents=True)
        self.registry=self.directory/'registry.py'
        self.registry.write_text('class AttentionBackendEnum:\n'
            '    TRITON_ATTN = "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"\n')
        (self.directory/'triton_attn.py').write_text('class TritonAttentionImpl:\n'
            '    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, '
            'output_scale=None, output_block_scale=None): pass\n'
            '    def do_kv_cache_update(self): pass\n')

    def tearDown(self):
        self.tmp.cleanup()

    def run_installer(self,*extra):
        return subprocess.run([sys.executable,str(ROOT/'tools/install_vllm_backend.py'),
            '--vllm-root',str(self.root),*extra],capture_output=True,text=True)

    def test_check_only_no_mutation(self):
        before=self.registry.read_bytes()
        result=self.run_installer('--check-only')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(before,self.registry.read_bytes())
        self.assertFalse((self.directory/'alu_attn.py').exists())

    def test_install_and_repeat_no_duplicate_registry(self):
        for _ in range(2):
            result=self.run_installer()
            self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(self.registry.read_text().count('    ALU = '),1)
        self.assertTrue(list(self.directory.glob('registry.py.before-alu-*')))

    def test_conflict_refuses_to_overwrite(self):
        self.registry.write_text(self.registry.read_text()+'    ALU = "another.backend"\n')
        before=self.registry.read_bytes()
        result=self.run_installer()
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(before,self.registry.read_bytes())

    def test_contract_mismatch_refuses_write(self):
        (self.directory/'triton_attn.py').write_text('class TritonAttentionImpl: pass\n')
        result=self.run_installer()
        self.assertNotEqual(result.returncode,0)
        self.assertFalse((self.directory/'alu_attn.py').exists())


if __name__=='__main__':
    unittest.main(verbosity=2)
