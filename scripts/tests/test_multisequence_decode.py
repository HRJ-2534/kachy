from types import SimpleNamespace
import pytest
torch=pytest.importorskip('torch')
t=pytest.importorskip('transformers')
from experiments.multisequence_decode import build_references,cohort


class Tokenizer:
    def encode(self,text,**kwargs):
        return [3+ord(c)%100 for c in text]


def test_live_cohort_cow_rounds_and_pressure():
    torch.set_num_threads(1)
    torch.manual_seed(12)
    config=t.Qwen2Config(vocab_size=128,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512)
    model=t.Qwen2ForCausalLM(config).eval()
    prefix,refs=build_references(model,Tokenizer(),'research article '*40,63,4,4,'cpu')
    results={mode:cohort(model,config,prefix,refs,blocks=26,block_size=16,
        device='cpu',dtype=torch.float32,mode=mode,steps=4)
        for mode in ('independent','shared','shared_swap')}
    assert results['independent']['completed']<4
    for mode in ('shared','shared_swap'):
        r=results[mode]
        assert r['all_completed']
        assert r['live_per_round']==[4]*4
        assert len(r['schedule_trace'])==12
        assert [x['request'] for x in r['schedule_trace'][:4]]==[0,1,2,3]
        assert all(x['tokens_match'] and len(x['tokens'])==4 for x in r['records'])
        assert r['cow_copies']==3
    pressure=cohort(model,config,prefix,refs,blocks=9,block_size=16,
        device='cpu',dtype=torch.float32,mode='shared_swap',steps=4)
    assert pressure['completed']==4
    assert pressure['swap_ins']>0


def test_decode_exhaustion_is_not_counted_as_completion():
    torch.manual_seed(13)
    config=t.Qwen2Config(vocab_size=128,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512)
    model=t.Qwen2ForCausalLM(config).eval()
    prefix,refs=build_references(model,Tokenizer(),'research '*40,63,1,20,'cpu')
    blocks=(refs[0]['prompt_length']+15)//16
    result=cohort(model,config,prefix,refs,blocks=blocks,block_size=16,
        device='cpu',dtype=torch.float32,mode='independent',steps=20)
    assert result['completed']==0
    assert result['records'][0]['status']=='decode_pool_exhausted'
    assert len(result['records'][0]['tokens'])<20
