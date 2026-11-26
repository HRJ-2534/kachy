import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
pytest.importorskip('torch')
t = pytest.importorskip('transformers')
from experiments.longbench_kv import prompt_tokens, run


class Tokenizer:
    def encode(self, text, **kwargs):
        return [3 + ord(c) % 100 for c in text]
    def decode(self, tokens):
        return str(tokens)


def test_question_preserved_and_context_truncated():
    tokenizer=Tokenizer()
    row={'context':'abcde'*100,'input':'What?'}
    tokens,meta=prompt_tokens(tokenizer,row,100)
    assert len(tokens)==100
    suffix=tokenizer.encode('\nQuestion: What?\nAnswer:')
    assert tokens[-len(suffix):]==suffix
    assert meta['truncated']
    with pytest.raises(ValueError):
        prompt_tokens(tokenizer,row,2)


def test_bundled_data_provenance():
    path=Path(__file__).resolve().parents[2]/'data/longbench'
    raw=(path/'qasper_first8.jsonl').read_bytes()
    manifest=json.loads((path/'manifest.json').read_text())
    assert hashlib.sha256(raw).hexdigest()==manifest['subset_sha256']
    assert [json.loads(x)['_id'] for x in raw.decode().splitlines()]==manifest['ids']


def test_multistep_real_text_pipeline(tmp_path,monkeypatch):
    model=t.Qwen2ForCausalLM(t.Qwen2Config(vocab_size=128,hidden_size=32,
        intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
        num_key_value_heads=2,max_position_embeddings=512))
    directory=tmp_path/'model'
    model.save_pretrained(directory)
    monkeypatch.setattr(t.AutoTokenizer,'from_pretrained',lambda *a,**k:Tokenizer())
    data=tmp_path/'input.jsonl'
    data.write_text(json.dumps(dict(_id='fixture',context='actual text '*100,input='Why?'))+'\n')
    out=tmp_path/'report.json'
    run(SimpleNamespace(model=str(directory),device='cpu',data=data,samples=1,
        input_limits=[96,144],new_tokens=4,pool_blocks=7,block_size=16,output=out))
    r=json.loads(out.read_text())
    assert r['complete']
    assert r['summary']['no_swap']['failures']==1
    assert r['summary']['swap']['failures']==0
    assert all(x['tokens_match'] for x in r['rows'] if x['status']=='ok')
    assert all(len(x['generated_tokens'])==4 for x in r['rows'] if x['status']=='ok')
