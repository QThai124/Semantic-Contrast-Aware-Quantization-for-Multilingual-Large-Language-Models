"""The tokenizer of the new model, and the two frozen ones of the earlier packages, which only check the prompt writer."""
from pathlib import Path
from common import sha,load
from design import C,weights

def find_tokenizer(f):
    want=C['tokenizers'][f];good=lambda p:all((p/k).is_file() and sha(p/k)==want[k] for k in ('tokenizer.json','tokenizer_config.json'))
    for p in [weights()] if f=='llama' else [r/'work/cache'/want['snapshot'] for r in sorted(Path.home().glob('NLP-Quantization-*'))]:
        if good(p):return p
    raise ValueError(f'No {f} tokenizer with the frozen hashes')

def open_tokenizer(f,path=None):
    from transformers import AutoTokenizer,PreTrainedTokenizerFast
    path=Path(path or find_tokenizer(f))
    if f!='mistral':return AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    cfg=load(path/'tokenizer_config.json')
    return PreTrainedTokenizerFast(tokenizer_file=str(path/'tokenizer.json'),**{k:cfg[k] for k in ('bos_token','eos_token','unk_token','chat_template')})
