"""The two frozen tokenizers, built as in V3-V6. The tool asks for one, although it gets token numbers from us."""
from pathlib import Path
from common import sha,load
from design import C

def find_tokenizer(f):
    want=C['tokenizers'][f]
    for root in sorted(Path.home().glob('NLP-Quantization-*')):
        p=root/'work/cache'/want['snapshot']
        if all((p/k).is_file() and sha(p/k)==want[k] for k in ('tokenizer.json','tokenizer_config.json')):return p
    raise ValueError(f'No {f} tokenizer with the frozen hashes under ~/NLP-Quantization-*/work/cache')

def open_tokenizer(f,path=None):
    from transformers import AutoTokenizer,PreTrainedTokenizerFast
    path=Path(path or find_tokenizer(f))
    if f=='qwen':return AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    cfg=load(path/'tokenizer_config.json')
    return PreTrainedTokenizerFast(tokenizer_file=str(path/'tokenizer.json'),**{k:cfg[k] for k in ('bos_token','eos_token','unk_token','chat_template')})
