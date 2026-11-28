"""Reproduction of the offline Colab NLLB translation workflow; not imported by Flask."""
import hashlib
import pandas as pd
from src.common import DATA, context, dump


def run():
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    df, _, out = context(False)
    name = 'facebook/nllb-200-distilled-600M'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(name, src_lang='hin_Deva')
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()
    path = DATA / 'translations.csv'
    rows = []
    batch_size = 16 if device == 'cuda' else 4
    for lang, source in [('hi', 'hin_Deva'), ('bn', 'ben_Beng')]:
        tokenizer.src_lang = source
        subset = df[df.language == lang]
        for start in range(0, len(subset), batch_size):
            batch = subset.iloc[start:start+batch_size]
            inputs = tokenizer(batch.text.tolist(), padding=True, truncation=True,
                               max_length=512, return_tensors='pt').to(device)
            with torch.inference_mode():
                outputs = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids('eng_Latn'), max_new_tokens=128)
            for (idx, row), text in zip(batch.iterrows(), tokenizer.batch_decode(outputs, skip_special_tokens=True)):
                text = text.strip()
                rows.append({'row_id':idx, 'text_sha256':hashlib.sha256(row.text.encode()).hexdigest(), 'translation':text, 'status':'ok' if text else 'failed'})
            print(f'Translated {len(rows)}/{len(df)}', flush=True)
            pd.DataFrame(rows).sort_values('row_id').to_csv(path.with_suffix('.partial.csv'), index=False)
    assert len(rows) == len(df)
    path.with_suffix('.partial.csv').replace(path)
    dump(out/'translation_summary.json', {'total':len(rows), 'failures':sum(r['status']=='failed' for r in rows), 'backend':name})

if __name__ == '__main__':
    run()
