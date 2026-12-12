import json, sys
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest
from sacrebleu.utils import print_results_table
b=json.load(open('bilge_27b_full.json')); d=json.load(open('deepl_full.json')); s=json.load(open('sources.json'))
OUT={'method':'sacrebleu 2.6.0 paired bootstrap resampling, 1000 samples, seed 12345; baseline=DeepL','splits':{}}
for k in s:
    ref=[s[k]['ref']]
    hb=b['splits'][k].get('hyp') or b['splits'][k].get('hyps')
    dd=d['splits'][k]; hd=dd.get('hyp') or dd.get('hyps') or dd.get('translations')
    tok = '13a'
    metrics={'BLEU':BLEU(references=ref), 'chrF2++':CHRF(word_order=2, references=ref)}
    named=[('DeepL',hd),('Bilge-27B-8bit',hb)]
    pt=PairedTest(named, metrics, references=None, test_type='bs', n_samples=1000)
    sigs,scores=pt()
    print('=====',k)
    for m in metrics:
        for name,r in zip(scores['System'],scores[m]):
            print(f"  {m:8s} {name:16s} {r.score:6.2f} ±{(r.ci or 0):.2f} p={r.p_value}")
            OUT['splits'].setdefault(k,{}).setdefault(m,{})[name]={'score':round(float(r.score),2),'ci95':round(float(r.ci or 0),2),'p_value':(None if r.p_value is None else round(float(r.p_value),4))}

json.dump(OUT,open('significance_bootstrap.json','w'),indent=2,ensure_ascii=False)
