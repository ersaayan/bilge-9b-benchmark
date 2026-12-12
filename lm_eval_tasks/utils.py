"""lm-evaluation-harness yardımcıları: BİLGEM Türkçe benchmark veri setleri için.

Görevler:
  tr_arc_challenge     ARC-Challenge-TR, 0-shot, şık metinlerinin olasılığı (acc / acc_norm)
  tr_arc_challenge_mc  ARC-Challenge-TR, 0-shot, harfli şıklar (veri seti kartındaki prompt), cevap harfinin olasılığı
  tr_hellaswag         HellaSwag-TR, 0-shot (acc / acc_norm)
  tr_piqa              PIQA-TR, 0-shot, validation (acc / acc_norm)
  tr_gsm8k             GSM8K-TR, 5-shot (train'in ilk 5 örneği), greedy üretim, exact match
"""
import re


def _arc_docs(ds):
    def f(d):
        labels = d["choices translated"]["label"]
        return {
            "q": d["question translated"].strip(),
            "choices": d["choices translated"]["text"],
            "gold": labels.index(d["answerKey"]),
        }

    return ds.map(f)


def _arc_mc_docs(ds):
    # BILGEM-AI/ARC-Challenge-TR veri seti kartındaki örnek prompt
    def f(d):
        c = d["choices translated"]
        opts = "\n".join(f"{l}) {t}" for l, t in zip(c["label"], c["text"]))
        q = (
            d["question translated"].strip()
            + "\n"
            + opts
            + "\nYanıt olarak yalnızca doğru seçeneğin etiketini yazın."
        )
        return {"q": q, "labels": list(c["label"]), "gold": c["label"].index(d["answerKey"])}

    return ds.map(f)


def _hs_docs(ds):
    def f(d):
        ch = d["choices"]
        return {
            "q": d["question"].strip(),
            "endings": [c["text"].strip() for c in ch],
            "gold": [c["label"] for c in ch].index(d["answer"]),
        }

    return ds.map(f)


def _gsm_docs(ds):
    def f(d):
        return {
            "question_tr": d["question translated"].strip(),
            "answer_tr": d["answer translated"].strip(),
        }

    return ds.map(f)


_NUM = re.compile(r"-?\d[\d.,]*")


def _norm(s):
    s = s.strip().rstrip(".").replace("$", "").replace(" ", "")
    # Binlik ayırıcılar: 1.000 / 1,000 -> 1000 ; ondalık virgül -> nokta
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", s):
        s = re.sub(r"[.,]", "", s)
    s = s.replace(",", ".")
    try:
        x = float(s)
        return str(int(x)) if x == int(x) else str(x)
    except Exception:
        return s


def gsm_results(doc, results):
    """strict: '#### N' kalıbındaki sayı; flex: üretimdeki son sayı."""
    gen = results[0]
    gold = _norm(str(doc["gold_answer"]))
    m = re.search(r"####\s*(-?[\d.,]+)", gen)
    strict = _norm(m.group(1)) if m else None
    nums = _NUM.findall(gen)
    flex = _norm(nums[-1]) if nums else None
    return {
        "exact_match_strict": float(strict == gold),
        "exact_match_flex": float(flex == gold),
    }
