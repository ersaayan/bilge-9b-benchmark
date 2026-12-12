import json
import os
import time
import requests
import sacrebleu

DEEPL_KEY = os.environ["DEEPL_API_KEY"]
ENDPOINT = "https://api-free.deepl.com/v2"
HEADERS = {"Authorization": f"DeepL-Auth-Key {DEEPL_KEY}"}

MT_DIR = os.environ.get("MT_DIR", "results/mt_eval")
SOURCES_PATH = os.path.join(MT_DIR, "sources.json")
OUT_FULL = os.path.join(MT_DIR, "deepl_full.json")
OUT_SCORES = os.path.join(MT_DIR, "deepl_full_scores.json")


def get_usage():
    r = requests.get(f"{ENDPOINT}/usage", headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()


def translate_batch(texts, src_lang, tgt_lang):
    delay = 2
    for attempt in range(6):
        r = requests.post(
            f"{ENDPOINT}/translate",
            headers=HEADERS,
            json={"text": texts, "source_lang": src_lang, "target_lang": tgt_lang},
            timeout=60,
        )
        if r.status_code == 200:
            return [t["text"] for t in r.json()["translations"]]
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(delay)
            delay *= 2
            continue
        raise RuntimeError(f"DeepL HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"Failed batch after retries: {r.status_code} {r.text[:200]}")


def main():
    usage_before = get_usage()
    print("DeepL usage before:", usage_before, flush=True)

    with open(SOURCES_PATH, "r", encoding="utf-8") as f:
        sources = json.load(f)

    plan = [
        ("flores_en-tr", "EN", "TR"),
        ("flores_tr-en", "TR", "EN-US"),
        ("wmt24pp_en-tr", "EN", "TR"),
    ]

    if os.path.exists(OUT_FULL):
        with open(OUT_FULL, "r", encoding="utf-8") as f:
            result = json.load(f)
    else:
        result = {
            "deepl_endpoint": "api-free.deepl.com",
            "usage_before": usage_before,
            "usage_after": None,
            "splits": {},
        }

    for split_name, src_lang, tgt_lang in plan:
        s_data = sources[split_name]
        src_list = s_data["src"]
        ref_list = s_data["ref"]
        if split_name not in result["splits"]:
            entry = {
                "src": src_list,
                "ref": ref_list,
                "hyp": [],
                "char_count": sum(len(x) for x in src_list),
                "source_lang": src_lang,
                "target_lang": tgt_lang,
            }
            if "ids" in s_data:
                entry["ids"] = s_data["ids"]
            result["splits"][split_name] = entry
        else:
            entry = result["splits"][split_name]

        start_idx = len(entry["hyp"])
        for start in range(start_idx, len(src_list), 40):
            batch = src_list[start : start + 40]
            hyps = translate_batch(batch, src_lang, tgt_lang)
            entry["hyp"].extend(hyps)
            with open(OUT_FULL, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"[{split_name}] {len(entry['hyp'])}/{len(src_list)} done", flush=True)
            time.sleep(0.3)

    usage_after = get_usage()
    result["usage_after"] = usage_after
    with open(OUT_FULL, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    scores = {
        "usage_before": usage_before,
        "usage_after": usage_after,
        "splits": {},
    }
    for split_name, entry in result["splits"].items():
        hyps = entry["hyp"]
        refs = entry["ref"]
        assert len(hyps) == len(entry["src"]) == len(refs), f"Length mismatch in {split_name}"
        assert all(isinstance(h, str) and len(h.strip()) > 0 for h in hyps), f"Empty hyp in {split_name}"
        bleu = sacrebleu.corpus_bleu(hyps, [refs])
        chrfpp = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)
        scores["splits"][split_name] = {
            "n_sentences": len(hyps),
            "char_count": entry["char_count"],
            "bleu": round(bleu.score, 2),
            "chrfpp": round(chrfpp.score, 2),
        }

    with open(OUT_SCORES, "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)

    print("=== DeepL Full 3,022 Scores ===")
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
