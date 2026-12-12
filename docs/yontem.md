# Yöntem

## Ortam

| | |
|---|---|
| Platform | Google Colab Pro |
| GPU | NVIDIA L4, 23,7 GB (ön deneme: Tesla T4, 15,6 GB) |
| CPU / RAM | 12 vCPU / 56,9 GB |
| Yazılım | Python 3.13, torch 2.14.1+cu130, transformers 5.24.1, lm-eval 0.4.13 |
| llama.cpp | `e43fe3b` (2026-12-11) + [`patches/patch_bilge.py`](../patches/patch_bilge.py), `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=native` |
| Model | `BILGEM-AI/Bilge-9B-base`, BF16, 9,03B parametre, Qwen3ForCausalLM mimarisi |

## Hız ölçümleri

Kod: [`notebooks/01_hiz_benchmark.ipynb`](../notebooks/01_hiz_benchmark.ipynb)

| Kısaltma | Tanım |
|---|---|
| **pp** | Prompt işleme: N token'lık prompt'un tek ileri geçişte işlenme hızı (tok/sn) |
| **TTFT** | İlk token'a kadar geçen süre: N token'lık prompt'un ön doldurma süresi |
| **tg** | Tek kullanıcının token üretim hızı (tok/sn) |
| **tg @ derinlik** | KV cache'te D token varken üretim hızı |
| **tp** | Batch throughput: B istek aynı anda çalışırken toplam üretilen token/sn |

- **transformers:** Girdiler rastgele token id'leri. Böylece ölçüm içerikten bağımsız ve tekrarlanabilir oluyor. Her ölçümden önce ısınma yapıldı.
  - pp: 3 tekrarın en hızlısı, `logits_to_keep=1`.
  - tg: 129 token üretim süresinden 1 token üretim süresi çıkarılarak hesaplandı, böylece ön doldurma süresi ayıklandı.
  - `attn_implementation="sdpa"`.
- **llama-bench:** `-ngl 99 -r 3 -o json`; `-p 512,2048 -n 128 -fa off,on` ve `-p 512 -n 128 -fa on -d 0,4096,16384`.
- **llama-batched-bench:** `-ngl 99 -fa on -c 16384 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8,16,32`.
- Ölçüm sırasında arka planda başka bir iş çalışmıyordu; llama.cpp derlemesi ölçümlerden önce bitti.

## Doğruluk ölçümleri

Kod: [`notebooks/02_dogruluk_benchmark.ipynb`](../notebooks/02_dogruluk_benchmark.ipynb) · Görevler: [`lm_eval_tasks/`](../lm_eval_tasks)

```bash
lm_eval --model hf \
  --model_args pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True \
  --include_path lm_eval_tasks \
  --tasks tr_arc_challenge,tr_arc_challenge_mc,tr_hellaswag,tr_piqa,tr_gsm8k \
  --batch_size 16 --device cuda:0 --output_path evals --log_samples
```

| Görev | Veri seti (sabitlenmiş revizyon) | Bölüm | Shot | Prompt | Metrik |
|---|---|---|---:|---|---|
| `tr_arc_challenge` | `BILGEM-AI/ARC-Challenge-TR@c861177` | test (1.172) | 0 | `Soru: {soru}\nCevap:` → şık metni | acc, acc_norm |
| `tr_arc_challenge_mc` | aynı | test | 0 | Soru + `A) …` şıklar + "Yanıt olarak yalnızca doğru seçeneğin etiketini yazın.\nYanıt:" → harf | acc |
| `tr_hellaswag` | `BILGEM-AI/Hellaswag-TR@55e4ac2` | validation (1.554) | 0 | Pasaj → devamı | acc, acc_norm |
| `tr_piqa` | `BILGEM-AI/PIQA-TR@2f8e3fe` | validation (1.838) | 0 | `Soru: {amaç}\nCevap:` → çözüm | acc, acc_norm |
| `tr_gsm8k` | `BILGEM-AI/GSM8K-TR@5d316a3` | test (1.319) | 5 (train'in ilk 5 örneği) | `Soru: …\nCevap:` + çözüm + `#### N` | exact match (strict: `####` sonrası, flex: son sayı) |

- **GSM8K üretim ayarları:** greedy (`do_sample=false`), `repetition_penalty=1.0`, en fazla 384 token, `Soru:` görülünce durur.
- **Sayı normalizasyonu:** Binlik ayırıcılar (1.000 / 1,000) temizlenir, ondalık virgül noktaya çevrilir, tam sayıya indirgenir.
- **Neden bu ayarlar:** Model kartı ölçüm yöntemini yazmadığı için lm-eval'in yaygın varsayılanlarına yakın bir kurulum seçtik. ARC için veri seti kartındaki prompt'u da ayrıca ölçtük.

## Sınırlar

- Her ölçüm tek koşu. Doğruluk için lm-eval'in standart hatası verildi, hız için `llama-bench`'in 3 tekrarı.
- Ham Colab çıktıları runtime'la birlikte silindi. [`results/`](../results) altındaki değerler koşu çıktılarından aktarıldı.
- İngilizce, kod, uzun bağlam kalitesi ve nicemlenmiş sürümlerin doğruluğu ölçülmedi.
- Hız sonuçları L4'e özgü. A100 ya da H100'de değerler belirgin biçimde daha yüksek olur.
