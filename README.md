# Bilge-9B-base: bağımsız hız ve doğruluk değerlendirmesi

![Bilge-9B-base sonuç özeti: doğruluk, hız ve repetition_penalty tuzağı](assets/bilge-9b-sonuclar.png)

TÜBİTAK BİLGEM'in Türkçe odaklı temel modeli [**Bilge-9B-base**](https://huggingface.co/BILGEM-AI/Bilge-9B-base) için bağımsız bir değerlendirme. Modeli saf **BF16** hâliyle ve GGUF nicemlemeleriyle (Q8_0 → Q4_K_M) tek bir **NVIDIA L4** üzerinde ölçtük. Model kartındaki dört Türkçe benchmark'ı (ARC Challenge TR, GSM8K TR, HellaSwag TR, PIQA TR) yeniden ürettik.

Repoda her şey tekrarlanabilir hâlde: Colab notebook'ları, sürüme sabitlenmiş lm-eval görevleri, llama.cpp yaması, ham sonuçlar ve bir [SWOT analizi](docs/swot.md).

> Bu çalışma bağımsızdır; TÜBİTAK BİLGEM ile bir bağı yoktur ve TÜBİTAK BİLGEM tarafından onaylanmış ya da doğrulanmış değildir. Model ve veri setleri kendi lisanslarına tabidir.
>
> **Built with Bilge — https://bilge.gov.tr/license** · Bu çalışmadaki ölçümler, TÜBİTAK BİLGEM'in geliştirdiği Bilge-9B-base modeli üzerinde yapılmıştır.

## Kısaca

| | Sonuç |
|---|---|
| **Model kartı doğrulanıyor mu?** | GSM8K, HellaSwag ve PIQA'da **evet**: farklar 1–1,5 puan, hata payı içinde |
| **ARC Challenge TR** | Skor formata çok bağlı: şık metniyle **44,6**, harfli şıklarla **73,7**, kartta 54,35 (yöntem yazılmamış) |
| **Güçlü yanı** | Türkçe sağduyu: HellaSwag ve PIQA'da karttaki bütün 8–9B rakiplerin önünde |
| **Zayıf yanı** | Matematik orta seviyede (%52,6); base model olduğu için talimat takip etmiyor |
| **Hız (L4, tek kullanıcı)** | BF16 15 tok/sn · **Q8_0 27 tok/sn** · Q4_K_M 45 tok/sn |
| **Hız (L4, 32 eşzamanlı)** | BF16 371 · **Q8_0 607** · Q4_K_M 826 tok/sn toplam |
| **Kritik tuzak** | `generation_config` içindeki `repetition_penalty=1.1` GSM8K'yı **0'a** düşürüyor; 1.0 ile 52,6 |
| **llama.cpp** | Kutudan çıktığı gibi desteklenmiyor; [yama](patches/) ile GGUF dönüşümü ve tokenizer birebir çalışıyor |

## Yeni: bağımsız Türkçe benchmark'lar ve DeepL karşılaştırması

![Bilge-9B-base bağımsız Türkçe testler ve Bilge-gemma3-27b-translate ile DeepL karşılaştırması](assets/bilge-bolum2-sonuclar.png)

**Bilge-9B-base, model kartında olmayan benchmark'larda** (A100, BF16, 0-shot; ayrıntılar [docs/bagimsiz_benchmarklar.md](docs/bagimsiz_benchmarklar.md)):

| Benchmark | Skor | Şans |
|---|---:|---:|
| Belebele TR (okuduğunu anlama) | **70,7** | 25 |
| XCOPA TR (nedensellik) | **70,0** | 50 |
| News Cat (haber sınıflandırma) | **82,4** | – |
| Global PIQA TR | **80,0** | 50 |
| Global-MMLU TR (14.042 soru) | 50,7 | 25 |
| INCLUDE TR (yerel sınav soruları) | 53,6 | 25 |
| TurkishMMLU (9 ders) | 35,4 | 20 |
| Türkçe atasözleri / bilmeceler (üretim) | 31,1 / 29,6 | – |

Okuduğunu anlama, sağduyu ve sınıflandırmada güçlü. Okul sınavı tarzı bilgi sorularında, özellikle matematik ve fende zayıf.

**Bilge-gemma3-27b-translate ve DeepL** (3.022 cümle; ayrıntılar [docs/ceviri_deepl.md](docs/ceviri_deepl.md)):

| Test seti | BLEU (Bilge / DeepL) | COMET-22 (Bilge / DeepL) |
|---|---:|---:|
| FLORES+ en→tr | **27,2** / 24,5 | 0,908 / **0,916** |
| FLORES+ tr→en | **40,7** / 36,8 | **0,902** / 0,901 |
| WMT24++ en→tr | **28,8** / 26,0 | 0,858 / **0,876** |

BLEU'da Bilge üç sette de anlamlı biçimde önde (bootstrap p=0,001). İnsan yargısıyla daha iyi örtüşen COMET-22'de ise İngilizceden Türkçeye DeepL önde, Türkçeden İngilizceye başa baş. Bilge 8 bit nicemlemeyle çalıştırıldı.

## Doğruluk

| Benchmark | Model kartı | Bu çalışma | Ayar |
|---|---:|---:|---|
| ARC Challenge TR | 54,35 | 44,62 / **73,72** | 0-shot · şık metni (acc_norm) / harfli (acc) |
| GSM8K TR | 51,48 | **52,62** | 5-shot · greedy · flex exact match |
| HellaSwag TR | 58,40 | **59,33** | 0-shot · acc (acc_norm 66,67) |
| PIQA TR | 72,91 | **72,03** | 0-shot · acc_norm |

BF16, `lm-evaluation-harness` 0.4.13, BİLGEM'in kendi Türkçe veri setleri. Ayrıntılar [docs/sonuclar.md](docs/sonuclar.md) ve [docs/yontem.md](docs/yontem.md) dosyalarında.

<details>
<summary>Model kartındaki rakiplerle karşılaştırma (kartın rakamları)</summary>

| Model | Ort. | ARC TR | GSM8K TR | HellaSwag TR | PIQA TR |
|---|---:|---:|---:|---:|---:|
| **Bilge-9B-Base** | **59,29** | 54,35 | 51,48 | **58,40** | **72,91** |
| gemma-2-9b | 58,91 | **57,00** | 51,02 | 58,04 | 69,59 |
| Qwen3-8B-Base | 58,45 | 52,90 | **66,34** | 50,51 | 64,04 |
| glm-4-9b-hf | 56,63 | 49,57 | 56,56 | 54,27 | 66,10 |

</details>

## Hız (NVIDIA L4, 24 GB)

| Sürüm | Boyut | pp512 | tg128 | tg128 @16K bağlam | 32 eşzamanlı (toplam) |
|---|---:|---:|---:|---:|---:|
| BF16 | 18,07 GB | 2.459 | 15,2 | 13,2 | 371 |
| Q8_0 | 9,60 GB | 2.669 | 27,2 | 21,4 | 607 |
| Q6_K | 7,42 GB | 2.214 | 34,3 | 25,6 | — |
| Q5_K_M | 6,44 GB | 2.452 | 39,1 | 28,2 | — |
| Q4_K_M | 5,53 GB | 2.554 | 44,6 | 31,0 | 826 |

Değerler tok/sn; llama.cpp, flash attention açık. transformers ile saf BF16'da TTFT 512 token'da **191 ms**, 8K token'da 3,3 sn; 64 eşzamanlı istekte toplam 588 tok/sn. Bütün tablolar [docs/sonuclar.md](docs/sonuclar.md) dosyasında.

**Pratik anlamı:** Tek bir L4, Q4_K_M ile 32 kullanıcıya aynı anda kişi başı yaklaşık 26 tok/sn veriyor; bu rahat bir sohbet hızı.

## Nerede kullanılır?

| Kullanım | Uygun mu? | Neden |
|---|:---:|---|
| Türkçe alan modeli için ince ayar tabanı (destek, e-ticaret, kamu) | ✅ | Türkçe temeli güçlü, küçük, ince ayarı ucuz |
| Sınıflandırma, niyet ve duygu analizi (few-shot ya da şık puanlama) | ✅ | Şıklı ve sağduyu görevlerinde güçlü |
| Türkçe metin tamamlama ve üretim (few-shot) | ✅ | Akıcı Türkçe |
| Kurum içi kurulum (KVKK, veri dışarı çıkmamalı) | ✅ | Tek GPU ya da Mac yeter |
| Hazır sohbet asistanı | ❌ | Base model; önce SFT gerekir |
| Matematik ve çok adımlı akıl yürütme | ⚠️ | %52,6 |
| Ajan, kod, araç kullanımı | ❌ | Bu amaçla eğitilmemiş |
| Kaynaksız bilgi soruları | ⚠️ | Halüsinasyon riski; RAG ile kullanın |

Güçlü ve zayıf yönler, fırsatlar ve tehditler için: **[docs/swot.md](docs/swot.md)**

## Tekrar üretmek

| Notebook | Ne yapar | Süre (L4) |
|---|---|---:|
| [`01_hiz_benchmark.ipynb`](notebooks/01_hiz_benchmark.ipynb) [![Colab'de aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ersaayan/bilge-9b-benchmark/blob/main/notebooks/01_hiz_benchmark.ipynb) | transformers BF16; llama.cpp'yi yamayla derleme; GGUF BF16 → Q8_0/Q6_K/Q5_K_M/Q4_K_M; tokenizer doğrulaması; llama-bench ve llama-batched-bench | ~1 sa |
| [`02_dogruluk_benchmark.ipynb`](notebooks/02_dogruluk_benchmark.ipynb) [![Colab'de aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ersaayan/bilge-9b-benchmark/blob/main/notebooks/02_dogruluk_benchmark.ipynb) | ARC (iki format), HellaSwag, PIQA, GSM8K, lm-eval ile; model kartıyla karşılaştırma tablosu | ~1 sa |

**Gerekenler:**
- En az 24 GB GPU (L4 ya da A100).
- Hugging Face'te modelin lisansını kabul etmiş olmak.
- Colab Secrets'ta `HF_TOKEN`.

Kendi makinende:

```bash
pip install lm-eval==0.4.13
lm_eval --model hf \
  --model_args pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16,add_bos_token=True \
  --include_path lm_eval_tasks \
  --tasks tr_arc_challenge,tr_arc_challenge_mc,tr_hellaswag,tr_piqa,tr_gsm8k \
  --batch_size 16 --output_path evals
```

llama.cpp ile GGUF:

```bash
git clone https://github.com/ggml-org/llama.cpp && python patches/patch_bilge.py llama.cpp
cd llama.cpp && python convert_hf_to_gguf.py /yol/Bilge-9B-base --outtype bf16 --outfile bilge-9b-bf16.gguf
```

## Öğrenimler

Başkalarının da karşılaşacağı tuzaklar [docs/ogrenimler.md](docs/ogrenimler.md) dosyasında:
1. `repetition_penalty=1.1` greedy üretimde de uygulanıyor; matematik ve few-shot'ı bozuyor.
2. lm-eval varsayılan olarak BOS eklemiyor; `add_bos_token=True` verilmeli.
3. llama.cpp pre-tokenizer'ı tanımıyor; regex, llama3'ünkünün İngilizce kısaltmaları çıkarılmış hâli.
4. ARC skoru formata göre yaklaşık 30 puan oynuyor; yöntem yazılmadan verilen skorlar kıyaslanamaz.
5. lm-eval'de `--batch_size auto` üretimde çok yavaş; GSM8K için sabit batch kullanın.

## Repo yapısı

```
├── assets/                  # sonuç görselleri (PNG) ve kaynakları (kart.html, kart2.html)
├── docs/
│   ├── sonuclar.md          # bütün tablolar
│   ├── bagimsiz_benchmarklar.md  # Cetvel, Global-MMLU, INCLUDE, TurkishMMLU, Belebele...
│   ├── ceviri_deepl.md      # Bilge-gemma3-27b-translate ve DeepL
│   ├── swot.md              # SWOT analizi
│   ├── ogrenimler.md        # tuzaklar ve ipuçları
│   └── yontem.md            # ortam, komutlar, tanımlar, sınırlar
├── notebooks/
│   ├── 01_hiz_benchmark.ipynb
│   └── 02_dogruluk_benchmark.ipynb
├── lm_eval_tasks/           # 5 görev (veri setleri revizyona sabitli) + utils.py
├── patches/                 # llama.cpp Bilge pre-tokenizer yaması (.patch + betik)
├── scripts/                 # A100 değerlendirme, çeviri ve anlamlılık betikleri
└── results/                 # L4 sonuçları, independent_base_a100/, mt_eval/
```

## English summary

An independent speed and accuracy evaluation of TÜBİTAK BİLGEM's Turkish-first base model **Bilge-9B-base** on a single NVIDIA L4.

- **Model card reproduced:** GSM8K TR 52.6 (card 51.5), HellaSwag TR 59.3 (58.4) and PIQA TR 72.0 (72.9) all fall within the margin of error.
- **ARC Challenge TR depends on the format:** 44.6 with option-text likelihood, 73.7 with lettered options; the card reports 54.35 without stating a method.
- **Speed on an L4:** single-stream generation is 15 tok/s in BF16, 27 in Q8_0 and 45 in Q4_K_M. With 32 concurrent streams, aggregate throughput reaches 607 tok/s (Q8_0) and 826 tok/s (Q4_K_M).
- **Pitfall:** the shipped `generation_config.json` sets `repetition_penalty=1.1`, which also applies to greedy decoding and drops GSM8K to 0. Set it to 1.0.
- **llama.cpp** does not recognise the model's pre-tokenizer. The patch in [`patches/`](patches/) adds it, and token ids then match the HF tokenizer exactly.
- **Independent Turkish benchmarks (A100, 0-shot):** Belebele 70.7, XCOPA 70.0, Global PIQA 80.0, Global-MMLU 50.7, INCLUDE 53.6, TurkishMMLU 35.4. Strong at reading comprehension and commonsense, weak at school-exam knowledge.
- **Bilge-gemma3-27b-translate vs DeepL (3,022 sentences):** Bilge leads on BLEU in all three sets (+2.7 to +3.9, p=0.001). On COMET-22, DeepL leads for English→Turkish; Turkish→English is a tie.

## Lisans

Bu repodaki kod ve belgeler [MIT](LICENSE) lisanslıdır. Bilge-9B-base modeli [Bilge Community License 1.0](https://bilge.gov.tr/license) (Apache 2.0 + BİLGEM ek şartları) altındadır. Veri setleri kendi lisanslarına tabidir: ARC-Challenge-TR CC BY-SA 4.0, GSM8K-TR MIT; diğerleri için Hugging Face sayfalarına bakın.
