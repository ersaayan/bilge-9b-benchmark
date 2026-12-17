# Bilge-9B-base: bağımsız hız ve doğruluk değerlendirmesi

![Bilge-9B-base sonuç özeti: doğruluk, hız ve repetition_penalty tuzağı](assets/bilge-9b-sonuclar.png)

TÜBİTAK BİLGEM'in Türkçe odaklı temel modeli [**Bilge-9B-base**](https://huggingface.co/BILGEM-AI/Bilge-9B-base) için bağımsız bir değerlendirme. Modeli saf **BF16** hâliyle ve GGUF nicemlemeleriyle (Q8_0 → Q4_K_M) tek bir **NVIDIA L4** üzerinde ölçtük. Model kartındaki dört Türkçe benchmark'ı (ARC Challenge TR, GSM8K TR, HellaSwag TR, PIQA TR) yeniden ürettik.

Repoda her şey tekrarlanabilir hâlde: Colab notebook'ları, sürüme sabitlenmiş lm-eval görevleri, llama.cpp yaması, ham sonuçlar ve bir [SWOT analizi](docs/swot.md).

> Bu çalışma bağımsızdır; TÜBİTAK BİLGEM ile bir bağı yoktur ve TÜBİTAK BİLGEM tarafından onaylanmış ya da doğrulanmış değildir. Model ve veri setleri kendi lisanslarına tabidir.
>
> **Built with Bilge — https://bilge.gov.tr/license** · Bu çalışmadaki ölçümler, TÜBİTAK BİLGEM'in geliştirdiği Bilge-9B-base modeli üzerinde yapılmıştır.
>
> Bu bağımsızlık notu bölüm 3'teki Ersa-Bilge-9B-Chat-TR için de geçerlidir: Bilge-9B-base üzerine bağımsız bir ince ayardır; resmî bir TÜBİTAK BİLGEM ürünü değildir ve BİLGEM tarafından onaylanmamıştır.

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
| **llama.cpp (güncelleme, 17 Aralık 2026)** | Bilge pre-tokenizer desteği [#34408](https://github.com/ggml-org/llama.cpp/pull/34408) ile 11 Aralık 2026'da upstream llama.cpp'ye girdi; bölüm 3'ün GGUF'ları b13394 ile test edildi. Yama, bu desteği içermeyen eski sürümler için hâlâ geçerli |

## Yeni (bölüm 3): Bilge-9B-base üzerine Türkçe sohbet modeli, Ersa-Bilge-9B-Chat-TR

![Ersa-Bilge-9B-Chat-TR v0.2: GSM8K-TR ve IFEval-TR'de diğer 9B modellerle karşılaştırma](assets/bilge-bolum3-sonuclar.png)

![Düşünme döngüsünün presence_penalty 0,5 ile azalması ve önerilen ayarın GSM8K-TR'ye etkisi](assets/bilge-bolum3-dongu.png)

Bölüm 1'deki "hazır sohbet asistanı değil, önce SFT gerekir" sonucunun devamı: Bilge-9B-base üzerine LoRA (r 64, 2 epoch, 83.714 satır) ile ince ayar yapılmış, hibrit düşünmeli (düşünme açık / kapalı) bir Türkçe sohbet modeli. v0.2, 17 Aralık 2026'da yayınlandı. Bütün modeller aynı betiklerle ölçüldü (vLLM; aksi belirtilmedikçe greedy):

- **Ölçtüğümüz Bilge tabanlı modeller (SBC, Kıvılcım, KTS) arasında en yüksek ya da başa baş, Qwen3.5-9B'nin açık ara gerisinde.** GSM8K-TR (düşünme kapalı) 73,2: SBC 72,1, Kıvılcım 70,0, KTS 66,6; SBC ile fark güven aralığı içinde. IFEval-TR prompt strict 40,9: SBC 38,6, Kıvılcım ve KTS 34,0, Turkish-Gemma-9b-T1 41,1 ile biraz önde. Qwen3.5-9B: 88,1 ve 70,9.
- **Sağlamlık kontrolünde diğer Bilge tabanlı modeller biraz önde:** sağlık geçişi 91,1; SBC 93,3, Kıvılcım ve KTS 95,6.
- **Düşünme döngüsünü veri filtresi az düzeltti, örnekleme ayarı çözdü:** düşünme açık örneklemeli döngü v0.1'de %6,0, v0.2'de %5,7, presence_penalty 0,5 ile %1,1. Ek eğitim gerekmedi.
- **Önerilen ayar doğruluğu da artırdı:** düşünme açık GSM8K-TR tam sette 81,0 (greedy 77,1; McNemar p≈0,0005, tek tohum). IFEval-TR değişmedi (40,6; greedy 40,9).
- **repetition_penalty'yi 1,0'dan büyük yapmayın:** 1,05 bile vLLM'de durma token'ını bastırıp çıktıların ~%80'ini kesiyor.
- **Önerilen ayar:** temperature 0,6 · top_p 0,95 · top_k 20 · presence_penalty 0,5 · repetition_penalty 1,0.

Model: [ersaayan/Ersa-Bilge-9B-Chat-TR](https://huggingface.co/ersaayan/Ersa-Bilge-9B-Chat-TR) (BF16; değerlendirme betikleri ve ham sonuçlar `eval/` klasöründe) · GGUF: [ersaayan/Ersa-Bilge-9B-Chat-TR-GGUF](https://huggingface.co/ersaayan/Ersa-Bilge-9B-Chat-TR-GGUF) (llama.cpp b13394 ile test edildi; Ollama test edilmedi). Eğitim, veri filtreleri, bütün tablolar (v0.1 → v0.2, rakipler, döngü taraması, GGUF quant'ları), öğrenimler ve sınırlar: **[docs/ersa_bilge_v02.md](docs/ersa_bilge_v02.md)**.

Karşılaştırma yalnız ölçtüğümüz Bilge tabanlı modelleri (SBC, Kıvılcım, KTS) ve iki referansı (Turkish-Gemma-9b-T1, Qwen3.5-9B) kapsıyor; rakipler yalnız düşünme kapalı ölçüldü.

> **Built with Bilge — https://bilge.gov.tr/license** · Resmî bir TÜBİTAK BİLGEM ürünü değildir ve BİLGEM tarafından onaylanmamıştır.
>
> Eğitim verisi Ahmet Karakuş'un (Marul AI) **Marul-SFT-TR** veri setini içerir (Apache-2.0); bu veri setini üreten model kaynakta açıklanmamıştır. Claude, GPT ya da Gemini gibi kapalı API'lerin çıktılarıyla bilerek distilasyon yapılmadı; Marul-SFT-TR'nin üreticisi açıklanmadığı için o kaynak adına bu kesin olarak garanti edilemez.

## Bölüm 2: bağımsız Türkçe benchmark'lar ve DeepL karşılaştırması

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

> **Güncelleme (17 Aralık 2026):** Bilge pre-tokenizer desteği 11 Aralık 2026'da [#34408](https://github.com/ggml-org/llama.cpp/pull/34408) ile upstream llama.cpp'ye girdi. Bölüm 3'ün GGUF'ları b13394 ile üretildi ve test edildi (ince ayarlı modelin tokenizer hash'i farklı olduğu için dönüştürücüye alias eklendi). Bilge-9B-base'i bu sürümlerde yamasız dönüştürmeyi ayrıca test etmedik; yama eski sürümler için hâlâ geçerli.

## Öğrenimler

Başkalarının da karşılaşacağı tuzaklar [docs/ogrenimler.md](docs/ogrenimler.md) dosyasında:
1. `repetition_penalty=1.1` greedy üretimde de uygulanıyor; matematik ve few-shot'ı bozuyor.
2. lm-eval varsayılan olarak BOS eklemiyor; `add_bos_token=True` verilmeli.
3. llama.cpp pre-tokenizer'ı tanımıyor; regex, llama3'ünkünün İngilizce kısaltmaları çıkarılmış hâli. **Güncelleme (17 Aralık 2026):** destek 11 Aralık 2026'da [#34408](https://github.com/ggml-org/llama.cpp/pull/34408) ile upstream'e girdi; GGUF'lar b13394 ile test edildi. Yama eski sürümler için hâlâ geçerli.
4. ARC skoru formata göre yaklaşık 30 puan oynuyor; yöntem yazılmadan verilen skorlar kıyaslanamaz.
5. lm-eval'de `--batch_size auto` üretimde çok yavaş; GSM8K için sabit batch kullanın.

Bölüm 3'ün (Ersa-Bilge-9B-Chat-TR) öğrenimleri [docs/ersa_bilge_v02.md](docs/ersa_bilge_v02.md#5-öğrenimler) dosyasında: düşünme döngüsünü veri filtresi az düzeltti, presence_penalty 0,5 çözdü; vLLM'de repetition_penalty > 1 istem token'larını da cezalandırıp durma token'ını bastırıyor; Hugging Face'te gizli depolama kotası dolunca yayın sunucu tarafı kopyayla yapıldı; Colab hareketsizlik ve uykuyla düşen runtime'lar checkpoint'ten sürdürüldü.

## Repo yapısı

```
├── assets/                  # sonuç görselleri (PNG) ve kaynakları (kart.html, kart2.html, kart3a.html, kart3b.html)
├── docs/
│   ├── sonuclar.md          # bütün tablolar
│   ├── ersa_bilge_v02.md    # bölüm 3: Ersa-Bilge-9B-Chat-TR v0.2 (ince ayar, ölçümler, öğrenimler)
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
- **llama.cpp** does not recognise the model's pre-tokenizer. The patch in [`patches/`](patches/) adds it, and token ids then match the HF tokenizer exactly. *Update (17 December 2026):* Bilge pre-tokenizer support was merged upstream in [#34408](https://github.com/ggml-org/llama.cpp/pull/34408) on 11 December 2026, and the part 3 GGUFs were tested with b13394. The patch is still useful for older llama.cpp builds.
- **Independent Turkish benchmarks (A100, 0-shot):** Belebele 70.7, XCOPA 70.0, Global PIQA 80.0, Global-MMLU 50.7, INCLUDE 53.6, TurkishMMLU 35.4. Strong at reading comprehension and commonsense, weak at school-exam knowledge.
- **Bilge-gemma3-27b-translate vs DeepL (3,022 sentences):** Bilge leads on BLEU in all three sets (+2.7 to +3.9, p=0.001). On COMET-22, DeepL leads for English→Turkish; Turkish→English is a tie.

**Part 3: Ersa-Bilge-9B-Chat-TR v0.2** ([model](https://huggingface.co/ersaayan/Ersa-Bilge-9B-Chat-TR), [GGUF](https://huggingface.co/ersaayan/Ersa-Bilge-9B-Chat-TR-GGUF), [details](docs/ersa_bilge_v02.md)), a hybrid-thinking Turkish chat model fine-tuned with LoRA SFT on Bilge-9B-base. Built with Bilge (https://bilge.gov.tr/license); not an official TÜBİTAK BİLGEM product and not endorsed by BİLGEM.

- **Results (same scripts, greedy, thinking off):** GSM8K-TR 73.2 and IFEval-TR prompt strict 40.9, the highest among the Bilge-based models we measured (SBC 72.1 / 38.6, Kıvılcım 70.0 / 34.0, KTS 66.6 / 34.0; the gap to SBC on GSM8K-TR is within noise). Qwen3.5-9B is clearly ahead (88.1 / 70.9), and the other Bilge fine-tunes score slightly higher on our health (robustness) check.
- **Thinking loops:** data filtering barely helped (sampled thinking-on loop rate 6.0% → 5.7%), but presence_penalty 0.5 brought it down to 1.1% and raised GSM8K-TR (thinking on, full set) from 77.1 (greedy) to 81.0. Keep repetition_penalty at 1.0: in vLLM it also penalises prompt tokens, including the stop token, and 1.05 truncates about 80% of answers.
- **Data:** includes Marul-SFT-TR by Ahmet Karakuş (Marul AI, Apache-2.0), whose generator model is not disclosed. We did not knowingly distill from closed Claude, GPT or Gemini APIs (this cannot be fully guaranteed for Marul-SFT-TR). GGUFs were tested with llama.cpp b13394 only; Ollama was not tested.

## Lisans

Bu repodaki kod ve belgeler [MIT](LICENSE) lisanslıdır. Bilge-9B-base modeli ve onun üzerine yapılan Ersa-Bilge-9B-Chat-TR [Bilge Community License 1.0](https://bilge.gov.tr/license) (Apache 2.0 + BİLGEM ek şartları) altındadır. Veri setleri kendi lisanslarına tabidir: ARC-Challenge-TR CC BY-SA 4.0, GSM8K-TR MIT; diğerleri için Hugging Face sayfalarına bakın.
