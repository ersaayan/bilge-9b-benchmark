# Bilge-gemma3-27b-translate ve DeepL: çeviri karşılaştırması

TÜBİTAK BİLGEM'in çeviri modeli [**Bilge-gemma3-27b-translate**](https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate) ile DeepL'i aynı test cümleleriyle karşılaştırdık. Toplam 3.022 cümle kullanıldı.

- **Tarih:** 2026-12-12.
- **Ham sonuçlar:** [`results/mt_eval/`](../results/mt_eval).
- **Betikler:** [`scripts/`](../scripts).

## Sonuç

| Test seti | Cümle | Sistem | BLEU | chrF++ | COMET-22 |
|---|---:|---|---:|---:|---:|
| FLORES+ devtest, en→tr | 1.012 | Bilge-27B (8 bit) | **27,24** | 56,62 | 0,9078 |
| | | DeepL | 24,49 | 56,85 | **0,9164** |
| FLORES+ devtest, tr→en | 1.012 | Bilge-27B (8 bit) | **40,69** | **64,02** | 0,9022 |
| | | DeepL | 36,84 | 62,84 | 0,9007 |
| WMT24++, en→tr | 998 | Bilge-27B (8 bit) | **28,76** | 55,89 | 0,8581 |
| | | DeepL | 26,02 | **56,67** | **0,8762** |

### Farklar anlamlı mı?

BLEU ve chrF++ için sacreBLEU'nun eşleştirilmiş bootstrap testini kullandık (1.000 örnekleme, temel sistem DeepL). Ham çıktı: [`significance_bootstrap.json`](../results/mt_eval/significance_bootstrap.json).

| Test seti | BLEU farkı | p | chrF++ farkı | p |
|---|---:|---:|---:|---:|
| FLORES en→tr | +2,75 | 0,001 | −0,23 | 0,17 (anlamsız) |
| FLORES tr→en | +3,85 | 0,001 | +1,18 | 0,001 |
| WMT24++ en→tr | +2,74 | 0,001 | −0,78 | 0,007 |

COMET-22 farkları için anlamlılık testi yapmadık. Farklar: en→tr FLORES'te −0,009, WMT24++'ta −0,018, tr→en'de +0,002.

## Nasıl yorumlanmalı?

- **BLEU'da Bilge üç sette de DeepL'den anlamlı biçimde önde** (+2,7 ile +3,9 puan). BLEU kelime örtüşmesini ölçer; Bilge'nin çevirileri referans çevirilerin kelime seçimine daha yakın.
- **İnsan yargısıyla en iyi örtüşen COMET-22'de tablo farklı.** İngilizceden Türkçeye çeviride DeepL önde. Fark, haber ve web metinlerinden oluşan WMT24++'ta daha büyük. Türkçeden İngilizceye çeviride iki sistem başa baş.
- Kısacası "Bilge DeepL'i geçti" demek yalnız BLEU için doğru. Türkçeden İngilizceye çeviride Bilge en az DeepL kadar iyi. İngilizceden Türkçeye çeviride DeepL hâlâ biraz önde.
- BİLGEM'in model kartı başka bir karşılaştırma veriyor: COMET-DA (WMT18) ve M-ETA ile Gemma ve Qwen modellerine karşı. Bu çalışma DeepL karşılaştırmasını ekliyor.

## Ayarlar

**Bilge-gemma3-27b-translate**
- `bitsandbytes` 8 bit, NVIDIA A100 40GB. Tam hassasiyetle sonuç biraz daha iyi olabilir.
- Model kartındaki istem ve sistem mesajı aynen kullanıldı: `Translate the following segment into {Turkish|English}, without additional explanation.`
- Greedy üretim, `max_new_tokens=256`, `repetition_penalty=1.0`, batch 16.

**DeepL**
- API'nin `/v2/translate` uç noktası, varsayılan ayarlar (resmiyet ve sözlük yok), kaynak ve hedef dil açıkça verildi. Her cümle ayrı bir metin olarak çevrildi; istekler birkaç cümleyi toplu gönderdi.

**Veri ve metrikler**
- [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) devtest (`eng_Latn`, `tur_Latn`) ve [WMT24++](https://huggingface.co/datasets/google/wmt24pp) en-tr_TR.
- sacreBLEU 2.6.0: BLEU (13a tokenizer) ve chrF++. COMET-22: `Unbabel/wmt22-comet-da`.

## Sınırlar

- Tek çalıştırma ve tek istem. Başka bir istemle ya da örnekleme ayarıyla sonuç değişebilir.
- WMT24++'ta bazı cümleler yalnızca `@user44` gibi kullanıcı adlarından oluşuyor. Referans bunları `@kullanıcı44` diye çeviriyor. Bu yüzden adı olduğu gibi bırakan çeviri puan kaybediyor. Etki küçük ve iki sistemi de etkiliyor.
- DeepL, sürekli güncellenen bir ticari ürün. Bu sonuç 12 Aralık 2026'daki sürümü yansıtıyor.
- İnsan değerlendirmesi yapılmadı.
