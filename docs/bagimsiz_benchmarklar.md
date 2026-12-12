# Bağımsız Türkçe benchmark'lar (Bilge-9B-base)

Model kartındaki dört BİLGEM setine ek olarak modeli, bağımsız ekiplerin geliştirdiği Türkçe benchmark'larda ölçtük.

- **Tarih ve donanım:** 2026-12-12, Google Colab, NVIDIA A100-SXM4-40GB.
- **Model:** `BILGEM-AI/Bilge-9B-base`, saf BF16, `add_bos_token=True`.
- **Araç:** `lm-evaluation-harness` 0.4.13. Cetvel görevleri [KUIS-AI/cetvel](https://github.com/KUIS-AI/cetvel) deposundan (commit `6119c517`).
- **Ayar:** Hepsi 0-shot, sohbet şablonu yok. Üretim görevlerinde greedy ve `repetition_penalty=1.0`.
- **Ham sonuçlar:** [`results/independent_base_a100/`](../results/independent_base_a100). Betikler: [`scripts/`](../scripts).

> Bunlar bir **base** modelin sonuçları. Sohbet modelleriyle ya da başka bir istem biçimiyle alınmış skorlarla doğrudan kıyaslanamaz.

## Özet

| Benchmark | Kaynak | Örnek | Metrik | Skor | Şans düzeyi |
|---|---|---:|---|---:|---:|
| Belebele (TR) | Meta, Cetvel | 900 | acc | **70,7** ±1,5 | 25 |
| XCOPA (TR) | Cetvel | 500 | acc | **70,0** ±2,1 | 50 |
| News Cat | Cetvel | 250 | acc / F1 | **82,4** / 81,4 | – |
| Turkish PLU, adım sıralama | Cetvel | 1.021 | acc | **67,8** ±1,5 | 50 |
| Turkish PLU, sonraki olay | Cetvel | 655 | acc_norm | **63,1** | 25 |
| Turkish PLU, adım çıkarımı | Cetvel | 612 | acc_norm | **55,4** | 25 |
| Turkish PLU, amaç çıkarımı | Cetvel | 837 | acc | **50,4** | 25 |
| Düzeltme işareti (circumflex) | Cetvel | 70 | acc | 61,4 ±5,9 | 50 |
| Global-MMLU (TR) | Cohere | 14.042 | acc | **50,7** ±0,4 | 25 |
| INCLUDE (TR) | INCLUDE | 548 | acc | **53,6** ±2,1 | 25 |
| Global PIQA (TR, nonparallel) | Global PIQA | 100 | acc_norm | **80,0** | 50 |
| TurkishMMLU (9 ders ort.) | TurkishMMLU | 900 | acc | **35,4** | 20 |
| XNLI (TR) | XNLI | 2.490 | acc | 42,4 ±1,0 | 33 |
| Bilmece (üretim) | Cetvel | 442 | exact match | 29,6 ±2,2 | – |
| Türkçe atasözleri (üretim) | Cetvel | 1.730 | exact match | 31,1 ±1,1 | – |

±: lm-eval'in standart hatası.

### Global-MMLU (TR) alt grupları
STEM 46,3 · Beşerî bilimler 45,4 · Sosyal bilimler 57,4 · Diğer 56,7.

### TurkishMMLU dersleri (her biri 100 soru)
Felsefe 56 · Din kültürü ve ahlak 45 · Coğrafya 40 · Türk dili ve edebiyatı 39 · Tarih 33 · Fizik 29 · Kimya 28 · Biyoloji 27 · Matematik 22.

## Güvenilmeyen sonuçlar

Aşağıdaki görevlerde skor şans düzeyine yakın ya da altında çıktı. Bunu modelin yeteneğinden çok görev ile istem biçiminin base modele uymamasına bağlıyoruz. Bu yüzden özet tabloya almadık:

| Görev | Skor | Neden şüpheli |
|---|---:|---|
| IronyTR | acc 50,0 / F1 66,7 | Model her örnekte aynı sınıfı seçiyor |
| STS-TR | acc 17,0 / acc_norm 23,3 | Benzerlik puanını sınıfa çeviren biçim; şansa yakın |
| X-FACT (TR) | acc 20,1 / acc_norm 24,3 | Şansa yakın |
| TRClaim-19 (doğrulamaya değerlik / ilgililik) | 37,6 / 42,2 | İkili görevde şansın altında |
| Global PIQA (TR, parallel) | acc_norm 30,1 | İkili görevde şansın altında; nonparallel sürümde 80,0 |

İlk koşuda Cetvel'in `nli_tr`, `trclaim19`, `turkish_plu` ve `turkishmmlu` grupları boş döndü: eski YAML grup biçimi lm-eval 0.4.13 ile uyumlu değil. `turkish_plu` ve `trclaim19` alt görevleri tek tek, `turkishmmlu` ise lm-eval'in yerleşik görevinden ayrıca koşuldu. Üretken özetleme (`tr-wikihow-summ`) ve `gecturk` süre yetmediği için tamamlanmadı.

## Nasıl yorumlanmalı?

- **Güçlü yanları:** Okuduğunu anlama (Belebele 70,7), nedensellik (XCOPA 70,0), metin sınıflandırma (News Cat 82,4) ve gündelik süreç bilgisi (Turkish PLU, Global PIQA).
- **Zayıf yanı:** Okul sınavı tarzı bilgi soruları. TurkishMMLU'da matematik, fen ve tarih şansa yakın, ortalama 35,4. Global-MMLU'da STEM 46,3.
- **Bağlam:** Başkalarının ölçümleri farklı istem biçimleri ve nicemlemelerle yapıldığı için bu tabloya rakip modeller koymadık. Aynı protokolle sohbet modellerinin karşılaştırması sonraki çalışmada.
