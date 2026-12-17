# Bölüm 3: Ersa-Bilge-9B-Chat-TR v0.2 (Bilge-9B-base üzerine Türkçe sohbet modeli)

Bölüm 1'de Bilge-9B-base'i ölçerken "hazır sohbet asistanı değil, önce SFT gerekir" demiştik. Bu bölümde o SFT'yi yaptık: Bilge-9B-base üzerine LoRA ile ince ayar yapılmış, hibrit düşünmeli bir Türkçe sohbet modeli. v0.2, 17 Aralık 2026'da Hugging Face'te açık olarak yayınlandı.

- **Model (BF16):** [ersaayan/Ersa-Bilge-9B-Chat-TR](https://huggingface.co/ersaayan/Ersa-Bilge-9B-Chat-TR). Değerlendirme betikleri `eval/scripts/`, v0.2'nin ham sonuç dosyaları `eval/results/` altında.
- **GGUF:** [ersaayan/Ersa-Bilge-9B-Chat-TR-GGUF](https://huggingface.co/ersaayan/Ersa-Bilge-9B-Chat-TR-GGUF)
- **Temel model:** [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base)

> **Built with Bilge — https://bilge.gov.tr/license**
>
> **Resmî bir TÜBİTAK BİLGEM ürünü değildir ve BİLGEM tarafından onaylanmamıştır.** Bağımsız bir ince ayardır; TÜBİTAK BİLGEM ile bir bağı yoktur. Model adı lisansın istediği gibi kendi adımızla başlar ("Ersa"), "Bilge" ikinci sıradadır.

![Ersa-Bilge-9B-Chat-TR v0.2: GSM8K-TR ve IFEval-TR'de diğer 9B modellerle karşılaştırma](../assets/bilge-bolum3-sonuclar.png)

![Düşünme döngüsünün örnekleme ayarıyla azalması ve önerilen ayarın GSM8K-TR'ye etkisi](../assets/bilge-bolum3-dongu.png)

## Kısaca

- **Ölçtüğümüz Bilge tabanlı modeller (SBC, Kıvılcım, KTS) arasında en yüksek ya da başa baş, Qwen3.5-9B'nin açık ara gerisinde.** Greedy, düşünme kapalı GSM8K-TR'de 73,2 (SBC 72,1, Kıvılcım 70,0, KTS 66,6); IFEval-TR prompt strict'te 40,9 (SBC 38,6, Kıvılcım ve KTS 34,0). SBC ile GSM8K-TR farkı güven aralığı içinde. Turkish-Gemma-9b-T1 IFEval-TR'de biraz önde (41,1). Qwen3.5-9B iki testte de çok önde: 88,1 ve 70,9.
- **Temel sağlamlık kontrolünde diğer Bilge tabanlı modeller biraz önde:** sağlık geçişi (düşünme kapalı) v0.2'de 91,1; SBC 93,3, Kıvılcım ve KTS 95,6.
- **Düşünme döngüsünü veri filtresi az düzeltti, örnekleme ayarı çözdü.** Düşünme açık örneklemeli döngü v0.1'de %6,0, v0.2'de %5,7; presence_penalty 0,5 ile %1,1. Ek eğitim gerekmedi.
- **Önerilen ayar doğruluğu da artırdı:** düşünme açık GSM8K-TR tam sette 81,0 (greedy 77,1; McNemar p≈0,0005). Talimat takibini değiştirmedi (IFEval-TR prompt strict 40,6; greedy 40,9).
- **repetition_penalty'yi 1,0'dan büyük yapmayın:** 1,05 bile çıktıların %79,3'ünü (düşünme kapalı) ve %83,2'sini (açık) kesiyor.
- **Önerilen ayar:** temperature 0,6 · top_p 0,95 · top_k 20 · presence_penalty 0,5 · repetition_penalty 1,0.

## 1. Ne yaptık?

### Model ve eğitim

| Ayar | Değer |
|---|---|
| Temel model | BILGEM-AI/Bilge-9B-base |
| Yöntem | LoRA ile SFT, sonra temel modelle birleştirildi (BF16) |
| LoRA | r 64, alpha 128 (ölçek 2,0), rsLoRA yok |
| Ek eğitilen token'lar | `trainable_token_indices` [6, 7]: `<tool_call>`, `</tool_call>` |
| Kayıp | Tüm asistan turları üzerinden |
| Epoch / adım | 2 epoch, 642 optimizer adımı |
| Öğrenme oranı | 1e-4, cosine, 19 adım ısınma |
| Etkin batch | 16, paketlenmiş diziler |
| Son kayıp | eğitim 1,078 (ortalama), doğrulama 1,166 (adım 642) |
| Donanım | Colab A100 40GB (bir kısmı A100 80GB, kısa süre L4), adım başına ~45 sn |

Eğitim, GPU oturumu değiştiği için üç kez checkpoint'ten kaldığı yerden sürdürüldü (adım 407, 444 ve 555; bkz. [Öğrenimler](#5-öğrenimler)).

### Veri

- **Boyut:** 83.714 eğitim satırı, 500 doğrulama satırı, 41,67M token. Düşünme token'larının payı %29,3 (v0.1: %34,8).
- **Kaynaklar:** [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR), [openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1](https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1) (tr), [barandinho/turkish-reasoning-distilled-sft](https://huggingface.co/datasets/barandinho/turkish-reasoning-distilled-sft) (doğrulanmış alt kümeler), [egenksban10/tohum-tr-talimat](https://huggingface.co/datasets/egenksban10/tohum-tr-talimat), [atasoglu/turkish-tool-calling-10k](https://huggingface.co/datasets/atasoglu/turkish-tool-calling-10k), [137N/trinity-turkish-sft](https://huggingface.co/datasets/137N/trinity-turkish-sft), [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Türkçe) ve elle hazırladığımız küçük bir kimlik ve güvenlik seti. Kaynak başına satır sayısı, token payı, lisans ve üretici model [model kartındaki](https://huggingface.co/ersaayan/Ersa-Bilge-9B-Chat-TR) tabloda.
- **Temizlik:** kimlik ve marka ifadeleri, kişisel veri, başka alfabe sızıntısı, tam ve yakın kopyalar için filtreler; eğitim verisi kullandığımız değerlendirme setlerine karşı n-gram ve embedding benzerliğiyle arındırıldı (ayrıntı model kartında).

**v0.2'de eklenen filtreler.** v0.1'deki düşünme döngüsünün kök nedeninin veride olduğunu düşünerek eklendi:

| Filtre | Elenen satır |
|---|---:|
| Tekrar ve bozulma (30-gram tekrar, 12-gram tekrar oranı, ardışık aynı satır, yakın kopya, kayan pencerede zlib oranı < 0,20) | 44 |
| Düşünme izi 3.000 token'dan uzun | 2.654 |
| Yeniden kontrol ifadeleri çok yoğun ("bir dakika", "tekrar hesapla" gibi; 1.000 kelimede 5'ten fazla) | 166 |
| Sonuca varmayan iz | 21 |
| Talimat izleme kaynağında orta uzunluk bandının dışındaki izler | 2.131 |

### Hibrit düşünme

Model iki modda çalışır: düşünme açıkken cevaptan önce `<think>` bloğunda adım adım düşünür, kapalıyken doğrudan cevap verir. Chat template'teki parametre `enable_thinking`'dir; verilmezse düşünme kapalıdır. Mesajda `/think` ya da `/no_think` yazarak da açılıp kapanır; ikisi birden geçerse `/no_think` kazanır. `<think>` özel token değil, düz metindir; `skip_special_tokens=True` ile çözseniz de çıktıda kalır. Ayrıntılı kullanım örnekleri (transformers, vLLM, llama.cpp) [model kartında](https://huggingface.co/ersaayan/Ersa-Bilge-9B-Chat-TR).

## 2. Nasıl ölçtük?

- **Aynı betikler:** v0.1, v0.2 ve bütün rakipler aynı betiklerle ölçüldü: `eval_gsm8k_tr.py`, `eval_ifeval_tr.py`, `eval_health.py` ve döngü için `dongu_olc.py`. Betikler ve v0.2'nin ham sonuç dosyaları model reposunun `eval/` klasöründe. Rakiplerin ham sonuç dosyaları yayınlanmadı.
- **Motor:** vLLM. Aksi yazmadıkça **greedy** ve `repetition_penalty 1,0`. Her model kendi chat template'iyle çalıştırıldı.
- **GSM8K-TR:** [BILGEM-AI/GSM8K-TR](https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR) test seti, n = 1.319, sıfır atış. Düşünme açıkken en çok 4.096 token.
- **IFEval-TR** ([bezir/IFEval_tr](https://huggingface.co/datasets/bezir/IFEval_tr)) ve **MaXIFE** (Türkçe ve İngilizceden Türkçeye bölümleri): düşünme kapalı. İstem sayıları ve token sınırları model kartında.
- **Sağlık kontrolü:** n = 110 istem (mod ve tohum başına). Bir yanıt kendiliğinden durur, kesilmez, boş değildir, Türkçedir, başka alfabe sızıntısı yoktur ve düşünme moduna uyarsa geçer. Kimlik istemleri geçiş oranına sayılmaz. Bu bir kalite puanı değil, temel bir sağlamlık kontrolüdür.
- **Döngü:** yanıt token sınırında kesilmiş ve sonu en az 3 kez birebir tekrar ediyorsa döngü sayılır. Örneklemeli ölçüm T 0,6, top_p 0,95, top_k 20; v0.2 için 4, v0.1 için 2 tohum.
- **Önceden kayıtlı ölçüt:** ayarları ölçmeden önce hedefi yazdık: döngü düşünme kapalıyken ≤%2, açıkken ≤%4, sağlık geçişi ≥%90.
- **Rakipler yalnız düşünme kapalı ölçüldü.** Qwen3.5-9B ve SBC'nin şablonu düşünmeyi destekliyor, ama bu modda ölçülmediler. Turkish-Gemma-9b-T1 her zaman düşünen bir model; düşünme kapalı protokolde sonuçları gerçek gücünü yansıtmıyor.

## 3. Sonuçlar

### v0.1 → v0.2 (greedy)

| Ölçüt | v0.1 | v0.2 |
|---|---:|---:|
| GSM8K-TR, düşünme kapalı (1.319) | 73,8 | 73,2 |
| GSM8K-TR, düşünme açık (1.319, 4.096 token) | 75,4 | **77,1** |
| GSM8K-TR açık: düşünmeyi kapatmadan kesilen yanıt | 216 | 222 |
| IFEval-TR prompt strict | 38,9 | **40,9** |
| IFEval-TR instruction strict | 48,1 | **51,7** |
| MaXIFE-TR instruction strict | 26,4 | **32,1** |
| MaXIFE en2tr instruction strict | 26,6 | **28,1** |
| Sağlık geçişi, düşünme kapalı (%) | 87,8 | **91,1** |
| Sağlık geçişi, düşünme açık (%) | **77,8** | 75,6 |
| Greedy döngü, kapalı / açık (%) | 7,3 / 13,6 | 4,5 / 14,5 |

Talimat izlemede belirgin, matematikte küçük bir ilerleme var. Düşünme açıkken greedy döngü ve sağlık geçişi ise v0.1'den iyi değil; bu yüzden düşünme açıkken greedy önermiyoruz (bkz. örneklemeli ölçüm).

### Diğer 9B modellerle (greedy, düşünme kapalı)

| Model | GSM8K-TR | IFEval-TR prompt strict | MaXIFE-TR inst strict | Sağlık geçişi |
|---|---:|---:|---:|---:|
| **Ersa-Bilge-9B-Chat-TR v0.2** | 73,2 | 40,9 | 32,1 | 91,1 |
| [semihbceylan/SBC-Bilge-9B-Instruct](https://huggingface.co/semihbceylan/SBC-Bilge-9B-Instruct) | 72,1 | 38,6 | 24,9 | 93,3 |
| [merterbak/Kivilcim-Bilge-9B-Instruct-TR](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR) | 70,0 | 34,0 | 25,9 | 95,6 |
| [AlperKTS/KTS-Bilge-9B-Sohbet](https://huggingface.co/AlperKTS/KTS-Bilge-9B-Sohbet) | 66,6 | 34,0 | 24,8 | 95,6 |
| [ytu-ce-cosmos/Turkish-Gemma-9b-T1](https://huggingface.co/ytu-ce-cosmos/Turkish-Gemma-9b-T1) (Gemma tabanlı, referans) | 52,4¹ | 41,1 | 47,3 | 0,0¹ |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (referans) | **88,1** | **70,9** | **67,9** | 66,7² |

¹ Turkish-Gemma-9b-T1 her zaman düşündüğü için "düşünme kapalı" protokole uymuyor: sağlık geçişinde bu kurala uymadığı için 0 aldı, GSM8K-TR'de yanıtların çoğu (1.319'da 1.035) 1.024 token sınırında kesildi. Bu iki sayı modelin gerçek gücünü yansıtmıyor.
² Qwen3.5-9B'nin sağlık geçişindeki düşük oran büyük ölçüde uzun cevaplarının token sınırına takılmasından geliyor; kalite eksikliği anlamına gelmiyor.

**Okuma:** Qwen3.5-9B matematikte ve talimat izlemede açık ara önde; bu farkın yalnız ince ayarla kapanacağını sanmıyoruz. Ölçtüğümüz Bilge tabanlı modeller (SBC, Kıvılcım, KTS) arasında v0.2 GSM8K-TR ve talimat izlemede en yüksek sonucu aldı; GSM8K-TR'de SBC ile farkı güven aralığı içinde. Turkish-Gemma-9b-T1 MaXIFE'de açıkça, IFEval-TR'de biraz önde. Sağlık geçişinde Kıvılcım, KTS ve SBC biraz daha yüksek. Bu karşılaştırma yalnız bu üç Bilge türevini kapsıyor; başka Bilge türevleri ölçülmedi.

### Örneklemeli döngü taraması (T 0,6, top_p 0,95, top_k 20; 110 istem/mod/tohum)

| Ayar | Mod | Tohum | Döngü %, ort. (min–maks) | Kesilme % | Sağlık geçişi % |
|---|---|---:|---|---:|---:|
| v0.1 | kapalı | 2 | 1,8 (1,8–1,8) | 2,7 | 92,2 |
| v0.1 | açık | 2 | 6,0 (5,5–6,4) | 7,3 | 87,8 |
| v0.2, ek ceza yok | kapalı | 4 | 0,7 (0,0–1,8) | 2,3 | 94,7 |
| v0.2, ek ceza yok | açık | 4 | 5,7 (2,7–7,3) | 6,2 | 86,1 |
| **v0.2 + presence_penalty 0,5** | kapalı | 4 | **0,7 (0,0–0,9)** | 1,1 | **96,1** |
| **v0.2 + presence_penalty 0,5** | açık | 4 | **1,1 (0,0–1,8)** | 1,6 | **91,4** |
| v0.2 + presence_penalty 1,0 | kapalı | 4 | 0,7 (0,0–0,9) | 1,1 | 96,1 |
| v0.2 + presence_penalty 1,0 | açık | 4 | 1,4 (0,0–3,6) | 2,5 | 90,3 |
| v0.2 + repetition_penalty 1,05 | kapalı | 4 | 0,0 | 79,3 | 3,9 |
| v0.2 + repetition_penalty 1,05 | açık | 4 | 5,5 | 83,2 | 1,7 |
| v0.2, T 0,8 | kapalı | 4 | 0,0 | 0,5 | 96,7 |
| v0.2, T 0,8 | açık | 4 | 2,2 (0,9–3,6) | 5,0 | 85,8 |

presence_penalty 0,5 ile v0.2 iki modda da önceden kayıtlı ölçütü geçiyor. Bu ayar aynı istem kümesinde dört aday (pp 0,5, pp 1,0, T 0,8, rp 1,05) arasından seçildi; bağımsız doğrulama için aşağıdaki GSM8K-TR tam set ve IFEval sonuçlarına bakın. Karşılaştırma için rakiplerin örneklemeli döngü oranı (düşünme kapalı, 1 tohum): KTS 0,0, Kıvılcım 0,0, SBC 0,9.

### presence_penalty 0,5'in doğruluğa etkisi (GSM8K-TR; örnekleme T 0,6, tohum 0)

| Koşu | n | Doğruluk | Strict | Token sınırına takılan | Ort. çıktı token |
|---|---:|---:|---:|---:|---:|
| Kapalı, greedy | 1.319 | 73,2 | 73,0 | 32 | 125 |
| Kapalı, örnekleme | 1.319 | 72,8 | 72,7 | 20 | 119 |
| Kapalı, örnekleme + pp 0,5 | 1.319 | 71,7 | 71,7 | 10 | 115 |
| Açık, greedy (ilk 400) | 400 | 74,5 | – | 74 | – |
| Açık, örnekleme (ilk 400) | 400 | 76,0 | 74,5 | 45 | 928 |
| Açık, örnekleme + pp 0,5 (ilk 400) | 400 | 79,5 | 78,8 | 28 | 771 |
| **Açık, örnekleme + pp 0,5 (tam set)** | 1.319 | **81,0** | 80,4 | 84 | 758 |

- Tam sette önerilen ayar 81,0 (%95 güven aralığı 78,8–83,1), greedy 77,1. Soru soru eşleştirilmiş McNemar testinde fark anlamlı (133'e 81, p ≈ 0,0005). Token sınırına takılan yanıtlar 227'den 84'e indi. Tek tohum.
- Düşünme kapalıyken maliyet 1–1,5 puan; güven aralığı içinde.
- "Strict": doğru ve token sınırına takılmamış (düşünme açıkken ayrıca `</think>` ile kapanmış) yanıt.

### presence_penalty 0,5'in talimat izlemeye etkisi (düşünme kapalı, tohum 0)

| Koşu | IFEval-TR prompt strict | IFEval-TR inst strict | MaXIFE-TR inst strict | MaXIFE en2tr inst strict |
|---|---:|---:|---:|---:|
| Greedy | 40,9 | 51,7 | 32,1 | 28,1 |
| Örnekleme | 41,1 | 50,8 | 33,0 | 30,1 |
| **Örnekleme + pp 0,5 (önerilen)** | 40,6 | 51,3 | 31,8 | 30,3 |

presence_penalty 0,5 talimat izlemeyi değiştirmiyor.

### GGUF quant'ları (llama.cpp b13394)

| Quant | Boyut (GB) | PPL | BF16'ya göre | tg128 tok/sn (A100) |
|---|---:|---:|---:|---:|
| BF16 (referans, yüklenmedi) | 18,07 | 5,241 | — | 71,8 |
| Q8_0 | 9,60 | 5,249 | +%0,1 | 109,9 |
| Q6_K | 7,42 | 5,276 | +%0,7 | 121,1 |
| Q5_K_M | 6,44 | 5,282 | +%0,8 | 128,2 |
| **Q4_K_M** | 5,53 | 5,297 | +%1,1 | 135,8 |
| IQ4_XS | 5,00 | 5,347 | +%2,0 | 165,6 |
| IQ3_M | 4,25 | 5,396 | +%3,0 | 136,6 |

- imatrix, eğitimde kullanılmayan ayrı bir temiz Türkçe metinle hesaplandı. Hepsi yayın eşiğimizi geçti (PPL ≤ BF16 × 1,08, örnek çıktılarda bozulma yok). HF ve llama.cpp tokenizer eşitliği 10 örneğin 10'unda sağlandı.
- Çoğu kullanıcı için varsayılan öneri Q4_K_M. Hız ölçümü yalnız A100'de yapıldı.
- Bilge pre-tokenizer desteği upstream llama.cpp'de var ([#34408](https://github.com/ggml-org/llama.cpp/pull/34408), 11 Aralık 2026); b13394 ya da daha yeni bir sürüm kullanın. Kendi GGUF'unuzu dönüştürecekseniz bu modelin tokenizer chkhsh değeri temel Bilge'ninkinden farklı; dönüştürücüdeki `bilge` girdisine alias gerekir (ayrıntı model kartında).
- **Ollama, LM Studio ve diğer llama.cpp tabanlı arayüzlerle test edilmedi.**

## 4. Önerilen ayar

| Parametre | Değer |
|---|---|
| temperature | 0,6 |
| top_p | 0,95 |
| top_k | 20 |
| presence_penalty | 0,5 |
| repetition_penalty | 1,0 (asla 1,0'dan büyük değil) |

Döngü ve doğruluk ölçümleri vLLM'de yapıldı. llama.cpp de `--presence-penalty` destekliyor, ama orada cezanın uygulandığı pencere farklı ve etkisini ölçmedik. transformers `generate` içinde presence_penalty bildiğimiz kadarıyla yok; düşünme açık ve uzun çıktılar için vLLM öneriyoruz.

## 5. Öğrenimler

### 5.1 Döngüyü veri filtresi az düzeltti

v0.2'de v0.1'deki düşünme döngüsüne karşı veri filtreleri ekledik: uzun, tekrarlı ve sonuçsuz düşünme izlerini eledik (düşünme token payı %34,8'den %29,3'e indi). Düşünme kapalıyken işe yaradı (greedy döngü 7,3 → 4,5, örneklemeli 1,8 → 0,7). Düşünme açıkken neredeyse hiç: örneklemeli döngü %6,0'dan yalnız %5,7'ye indi, greedy döngü 13,6'dan 14,5'e çıktı.

### 5.2 presence_penalty 0,5 çözdü

Aynı v0.2 ağırlıklarıyla yalnız örnekleme ayarını değiştirerek düşünme açık döngü %5,7'den %1,1'e, kesilme %6,2'den %1,6'ya indi; sağlık geçişi 86,1'den 91,4'e çıktı. Üstelik GSM8K-TR düşünme açık tam sette doğruluk 77,1'den (greedy) 81,0'a çıktı. Döngüyle karşılaşınca önce örnekleme ayarını ölçmek, yeni bir eğitim turundan çok daha ucuz.

### 5.3 repetition_penalty > 1, vLLM'de durma token'ını bastırıyor

vLLM'de repetition_penalty yalnız üretilen metne değil, istemdeki token'lara da uygulanıyor. Sohbet şablonunda her turun sonunda `<|im_end|>` (id 1) var ve bu token modelin durma işareti. Ceza bu token'ı da bastırınca model duramıyor: repetition_penalty 1,05 ile çıktıların %79,3'ü (kapalı) ve %83,2'si (açık) kesildi, sağlık geçişi %3,9 ve %1,7'ye düştü. Bilge-9B-base'in `generation_config` dosyasındaki 1,1 değeri de aynı tuzak; Bölüm 1'de GSM8K'yi sıfırlıyordu ([ogrenimler.md](ogrenimler.md), madde 1). Ersa-Bilge'nin `generation_config` dosyasında değer 1,0.

### 5.4 Hugging Face: gizli depolama kotası ve sunucu tarafı kopya

Bütün checkpoint'leri, adapter'ı, birleştirilmiş BF16 ağırlıkları, GGUF'ları, değerlendirme ve veri dosyalarını gizli bir yedek repoda tuttuk; repo ~100,6 GB'a ulaştı ve hesabın gizli depolama kotasını doldurdu. Public repoların bu kotaya sayılmadığını varsaydık (doğrulamadık). Yayında ağırlıkları yeniden yüklemek yerine gizli repodaki dosyaları public repolara **sunucu tarafında kopyaladık** (`huggingface_hub` ile `create_commit` + `CommitOperationCopy`): BF16 ağırlıklar (18,07 GB) ve altı quant dakikalar içinde kopyalandı, makineden yalnız README'ler ve `eval/` klasörü yüklendi. Önce küçük bir dosyayla (imatrix) kanarya kopyası yapıp boyut ve sha256'yı kaynakla karşılaştırdık. Kota dolu olduğu için yayından sonra bir repoyu yeniden gizliye çevirmek büyük olasılıkla reddedilir; sıralamayı buna göre planlayın.

İlgili not: Mac'ten HF'ye yükleme çok yavaştı (~1 saatte 2 GB). Colab'dan doğrudan yazma token'ıyla yükleme checkpoint başına 10–55 sn sürdü.

### 5.5 Colab: hareketsizlik, uyku ve checkpoint'ten devam

- Colab arayüz oturumu, hücre çalışmıyorsa hareketsizlikten düşüyor. Colab MCP üzerinden yapılan çağrılar etkinlik sayılmıyor. Mac uykuya geçince de oturum düşüyor.
- Gece boyunca runtime üç kez kaybedildi (bir kez hareketsizlik, iki kez Mac uykusu). Üçünde de HF'deki checkpoint'ten kaldığı yerden devam ettik (adım 407, 444, 555). Checkpoint'leri sık ve doğrudan Colab'dan HF'ye yazmak bu yüzden şart.
- Çözüm: kuyruk bitene kadar dönen bir bekleme hücresi çalıştırmak, oturumu "etkin" tutuyor.
- Eğitim betiğinin kendi HF push'u README metadata hatası verdi (`base_model` yerel bir yol olarak yazılmıştı); adapter'ı README'siz, ayrı bir yükleyiciyle yükledik.

### 5.6 llama.cpp artık Bilge'yi tanıyor

Bölüm 1'de llama.cpp, Bilge'nin pre-tokenizer'ını tanımıyordu ve [yama](../patches/) gerekiyordu. Bilge pre-tokenizer desteği 11 Aralık 2026'da [#34408](https://github.com/ggml-org/llama.cpp/pull/34408) ile upstream'e girdi; Ersa-Bilge GGUF'ları b13394 ile üretildi ve test edildi. Yama, bu desteği içermeyen eski llama.cpp sürümleri için hâlâ geçerli.

## 6. Sınırlar

- **Qwen3.5-9B birçok ölçütte açık ara önde** (GSM8K-TR 88,1'e karşı 73,2; IFEval-TR prompt strict 70,9'a karşı 40,9; MaXIFE-TR 67,9'a karşı 32,1). Matematik ve karmaşık talimat izleme öncelikliyse Qwen3.5-9B daha iyi bir seçim olabilir.
- **Karşılaştırma kapsamı dar:** Bilge tabanlı rakiplerden yalnız SBC, Kıvılcım ve KTS ölçüldü; "tüm Bilge türevleri" için bir iddiamız yok. Rakipler yalnız düşünme kapalı ölçüldü.
- **Düşünme açıkken greedy kod çözmede döngü riski var** (%14,5). Önerilen örnekleme ayarını kullanın ve düşünme açıkken en az 4.096 token bırakın.
- **Tek tohum:** presence_penalty'nin GSM8K-TR ve IFEval etkisi tek tohumla ölçüldü. Ayar, döngü ölçümündeki aynı istem kümesinde seçildi.
- **Sağlık geçişi düşünme açıkken v0.1'den biraz düşük** (77,8'e karşı 75,6, greedy).
- **Ölçülmeyen alanlar:** uzun bağlam, araç çağırma başarısı, genel bilgi testleri, kapsamlı güvenlik testleri ve halüsinasyon oranı. 9B'lık bir model olarak olgu hatası yapabilir.
- **Yalnız SFT;** tercih eğitimi (DPO vb.) yapılmadı.
- **GGUF yalnız llama.cpp b13394 ile test edildi** (PPL, tokenizer eşitliği, greedy ve düşünme kapalı örnek istemler). `--jinja` şablon yolu ve düşünme açık mod ayrıca test edilmedi. **Ollama test edilmedi.**

## 7. Atıflar ve lisans

- **Built with Bilge — https://bilge.gov.tr/license.** Model, Bilge Community License 1.0 (Apache 2.0 + BİLGEM ek şartları) kapsamında Bilge-9B-base temel alınarak yapıldı. Resmî bir TÜBİTAK BİLGEM ürünü değildir ve BİLGEM tarafından onaylanmamıştır.
- **Marul-SFT-TR:** Eğitim verisi, Ahmet Karakuş (Marul AI) tarafından hazırlanan [Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) veri setini içerir (Apache-2.0). **Bu veri setini üreten model kaynakta açıklanmamıştır.** Veri setindeki "Yedikule/Marul AI" kimlik ifadeleri ayıklandı ya da değiştirildi.
- **Distilasyon beyanı:** Claude, GPT ya da Gemini gibi kapalı ticari modellerin API çıktılarıyla bilerek distilasyon yapmadık. Marul-SFT-TR'nin üretici modeli açıklanmadığı için o kaynak adına bunu kesin olarak garanti edemiyoruz. Diğer sentetik veriler, veri kartlarına göre açık ağırlıklı modellerle üretilmiş setlerden geliyor.
- **Değerlendirme setleri:** [BILGEM-AI/GSM8K-TR](https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR), [bezir/IFEval_tr](https://huggingface.co/datasets/bezir/IFEval_tr), OPPO-Mente-Lab MaXIFE.
- **Rakip modeller:** SBC-Bilge-9B-Instruct (semihbceylan), Kivilcim-Bilge-9B-Instruct-TR (merterbak), KTS-Bilge-9B-Sohbet (AlperKTS), Turkish-Gemma-9b-T1 (ytu-ce-cosmos), Qwen3.5-9B (Qwen). Hepsi aynı betiklerle bizim ölçümümüz.
