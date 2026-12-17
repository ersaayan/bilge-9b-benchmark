# Öğrenimler ve tuzaklar

Bilge-9B'yi çalıştırırken ve ölçerken karşılaştığımız, başkalarının da karşılaşacağını düşündüğümüz durumlar.

## 1. `repetition_penalty=1.1`, greedy üretimi de bozuyor

Modelin `generation_config.json` dosyası:

```json
{"do_sample": true, "temperature": 0.6, "top_p": 0.9, "repetition_penalty": 1.1}
```

`do_sample=False` verseniz de `repetition_penalty` bir logits işlemcisi olduğu için uygulanmaya devam ediyor. Few-shot matematikte sayılar ve kalıplar zaten tekrar ettiği için model cezalandırılıyor ve anlamsız çıktı üretiyor:

| Ayar | GSM8K TR (5-shot) |
|---|---:|
| Varsayılan (`repetition_penalty=1.1`) | **0,0** |
| `repetition_penalty=1.0` | **52,6** |

**Çözüm:** Matematik, kod, few-shot ve yapılandırılmış çıktı için `repetition_penalty=1.0` verin. lm-eval görevimizde bu ayar `generation_kwargs` içinde.

## 2. BOS token'ı

Tokenizer'ın post-processor'ı her girdinin başına `<|im_start|>` (id 0) ekliyor. lm-eval ise varsayılan olarak BOS eklemiyor. Modelin eğitim biçimine uymak için `add_bos_token=True` ile ölçtük. 20 örneklik ön denemede çoktan seçmeli skorlar BOS'tan belirgin etkilenmedi.

## 3. llama.cpp pre-tokenizer'ı tanımıyor

`convert_hf_to_gguf.py` "BPE pre-tokenizer was not recognized" hatası veriyor. Bilge'nin pre-tokenizer regex'i, llama3'ünkünün İngilizce kısaltma kuralları (`'s`, `'t`, `'re`…) çıkarılmış hâli:

```
[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Bu sayede "Ankara'dır" kelimesi `Ankara` + `'dır` olarak bölünüyor. [`patches/`](../patches) klasöründeki yama 3 dosyaya dokunuyor:
- `src/llama-vocab.h`: `LLAMA_VOCAB_PRE_TYPE_BILGE` enum değeri.
- `src/llama-vocab.cpp`: regex ve `tokenizer_pre == "bilge"` eşlemesi.
- `conversion/base.py`: tokenizer hash'i (`01afdd8e…24a6`) → `"bilge"`.

Yamayla HF ve llama.cpp, 5 Türkçe test cümlesinin 5'inde de aynı token id'lerini üretti. Cümleler arasında "Çekoslovakyalılaştıramadıklarımızdan mısınız?" ve kod da vardı.

> **Güncelleme (17 Aralık 2026):** Bilge pre-tokenizer desteği 11 Aralık 2026'da [#34408](https://github.com/ggml-org/llama.cpp/pull/34408) ile upstream llama.cpp'ye girdi; [bölüm 3](ersa_bilge_v02.md)'ün GGUF'ları b13394 ile üretildi ve test edildi (ince ayarlı modelin tokenizer hash'i farklı olduğu için dönüştürücüye alias eklendi). Bilge-9B-base'i bu sürümlerde yamasız dönüştürmeyi ayrıca test etmedik; yama eski sürümler için hâlâ geçerli.

## 4. ARC skoru formata çok bağlı

| Format | ARC Challenge TR |
|---|---:|
| `Soru: …\nCevap:` + şık metninin olasılığı (acc_norm) | 44,6 |
| Harfli şıklar + "Yanıt olarak yalnızca doğru seçeneğin etiketini yazın." + harfin olasılığı | 73,7 |
| Model kartı (yöntem yazmıyor) | 54,35 |

Türkçe model karşılaştırmalarında prompt ve metrik mutlaka yazılmalı; yazılmazsa sayılar kıyaslanamaz.

## 5. lm-eval: `--batch_size auto` üretimde çok yavaş

GSM8K'da `auto` seçeneği soruları tek tek üretti (soru başına 10–20 sn, toplam saatler). `--batch_size 16` ile 1.319 soru L4'te 46 dakika sürdü ve bellek yetti.

## 6. llama.cpp: `--no-mmap` artık yok

Güncel `llama-batched-bench`, `--no-mmap` bayrağını tanımıyor ve çıkış kodu 1 ile duruyor. Çıktıyı ayrıştıran kod sessizce boş tablo üretmişti. Alt süreçlerin çıkış kodunu her zaman kontrol edin.

## 7. Nicemleme ve hız (L4, llama.cpp)

- Prompt işleme hızı sürümler arasında neredeyse aynı (yaklaşık 2.400–2.700 tok/sn), fark üretim hızında çıkıyor.
- Tek kullanıcı üretim hızı: BF16 15, Q8_0 27 (1,8 kat), Q4_K_M 45 tok/sn (2,9 kat).
- Flash attention pp2048'i yaklaşık %20 hızlandırıyor, tg'yi değiştirmiyor.
- 16K bağlamda tg %12 (BF16) ile %31 (Q4_K_M) arasında düşüyor.
- T4'te bitsandbytes 8-bit (4,65 tok/sn), NF4'ten (10,5 tok/sn) iki kat yavaş.

## 8. Colab notları

- **GPU bulunabilirliği:** A100, L4 ve G4 seçildiğinde birkaç kez T4'e düştü. Colab MCP'nin `create_runtime` çağrısı da bu GPU'lar için `FAILED_PRECONDITION` döndü. L4 birkaç denemeden sonra alındı.
- **Secrets:** API ile oluşturulan runtime'larda `userdata.get()` çalışmıyor; Secrets yalnızca Colab arayüzünden çalışan notebook'larda okunabiliyor.
- **Arka plan işleri:** Derleme gibi uzun işleri `start_new_session=True` ile ayrı bir süreç grubunda başlatın; duraklatmak ya da durdurmak gerekirse yalnızca o grubu hedefleyin. `pkill -f 'c++'` gibi geniş bir desen, regex olarak neredeyse her süreçle eşleşir ve Jupyter sunucusunu da durdurur.
