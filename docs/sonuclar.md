# Ayrıntılı sonuçlar

Bütün ölçümler 2026-12-11 tarihinde Google Colab'de yapıldı. Ana koşu NVIDIA L4'te (23,7 GB, 12 vCPU), ön deneme T4'te. Ham sayılar [`results/`](../results) klasöründe, yöntem [yontem.md](yontem.md) dosyasında.

## 1. Doğruluk (BF16, lm-evaluation-harness 0.4.13)

| Görev | Shot | acc | acc_norm | Diğer | Std. hata |
|---|---:|---:|---:|---|---:|
| `tr_arc_challenge` (şık metni) | 0 | 43,34 | 44,62 | | ±1,45 |
| `tr_arc_challenge_mc` (harfli) | 0 | **73,72** | | | ±1,29 |
| `tr_gsm8k` | 5 | | | strict 52,54 · flex **52,62** | ±1,38 |
| `tr_hellaswag` | 0 | **59,33** | 66,67 | | ±1,25 / ±1,20 |
| `tr_piqa` | 0 | 71,65 | **72,03** | | ±1,05 |

### Model kartıyla karşılaştırma

| Benchmark | Model kartı | Bu çalışma | Fark |
|---|---:|---:|---:|
| ARC Challenge TR | 54,35 | 44,62 (şık metni) / 73,72 (harfli) | yönteme bağlı |
| GSM8K TR | 51,48 | 52,62 | +1,14 |
| HellaSwag TR | 58,40 | 59,33 (acc) | +0,93 |
| PIQA TR | 72,91 | 72,03 (acc_norm) | −0,88 |

GSM8K, HellaSwag ve PIQA farkları istatistik hata payı içinde, yani kartın iddiaları yeniden üretilebiliyor. Model kartı ARC için kullanılan yöntemi yazmıyor; kartın skoru iki formatımızın arasında kalıyor.

### Model kartındaki rakipler (kartın kendi rakamları)

| Model | Ort. | ARC TR | GSM8K TR | HellaSwag TR | PIQA TR |
|---|---:|---:|---:|---:|---:|
| **Bilge-9B-Base** | **59,29** | 54,35 | 51,48 | **58,40** | **72,91** |
| gemma-2-9b | 58,91 | **57,00** | 51,02 | 58,04 | 69,59 |
| Qwen3-8B-Base | 58,45 | 52,90 | **66,34** | 50,51 | 64,04 |
| glm-4-9b-hf | 56,63 | 49,57 | 56,56 | 54,27 | 66,10 |

## 2. Hız: transformers, saf BF16 (L4, sdpa)

| Prompt (token) | pp (tok/sn) | TTFT |
|---:|---:|---:|
| 128 | 1.386 | 92 ms |
| 512 | 2.685 | 191 ms |
| 1.024 | 2.912 | 352 ms |
| 2.048 | 2.777 | 738 ms |
| 4.096 | 2.621 | 1,56 sn |
| 8.192 | 2.457 | 3,33 sn |

| Bağlam derinliği | tg128 (tok/sn) |
|---:|---:|
| 0 | 13,78 |
| 1.024 | 13,54 |
| 4.096 | 12,93 |
| 8.192 | 12,01 |

| Eşzamanlı istek (128 prompt + 128 üretim) | Toplam (tok/sn) | İstek başına |
|---:|---:|---:|
| 1 | 13,7 | 13,7 |
| 2 | 26,2 | 13,1 |
| 4 | 52,1 | 13,0 |
| 8 | 101,6 | 12,7 |
| 16 | 194,2 | 12,1 |
| 32 | 340,9 | 10,7 |
| 64 | 588,0 | 9,2 |

GPU belleği en fazla 20,69 GB'a çıktı.

## 3. Hız: llama.cpp (L4, CUDA, `-ngl 99 -r 3`)

### GGUF dosyaları

| Sürüm | Boyut | Üretim süresi |
|---|---:|---:|
| BF16 | 18,07 GB | 116 sn (HF → GGUF) |
| Q8_0 | 9,60 GB | 79 sn |
| Q6_K | 7,42 GB | 116 sn |
| Q5_K_M | 6,44 GB | 170 sn |
| Q4_K_M | 5,53 GB | 169 sn |

Tokenizer doğrulaması: HF tokenizer ile yamalı llama.cpp, 5 Türkçe test cümlesinin 5'inde de birebir aynı token'ları üretti.

### llama-bench: pp ve tg, flash attention kapalı ve açık (tok/sn)

| Sürüm | FA | pp512 | pp2048 | tg128 |
|---|---|---:|---:|---:|
| BF16 | kapalı | 2.372 | 1.950 | 15,1 |
| BF16 | açık | 2.459 | 2.401 | 15,2 |
| Q8_0 | kapalı | 2.473 | 2.008 | 26,8 |
| Q8_0 | açık | 2.669 | 2.581 | 27,2 |
| Q6_K | kapalı | 2.068 | 1.747 | 33,4 |
| Q6_K | açık | 2.214 | 2.196 | 34,3 |
| Q5_K_M | kapalı | 2.268 | 1.868 | 38,1 |
| Q5_K_M | açık | 2.452 | 2.385 | 39,1 |
| Q4_K_M | kapalı | 2.350 | 1.923 | 43,3 |
| Q4_K_M | açık | 2.554 | 2.475 | 44,6 |

### Dolu KV cache ile (FA açık, tok/sn)

| Sürüm | pp512 @0 | tg128 @0 | pp512 @4K | tg128 @4K | pp512 @16K | tg128 @16K |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 619* | 15,0 | 1.659 | 14,6 | 1.512 | 13,2 |
| Q8_0 | 2.687 | 27,2 | 2.394 | 25,4 | 1.629 | 21,4 |
| Q6_K | 2.303 | 34,4 | 2.123 | 31,6 | 1.506 | 25,6 |
| Q5_K_M | 2.523 | 39,3 | 2.265 | 35,7 | 1.588 | 28,2 |
| Q4_K_M | 2.659 | 45,0 | 2.394 | 40,3 | 1.660 | 31,0 |

\* Tek seferlik sapma (muhtemelen ısınma). Aynı koşudaki diğer BF16 pp512 ölçümlerinin hepsi yaklaşık 2.400–2.460.

### llama-batched-bench: eşzamanlı istek (128 prompt + 128 üretim, FA açık)

Toplam üretim hızı (S_TG, tok/sn):

| Eşzamanlı | BF16 | Q8_0 | Q4_K_M |
|---:|---:|---:|---:|
| 1 | 14,8 | 27,1 | 44,4 |
| 2 | 28,7 | 51,3 | 83,2 |
| 4 | 56,2 | 98,3 | 154,2 |
| 8 | 110,7 | 195,3 | 295,5 |
| 16 | 207,4 | 367,5 | 502,3 |
| 32 | 370,7 | 606,7 | 825,6 |

## 4. Ön deneme: Tesla T4 (15,6 GB), bitsandbytes

Saf BF16 T4'e sığmıyor. Nicemlenmiş hâllerin sonuçları:

| Mod | Yükleme | Ağırlık | pp128 | pp512 | pp2048 | TTFT (512) | tg | 4 / 8 / 16 eşzamanlı | En yüksek bellek |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 8-bit | 91 sn | 10,22 GB | 512 | 1.120 | 1.239 | 443 ms | 4,65 | 17,6 / 31,5 / 54,9 | 11,14 GB |
| NF4 | 76 sn | 6,82 GB | 517 | 844 | 983 | 580 ms | 10,52 | 35,5 / 67,3 / 125,1 | 7,73 GB |

T4'te bitsandbytes 8-bit, NF4'ten iki kat yavaş üretiyor. T4'te çalıştırmak gerekirse llama.cpp ve Q4_K_M ya da Q5_K_M daha mantıklı.
