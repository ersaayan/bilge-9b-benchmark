# Bilge-9B-base: SWOT analizi

Bu analiz, [sonuclar.md](sonuclar.md) dosyasındaki ölçümlere ve modelin kullanımında karşılaştığımız durumlara dayanıyor. Ölçmediğimiz konular (İngilizce, kod, nicemlemenin doğruluğa etkisi, uzun bağlam kalitesi) ayrıca belirtildi.

## Güçlü yönler (Strengths)

| | Dayanak |
|---|---|
| **Türkçe sağduyuda sınıfının önünde** | HellaSwag TR 59,3 ve PIQA TR 72,0; model kartındaki gemma-2-9b, Qwen3-8B-Base ve glm-4-9b'nin hepsinden yüksek |
| **Model kartı yeniden üretilebiliyor** | GSM8K, HellaSwag ve PIQA'da bağımsız ölçüm kartla 1–1,5 puan içinde, yani hata payında |
| **Şıklı sorularda güçlü** | ARC Challenge TR harfli formatta %73,7 |
| **Türkçeye uygun tokenizer** | 144k kelime dağarcığı; kesme işaretinden sonraki ekler ayrı ele alınıyor ("Ankara" + "'dır") |
| **Küçük ve hızlı** | L4'te Q8_0 (9,6 GB) tek kullanıcıya 27 tok/sn, 32 eşzamanlı kullanıcıya toplam 607 tok/sn; Q4_K_M 5,5 GB |
| **Ucuz donanımda çalışıyor** | Tek bir 24 GB GPU saf BF16 için yeter; nicemlenmiş hâli 16 GB'lık bir Mac'e sığar |
| **Akıcı Türkçe** | Kalite örnekleri doğal ve dil bilgisi açısından düzgün |
| **Değerlendirme altyapısı açık** | BİLGEM Türkçe ARC, GSM8K, HellaSwag ve PIQA veri setlerini de yayınlamış; çeviriler model jürili bir çeviri–eleştiri–düzeltme döngüsüyle yapılmış |

## Zayıf yönler (Weaknesses)

| | Dayanak |
|---|---|
| **Yalnız base model** | Talimat takip etmiyor, sohbet şablonu yok; asistan olarak kullanmak için ince ayar (SFT) gerekir |
| **Matematik orta seviyede** | GSM8K TR %52,6; Qwen3-8B-Base %66,3 |
| **Varsayılan üretim ayarı tuzaklı** | `generation_config.json` içindeki `repetition_penalty=1.1` greedy üretimde de uygulanıyor; GSM8K skorunu 0'a düşürüyor |
| **llama.cpp desteği yok** | GGUF dönüşümü pre-tokenizer yaması olmadan çalışmıyor; Ollama ve LM Studio kutudan çıktığı gibi kullanılamıyor |
| **Değerlendirme yöntemi belirsiz** | Model kartı shot sayısını, prompt'u ve metriği yazmıyor; ARC skoru formata göre 44,6 ile 73,7 arasında oynuyor |
| **Bilgi doğruluğu** | Kalite örneklerinde kendinden emin ama yanlış bilgiler gördük (örneğin Fırat'ın uzunluğu) |
| **Erişim engelli ve özel lisanslı** | Hugging Face'te lisans onayı gerekiyor; lisans "TÜBİTAK Bilge Community License" |
| **Ölçülmeyenler** | İngilizce, kod, uzun bağlam kalitesi ve nicemlemenin doğruluğa etkisi bu çalışmada ölçülmedi |

## Fırsatlar (Opportunities)

| | Neden |
|---|---|
| **Türkçe alan modeli için temel** | Müşteri destek, e-ticaret, kamu, hukuk ve sağlıkta ince ayar için güçlü ve ucuz bir başlangıç noktası |
| **Yerel kurulum ve veri gizliliği** | KVKK ya da sektör kuralları nedeniyle verinin dışarı çıkamadığı kurumlar için tek GPU'da çalışan bir Türkçe model |
| **Ucuz Türkçe NLP hatları** | Sınıflandırma, niyet tespiti, bilgi çıkarma ve özetleme; şıklı puanlama ya da few-shot ile ince ayarsız da kullanılabiliyor |
| **llama.cpp'ye resmî destek** | Buradaki yama upstream'e PR olarak gönderilirse Ollama, LM Studio ve mobil/edge tarafı açılır |
| **Türkçe değerlendirme standardı** | BİLGEM veri setleri ve buradaki sürüme sabitlenmiş lm-eval görevleri, Türkçe modelleri karşılaştırmak için ortak zemin olabilir |
| **Instruct ve chat sürümleri** | Aynı tabanın talimat takip eden bir sürümü, Türkçe açık asistan boşluğunu doldurabilir |

## Tehditler (Threats)

| | Neden |
|---|---|
| **Yeni nesil çok dilli modeller** | Model kartı 2024–2025 nesli rakiplerle kıyaslıyor; daha yeni açık modellerin Türkçesi bu farkı kapatabilir. Bunu ölçmedik |
| **Çeviri benchmark'ları** | ARC, GSM8K ve PIQA İngilizceden makine çevirisi; gerçek Türkçe kullanımı tam yansıtmayabilir (HellaSwag-TR ise Türkçe kaynaklardan üretilmiş) |
| **Karşılaştırmaların kırılganlığı** | Yöntem yazılmadan verilen skorlar (özellikle ARC) farklı ekiplerin sonuçlarını kıyaslanamaz hâle getiriyor |
| **Ucuzlayan API'ler** | Büyük modellerin API fiyatları düştükçe kendi sunucusunda çalıştırmanın maliyet avantajı azalıyor; asıl avantaj gizlilik ve kontrol olarak kalıyor |
| **Lisans koşulları** | Ticari kullanım ve yeniden dağıtım şartları, ürüne koymadan önce dikkatle okunmalı |

## Sonuç

Bilge-9B-base, **Türkçe odaklı bir ürünün temel modeli** olarak güçlü bir aday: Türkçe sağduyuda kendi sınıfının önünde, küçük, tek GPU'da hızlı ve model kartındaki iddialar büyük ölçüde doğrulanıyor. Ama hazır bir asistan değil. En verimli kullanım, kendi verinle ince ayar yapıp Q8_0 olarak tek bir L4'te ya da kurum içinde çalıştırmak.
