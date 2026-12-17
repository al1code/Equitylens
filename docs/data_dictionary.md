# Veri sözlüğü ve denetim

Her kaynakta başlıksız metin kodu, 221 sayısal finansal gösterge, metin sektör, kayan noktalı fiyat değişimi ve tam sayı Class bulunur. Yıllar arasında tek başlık farkı hedef yıldır. Panel 226 sütundur. Ana girdiler src/features.py içindeki GROUPS ve Sector ile sınırlıdır.

| Alan | Anlamı | Kullanım |
|---|---|---|
| ticker | İlk sütunun kırpılmış büyük harfli değeri | Eşleştirme ve filtreleme |
| year | Dosya adındaki mali yıl | Zaman bölmesi |
| Sector | 11 sektör | Eğitimde öğrenilen one-hot kategorileri |
| next_year_return | Sonraki yılın PRICE VAR [%] değeri, 5 değeri %5 demektir | Regresyon hedefi |
| Class | Fiyat değişimi kesinlikle pozitifse 1 | Sınıflandırma hedefi |
| score | Ormanın sınıf 1 için ham skoru | Kalibre edilmiş olasılık varsayılmaz |
| return_prediction | Eğitim medyanı, yüzde ölçeği | Referans |

results/columns.csv tüm alanları yıllara göre listeler. source kaynak adını, dtype okuma sonrası türü, missing boş payını, unique farklı gözlem sayısını, infinite sonsuz değer sayısını gösterir. constant en çok bir farklı değer, near_constant en sık gözlenen değerin dolu satırlardaki payı en az %99 demektir. Sayısal başlıklar kantillerdir. year eklenmiş sütundur ve tek dosyada sabittir. Denetim tablosundaki Class kaynağın özgün etiketidir. audit.csv içindeki positive temiz hedef sayısıdır. sectors.csv temiz panelin dağılımıdır.

PE ratio ile priceEarningsRatio gibi benzer isimler otomatik birleştirilmedi. Oranların iki sürümünde eksik payları farklı olabilir. Örneğin 2014 AAPL net kârı 39,51 milyar, hasılatı 182,795 milyar. Bölüm yaklaşık 0,216 olur ve Profit Margin alanıyla uyumludur. Ekranda %21,6 gösterilir. Her sağlayıcı formülünün ve bütün parasal alanların para biriminin doğrulandığı varsayılmaz. Kaynak yuvarlama ve sıfır kodlaması özellikle zarar dönemlerinde yorumu sınırlar.

## Yeni denetim alanları

Yerel data/processed/decisions.csv her özgün gözlem için kaynak satırı, özgün sınıf, düzeltilmiş sınıf, karar, %1.000 üstü hedef, zarar ve negatif öz kaynak bilgisini taşır. Bu veri sürümünde tam yinelenen satır yok. Sınıf düzeltmesi 25 kayıtta, eksi yüzde yüz altı dışlaması tek kayıttadır. quality.csv içinde observed alanı doldurma öncesindeki 29 ana göstergenin dolu sayısıdır. computed_roa, aynı kod ve sektörde ardışık iki pozitif aktif bakiyesiyle hesaplanır. roa_difference kaynak oran eksi hesaplanan orandır. Tekrarlanan ticker kalıcı ihraççı kimliği sağlamaz. Bu günlükler yereldir ve eğitim girdilerine eklenmez.
