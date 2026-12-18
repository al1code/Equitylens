# İkinci model çalışması

## Eğitim öncesi kararlar

2014–2017 mali verileri, her doğrulama yılında yalnız daha eski yıllarla eğitim. Aynı üç dilim ve aynı şirketler. 2018 mali verisi ile 2019 getirisi daha önce görüldü. Adaylar ve ayarları kaydedildikten sonra bu dönem yalnız tarihsel kontrol için açılır. Uygulamanın kayıtlı modelleri ayrı tutulur.

- Sınıflandırmada ana ölçüt yıllara eşit ağırlık veren dengeli doğruluk. Mevcut ormana göre en az 0,5 yüzde puan ve üç yılın en az ikisinde artış aranır. Ham doğruluk, makro F1 ve AUC ayrıca izlenir.
- Regresyonda ham yüzde değişim hatası kullanılır. Eğitim medyanına göre ortalama MAE en az %1 düşmeli ve en az iki yılda iyileşmeli. Testte uç kayıtlar dahil tüm gözlemler korunur.
- Eşiği geçenler arasında ana ölçüte göre en iyi aday, geçen yoksa araştırma için en iyi alternatif kaydedilir. Aynı dilimlerde ayar ve seçim yapıldığı için bu sayılar keşif amaçlıdır. Otomatik model değişimi yapılmaz.
- Yeni değişkenler aynı kod ve sektörde tam bir yıl önceki farklar, cari bilanço oranları ve aynı mali yılın sektör içi sıralarıdır. Sıralar tüm yıllık kesiti gerektirir. Açıklama tarihi bilinmediğinden gerçek zamanlı tahmin iddiası yoktur. Gelecek fiyatları, hedef sınıf ve şirket kodu model girdisi olmaz.

## İlk keşif turundan sonra

Ek paketler olmadan ilk turda Extra Trees 9 derinlikte %56,55 dengeli doğruluk verdi. İyileşme tek bir dilimde görüldü. İşaretli log dönüşümlü Ridge MAE değeri 180,06 oldu. Bu sonuçlardan sonra, tarihsel karşılaştırma açılmadan önce, yılların yön dağılımındaki değişime duyarlılığı ölçmek için Annual modelleri eklendi. Her eğitim yılı ve yön çifti aynı toplam ağırlığı alır.

## Sonuçlar

| Görev | Referans | En iyi araştırma adayı | 2015–2017 doğrulama | Yıl kazanımı | Eşiği geçti |
|---|---|---|---:|---:|---|
| Yön · BA | Forest | Annual-ExtraTrees-9 | %56,33 → %56,86 | 1/3 | Hayır |
| Değişim · MAE | Medyan | Ridge-balanced | 181,41 → 179,62 | 2/3 | Hayır |

Yön adayının ortalama BA artışı 0,53 yüzde puan olsa da yalnızca 2016'da BA iyileşti; gerekli iki yıl şartı sağlanmadı. Ridge-balanced MAE'yi %0,98 düşürdü; gerekli %1 sınırının az farkla altında kaldı. Dolayısıyla iki aday da seçim ölçütlerini geçmedi. Arayüzde en iyi araştırma alternatifi olarak gösterilirler; kayıtlı ana modellerin yerini almazlar.

2018 mali yılı/2019 fiyat yılı, seçim ve ayarlar kaydedildikten sonra yalnız tarihsel kontrol için açıldı. Yön adayında BA %67,16'dan %67,26'ya, doğruluk %66,55'ten %69,54'e, AUC 0,726'dan 0,743'e ve makro F1 0,645'ten 0,661'e çıktı. Regresyonda MAE 39,89'dan 39,82'ye inerken R² −0,057'den −0,062'ye geriledi. Tüm uç gözlemler değerlendirildi; sonuçlar 2019 üzerinde model seçmek veya başarı garantisi vermek için kullanılmadı.

## Ham getiriler ve veri güveni

Ham dosyalarda %1.000'i aşan yıllık değişim sayısı 2014→2015'te 20, 2015→2016'da 6, 2016→2017'de 14, 2017→2018'de 3 ve 2018→2019'da 2'dir. En büyük iki yerel örnek kaynak doğrulaması gerektiriyor:

- GNL'nin 2014→2015 getirisi %2.418.601. Aynı satırdaki piyasa değeri 58.941, toplam varlıkları 2,43 milyardır; 2015 satırında piyasa değeri 1,34 milyar ve bir sonraki getiri %0,93'tür. Bu ölçek farkı tek başına fiyat getirisinin yanlış olduğunu kanıtlamaz.
- JPT'nin 2016→2017 getirisi %1.321.281; 2016 ve 2017 satırlarının ikisinde de 29 ana finansal göstergenin hiçbiri gözlenmiyor. 2017 satırındaki sonraki getiri −%12,16'dır.

2016 doğrulama diliminde %1.000 üzerindeki 14 kayıt, medyan referansın toplam mutlak hatasının %91,5'ini oluşturuyor; MAE 379,81 iken medyan mutlak hata 19,95. Buna karşılık ayrılmış 2019 fiyat dönemindeki iki %1.000 üzeri kayıt medyan referansın toplam mutlak hatasının %2,88'i. Bu fark, regresyon değerlendirmesinin yıl ve aykırı gözlemlere duyarlı olduğunu gösterir.

Bu beş CSV getiri hedefinin kendisini içeriyor; kullanılan günlük fiyat serileri, bölünme/temettü ayarlamaları, tarihsel ticker eşlemesi ve finansalların açıklanma zamanı yok. Bu nedenle uç getirilerin gerçek fiyat hareketi mi, kurumsal işlem mi yoksa veri eşleşme hatası mı olduğu yalnız bu veriyle doğrulanamaz. Büyüklüğüne bakıp kayıtları silmedik veya test hedeflerini değiştirmedik.

**Sonraki veri kararı:** Mevcut veri setini kıyaslama tabanı olarak koruyup, sonuçları doğrulamak için daha uzun tarih aralığı, ayarlanmış günlük fiyatlar ve kurumsal işlem/ticker eşlemesi sağlayan ayrı bir veri sürümü hazırlamak gerekir. Yeni sürüm, mevcut tarih sıralı değerlendirmeyle karşılaştırılmalı; eski test dönemi model seçimine açılmamalıdır.

## Yöntem

30 yön ve 21 değişim adayı referansları ve eşit ağırlıklı ortalamaları içerir. Aday sayısı farklı algoritma sayısından yüksektir. Aynı algoritma için birkaç derinlik veya hedef dönüşümü denenir. Her ağaç ailesinde son ek olarak verilen sayı azami derinliktir. Forest+ aynı temel ormanı genişletilmiş girdilerle eğitir. Yön modelleri ham skoru 0,5 üzerinde olan şirketler için yükseliş tahmin eder.

29 oran ve sektör alanına 32 sayısal özellik eklenir. Bunların 9'u yıllık fark, 9'u sektör sırası, 14'ü bilanço büyüklüğü, kalitesi ve nakit akışıyla ilgili ölçümlerdir. Eğitim satırlarında %60'tan fazla eksik veya sabit olan değişkenler çıkarılır. Bu nedenle ilk dilimde geçmiş gerektiren farklar kullanılmaz. Medyanlar, uç değer sınırları ve ölçekleme yalnız geçmiş yıllardan öğrenilir.

Regresyonda log işaretli logaritmayı, clip eğitim hedefinin 2. ve 98. yüzdeliklerde sınırlandırılmasını gösterir. Center her eğitim yılının medyanını çıkarır, kalanı ±80 puanda sınırlar ve tahmine tüm eğitim döneminin medyanını ekler. Tahminler değerlendirmeden önce özgün birime döner. Ridge-balanced yalnız eğitimde yıl ve yön ağırlıkları kullanır. Medyan mutlak hata tipik hisseye ilişkin ek bir ölçüdür. Model seçimi tüm mutlak hataların ortalamasına dayanır.

Yön birleşimi Forest+, ExtraTrees-9 ve derinliği 3 olan dört boosting modelini içerir. Değişim birleşiminde ExtraTrees-center, Huber ve derinliği 3 olan dört boosting modeli kullanılır. Ağırlıklar eşittir. Süre sütunu ön işleme hariç eğitim ve tahmini, birleşim satırlarında üyelerin toplamını verir.

[Ayarlar ve veri özetleri](../results/study_02/parameters.json) · [Yıllık ölçümler](../results/study_02/folds.csv) · [Ortalama sonuçlar](../results/study_02/summary.csv) · [Tarihsel kontrol](../results/study_02/history.csv)

## Yıllar arasındaki fark

| Mali yıl → fiyat yılı | Şirket | Yükselen payı | Medyan değişim | %1.000'i aşan değişim sayısı | Bu satırların medyan modelinin mutlak hatasındaki payı |
|---|---:|---:|---:|---:|---:|
| 2015 → 2016 | 4.120 | %70,00 | %17,28 | 6 | %67,36 |
| 2016 → 2017 | 4.797 | %67,04 | %10,91 | 14 | %91,50 |
| 2017 → 2018 | 4.960 | %27,56 | −%13,34 | 3 | %21,53 |

Son dilimde yükselen hisse payı önceki yılın yarısından daha düşük. Bu yüzden her yılın iki sınıfına eşit önem veren dengeli doğruluk özellikle değerli. Regresyonda az sayıdaki şüpheli fiyat değişimi ortalama hatayı belirgin şekilde etkiliyor. Bu gözlemlerin hatalı olduğu tek başına büyüklüklerinden anlaşılamaz. Özgün fiyat serileri ve şirket kimlikleri doğrulanmadan değerlendirmeden çıkarılmadılar.
