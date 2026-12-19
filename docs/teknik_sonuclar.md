# StockTrend · Teknik sonuçlar

## Hangi sonuç hangi modele ait?

[İlk karşılaştırmada](../results/model_comparison.csv) altı sınıflandırıcı ve bir referans değerlendirildi. 2015, 2016 ve 2017 mali yıllarının her biri için yalnız daha önceki yıllar eğitimde kullanıldı. GridSearchCV ile seçilen Random Forest üç dilimde ortalama %56,33 dengeli doğruluk elde etti. Senaryo ve temel laboratuvar ekranlarındaki sonuçlar bu modele aittir.

Ana sayfada [ayrı bir deneyle](../results/study_03/summary.csv) seçilen Extra Trees kullanılır. Temel 29 finansal gösterge ve sektöre 32 özellik eklenmiştir. Eğitimde değişkenlerin kullanılabilirliği ayrıca kontrol edilir. 150 ağaç, azami derinlik 9, yaprak başına en az 15 gözlem ve yıl ile sınıf çiftlerine göre ağırlıklandırma kullanılır. Karar eşiği 0,48'dir. Doğrulamada yıllara eşit ağırlık verildiğinde ham doğruluk %56,04 ve dengeli doğruluk %56,85'tir.

## Veri ve tarihsel değerlendirme

[Veri denetimi](../results/audit.csv) 22.077 ham satırdan fiyat değişimi −%100'ün altında olan bir satırın çıkarıldığını gösterir. Sıfır değişimli 25 sınıf etiketi düzeltildi. 4.980 hisse kodu ve 11 sektörden 22.076 satır kaldı. Eğitimde 2014–2017 mali yıllarından 17.684 satır kullanıldı. 2018 finansal verileri 2019 fiyat yönüyle karşılaştırıldı. Hedef, pozitif değişimde 1, yatay veya negatif değişimde 0'dır.

| 2019 fiyat yılı | Doğruluk | Dengeli doğruluk | Makro F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Her zaman yükseliş | %69,19 | %50,00 | 0,4090 | 0,5000 |
| Random Forest | %66,55 | %67,16 | 0,6447 | 0,7264 |
| Extra Trees | %70,86 | %65,72 | 0,6575 | 0,7432 |

[Extra Trees](../results/study_03/history.json) 4.392 hisseden 3.112'sinin yönünü doğru tahmin etti. Sürekli yükseliş tahminine göre 73 ek doğru karar verdi. [Random Forest](../models/model_metadata.json) daha yüksek dengeli doğruluk sağladı. Tüm temel oranları eksik olan 29 hisse toplu değerlendirmede yer alır, bireysel tahmin ekranında bu hisselere skor gösterilmez.

| Model | Doğru negatif | Yanlış pozitif | Yanlış negatif | Doğru pozitif |
|---|---:|---:|---:|---:|
| Random Forest | 930 | 423 | 1.046 | 1.993 |
| Extra Trees | 708 | 645 | 635 | 2.404 |

## Olasılık ve yüzde değişimi

[Kalibrasyon ölçümleri](../results/calibration/metrics.csv) 2019 Brier hatasının 0,22725'ten 0,22943'e çıktığını gösterir. Düşük değer daha iyidir. Yükseliş olasılığı deneyseldir ve fiyat değişiminin büyüklüğünü ifade etmez. Ham skor eşiğinin olasılık karşılığı yaklaşık %52,84'tür.

[İlk regresyon karşılaştırmasında](../results/regression_cv.csv) eğitim medyanı en düşük doğrulama MAE değerini aldı. 2019'da medyanın ortalama mutlak hatası 39,89 yüzde puan, Huber regresyonunun 38,75 yüzde puandır. Huber önceki iki yılda medyanı geçemedi ve 2019 R² değeri −0,0496 oldu. Uygulamada şirkete özgü değişim tahmini sunulmaz.

## Bulguların yorumu

[StockTrend raporunun](../report/report.pdf) 6. sayfasındaki hata matrislerine göre Extra Trees, Random Forest’a kıyasla yükselen hisselerde 411 fazla, diğer sınıfta 222 daha az doğru karar verdi. Toplamda 189 ek doğru karara ulaştı. İki sınıfın başarı oranlarına eşit ağırlık verildiğinde Random Forest öne çıktı.

[Skor sıralamasında](../results/study_03/predictions.csv) en düşük skorlu 440 hissenin 175’i (%39,8), en yüksek skorlu 440 hissenin 414’ü (%94,1) yükseldi. Bu oranlar 2019’da gruplar içinde gerçekleşen yükseliş sıklığını gösterir. Rapordaki [değişken önemleri](../results/importance.csv) yalnızca Random Forest için hesaplandı.

2019 proje geliştirilirken de incelendi. Finansal tabloların ilk yayımlanma tarihleri ve sonraki düzeltmeler doğrulanamadığı için yeni yıllardaki başarıyı ek testlerle ölçmek gerekir. [Gecikmeli bilanço deneyinde](../results/direction_lag.csv) aynı hisse kodu ve sektörle iki yıl üst üste gözlenen 4.374 hissede dengeli doğruluk, 2018 bilançosuyla %64,09 ve bir yıl önceki bilançoyla %63,38 oldu.
