# StockTrend

Hisse senetlerinin finansal göstergelerinden sonraki yılın fiyat yönünü inceleyen makine öğrenmesi projesi.

**Ders:** Introduction to Machine Learning

**Öğretim üyesi:** Doç. Dr. M. Erdem İsenkul

**Öğrenciler:** Ali Kemal Dilek (1306230043), Göktuğ Doğan (1306220120)

## Problem ve veri seti

Proje, ABD şirketlerinin finansal göstergelerini kullanarak sonraki takvim yılındaki fiyat değişiminin pozitif olup olmadığını sınıflandırır. Ayrıca fiyat değişim yüzdesi için regresyon modellerini karşılaştırır.

Veri seti: [200+ Financial Indicators of US Stocks (2014–2018), Kaggle](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018). Veri edinme ve dosya bilgileri için [data/README.md](data/README.md) sayfasına bakın.

## Yöntem

- Veri şeması ve hedef sütunları denetlenir; yinelenen, geçersiz ve eksik değerler işlenir.
- Sayısal göstergeler sınırlandırılıp doldurulur; sektör bilgisi kategorik özellik olarak kodlanır.
- Logistic Regression, KNN, Decision Tree, Random Forest, SVM ve Gradient Boosting modelleri karşılaştırılır.
- Hiperparametreler `GridSearchCV` ve kronolojik doğrulama ile seçilir. 2018 verisi, 2019 değerlendirmesi için ayrılır.
- Sınıflandırma ve regresyon sonuçları `results/` altında saklanır. Ana uygulama 2019 tarihsel yön tahminini ve model ölçümlerini gösterir.

## Model performansı ve karşılaştırma

Sınıflandırma modelleri, her yıl yalnızca önceki yıllarla eğitilen 2015–2017 kronolojik doğrulama dilimlerinde karşılaştırıldı. Aşağıdaki değerler optimize edilmiş ayarların ortalama dengeli doğruluğu ve yıllar arasındaki standart sapmasıdır.

| Algoritma | Dengeli doğruluk (ortalama ± std.) |
|---|---:|
| Random Forest | **%56,33 ± 3,46** |
| SVM | %55,24 ± 3,58 |
| Gradient Boosting | %55,06 ± 1,91 |
| KNN | %55,02 ± 2,57 |
| Decision Tree | %54,52 ± 3,28 |
| Logistic Regression | %54,10 ± 3,27 |

Random Forest bu doğrulama ölçütünde en yüksek ortalamayı verdi. Yıllar arasında performansın değişmesi ve en iyi ortalamanın sınırlı olması, tek bir skorun tüm dönemlerde aynı başarıyı garanti etmediğini gösteriyor. Ayrıntılar: [sınıflandırma karşılaştırması](results/model_comparison.csv).

Regresyon modelleri sonraki yılın fiyat değişimini yüzde puan cinsinden tahmin etti. Kronolojik doğrulamadaki ortalama mutlak hata (MAE) şöyledir:

| Algoritma | MAE (yüzde puan) |
|---|---:|
| Medyan referansı | **181,41** |
| Gradient Boosting | 181,72 |
| KNN | 297,66 |
| Random Forest | 931,27 |
| Ridge | 4.114,60 |
| Linear Regression | 4.136,05 |

Medyan referansı ve Gradient Boosting en düşük doğrulama hatalarını verdi; regresyon modellerinin hiçbiri bu veri üzerinde fiyat değişimi tahmininde belirgin bir üstünlük sağlamadı. Ayrıntılar: [regresyon karşılaştırması](results/regression_cv.csv).

Ana uygulamadaki Extra Trees modeli, 2019 tarihsel döneminde %70,86 doğruluk ve %65,72 dengeli doğruluk elde etti ([ölçümler](results/study_03/history.json)). Bu dönem proje çalışmaları sırasında ayrıca incelendiğinden sonuç bağımsız, daha önce görülmemiş bir ileri dönem testi olarak yorumlanmamalıdır.

Bu çalışma tarihsel araştırmadır; canlı piyasa verisi veya yatırım önerisi sunmaz. Veri açıklama tarihleri ve şirketlerin geçmiş dönemlerdeki sürekliliği doğrulanamadığından sonuçlar gerçek zamanlı performans kanıtı değildir.

## Kurulum ve çalıştırma

Python 3.14 ve proje kök dizininde terminal kullanın.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Uygulamayı `http://localhost:8501` adresinde açın. macOS/Linux'ta sanal ortamı `python3.14 -m venv .venv` ile oluşturup `.venv/bin/python -m pip` ve `.venv/bin/python -m streamlit run app.py` komutlarını kullanın.

## Veriyi hazırlama ve modelleri eğitme

Ham veriyi Kaggle'dan indirip `data/raw/archive.zip` konumuna koyun. Hazır model dosyalarıyla veriyi ve uygulama çıktısını oluşturmak için:

```powershell
.\.venv\Scripts\python.exe restore.py
```

Modelleri ham veriden yeniden eğitmek için arşivi `data/raw/archive.zip` içine koyduktan sonra:

```powershell
.\.venv\Scripts\python.exe restore.py --raw-only
.\.venv\Scripts\python.exe train.py
```

## Testler

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Proje yapısı

- `app.py`, `src/` — Streamlit uygulaması, veri işleme ve modelleme kodu
- `data/` — Veri edinme yönergesi
- `models/` — Eğitilmiş modeller ve metadata
- `results/` — Model değerlendirme ve deney çıktıları
- `notebooks/` — Analiz defterleri
- `tests/` — Otomatik testler
- `report/` — Proje raporu ve ekleri
- `docs/` — Metodoloji, veri sözlüğü ve teknik çalışma rehberi
