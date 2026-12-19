# StockTrend

Hisse senetlerinin finansal göstergelerinden sonraki yılın fiyat yönünü inceleyen makine öğrenmesi projesi.

**Ders:** Introduction to Machine Learning

**Öğretim üyesi:** Doç. Dr. M. Erdem İsenkul

**Öğrenciler:** Ali Kemal Dilek (1306230043), Göktuğ Doğan (1306220120)

[GitHub deposu](https://github.com/al1code/StockTrend) · [Proje raporu (PDF)](report/report.pdf) · [Kurulum](#kurulum-ve-çalıştırma) · [Teknik sonuçlar](docs/teknik_sonuclar.md)

![StockTrend tahmin terminalinde AAPL için 2019 yön tahmini ve gerçekleşen fiyat değişimi](docs/stocktrend.png)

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

### 2019 için yön tahminleri

2018 finansal verilerini kullanarak 4.392 hissenin 2019 fiyat yönünü değerlendirdik. Ana ekranda [Extra Trees](results/study_03/history.json), senaryo analizinde [Random Forest](models/model_metadata.json) kullanılıyor.

| Model | Doğruluk | Dengeli doğruluk | Makro F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | %66,55 | **%67,16** | 0,6447 | 0,7264 |
| Extra Trees | **%70,86** | %65,72 | **0,6575** | **0,7432** |

Extra Trees 3.112 doğru kararla her hisseye yükseliş öngören kuralı (%69,19) 73 doğru karar farkla geçti. Random Forest yatay seyreden veya düşen hisselerin 930’unu, Extra Trees ise 708’ini doğru belirledi. Proje geliştirilirken 2019 sonuçları da incelendiği için bu tablo tarihsel bir karşılaştırma sunuyor.

### İlk sınıflandırma deneyi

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

### Regresyon deneyleri

İlk karşılaştırmada regresyon modelleri sonraki yılın fiyat değişimini yüzde puan cinsinden tahmin etti. Kronolojik doğrulamadaki ortalama mutlak hata (MAE) şöyledir:

| Algoritma | MAE (yüzde puan) |
|---|---:|
| Medyan referansı | **181,41** |
| Gradient Boosting | 181,72 |
| KNN | 297,66 |
| Random Forest | 931,27 |
| Ridge | 4.114,60 |
| Linear Regression | 4.136,05 |

[İlk karşılaştırmada](results/regression_cv.csv) en düşük doğrulama hatasını eğitim medyanı verdi. [Ek deneyde](results/refine/summary.csv) genişletilmiş girdiler ve işareti koruyan logaritmik hedef dönüşümüyle Ridge (α = 5.000) aynı doğrulama döneminde MAE’yi 181,41’den 179,59 yüzde puana indirdi.

[2019 değerlendirmesinde](results/refine/history.csv) bu Ridge modelinin MAE değeri 39,90, medyanınki 39,89 yüzde puandı. [Huber regresyonu](results/calibration/metrics.csv) 2019’da 38,75 yüzde puana ulaştı ancak önceki iki yılda medyanı geçemedi. Bu nedenle terminalde fiyat değişiminin büyüklüğü için tahmin sunulmuyor.

Bu çalışma tarihsel araştırmadır; canlı piyasa verisi veya yatırım önerisi sunmaz. Veri açıklama tarihleri ve şirketlerin geçmiş dönemlerdeki sürekliliği doğrulanamadığından sonuçlar gerçek zamanlı performans kanıtı değildir.

## Kurulum ve çalıştırma

Python 3.14 kullanın. Önce [Kaggle veri setini](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018) indirin. ZIP dosyasını açmadan `data/raw/archive.zip` olarak kaydedin. Alternatif olarak beş özgün CSV dosyasını doğrudan `data/raw/` altına koyabilirsiniz. Ham veri depoda bulunmaz.

Proje klasöründe PowerShell açın. Aşağıdaki komutlar hazır modellerle ilk kurulum içindir. Yalnızca güvendiğiniz kaynaktan alınmış joblib dosyalarını yükleyin.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe restore.py
.\.venv\Scripts\python.exe restore.py --check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Uygulamayı [yerel sunucuda](http://127.0.0.1:8501) açın. Sonraki açılışlarda yalnız son komut yeterlidir. macOS ve Linux için ilk komutta `python3.14 -m venv .venv`, diğer komutlarda yorumlayıcı olarak `.venv/bin/python` kullanın.

## İsteğe bağlı yeniden eğitim

İlk kurulumun ardından ana karşılaştırmayı tekrarlamak için aşağıdaki komutları kullanın. Her çalışma sonuçları ayrı bir `runs/` klasörüne yazar. Ana sayfanın sabit sonuçları korunur.

```powershell
.\.venv\Scripts\python.exe restore.py --raw-only
.\.venv\Scripts\python.exe train.py
```

`train.py` temel Random Forest ve regresyon deneyini çalıştırır. `direction.py` ana sayfadaki Extra Trees seçimini tekrarlar. `calibrate.py` varsayılan yön arşivini kullanarak olasılık dönüşümünü ve Huber karşılaştırmasını üretir. `research.py --history` ile yapılan ek karşılaştırma için `requirements-study.txt` gerekir. Notebook çalıştırmak için aynı ortama `nbclient` ve `ipykernel` kurun.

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
- `report/` — [StockTrend proje raporu (PDF)](report/report.pdf)
- `docs/` — Metodoloji, veri sözlüğü, teknik sonuçlar ve uygulama ekran görüntüsü
