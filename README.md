# EquityLens

**Machine Learning Based Financial Analysis and Stock Performance Prediction Platform**

Introduction to Machine Learning · Doç. Dr. M. Erdem İsenkul · Finans · Aralık 2026

Öğrencilerin adları ve numaraları:
Ali Kemal Dilek - 1306230043    
Göktuğ Doğan - 1306220120

ABD hisselerinin 2014–2018 yıllarındaki finansal göstergeleriyle izleyen takvim yılının fiyat yönü ve yüzdesel değişimi incelenir. Uygulama tarihsel araştırma içindir. Canlı piyasa verisi, yatırım önerisi veya uygulanabilir portföy testi sunmaz.

## Ana sayfada yükseliş olasılığı

2019 yönü Extra Trees'in 0,48 ham skor eşiğiyle belirlenir. Skorun geçmişteki sınıflarla ilişkisini lojistik regresyonla modellediğimizde bu sınır yaklaşık %52,84 yükseliş olasılığına karşılık gelir. Gösterilen olasılık deneysel bir tahmindir. 2019 yön kararları değişmedi. Gerçekleşen değişim, fiyatın o yıl ne kadar değiştiğidir.

`python calibrate.py` önce 2015–2017 mali yılları için her dilimden önceki yıllarla eğitilen Extra Trees skorlarını üretir. Kalibrasyon ve Huber regresyonu için 2016–2018 fiyat yıllarındaki 13.877 örnek kullanılır. Her ara değerlendirmede yalnız daha eski skorlar kullanılır. 2019 etiketleri dönüşümün eğitimine katılmaz. Model ailesi önceki araştırmada seçildiğinden bu bir tarihsel kontroldür.

[Değerlendirme](results/calibration/metrics.csv) düşük Brier değerinin daha iyi olduğu olasılık ölçümünü ve yüzde puan cinsinden regresyon hatalarını içerir. 2019 Brier hatası 0,22725'ten 0,22943'e yükseldi. Huber modeli skorla yüzde değişim arasındaki ilişkiyi öğrenir. Hisse bazında yayın için bütün karşılaştırma yıllarında medyandan düşük MAE ve pozitif R² aranır. 2019 MAE 38,75 puana inse de R² negatif ve önceki iki yılın hataları medyandan yüksek olduğundan yüzde değişim tahmini yayınlanmadı.

Yeniden üretim çıktıları ayrı bir `runs/calibration_*` klasörüne yazılır. Uygulama yalnızca kayıtlı yön modeliyle eşleşen `results/calibration` dosyalarını kullanır. Dosyalar bulunmadığında veya eşleşmediğinde ham skor olasılık olarak gösterilmez.

## Ana veriyle son karşılaştırma

`python refine.py` ana veri setinde 25 yön ayarını ve medyan dahil yedi regresyon seçeneğini karşılaştırır. 2015–2017 mali yıllarındaki doğrulamada yön modelini değiştirmek için ortalama doğruluğun en az 0,5 puan yükselmesi, üç yılın en az ikisinde kazanım ve dengeli doğruluk ile makro F1 değerlerinin korunması aranır. En düşük yıllık doğruluğun 0,5 puandan fazla düşmesine izin verilmez. Bu koşulların tümünü sağlayan alternatif çıkmadı.

İşaretli log hedefli Ridge (α = 5000), doğrulama MAE değerini 181,41'den 179,59 puana indirdi. 2019'da MAE 39,90 oldu, medyan referansı 39,89 verdi. Bu aday araştırma sonucu olarak saklandı. Ana ekranda yalnız fiyat yönü gösterilir. [Doğrulama](results/refine/summary.csv) · [2019 karşılaştırması](results/refine/history.csv)

## 18 Aralık · 2019 yön tahmini

Ana sayfada bir hisse seçin. 2018 bilançosundan üretilen yön tahmini, gerçekleşen 2019 fiyat değişimi ve 2014–2018 geçmişi birlikte gösterilir. Örneğin 2018 fiyat değişimi 2017 mali kaydının hedefidir. 2018 bilançosundaki hedef 2019 yılına aittir. Fiyat düzeyleri veya gün içi fiyatlar mevcut değildir.

2019 testinde 4.392 kaydın 3.112'si doğru sınıflandırıldı. Ana sayfadaki Extra Trees modeli %70,86 doğruluk ve %65,72 dengeli doğruluk elde etti. Model olasılığı, geçmiş doğrulama dönemlerinden öğrenilen kalibrasyonla gösterilir. Tüm kayıtlar genel ölçümlere dahildir; 29 temel göstergenin tamamı eksik olan hissede bireysel tahmin gösterilmez.

**Seçim ve sınırlar.** [direction.py](direction.py) 2014–2017 mali yıllarında genişleyen eğitim pencereleriyle beş adayın beş eşiğini karşılaştırır. 0,50 eşikli önceki Extra Trees'e göre en az iki yılda ve ortalamada doğruluk artışı, makro F1 kaybı olmaması ve dengeli doğrulukta en fazla 0,5 puan kayıp aranır. Uygun adaylar arasında doğruluk, sonra dengeli doğruluk sıralanır. 2016, 2017 ve 2018 fiyat yıllarındaki doğruluklar sırasıyla %58,35, %67,00 ve %42,78 oldu. Ortalama %56,04. Önceki çalışmaların gördüğü 2019 yılı bağımsız bir ileri dönem testi değildir. Dört tohumda aynı dönemin doğruluğu %70,86–71,38 aralığındadır. Gösterilen tohum 42 olarak korunur.

[Doğrulama](results/study_03/folds.csv) · [Adaylar](results/study_03/summary.csv) · [Tekrarlı eğitim](results/study_03/stability.csv) · [2019](results/study_03/history.json)

Ana ortamda `python direction.py` ayrı bir `runs/direction_*` klasörüne yazar. Ana sayfa `results/study_03` içindeki doğrulanmış sabit sonuçları kullanır. Dosyalar doğrulanamazsa uyarı ile temel modele döner. Özel eğitim koşularında, senaryo ekranında ve temel model raporunda orijinal sınıflandırıcı korunur.

**17 Aralık güncellemesi.** [Deney eki](report/deney_eki.md) · [Deney planı](docs/experiment_plan.md) · [Geliştirme ölçümleri](results/study_01/). İlk modeller korunuyor. Yeni karşılaştırmalar yalnız 2014–2017 verilerini kullandı. 2018 → 2019 daha önce görülmüş tarihsel dönemdir. Tüm göstergeler boşsa şirket ekranında tahmin sunulmaz.

## Yön modeli denetimi

`Baslat.cmd --check` varsayılan pakette temel dosyaları doğrular, ardından güvenilir yerel Extra Trees modelini yükleyip 4.392 skoru yeniden hesaplar. Kod, yıl, hedef, sınıf, karar eşiği ve rapor ölçümleri arşivle eşleşmelidir. Eğitim girdilerine hedef sütunları aktarılmaz. Özel koşular ve olağan başlatma temel paket kontrolünü kullanır. Normal açılışta araştırma sonuçları eksikse mevcut yedek modele dönüş korunur.

`python audit_direction.py` ayrıca bir yıl eski bilançolarla yeniden eğitim yapar. [Gecikme deneyi](results/direction_lag.csv) her iki modelde de yalnız aynı kod ve sektörde ardışık iki yıl bulunan şirketleri kullanır. Her yıl önceki mali yıllarla yeniden eğitim yapılır. Extra Trees ve 0,48 eşiği sabit kalır. İki kolun eğitim ve değerlendirme örneklemleri aynıdır.

| Fiyat yılı | Hisse | Cari bilanço doğruluğu | Bir yıl eski bilanço doğruluğu |
|---|---:|---:|---:|
| 2017 | 4.118 | %62,87 | %62,02 |
| 2018 | 4.794 | %38,07 | %38,65 |
| 2019 | 4.374 | %71,90 | %71,56 |

Yılların eşit ağırlıklı ortalaması %57,61 ve %57,41. Dengeli doğruluk ortalamaları %56,49 ve %56,31. 2019 satırı farklı bir örneklemde yeniden eğitim içerir ve ana sayfadaki sonucun yerine geçmez. Dönemler arası fark, bilanço gecikmesinin etkisinden daha büyüktür. Kesin açıklama tarihleri bilinmediği ve dönemler daha önce incelendiği için bu çalışma gerçek zamanlı uygulanabilirliği kanıtlamaz.

## Yeni model deneyi

[İkinci çalışma](docs/study_02.md) kapsamındaki sonuçlar Model laboratuvarında, 2018 mali yılına ait hisse karşılaştırması senaryo ekranında yer alır. Kayıtlı sonuçları incelemek için ek paket gerekmez. Varsayılan modeller korunur.

Ham veriler hazırsa ikinci deneyi bağımsız olarak tekrarlamak için aşağıdaki komutlar kullanılabilir.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-study.txt
.\.venv\Scripts\python.exe research.py --history
~~~

Her çalıştırma ayrı bir `runs/research_*` klasörü oluşturur. `--history` olmadan yalnız geliştirme dönemi işlenir. Ek kütüphaneler kurulmadan çekirdek adayları denemek için `research.py --packages` kullanılabilir. Bu küçük deneyde birleşik modelin üyeleri de değişir. Varsayılan uygulama yalnızca `results/study_02` altındaki sabit karşılaştırmayı gösterir.

## Windows'ta hızlı açılış

Bu yol iki güvenilir joblib dosyası, model metadatası ve sonuç tabloları bulunan paket içindir. Git kopyasında aşağıdaki tam üretim yolunu kullanın.

1. Proje ZIP'ini normal bir klasöre çıkarın. 
2. [Kaggle veri setini](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018) indirin. 
3. Baslat.cmd dosyasını açın. Proje ortamı mevcutsa onu kullanır. Yeni bir konumda Python 3.14 ve internet erişimiyle .venv oluşturur ve paketleri kurar. Hazır modeller varsa uygulamayı yeniden eğitmeden başlatır. Tarayıcı açılmazsa http://127.0.0.1:8501 adresine gidin. Sunucuyu durdurmak için komut penceresinde Ctrl+C kullanın.

Yalnız kendi ürettiğiniz veya kaynağına güvendiğiniz joblib dosyalarını açın. Kaydedilmiş modeller Python 3.14.5, scikit-learn 1.9.1 ve NumPy 2.5.5 ile üretildi.

## Komut satırı

Proje kökünde Python 3.14 ile Windows PowerShell kurulumu aşağıdadır. macOS ve Linux için python3.14 ve .venv/bin/python yollarını kullanın.

~~~powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe restore.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless false
~~~

Başlatıcı eksik model gördüğünde eğitimi kendiliğinden başlatmaz. `Baslat.cmd --check` sunucu açmadan dosyaları kontrol eder ve hazır model varsa eksik paneli geri yükler. Modellerden biri eksikse eşleşen paketi geri getirin veya tam üretimi kullanın. Hash kontrolü dosya bütünlüğünü doğrular. Bilinmeyen kaynaktan gelen modelin güvenilirliğini kanıtlamaz.

## Tam yeniden üretim

Python 3.14 ortamını yukarıdaki ilk iki komutla kurun. İndirilenler altındaki archive.zip, data/raw/archive.zip veya beş ham CSV yeterli. Aşağıdaki işlem birkaç dakika sürebilir. Girdi sürümü denetlenir. Eğitim her çalışmada yeni bir dizine yazılır ve mevcut koşu adı tekrar kullanılmaz. Ana eğitim, aday seçimi, tarihsel karşılaştırma, ek deneyler ve grafikler sırayla otomatik çalışır.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py restore.py --raw-only
& $py -m src.data_processing
$env:EQUITYLENS_RUN = "train_" + (Get-Date -Format "yyyyMMdd_HHmmss")
& $py train.py
& $py restore.py --check
& $py -m unittest discover -s tests -v
.\Baslat.cmd
~~~

Koşu adı bu terminalde seçili kalır. Aynı koşuyu başka bir terminalde açmak için `$env:EQUITYLENS_RUN = "koşu_adı"` satırında runs/ altındaki gerçek klasör adını yazın. İsimde ASCII harf, rakam, tire ve alt çizgi kullanın. İlk modellere dönmek için `Remove-Item Env:EQUITYLENS_RUN -ErrorAction SilentlyContinue` çalıştırın. Bu komut yalnız terminal değişkenini kaldırır. Notebook'lar da seçili koşuyu kullanır. Yeni deneyde kısmi klasör kaldıysa yeni ad seçin.

`python study.py` yalnız geliştirme yıllarında ek orman ve regresyon deneyleri üretir. Kayıtlar runs/study_*/ altında saklanır. Başlatıcı bir deney sonucunu otomatik olarak etkinleştirmez. Model laboratuvarındaki sabit çalışma sonuçları results/study_01 içindedir. Bu klasördeki iki *_candidates.json dosyası ana eğitimin yeniden üretimindeki tüm adayları, classification.csv ve regression.csv ek duyarlılık deneylerini içerir.

Notebook için aynı ortama jupyterlab ve ipykernel ekleyin. notebooks altındaki dosyaları temiz çekirdeklerde açın. İlk raporun PDF ve TeX sürümleri korundu. Güncel değerlendirme için [rapor ekini](report/deney_eki.md) de okuyun.

## Veri ve yöntem

22.077 ham kayıt arasından fiyat değişimi −%100'ün altında olan tek satır çıkarıldı. Sıfır değişimli 25 etiket düzeltildi. 4.980 kod ve 11 sektör için 22.076 satır kaldı. Sınıf 1 fiyat artışı, sınıf 0 sıfır veya düşüştür. Birincil girdiler 29 finansal gösterge ve sektördür. Şirket kimliği, yıl, Class ve fiyat değişimi ana modelin dışında tutulur.

Her eğitim diliminde yüksek eksik oranı ve sabitlik denetlenir. Sayısal göstergeler eğitim yüzdeliklerinde sınırlanır ve medyanla, sektör modla doldurulur. One-hot kodlama ve modele bağlı standartlaştırma Pipeline içinde uygulanır. 2015, 2016 ve 2017 doğrulama yıllarının her biri için daha eski mali yıllar eğitimde kullanılır. GridSearchCV adayları seçer. 2018 finansalları ve 2019 hedefleri seçim bitene kadar ayrılır.

| Sınıflandırıcı | Başlangıç BA | Arama BA | Arama std. |
|---|---:|---:|---:|
| Logistic Regression | 0,5469 | 0,5410 | 0,0327 |
| KNN | 0,5362 | 0,5502 | 0,0257 |
| Decision Tree | 0,5276 | 0,5452 | 0,0328 |
| Random Forest | 0,5524 | **0,5633** | 0,0346 |
| SVM | 0,5550 | 0,5524 | 0,0358 |
| Gradient Boosting | 0,5515 | 0,5506 | 0,0191 |

BA dengeli doğruluktur. Arama sonuçları başlangıçtan ayrı tutulur. En yüksek ortalama 100 ağaçlı, derinliği 6 ile sınırlı Random Forest modelindedir.

2019 testinde seçilen Random Forest modeli %66,55 doğruluk, %67,16 dengeli doğruluk, 0,6447 makro F1 ve 0,7264 ROC-AUC elde etti. Ana sayfa, ayrıca doğrulanan Extra Trees tahminlerini gösterir. Regresyonda medyan, doğrusal, Ridge, KNN, orman ve boosting karşılaştırıldı. Doğrulama MAE'siyle eğitim medyanı seçildi. Test MAE 39,89 yüzde puan ve R² −0,057 oldu.

![Gerçek test döneminin ROC, PR ve kalibrasyon eğrileri](results/figures/curves.png)

Kalibrasyon grafiği ham skorların doğrudan olasılık gibi okunmaması gerektiğini gösterir. 4.392 test kodunun yalnız 17'si yeni. Açıklama tarihleri, sonradan düzeltmeler, kaybolan şirketler ve fiyat ayarlamaları doğrulanamıyor. Tek yıllık sonuçlar yeni yıllara doğrudan genellenemez.

## Uygulama ve sunum akışı

Piyasa özetinde yıllar arasındaki sınıf dengesini inceleyin. Hisse tarayıcıda sektör ve oranlarla filtreleyip CSV alın. Şirket analizinde geçmişi okuyun. Tahmin ekranında 2018 ile bir eğitim yılını karşılaştırın. Karşılaştırma ekranında en fazla üç şirketi seçin. Laboratuvarda test matrisini, ek deneyleri ve regresyonu açın. Model açıklamasında karıştırma önemlerini okuyun. Senaryoda tek bir oranı değiştirin. Tarihsel değerlendirmede hatalı kayıtları süzün.

## Dosya haritası

| Konum | İçerik |
|---|---|
| app.py, src/visualization.py | Streamlit ve Plotly arayüzü, çevrimdışı Altair alternatifi |
| train.py, src/ | Panel denetimi, ön işleme, seçim, metrikler |
| experiments.py, analysis.py | PCA, grup, gecikme, seçilim ve açıklama deneyleri |
| data/ | [Veri edinme ve lisans](data/README.md) |
| notebooks/ | Üç açıklamalı Jupyter defteri |
| models/ | İki kaydedilmiş pipeline ve metadata |
| results/ | CSV tabloları, parametreler, çizimler |
| tests/ | Çekirdek işlem ve arayüz testleri |
| report/ | [Rapor](report/report.pdf) ve LaTeX kaynağı |
| docs/ | [Yöntem ve kaynaklar](docs/methodology.md), [veri sözlüğü](docs/data_dictionary.md), [oranlar](docs/financial_indicators.md), [sınav rehberi](docs/ml_study_guide.md), [prova](docs/technical_questions.md) |

## Doğrulama ve sınırlar

Python 3.14.5 ile yerel paket önbelleğinden temiz sanal ortam kuruldu. Hazır modellerden geri yükleme ve ham veriden yeniden eğitim doğrulandı. Üç notebook bağımsız Jupyter çekirdeklerinde çalıştırıldı. 43 test, dört ana bölüm, filtreleme, CSV içeriği, eksik profil, senaryo sıfırlama, hata türü ve model bütünlüğünü kapsıyor. Yerel Streamlit sağlık kontrolü ve Windows başlatıcısının --check modu denendi. Tarayıcı erişim bağlantısı kurulamadığı için görsel düzen, mobil kullanım, gerçek dosya indirme ve otomatik tarayıcı açılışı doğrulanamadı. İnternetten temiz kurulum ve XeLaTeX derlemesi sınanmadı.

Ham veri, karar günlükleri, işlenmiş panel, satır tahminleri ve runs/ klasörü yerel kalır. Git için model ağırlıkları dışarıda bırakılır. Ağırlıklar olmadan çalıştırmak için tam yeniden üretimi izleyin. İlk raporun model ve metrikleri özgün sürüme aittir.
