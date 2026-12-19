# Deney protokolü

1. Veri sözleşmesi her yıl için başlık, fiyat yılı, sayısallık, tekil kod ve hedef koşullarını doğrular. Kimlik ve hedef sütunları beyaz listeye girmez. Fiyat değişimi yüzde puan ölçeğinde korunur. Eksi yüzde yüzün altı veya sonlu olmayan hedefler dışarıda kalır.
2. Eğitim 2014 ile başlar. Doğrulama yılları 2015, 2016 ve 2017'dir. Her seferinde daha eski mali yılların tamamı kullanılır. Bunlar sırasıyla 2016, 2017 ve 2018 fiyat hedeflerine karşılık gelir. Son test 2018 → 2019'dur.
3. Her aile aynı girdileri ve satırları kullanır. Her dilimde öğrenilen istatistikler yalnız o dilimin eğitim parçasına aittir. %60 eksik eşiği çoğunluğu dolgu olacak alanları sınırlayan bir tercihtir. 1. ve 99. yüzdelikler özellikle doğrusal ve mesafe tabanlı modelleri aşırı gözlemlerden korumayı amaçlar. Sabit sütunlar dolgu sonrasında da denetlenir.
4. Ana sınıflandırma ölçütü yıl bazında eşit ağırlıklı dengeli doğruluktur. Regresyon için MAE kullanılır. Eğitim skoru teşhis amaçlıdır. GridSearchCV her ailede üç geçerli adayı dener. Temel ayarlar ayrıca yarışır. Seçim sonuçları results/selection.json içinde test yüklenmeden kaydedilir.
5. İki kazanan geliştirme döneminin tamamında öğrenilir ve saklanır. Ana test ve önceden belirlenmiş referanslar karşılaştırılır. Test sonrası açıklamalar seçimi değiştirmez. Sonradan farklı eşik seçmek için bağımsız yeni test dönemi gerekir.
6. Ek deneyler lojistik regresyonla sınırlıdır. wide ham 221 değişkeni, main 29 alanı dener. correlation eşiği mutlak Spearman 0,90'dır. kbest ANOVA ile 12 değişken alır. PCA sayısal varyansın en az %95'ini tutar. engineered negatif öz kaynak ve (nakit − kısa vadeli borç) / varlıklar ölçülerini ekler. Varlıklar sıfır veya negatifse ikinci oran eksik kalır.
7. random ile group üçer dilim kullanır ve yılları karıştırır. group her kodu yalnız bir doğrulama dilimine atar. gap en yakın eğitim yılını çıkarır. matched ve lag yalnız ardışık yıllarda aynı sektörle eşleşen kodları kullanır. lag için t−1 göstergeleri t+1 fiyatını açıklar. Son iki karşılaştırma ikişer dilimlidir.
8. Orijinal veri kartına göre izleyen takvim yılının ilk ve son işlem günü arasındaki fiyat değişimi hedeftir. Son eğitim etiketi ancak Aralık sonunda bilinebilir. Raporların fiilî açıklanma zamanları ile sonradan düzeltmeleri yoktur. Gecikme sorunu azaltabilir ancak tam zaman uyumunu kanıtlamaz. Kaybolan kodlar ve veri kesitleri hayatta kalma yanlılığına yol açabilir. Temettü, maliyet ve günlük fiyat yolu olmadan portföy getirisi hesaplanmadı.

## Çıktılar nasıl okunur?

model_comparison.csv içindeki mean ve std doğrulama dilimlerinin ortalama ve nüfus standart sapmasıdır. train eğitim dilimi ortalamasıdır. seconds aday taramasını ve puanlamayı kapsar. regression_cv.csv içindeki sayılar pozitif MAE'dir. model_metadata.json içindeki reference başlangıç modellerinin test sonuçlarıdır. classification.test ana seçimin sonucudur. Logistic.csv ve Forest.csv geliştirme dönemi başlangıç modellerinin katsayı ve safsızlık önemlerini saklar. importance.csv ayrılmış testte seçili modelin karıştırma sonuçlarını saklar. SHAP için ilave bağımlılık kullanılmadı.

## Okuma

- [Kaggle veri kartı](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018)
- [SEC Form 10-K, A.2](https://www.sec.gov/files/form10-k.pdf)
- [Scikit-learn, çapraz doğrulama](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Scikit-learn, veri sızıntısı](https://scikit-learn.org/stable/common_pitfalls.html)
- [Scikit-learn, permütasyon önemi](https://scikit-learn.org/stable/modules/permutation_importance.html)

## Duyarlılık deneyleri

[Deney planı](experiment_plan.md) veri kapsamını ve model duyarlılığını ele alır. [Sınıflandırma](../results/study_01/classification.csv) ve [regresyon](../results/study_01/regression.csv) sonuçları her doğrulama yılı için ayrı kaydedildi. Referans 2018 → 2019 dönemi yeni deneylerde seçim için kullanılmaz. Yeni bir dış dönem gerekir.

Her aday bir sklearn clone kopyası alır. Eğitim öncesi 221 finansal başlık src/financial_columns.json ile doğrulanır. Her yeni runs/ klasöründe classification_candidates.json ve regression_candidates.json dosyaları results/ altındadır. delta, aday ortalaması eksi başlangıç ortalamasıdır. gap, ortalama eğitim skoru eksi ortalama doğrulama skorudur. MAE için daha düşük değer daha iyidir. Süreler saniyedir. manifest.json temel dosyaların SHA-256 özetlerini saklar. Sunumda gözlenen finansal gösterge yoksa skor gizlenir. Geçmiş deneyin referans kayıtları korunur.
