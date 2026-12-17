# EquityLens ile yazılı sınava hazırlık

Önce bir şirket-yıl satırını ve hangi gün neyi bilebileceğini çiz. Sonra tahminin nasıl üretildiğini, en son da nasıl ölçüldüğünü açıkla. Aşağıdaki küçük aritmetik alıştırmaları kavramları göstermek içindir. Model performansları proje çıktılarından alınmıştır.

## 1. Öğrenme türleri

Denetimli öğrenmede her girdiye bir doğru cevap eşlik eder. Sınıflandırmada cevap bir kategori, regresyonda bir sayıdır. EquityLens'te 2018 ROE, borç ve sektör gibi girdiler X; 2019 fiyat değişiminin işareti veya büyüklüğü y olur. Bir satır bir hisse kodunun bir mali yılıdır. 4.980 farklı kod ile 22.076 satır ayrımını açıkla.

Denetimsiz öğrenme verilmiş hedef olmadan yapı arar. PCA varyans yönlerini, K-Means birbirine yakın gözlem gruplarını bulur. K-Means her noktayı en yakın merkeze atar, sonra merkezleri grup ortalamalarıyla günceller. Örneğin 1, 2, 8, 9 için merkezler 1 ve 8 ise ilk grup 1 ve 2, ikinci grup 8 ve 9 olur. Yeni merkezler 1,5 ve 8,5 olur. Kümeler değişmeyince durulur. Kareli uzaklık kullanıldığından ölçek ve uç değerler önemlidir. Küme etiketi otomatik bir fiyat yönü vermez. Bu projede kümeleme uygulanmadı.

## 2. Veriyi tanıma ve dönüştürme

EDA satır sayıları, sınıf oranları, eksik payı, kırılmalar ve birimlerin denetimidir. Histogram dağılımı, kutu grafiği çeyrekleri ve medyanı, korelasyon matrisi birlikte değişimi özetler. Her şeyi tek korelasyon matrisine sığdırmak yerine aynı ekonomik soruya yanıt veren değişkenleri karşılaştır.

- Eksik bir oran sıfırdan farklı bilgi taşır. Eğitim değerleri 2, 3, 100 ise ortalama 35, medyan 3 olur. Eksik yere medyan yazmak 100'ün etkisini azaltır. Eksikliğin kendisi sektörle ilişkiliyse bu yöntem de yanlı olabilir.
- Q1 = 2 ve Q3 = 6 ise IQR = 4 olur. Alt sınır 2 − 6 = −4 ve üst sınır 6 + 6 = 12 çıkar. 15 bir inceleme adayıdır. Projede IQR sayım içindir. Model girdilerinde eğitim yüzdeliklerine göre sınırlama yapılır. Hedefe bu işlem uygulanmaz.
- Min-max normalizasyonunda (x − min)/(max − min) kullanılır. x = 30, min = 10 ve max = 50 için 20/40 = 0,5 olur. Yeni bir değer 50'yi aşarsa sonuç 1'i aşabilir. Vektörü birim norma bölmek de başka bir normalizasyon biçimidir.
- Standardizasyon z = (x − ortalama)/standart sapma verir. 30, ortalama 20 ve sapma 5 için z = 2 olur. Standartlaştırma dağılımı kendiliğinden normal yapmaz. RobustScaler medyan ve IQR kullanır.
- Sektörlere 1, 2, 3 atamak sahte bir sıralama oluşturur. One-hot kodlama ayrı sütunlar açar. Bilinmeyen sektör handle_unknown ile bu blokta sıfırlar alır.
- Pearson doğrusal ilişkiyi, Spearman sıraların ilişkisini ölçer. Çoklu doğrusal bağlantıda bir girdi diğerlerinin yakın bir doğrusal birleşimidir. Katsayılar kararsızlaşabilir. İki oranın birlikte artması nedensellik göstermez.

## 3. Değişken üretimi, seçimi ve PCA

Feature engineering yeni ekonomik bilgi ifade eden dönüşüm kurar. Örneğin nakit 90, kısa vadeli borç 30, varlıklar 300 ise nakit tamponu (90 − 30)/300 = 0,20 olur. Varlıklar pozitif değilse oran boş kalır. Feature selection mevcut sütunlardan alt küme seçer. SelectKBest sınıf grupları arasındaki ve içindeki değişimi karşılaştıran F puanına göre 12 sayısal sütun seçti. Tek başına zayıf fakat birlikte yararlı değişkenleri kaçırabilir.

PCA merkezlenmiş girdi kovaryansının özvektörleri boyunca yeni dik eksenler oluşturur. Özdeğerler 6, 3, 1 ise toplam 10, ilk bileşen %60, ilk ikisi %90 açıklar. %95 için üçünü de almak gerekir. Projede standartlaştırılmış 29 değişken 23 bileşene indi. Ortalama açıklanan varyans %95,96, dengeli doğruluk %54,69 oldu. PCA hedefi görmediği için sınıfı ayıran düşük varyanslı bilgiyi kaybedebilir.

## 4. Doğrusal modeller

Doğrusal regresyon kare hatalar toplamını küçültür. Tahmin b + wx şeklindedir. b = 2, w = 3, x = 4 için tahmin 14 olur. Gerçek 10 ise artık −4 ve kare hata 16'dır. Ridge amaç fonksiyonuna αΣw² ekler. w = 3 ve α = 2 ise ceza 18 olur. Büyük α katsayıları küçültür, çok büyük α eksik uyuma yol açabilir. L1 mutlak değer cezası bazı katsayıları tam sıfıra indirebilir.

Lojistik regresyon sınıflandırıcıdır. Önce z = b + wX, sonra p = 1/(1+exp(−z)) hesaplanır. b = −1, w = 0,5, x = 4 için z = 1, p ≈ 0,731 ve 0,5 eşikle sınıf 1 olur. Gerçek sınıf 1 ise log kaybı −ln(0,731) ≈ 0,313'tür. Küçük C daha güçlü düzenlileştirme getirir. Doğrusal sınır karmaşık etkileşimleri kaçırabilir. Eğitimde sınıf ağırlıkları kararı ve skorun kalibrasyonunu değiştirir.

## 5. Komşuluk ve marj

KNN, eğitim gözlemlerine olan uzaklıkları hesaplar. (1,2) ve (4,6) arasında Öklid uzaklığı √(3²+4²) = 5, Manhattan uzaklığı 3+4 = 7 olur. En yakın üç komşu 1, 0, 1 sınıfındaysa eşit oyla 1 seçilir. Küçük k gürültüye duyarlı, büyük k aşırı düzgün olabilir. Ölçekleme yapılmazsa yüksek birimli sütun baskın olur. Regresyonda oy yerine hedeflerin ortalaması alınır.

SVM karar sınırına yakın destek vektörlerinin marjını büyütür. Büyük C eğitim hatalarını daha pahalı yapar. RBF çekirdeğinde exp(−γ‖x−z‖²) kullanılır. Uzaklığın karesi 4 ve γ = 0,25 ise benzerlik exp(−1) ≈ 0,368 bulunur. Büyük γ çok yerel sınırlar yaratabilir. Çok sayıda gözlemde eğitim pahalıdır. Projede arama yaklaşık 77 saniye sürdü. Karar skoru kendiliğinden olasılık değildir.

## 6. Karar ağaçları ve topluluklar

Bir düğümde 6 pozitif ve 4 negatif olsun.

1. Gini = 1 − (0,6² + 0,4²) = 0,48.
2. Entropi = −0,6 log₂(0,6) − 0,4 log₂(0,4) ≈ 0,971 bit.
3. Bir bölme solda 4 pozitif, sağda 2 pozitif ve 4 negatif bırakırsa sol saf olduğu için iki safsızlığı da sıfırdır.
4. Sağ Gini = 1 − (1/3)² − (2/3)² = 4/9. Ağırlıklı Gini = 0,4 × 0 + 0,6 × 4/9 = 0,267. Azalma 0,213.
5. Sağ entropi yaklaşık 0,918 olur. Bilgi kazancı 0,971 − 0,6 × 0,918 ≈ 0,420 bittir. Çocukları gözlem sayısıyla ağırlıklandır.

Derinlik, bölünme için asgari örnek ve yaprak büyüklüğü ağacın esnekliğini kontrol eder. Tek ağaç yorumlanabilir fakat örneklem değişimine hassastır. Bagging yerine koyarak örnekler, modelleri bağımsız eğitir ve birleştirir. Random Forest ayrıca her bölünmede değişken alt kümesi seçerek ağaçların benzerliğini azaltır. Ağaç skorları 0,6, 0,7 ve 0,2 ise ortalama 0,5 olur. Eşitlik durumunda kullanılan kütüphanenin sınıf sırası önemlidir.

Boosting ardışık modellerle hatayı düzeltir. Gradient Boosting kaybın negatif gradyanına yeni ağaç uydurur. Kare hata örneğinde başlangıç 10, gerçek 16, artık 6 ise ve yeni ağaç 6 verirse öğrenme oranı 0,1 ile yeni tahmin 10,6 olur. Ağaç sayısı ve derinliği gereğinden fazla arttığında aşırı uyum oluşabilir. Sınıflandırmada gradyan, seçilen sınıflandırma kaybına bağlıdır.

## 7. Değerlendirme ve sızıntı

Yüksek bias, karmaşık ilişkiyi yakalayamayan modelde eğitim ve doğrulama hatalarını birlikte artırır. Yüksek variance, veriye duyarlı modelde güçlü eğitim ve zayıf doğrulama sonucuyla görülebilir. Başlangıç ormanı %99,50 eğitim ve %55,24 doğrulama dengeli doğruluğu verdi. Sınırlanan orman %67,49 ve %56,33 verdi. Aradaki fark küçülürken doğrulama biraz arttı.

GridSearchCV tanımlı tüm adayları, RandomizedSearchCV seçilen sayıda örnek ayarı dener. Örneğin dört k değeri ve iki uzaklık tam çarpımla sekiz aday ve üç dilimde 24 eğitim üretir. Projede her öğrenen aile için üç özel ayar ve bir başlangıç koşusu vardır. Altı aile × dört ayar × üç dilim = 72 eğitim. Dummy ile toplam 75. Son yeniden eğitimler bu hesaba dahil değildir.

Zamansal doğrulama sonraki yılı, GroupKFold görülmemiş şirketleri sınar. Rastgele katmanlı bölme sınıf oranını korur ancak yılları karıştırır. İleriye bakış yanlılığı, 2018 raporu henüz yayımlanmadan 2019 başında kullanılabilir sayıldığında doğar. Fiyat değişimini girdi yapmak doğrudan hedef sızıntısıdır. Test medyanıyla doldurmak da sızıntıdır. Bu nedenle Pipeline her dilimde yeniden fit edilir. Test yalnız transform ve predict görür.

## 8. Gerçek test matrisini elle çöz

| Gerçek / Tahmin | 0 | 1 |
|---|---:|---:|
| 0 | TN 930 | FP 423 |
| 1 | FN 1046 | TP 1993 |

1. Accuracy = (930 + 1993)/4392 = %66,55.
2. Precision = 1993/(1993+423) = %82,49. Pozitif dediklerimin kaçı doğru?
3. Recall = 1993/(1993+1046) = %65,58. Gerçek pozitiflerin kaçını yakaladım?
4. Specificity = 930/1353 = %68,74.
5. Balanced accuracy = (0,6558+0,6874)/2 ≈ %67,16.
6. F1 = 2TP/(2TP+FP+FN) = 3986/5455 ≈ %73,07. Makro F1 iki sınıfın F1 ortalamasıdır. (0,4706 + 0,6874)/2 sınıf 0 F1'i vermez. Harmonik ortalama ile yaklaşık 0,5587 elde edilir. Sonuç (0,5587+0,7307)/2 = 0,6447.

ROC her eşikte yanlış pozitif oranına karşı duyarlılığı çizer. AUC pozitif bir örneğin negatif örnekten yüksek sıralanma olasılığını eşitliklere yarım puan vererek özetler. PR eğrisi kesinlik ve duyarlılığı karşılaştırır. Average Precision, duyarlılık artışlarıyla ağırlıklandırılmış kesinliktir. Kalibrasyonda yaklaşık 0,7 skor verilen grubun ne kadarının pozitif olduğuna bakılır. Brier ortalama (p−y)² değeridir. Gerçek 1 ve skor 0,8 ise katkı 0,04 olur.

## 9. Regresyon hataları

Aritmetik alıştırmasında gerçek değerler 2, 4, 6 ve tahminler 3, 4, 4 olsun.

1. Artıklar −1, 0, 2. MAE = (1+0+2)/3 = 1.
2. Kare hatalar 1, 0, 4. MSE = 5/3 ve RMSE = √(5/3) ≈ 1,291.
3. Gerçek ortalama 4. Toplam kare sapma 4+0+4=8. R² = 1−5/8 = 0,375.
4. Kare hata toplamı 8'i aşarsa R² negatiftir. Projede tüm modellerde görüldü. Mutlak kayıpta medyan, kare kayıpta ortalama en iyi sabittir.

## 10. Kaydetme ve sunma

Serialization, öğrenilmiş Python pipeline'ını joblib ile dosyada saklar. Deployment sırasında Streamlit güvenilen dosyayı aynı sürümlerle açar, doğru sütunları seçer ve tahmini gösterir. İstek sırasında yeniden eğitim hem yavaştır hem sonuçları değiştirebilir. Kaynağı belirsiz joblib dosyası açılmaz. Model açıklamasında permütasyon önemi, tek değişken karıştığında skorun ne kadar düştüğünü ölçer. Değişkenler ilişkiliyse önem paylaşılabilir. Bu sonuçtan nedensel yorum çıkarılmaz.

## 11. Yeni deneyleri yorumlama

- 2017 mali yılının fiyat etiketi 2018 sonunda tamamlanır. 2019 başında eğitim etiketi tamamlanmış olabilir. 2018 yıllık tabloları ise şubatta açıklanabilir. Yılları ayırmak girdi yayınını garanti etmez.
- Huber kaybı küçük hatalarda karesel, büyüklerde doğrusal davranır. Bu veri üzerinde Huber boosting MAE 182,02 ile medyan 181,41'in gerisinde kaldı. Dayanıklılık her veri kümesinde üstünlük vaat etmez.
- İşaretli logaritma ile Ridge için iyileşme yaklaşık (181,41 − 180,15) / 181,41 = %0,69. %1 eşiğini geçmedi. MAE yüzdesel değişimin biriminde ölçüldüğü için mutlak fark yaklaşık 1,26 yüzde puandır.
- Ormanda BA %56,33’ten %56,65’e çıktı. Artış yaklaşık 0,32 yüzde puan. Deneme sayısı arttıkça tesadüfen iyi görünen ayarlar bulunabilir. Bağımsız test yılı olmadan kesin üstünlük ilan edilmez.
