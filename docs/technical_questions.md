# Yazılı prova ve proje savunması

Bunlar çalışma sorularıdır. Önce yanıtları kapatıp kısa birer cevap yazın.

| Soru | Cevap anahtarı |
|---|---|
| Neden hisse başına tek satır yok? | Her şirket birden çok mali yılda gözlenir. Anahtar ticker ve yıldır. |
| 2017 dosyasının hedefi hangi dönem? | 2018'in ilk ve son işlem günü arasındaki fiyat değişimi. |
| Yüzde sıfır hangi sınıf? | Pozitif olmadığı için 0. Kaynakta 25 satır düzeltildi. |
| Neden tüm boşlukları sıfır yapmadın? | Eksik veri ekonomik bir sıfır anlamına gelmez. Medyan eğitimden öğrenildi. |
| Sınırlama niçin testten öğrenilmez? | Test dağılımı eğitimi yönlendirir. |
| 2015 finansallarını doğrularken 2016 finansalları kullanılabilir mi? | Hayır. Yalnız 2014 finansalları eğitimdedir. |
| Neden bir yıl boşluk denendi? | Son eğitim hedefinin tamamlanma zamanı ile tahmin anı arasındaki yakınlığı incelemek için. |
| Gecikme ile boşluk aynı işlem mi? | Gecikme girdinin mali yılını geri alır. Boşluk en yakın eğitim dönemini atlar. |
| GroupKFold neden tek başına yeterli olmaz? | Aynı kodu ayırır ama gelecekteki yıllar eğitimde bulunabilir. |
| Ağaçta Gini ve entropi ne zaman sıfır? | Bir düğüm tamamen tek sınıftan oluştuğunda. |
| SVM'de C artarsa ne beklenir? | İhlaller daha ağır cezalandırılır. Aşırı uyum riski yükselebilir. |
| KNN'de k neden çok küçük seçilmez? | Gürültüye ve tekil örneklere duyarlılık artar. |
| PCA ve SelectKBest farkı? | PCA yeni eksen üretir. SelectKBest hedefle ilişkiye göre özgün sütun seçer. |
| Rastgele ormanda iki rastgelelik nedir? | Bootstrap satır örneklemesi ve düğümlerde değişken alt kümesi. |
| Boosting ile bagging farkı? | İlki kaybı sırayla düzeltir. İkincisi ayrı modellerin çıktısını birleştirir. |
| Referans daha yüksek doğruluk aldığı hâlde orman neden seçildi? | Önceden belirlenen ölçüt dengeli doğruluktur. Referans sınıf 0'ı hiç yakalamaz. |
| 423 hangi hatadır? | Gerçekte 0, tahmin 1. Yanlış pozitif. |
| 1046 sayısı hangi ölçüyü düşürür? | Kaçan pozitifler duyarlılığı düşürür. |
| 0,726 AUC, %72,6 doğru tahmin anlamına gelir mi? | Hayır. Sıralama ayrımını ölçer. |
| Testte Boosting daha düşük MAE verdi. Neden model değişmedi? | Testten seçmek iyimser yanlılık yaratır. Doğrulamada medyan kazandı. |
| Medyanın negatif R² alması nasıl mümkün? | Test ortalamasının toplam kare hatası daha küçüktür. |
| Üretime geçmek için ne eksik? | Gerçek yayın tarihleri, revizyon geçmişi, kalıcı kimlikler, daha çok test yılı ve dağılım takibi. |
| Kullanıcı 200 sütun girmek zorunda mı? | Hayır. Hisse-yıl seçimi girdileri getirir. Senaryoda bir gösterge değişir. |
| İlk üç önem sırası hangi veri üzerinde? | 2018 test girdilerinde sektör, hisse başına faaliyet nakdi ve kazanç verimi. |

## Hesaplama provası

1. Gerçek matrisi rehbere bakmadan çizip kesinliği, duyarlılığı ve dengeli doğruluğu hesaplayın. Kontrol değerleri %82,49, %65,58 ve %67,16.
2. 2015–2017 doğrulama skorlarını 0,5791, 0,5954 ve 0,5153 kabul edip ortalamayı bulun. Toplam 1,6898, sonuç 0,5633.
3. Sınıf sayıları 3 ve 1 olan bir düğümü iki saf çocuğa bölerseniz Gini azalması 1−(0,75²+0,25²) = 0,375 olur. Entropi kazancı yaklaşık 0,811 bittir.
4. Bir göstergeyi değiştirince skorda 0,04 artış görüldüğünde neden yatırım getirisi artışı iddia edilemez? Modelin verdiği skor, kalibrasyon ve nedensellik ayrı kavramlardır.

## Ek prova

1. Bir kodun 29 oranı da boşsa orman nasıl skor verebilir? Medyan doldurma ve sektör kodu bir girdi vektörü oluşturabilir. Bu durumda arayüz şirket tahmini sunmaz.
2. Bir önceki yılı eşleştirmek için neden yalnız sıralama yeterli olmayabilir? Aradaki yıl eksikse sıradaki önceki gözlem iki yıl eski olabilir.
3. Adaylar aynı Python model nesnesini kullanırsa ne olur? Parametre değişikliği diğer adayı etkileyebilir. Bağımsız kopyalar bu etkiyi önler.
4. İki kayıt kare hatanın yarısını oluşturuyorsa ne yaparsın? Kaynağı araştırır, özgün hedefleri saklar, MAE ve RMSE ile dayanıklı kayıpları aynı dilimlerde karşılaştırırım.
