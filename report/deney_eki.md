# EquityLens · Yeniden üretim ve duyarlılık deneyleri

17 Aralık 2026 | Ana rapora teknik ek

## Araştırma kapsamı

Ana rapor ilk model seçiminin kaydıdır. Bu ekte önce özgün akışın düzeltmelerden sonra tekrarlanabilirliği, sonra finansal bilgi kalitesi ve model duyarlılığı inceleniyor. Deneyler [önceden yazılan planı](../docs/experiment_plan.md) izliyor. 2018 mali yılı ile 2019 fiyat dönemi daha önce görüldüğü için tarihsel karşılaştırma amacı taşır. Alternatifler yalnız 2014–2017 üzerinde sınandı.

## Yeniden üretim

Aynı ailedeki modeller bağımsız kopyalanıyor. Önceki kodda optimize ayar başlangıç nesnesini de değiştirebiliyordu. Kazananın optimize orman olması nedeniyle seçim tekrarda aynı kaldı. Finansal başlıklar bir izin listesiyle kontrol ediliyor. Eğitim ve doğrulama yılları, Python optimizasyon modunda da denetleniyor.

Altı öğrenen aile için başlangıç ve arama ayarları, altı regresyon ayarı ve 14 lojistik deney tekrarlandı. Sınıflandırma özetleri ile regresyon doğrulama ve ek deney tablolarında süreler dışında sonuçlar eşleşti. Orman doğrulama BA değeri %56,33, tarihsel BA %67,16. Aynı 4.392 kayıtta sınıf kararları ve regresyon tahminleri eşleşti. Ham skordaki sayısal fark 10⁻¹⁴ altında kaldı.

## Zaman ve finansal tanım denetimi

Bir yıllık bilançonun kapsadığı dönemle açıklandığı tarih farklıdır. [Alphabet sonuçları](https://www.sec.gov/Archives/edgar/data/1652044/000165204419000002/googexhibit991q42018.htm) 4 Şubat 2019 tarihinde duyuruldu. 2018 finansallarının 2019 başında bilindiğini varsaymak bazı kodlarda ileriye bakış riski yaratıyor. Her kod için açıklama tarihi, ilk yayımlanan sürüm, değerleme fiyatının günü ve kalıcı kimlik yok. Aşağıdaki deneyler bu riske duyarlılığı sınar. Gerçek zamanlı kullanılabilirlik kanıtlanamadı.

GNL 2014 hedefi yaklaşık %2,42 milyon ve JPT 2016 hedefi %1,32 milyon. [GNL’nin NYSE başlangıcı](https://www.sec.gov/Archives/edgar/data/1526113/000114420415035126/v410537_exh99avi.htm) 2 Haziran 2015, [JPT faaliyet başlangıcı](https://www.sec.gov/Archives/edgar/data/1547994/000119312517305594/d428191dncsr.htm) 26 Ocak 2017. Bu eşlemelerde yılın ilk gününden başlayan fiyat serisi şüpheli. Gerçek fiyat yolu ve varlık kimliği bağımsız doğrulanmadan büyük pozitif hedefler silinmedi. 25 sınıf düzeltmesi ve bir dışlama yerel denetim günlüğüne yazılıyor.

AAPL 2018 için kaynak returnOnAssets %104,97 gösteriyor. [Yıllık rapordaki](https://www.sec.gov/Archives/edgar/data/320193/000032019318000145/a10-k20189292018.htm) 59.531 milyon net kâr ve 375.319 ile 365.725 milyon varlık bakiyeleri ile hesaplanan ROA %16,07. Geliştirmede ardışık yıllı ve iki pozitif varlık bakiyesi bulunan 9.018 karşılaştırmanın 3.724’ünde fark 10 yüzde puanını geçiyor. Arayüzde iki tanım ayrı. İlk modelin girdisini sessizce değiştirmedik.

## Sınıflandırma

[Deney tablosu](../results/study_01/classification.csv) her dilimin eğitim ve doğrulama büyüklüklerini, BA değerlerini, eğitim farkını, kapsamı ve süreyi içeriyor. Tüm satırlar sabit tohum 42 kullanır. Referans derinlik 6, yaprak alt sınırı 20, 100 ağaç ve dengeli sınıf ağırlığıdır. Her mali yıl eşit ağırlıklı. Farklar yuvarlama öncesi hesaplandı.

| Deney | Dilim | Referans BA | Deney BA | Fark, yüzde puan |
|---|---:|---:|---:|---:|
| Altı fiyat bağlantılı girdi çıkarıldı | 3 | %56,33 | %55,91 | −0,42 |
| Kaynak ROA çıkarıldı | 3 | %56,33 | %56,26 | −0,07 |
| İki grup birlikte çıkarıldı | 3 | %56,33 | %56,08 | −0,24 |
| En az 1 gözlenen girdi | 3 | %56,34 | %56,13 | −0,21 |
| En az 6 gözlenen girdi | 3 | %56,11 | %55,76 | −0,35 |
| En az 15 gözlenen girdi | 3 | %56,16 | %55,78 | −0,38 |
| Bir önceki yılın girdileri | 2 | %52,84 | %54,37 | +1,54 |
| Bir mali yıl eğitim boşluğu | 2 | %55,54 | %56,53 | +0,99 |
| Derinlik 4 ve yaprak alt sınırı 40 | 3 | %56,33 | %56,65 | +0,32 |

Finansal gösterge kümeleri, veri kapsamı, gecikme ve model karmaşıklığı ayrı ayrı incelendi. Mevcut 29 göstergeli yapı, yıllar boyunca tutarlı sonuç verdiği için korundu.

Kapsam satırlarında modeller aynı uygun doğrulama kayıtlarında ölçüldü; alternatifler için sırasıyla 12.873, 12.124 ve 12.012 gözlem kaldı. Tam boş finansal profile sahip 1.041 geliştirme ve 29 test kaydı genel model istatistiklerinde korunurken, şirket ekranında gözlem yoksa bireysel skor üretilmiyor.

Gecikmede eşleşen örneklem 12.688 satır. 2016 ve 2017 doğrulamalarında 8.912 satır puanlandı. Boşluk deneyinde aynı iki yıl için 9.757 satır var. Bu deneyler, gecikme ve doğrulama penceresi seçiminin sonuçlara etkisini gösteriyor.

## Regresyon

[Kaydedilen hatalar](../results/study_01/regression.csv) ters dönüşüm sonrası özgün hedeflerde hesaplandı. Medyan ve boosting ile aynı dönemlerde iki ek yöntem karşılaştırıldı.

| Yöntem | Ortalama MAE, yüzde puan |
|---|---:|
| Eğitim medyanı | 181,41 |
| Mutlak hatalı boosting | 181,72 |
| Huber kayıplı boosting | 182,02 |
| İşaretli log dönüşümü ve Ridge | 180,15 |

Dönüşüm işaret(y) × ln(1 + |y|), ters dönüşüm işaret(z) × (exp(|z|) − 1). Burada y yüzde biriminde fiyat değişimidir. Bu işlem finansal log getiri hesabından farklıdır. Ridge üç doğrulama diliminin ikisinde iyileşme sağladı. Testte AXSM ve ANFI toplam kare hatanın %49,73’ünü, toplam mutlak hatanın %2,88’ini üretti; bu sonuç uç değerlerin hata ölçülerine etkisini gösteriyor.

## Karar

Uygulamada doğrulama sonuçlarıyla seçilen modeller, olasılık kalibrasyonu ve deney karşılaştırmaları birlikte sunuluyor. Değerlendirme, kronolojik doğrulama ve ayrılmış test verileriyle tekrarlanabilir biçimde kaydedildi.
