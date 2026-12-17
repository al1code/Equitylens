# Finansal göstergeleri okuma

Formüller eğitim amaçlı yaygın tanımlardır. Kaynak sağlayıcının dönem sonu veya ortalama bakiye seçimi değişebilir. Örnek işlemler oran okumayı öğretir. Ekrandaki şirket gözlemleri Kaggle kayıtlarından gelir.

| Gösterge | Formül ve örnek | Sektör, yorum ve modeldeki rol |
|---|---|---|
| Fiyat/kazanç · P/E | Fiyat / hisse başına kâr. 60 / 3 = 20 kat. | Yüksek çarpan büyüme beklentisini veya pahalı fiyatı yansıtabilir. Döngüsel sanayide düşük çarpan zirve kârından doğabilir. Zarar dönemlerinde yorum sınırlıdır. Değerleme girdisidir. |
| Piyasa/defter · P/B | Piyasa değeri / öz kaynak. 300 / 150 = 2 kat. | Bankacılıkta defter değeri görece anlamlıdır. Yazılımda kayda girmeyen maddi olmayan varlıklar oranı yükseltebilir. Negatif öz kaynakla sıralama sakıncalıdır. |
| Firma değeri/FAVÖK · EV/EBITDA | Basit EV = piyasa değeri + finansal borç − nakit. (400+80−30)/50 = 9 kat. | Yüksek değer büyüme beklentisine işaret edebilir. Yoğun yatırım gerektiren sanayide FAVÖK serbest nakit değildir. Finansal kuruluşlarda borcun işlevi farklıdır. |
| Öz kaynak kârlılığı · ROE | Net kâr / ortalama öz kaynak. 12/80 = %15. | Yüksek oran verimlilikten veya düşük sermayeden doğabilir. Bankalar sermaye yapılarıyla birlikte yorumlanır. Kaldıraçla etkileşimi önemlidir. |
| Aktif kârlılığı · ROA | Net kâr / ortalama aktifler. 8/200 = %4. | Düşük marj ve büyük bilanço bankalarda olağandır. Varlık yoğunluğu farklı şirketlerde kârlılık tabanını ayırır. |
| Yatırılan sermayenin getirisi · ROIC | Vergi sonrası faaliyet kârı / yatırılan sermaye. 24/160 = %15. | Sermaye maliyetini sürekli aşması olumlu yorumlanabilir. Altyapı ve yazılımda sermaye gereği ayrışır. Sermaye verimliliğini temsil eder. |
| Borç/öz kaynak · Debt to Equity | Finansal borç / öz kaynak. 90/60 = 1,5 kat. | Yüksek oran faiz riskini büyütebilir. Düzenli nakit akışlı altyapıda daha yüksek borç görülebilir. Negatif payda düşük borç anlamına gelmez. |
| Cari oran · Current Ratio | Dönen varlık / kısa vadeli yükümlülük. 150/100 = 1,5 kat. | Düşük oran refinansman riskine işaret edebilir. Hızlı nakit toplayan perakendede düşük oran olağan olabilir. Aşırı yüksek oran atıl varlık içerebilir. |
| Asit test · Quick Ratio | (Nakit + menkul değer + alacak) / kısa vadeli yükümlülük. (20+10+50)/100 = 0,8 kat. | Stokları dışarıda bırakır. Stok yoğun imalatta cari oranla fark önemlidir. Tahsil edilemeyen alacaklar yanıltabilir. |
| Serbest nakit akışı · Free Cash Flow | Faaliyet nakdi − pozitif yatırım harcaması. 100−40 = 60. Harcama negatif yazılıysa toplanır. | Negatif değer yeni kapasite yatırımlarından gelebilir. Telekom ile yazılımın harcamaları farklıdır. Model ham tutar yerine marj ve getiriyi kullanır. |
| Serbest nakit getirisi · FCF Yield | Serbest nakit / piyasa değeri. 60/600 = %10. | Yüksek değer güçlü nakit üretimi veya düşük fiyatla ilgilidir. Enerji döngüsü tek yılı bozabilir. Değerleme ve nakdi birleştirir. |
| Net kâr marjı · Profit Margin | Net kâr / hasılat. 12/200 = %6. | Düşük marj yüksek devirle birlikte perakendede sürdürülebilir. Sağlıkta araştırma harcamaları zarara yol açabilir. Kârlılık girdisidir. |
| Hasılat büyümesi · Revenue Growth | Hasılat / önceki pozitif hasılat − 1. 120/100−1 = %20. | Hızlı büyüme düşük bazdan gelebilir. Olgun sektörlerle genç firmalar ayrışır. Büyüme eğilimini gösterir. |
| Aktif devir hızı · Asset Turnover | Hasılat / ortalama aktif. 300/200 = 1,5 kat. | Perakendede yüksek, sermaye yoğun üretimde düşük olabilir. Varlık kullanımı ve marj birlikte değerlendirilir. |
| Kazanç verimi · Earnings Yield | Hisse başına kâr / fiyat. 3/60 = %5. | Düşük oran yüksek fiyat beklentisini yansıtabilir. Döngüsel kârda tek yıl yanıltır. Fiyat ve kâr ilişkisini temsil eder. |
| Hisse başına faaliyet nakdi · Operating Cash Flow per Share | Faaliyet nakdi / ortalama hisse. 90/30 = hisse başına 3 birim. | Yüksek değer nakit üretimini gösterebilir. İşletme sermayesi değişimleri perakendede geçici sıçrama yaratır. Hisse bölünmeleri ayrıca kontrol edilmelidir. |

Ekran oranları ondalıktan yüzdeye dönüştürür. Ham fiyat değişimi zaten yüzdedir. P/E gibi çarpanlar 100 ile çarpılmaz. Kaynakta sıfır yazılmış bir P/E mutlaka sıfır piyasa fiyatı anlamına gelmez. Medyanla doldurma finansal gerçek üretmez, yalnız modelin eksikle çalışmasını sağlar.

## Diğer ana girdiler ve birimler

Aşağıdaki sayılar hesaplama alıştırmasıdır. Formüller genel tanımlardır. Sağlayıcının kullandığı bakiye, normalizasyon ve işaret seçimleri her alanda bilinmiyor.

| Gösterge ve kaynak başlığı | Yaygın hesap ve örnek | Ekonomik yorum ve modeldeki rol |
|---|---|---|
| Brüt marj · Gross Margin | Brüt kâr / satış. 35/100 = %35 | Üretim maliyetlerini ve fiyatlama gücünü yansıtabilir. Hizmet ve perakendede farklılaşır. |
| Faiz ve vergi öncesi marj · EBIT Margin | EBIT / satış. 14/100 = %14 | Faaliyet maliyetlerine duyarlıdır. Finans şirketleriyle sanayiyi doğrudan kıyaslamak zordur. |
| Fiyat/satış · Price to Sales Ratio | Piyasa değeri / hasılat. 200/100 = 2 kat | Zararda da tanımlanabilir. Yazılım ile düşük marjlı perakendede aynı çarpan benzer beklenti anlamına gelmez. |
| Borç/aktif · Debt to Assets | Borç / aktif. 40/100 = %40 | Varlık finansmanını ölçer. Finans kuruluşlarında farklı bilanço yapısı vardır. |
| Faiz karşılama · Interest Coverage | EBIT / faiz gideri. 24/6 = 4 kat | Finansman baskısı göstergesi. Bankalarda faiz gideri temel faaliyetin parçasıdır. Sıfır payda ayrıca ele alınır. |
| Net borç/FAVÖK · Net Debt to EBITDA | (Borç − nakit) / FAVÖK. (80−20)/30 = 2 kat | Borç yükünü faaliyet sonucuyla ilişkilendirir. Döngüsel sektörlerde FAVÖK oynaktır. Negatif payda yorumu bozar. |
| Nakit oranı · cashRatio | Nakit ve benzerleri / kısa vadeli yükümlülükler. 20/50 = 0,4 kat | Kısa dönem ödeme gücü. Perakendede tahsilat hızı ile birlikte okunur. |
| Varlık büyümesi · Asset Growth | Aktif / önceki aktif − 1. 110/100−1 = %10 | Kapasite ve satın almaları yansıtabilir. Sermaye yoğun sanayi ile hizmetler farklıdır. |
| Hisse başına kâr büyümesi · EPS Growth | EPS / önceki pozitif EPS − 1. 3/2−1 = %50 | Kârlılık ve hisse adedi değişebilir. Döngüsel sektörlerde düşük baz önemlidir. |
| Faaliyet kârı büyümesi · Operating Income Growth | Faaliyet kârı / önceki pozitif kâr − 1. 18/15−1 = %20 | Maliyet ve talebe duyarlılığı gösterebilir. Emtia sektöründe döngüseldir. |
| Stok devir hızı · inventoryTurnover | Satış maliyeti / ortalama stok. 60/10 = 6 kat | Stok yönetimini açıklar. Hizmet şirketinde stok olmayabilir. |
| Alacak devir hızı · Receivables Turnover | Vadeli net satış / ortalama alacak. 120/20 = 6 kat | Tahsilat döngüsünü özetler. Perakende ve kurumsal satış ayrışabilir. Satış tanımı doğrulanmalı. |
| Serbest nakit marjı · Free Cash Flow margin | Serbest nakit / satış. 8/100 = %8 | Satışların nakde dönüşümünü gösterir. Yatırım dönemindeki altyapı şirketlerinde düşebilir. |
| Yatırım harcaması/hasılat · Capex to Revenue | Pozitif yatırım harcaması / satış. 12/100 = %12 | Sermaye yoğunluğunu ölçer. Telekom ile yazılım farklıdır. Nakit akışı tablosunda harcama eksi olabilir. |

### Kaynak başlıkları ve uyarılar

Yukarıdaki ilk tabloda ROA, EV/FAVÖK ve FCF Yield için kullanılan kaynak adları sırasıyla returnOnAssets, Enterprise Value over EBITDA ve Free Cash Flow Yield. PE ratio, PB ratio ve currentRatio birer çarpan. Kaynak net kâr marjı Profit Margin ve büyüme Revenue Growth alanında tutulur. Diğer başlıkların tam listesi src/features.py içindeki GROUPS tanımındadır.

Kaynak returnOnAssets ile ortalama aktif üzerinden hesap aynı anlamı taşımayabilir. Bu nedenle iki değer ayrı gösterilir. P/E sıfır ve net kâr negatifse veri sağlayıcının sıfır kodlamasını inceleyin. Zarar ile negatif öz kaynak bir aradayken öz kaynak kârlılığı pozitif görünebilir. Hasılat veya kâr bazının sıfır, negatif veya eksik olduğu durumlarda sıradan büyüme hesabı anlamlı olmayabilir. Aynı sektör ve ardışık mali yıllar kontrol edilmeden büyüme türetilmemelidir.
