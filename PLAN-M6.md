# M6 planı: D1 raporu, README ve sayı kontrolü

**Durum: TAMAMLANDI 2026-12-02** (onay ve uygulama aynı gün). Tasarım: [docs/design.md](docs/design.md) §7 M6.
Önceki aşama: [PLAN-M5.md](PLAN-M5.md); sonuçlar `results/m5_test_d1.md`, `results/m5_phase2.md`.

## Neden

M0–M5 bitti. Bulgular şu an sonuç dosyalarına ve planların Sonuç bölümlerine dağılmış durumda, Türkçe ve iç
kullanıma göre yazılmış. M6 bunları dışarıdan okunabilecek tek bir rapora toplar. Tasarımın M6 kriteri:
**rapordaki tüm sayılar sonuç dosyalarıyla eşleşiyor**. Bu plan bunu elle kontrol yerine yapıyla sağlar: rapor
sayıları elle yazılmaz, sonuç dosyalarından üretilir ve bir test bunu her seferinde doğrular.

## Alper'in kararları (2026-12-02)

1. **D2 bekletiliyor.** Mevzuat seti (M1) ve onun test koşusu (M5b) şimdilik yapılmıyor. Rapor yalnızca D1
   sonuçlarını verir; her öneri "D1'de" diye sınırlanır ve tasarımdaki "genel / alana özgü" ayrımı yapılmaz.
   D2 ileride gelirse rapora ek bölüm olarak eklenir.
2. **Rapor ve README İngilizce.** Planlar ve tasarım Türkçe kalır.
3. **Blog yazısı M6'da yok.** Rapordan sonra ayrı bir adım.
4. **Birkaç grafik.** Sonuç dosyalarından script ile üretilen 3–4 PNG.

## Sabit kararlar

- **Yeni deney yok, test seti yeniden koşulmaz.** Rapor yalnızca `results/` altındaki mevcut dosyaları okur.
  Bu dosyalardan yeni bir hesap (ör. farklı bir kırılım) yapılırsa raporda "exploratory" diye etiketlenir;
  önceden kayıtlı iddiaların yerine geçmez.
- **Sayılar şablondan.** Rapor `docs/report.tmpl.md` şablonundan üretilir. Şablondaki `{{anahtar}}`
  yer tutucuları sonuç dosyalarından hesaplanan değerlerle doldurulur; tablolar da üretilir. Üretilen
  `docs/report.md` commit'lenir. `scripts/build_report.py --check` ve bir pytest testi, commit'lenmiş raporun
  sonuç dosyalarından yeniden üretilenle birebir aynı olduğunu doğrular. Bilinmeyen ya da kullanılmayan bir
  anahtar hata verir.
- **README'deki sayılar da aynı yoldan.** README'nin bulgu bölümü bir `<!-- gen:summary -->` bloğu içinde
  üretilir; blok dışı elle yazılır.
- **Grafikler** `docs/figures/*.png`, `scripts/make_figures.py` ile aynı hesaplanmış değerlerden çizilir.
  PNG'ler bayt bazında kontrol edilmez (matplotlib çıktısı sürüme bağlı); grafiğin beslendiği veri tablosu
  rapordaki tabloyla aynı fonksiyondan gelir.
- **Dil ve ton:** Sonuçlar karar kuralının etiketleriyle verilir (recommended / significant, below threshold /
  not significant / harmful). "Önerilir" dışındaki bir sonuç öneri gibi sunulmaz.

## Rapor içeriği (`docs/report.md`)

1. **Summary:** soru, korpus, tek paragraf bulgular, öne çıkan tablo (7 ana iddia).
2. **Setup:** D1 (RAGTurk Wikipedia), dev/test ayırımı, tam korpus, gold span'ları, Hit@512 ve answer@512,
   doküman içi rastgele taban, karar kuralı (Δ ≥ +2 puan ve Holm p < 0,05), McNemar ve bootstrap.
3. **Results by RQ (RQ1–RQ5):** her RQ için dev'de neyin seçildiği (bir cümle, plan dosyasına link) ve test
   tablosu. RQ4'te contextual retrieval maliyeti (3,7 saat GPU) ve late chunking çöküşünün teşhisi.
4. **End to end (Phase 2):** 4 hat, judge doğruluğu, kategori kırılımı, judge'ın elle etiketlerle uyumu (%87,
   kappa 0,729) ve judge sınırlılıkları (aynı aile, alt dize okuyucu).
5. **Recommended pipeline:** C0 ve C1, maliyet-fayda.
6. **Threats to validity:** tasarım §4'teki maddeler ve ölçümleri (leksikal örtüşme yarıları, RAGTurk
   chunker'ı, hit'in büyük chunk'ları kayırması, answer metriğinin kapsamı).
7. **Deviations and limitations:** planlardaki sapmaların kısa listesi ve linkleri; D2'nin bekletilmesi;
   tek GPU, 4B modeller.
8. **Reproduce:** ortam, komutlar, tek seferlik test koruması (`m5-prereg`).

**Grafikler:** (a) 7 ana iddianın Δ ve %95 güven aralığı (karar eşiği çizgisiyle); (b) RQ1: chunking başına
answer@512, iki retriever; (c) RQ5/RQ4 hat düzeyi hit@512; (d) Faz 2: hat başına judge doğruluğu, FACTUAL ve
INTERPRETATION ayrı.

## Görevler

Her görev test-first (kırmızı/yeşil commit), her görevden sonra ren-reviewer; commit yalnızca pytest çıkış kodu
0 iken.

### T1: Değerler (`src/trrag/report.py`)
- Sonuç dosyalarından rapor değerlerini toplayan saf fonksiyonlar: özet dosyaları, eşleştirilmiş satırlar
  (M5'in `family_rows` ile, `results/m5` jsonl'lerinden), Faz 2 özeti ve elle etiket uyumu.
- `render(template, values)`: `{{anahtar}}` doldurur; eksik ya da kullanılmayan anahtar → hata. Sayı biçimi
  tek yerde (ör. Δ işaretli 2 ondalık).
- Testler: küçük sahte sonuç dosyalarıyla değerler ve render; M5 raporundaki birkaç değerle tutarlılık
  (ör. RQ2 lemma +4.37, Faz 2 P3 57.2, uyum 87.0).

### T2: Üretici ve kontrol (`scripts/build_report.py`)
- `docs/report.tmpl.md` → `docs/report.md`; README'deki `gen:summary` bloğunu yeniler.
- `--check`: yeniden üretir, commit'lenmiş dosyalarla karşılaştırır, farkta 1 ile çıkar ve farkı gösterir.
- `tests/test_report_build.py`: `--check` yolunu çağırır (repo raporu güncel değilse test kırmızı).

### T3: Grafikler (`scripts/make_figures.py`)
- matplotlib dev bağımlılığı olarak eklenir (CPU, Windows'ta da çalışır).
- Yukarıdaki 4 grafik; veriyi T1'in fonksiyonlarından alır.
- Test: grafik verisi fonksiyonlarının birim testi; dosyaların üretildiğini kontrol eden bir duman testi.

### T4: Rapor metni (`docs/report.tmpl.md`)
- Yukarıdaki içerik, İngilizce. Elle yazılan her sayı yasak; hepsi yer tutucu.
- Plan dosyalarındaki Sonuç bölümleriyle tutarlılık; M5 son review'ında düzeltilen ifadeler korunur.

### T5: README ve tasarım notu
- README: amaç, öne çıkan bulgular (üretilen blok), rapora link, kurulum ve yeniden üretim, lisanslar, durum
  (D1 tamam, D2 bekletildi). "Current plan" satırı güncellenir.
- `docs/design.md` §7 ve §9: D2'nin bekletildiği (2026-12-02) not edilir.

### T6: Son review ve kapanış
- ren-reviewer tüm M6 üzerinde: sayı kontrolü geçiyor mu, metin iddiaları sonuçlarla uyumlu mu, abartı var mı.
- PLAN-M6 Sonuç bölümü; merge için Alper'e sorulur.

## Kurallar

- Test koruması (`TRRAG_TEST_RUN`) gerektiren hiçbir komut çalıştırılmaz; M6 yalnızca commit'lenmiş sonuçları
  okur.
- Sonuç dosyaları değiştirilmez.
- Push yapılmaz; main'e merge Alper'in onayıyla.

## Kapsam dışı

Blog yazısı, D2 / M1 / M5b, yeni deneyler ya da ek model, HF'te veri yayını, web sitesi.

## Tahmini süre

Kod (T1–T3) ~3–4 saat; metin (T4–T5) ~3 saat; review ve düzeltmeler ~1–2 saat. GPU gerekmez.

## Sapmalar

- **T1, eşleştirilmiş tablolar okunur, yeniden hesaplanmaz.** M5'in bootstrap'ı saf Python; tüm aile tablolarını
  jsonl'den yeniden hesaplamak ~yarım saat sürer, `--check` testi için fazla. `src/trrag/report.py` bu tabloları
  M5'in kendi çıktısından (`results/m5_test_d1.md`, `results/m5_phase2.md`) okur. `tests/test_report.py`,
  bootstrap'a bağlı olmayan her sütunu (n, wins, losses, Δ, p, Holm p, karar) `family_rows` ile jsonl'den, Faz 2
  özetini ve elle etiket uyumunu ham dosyalardan yeniden hesaplayıp okunanla karşılaştırır.
  Leksikal örtüşme yarıları ise kopyalanır, yeniden hesaplanmaz: hesap test sorularının metnini ister, o da test
  korumasından (`TRRAG_TEST_RUN`) geçer ve M6 onu çalıştırmaz.
- **T4, "elle sayı yok" kuralının kapsamı.** Sonuç sayılarının hepsi yer tutucu. Tasarım sabitleri (karar eşiği
  +2 puan ve p < 0,05, %20/%80 ayırım, 512 token bütçe, 8 GB GPU, 4B modeller, tarih) metinde elle yazılı; bunlar
  sonuç dosyalarından gelmiyor. Judge ayrıştırıcısının yanlış saydığı "kısmen doğru" çıktılarının sayısı sonuç
  dosyalarında olmadığı için rapora sayı olarak girmedi, PLAN-M5'e link verildi.
- **T3:** Hat grafiği çubuk yerine nokta grafiği oldu (eksen sıfırdan başlamıyordu, çubuklar farkı büyütüyordu).
  Satırlar C0–C3 sırasında ve adlarıyla; ana iddia grafiğinde her satır metriğini taşıyor.
- **T6 son review (REJECT → düzeltildi):** Koşu tablolarının satır sırası platforma bağlıydı (Windows yolları
  büyük/küçük harf duyarsız sıralanıyor). `--check` WSL'de geçip Windows'ta düşüyordu. Özet dosyaları artık ad
  dizgisine göre sıralanıyor; iki platformda da kontrol geçiyor.
- **TDD notu:** `452b785` (T4 ikinci review turu, metin) test sabitlemesini ve metni aynı commit'e koydu. T5
  yalnızca belge; README bloğu mevcut `--check` testiyle kapsanıyor. T5 ayrı review'dan geçmedi, T6 son review'ı
  onu da kapsadı.

## Sonuç

- **Çıktılar:** `docs/report.md` (İngilizce, 8 bölüm, 4 grafik), README'nin üretilen bulgu bloğu,
  `docs/figures/*.png`, `docs/design.md` §7 ve §9'da D2 notu.
- **Sayı kontrolü (tasarımın M6 kriteri):**
  - Raporun ve README bloğunun her sonuç sayısı `src/trrag/report.py` üzerinden sonuç dosyalarından geliyor.
  - `scripts/build_report.py --check` ve `test_committed_report_and_readme_are_current` farkı yakalıyor.
  - Şablonda kullanılmayan bir değer ya da değeri olmayan bir yer tutucu hata veriyor.
  - Eşleştirilmiş tabloların bootstrap'a bağlı olmayan sütunları jsonl'den, Faz 2 özeti ve etiket uyumu ham
    dosyalardan testte yeniden hesaplanıyor.
- **Review'lar:**
  - T1: APPROVE (bulgular düzeltildi).
  - T2: APPROVE.
  - T3: APPROVE (bulgular düzeltildi).
  - T4: REJECT; iki düzeltme turundan sonra APPROVE. Asıl bulgu, late chunking'in etiketine aykırı bir "kullanmayın"
    cümlesiydi.
  - T6 son review: REJECT (platform sırası); düzeltildi, iki platformda doğrulandı.
- **Testler:** 224 geçiyor (WSL); rapor testleri Windows'ta da geçiyor. Sonuç dosyalarına dokunulmadı
  (`git diff main..m6 -- results/` boş), test koruması gerektiren hiçbir şey çalıştırılmadı.
- **Açık kalanlar:** Blog yazısı (ayrı adım), D2 (M1, M5b) bekletiliyor. Rapordaki ve README'deki birer cümle ("C0 ve C1 tabana
  göre önerilir, birbirinden anlamlı farklı değil") etiketlerden üretilmiyor, elle yazılı; sonuçlar donmuş olduğu
  için kabul edildi.
