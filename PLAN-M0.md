# M0 planı: repo, veri ve gold-span değerlendirme altyapısı

**Durum: ONAYLANDI 2026-11-25, uygulandı. Plandan sapmalar sonda "Sonuç" bölümünde.** Tasarım:
[docs/design.md](docs/design.md) (onaylı, 2026-11-25).

## Neden

Bundan sonraki her deney (M2–M5) iki şeye dayanıyor: chunk boyutundan bağımsız bir gold tanımı (karakter
span'ları) ve sabit bir token bütçesiyle ölçülen Hit@B. Bu ikisi yanlış olursa sonraki bütün sayılar da yanlış
olur. M0 bu altyapıyı kurar ve sağlamasını yapar. M0'da hiçbir retrieval modeli koşmaz.

## Yazmadan önce kontrol edilen gerçekler (2026-11-25)

- **RAGTurk release'i** (`metunlp/ragturk`, revizyon `86d35335`, CC-BY-NC-SA-4.0)
  - `formal_5k/dataset/json/` altında 2.790 Wikipedia makalesi var (paginated tree API ile sayıldı). Makalenin
    istatistik dosyası 4.891 diyor, yani release eksik.
  - Web bölümü `formal_5k/dataset/raw/articles/` altında 5.324 klasör. Kapsam dışı, indirilmeyecek.
  - JSON yapısı: `article.content`, `chunks[] {id, start_char, end_char, content}`,
    `questions.items[] {question, answer, related_chunk_ids, category}`.
  - Rastgele 40 makaledeki 283 chunk kontrol edildi. 128'inde `content[start:end]` chunk metnine birebir eşit,
    155'inde yalnızca baştaki/sondaki boşluk farkı var. Bulunamayan chunk ya da eksik chunk id **yok**.
  - Aynı örnekteki 80 sorunun 40'ında 1, 17'sinde 2, 23'ünde 3 ilgili chunk var. Bu yüzden span birleştirme şart.
- **Mevzuat** (`hasankursun/turkish-legislation-corpus`, revizyon `ea8d51f8`, CC-BY-4.0): tek bir
  `turkish_legislation_cleaned.jsonl` dosyası, 899 kanun. M0'da yalnızca indirilir, parser M1'de.
- **Referans tokenizer:** `Qwen/Qwen3-4B` (revizyon `1cfa9a72`), yalnızca `tokenizer.json` indirilir. Bütçe
  B, Faz 2'deki cevap üretecinin token'larıyla ölçülür.
- **Ortam:** Windows'ta uv 0.12.5 ve Python 3.13 kurulu. M0 GPU gerektirmiyor, bu yüzden Windows'taki `.venv`
  yeterli. GPU ortamı (WSL, sql-rl'deki `setup_wsl.sh` gibi) M2 planına kalıyor.

## Kurallar

- sql-rl'deki gibi test-first çalışılır: önce `(red)` commit'i, sonra `(green)`, sonra review.
- `data/raw/` git'e girmez. İndirmeler revizyona sabitlenir ve sha256 manifest'i tutulur.
- Hiçbir API çağrısı ve LLM kullanılmaz.

## Görevler

### T1: Repo iskeleti
- `git init` ve ilk commit. İlk commit'te yalnızca `docs/design.md` ve bu plan olur, `main` dalında. Sonraki
  işler `m0-data` dalında yapılır.
- `pyproject.toml`: proje adı `trrag`, `src/trrag` paketi, hatchling, `requires-python >=3.11`, Apache-2.0,
  `dev = ["pytest>=8"]`. Bağımlılıklar: `huggingface_hub` ve `tokenizers`.
- Ayrıca `.gitignore` (`data/raw/`, `.venv/`, `__pycache__/`), `LICENSE` (Apache-2.0) ve kısa bir `README.md`
  (veri lisansı notu: türetilen D1 değerlendirme verisi NC-SA'dır).
- **Doğrulama:** `uv sync` ve `uv run pytest` hatasız çalışıyor (0 test).

### T2: Veri modeli ve RAGTurk yükleyici
Dosyalar: `src/trrag/data/types.py`, `src/trrag/data/ragturk.py`, `tests/test_ragturk.py`,
`tests/fixtures/ragturk_mini/*.json` (elle yazılmış 2 küçük makale).
- `Document(doc_id, title, text)`, `Chunk(doc_id, chunk_id, start, end)`, `Span(doc_id, start, end)`,
  `Question(qid, doc_id, text, answer, category, gold: tuple[Span, ...])`.
- `load_article(path) -> (Document, list[Chunk], list[Question])`.
  - **Offset normalizasyonu:** Eğer `text[s:e] == content` ise offset olduğu gibi kullanılır. Değilse ve
    `text[s:e].strip() == content.strip()` ise span, boşluklar atılmış sınırlara daraltılır. İkisi de tutmazsa
    `ValueError`.
  - **Gold:** İlgili chunk'ların span'ları alınır. Örtüşen ya da bitişik olanlar birleştirilir ve sıralanır.
  - `qid = f"{doc_id}#q{i}"` biçiminde, deterministik.
- **Testler (önce red):**
  1. birebir offset;
  2. boşluk farklı offset daraltılıyor;
  3. örtüşen iki gold chunk tek span oluyor;
  4. ayrık iki gold chunk iki span kalıyor;
  5. bilinmeyen chunk id hata veriyor;
  6. içerik uyuşmazlığı hata veriyor;
  7. qid deterministik.

### T3: İndirme scripti ve manifest
Dosya: `scripts/download_data.py`.
- RAGTurk: `snapshot_download(revision="86d35335…", allow_patterns="formal_5k/dataset/json/*.json")`, hedef
  `data/raw/ragturk/`.
- Mevzuat: `revision="ea8d51f8…"`, hedef `data/raw/mevzuat/`.
- Tokenizer: Qwen3-4B `tokenizer.json`, revizyon `1cfa9a72…`, hedef `data/raw/tokenizer/`.
- Her şey için `data/MANIFEST.json` yazılır: kaynak, revizyon, dosya sayısı, toplam boyut ve dosya başına
  sha256. Manifest git'e girer.
- **Doğrulama:** 2.790 RAGTurk JSON'u ve 1 mevzuat dosyası iniyor. Script ikinci kez çalıştırıldığında aynı
  manifest'i üretiyor.

### T4: Dev/test ayırımı
Dosyalar: `src/trrag/data/split.py`, `scripts/make_split.py`, `tests/test_split.py`.
- Ayırım **makale düzeyinde** yapılır. Retrieval her zaman 2.790 makalelik korpusun tamamında yapılır; ayırım
  yalnızca soruların hangi kümeye gireceğini belirler.
- Dağılım %20 dev, %80 test, sabit seed (`20261125`), sıralı doc_id listesi üzerinden. Çıktı
  `data/splits/ragturk_wiki.json` olur ve git'e girer.
- **Testler:**
  1. deterministik;
  2. dev ve test ayrık;
  3. birleşimleri tüm makaleler;
  4. dev oranı 0.20 ± 1 makale;
  5. bir makalenin bütün soruları aynı kümede.

### T5: Bütçeli kapsama metriği
Dosyalar: `src/trrag/eval/coverage.py`, `tests/test_coverage.py`.
- Fonksiyon:
  `coverage_at_budget(ranked: list[Span], gold: tuple[Span,...], budget: int, count_tokens) -> CoverageResult(hit_all, hit_any, span_recall, tokens_used)`.
- **Bağlam doldurma:** Sıralı span'lar sırayla eklenir. Bütçeyi aşan span, token sınırında kesilip yalnızca
  sığan kadarı eklenir. Bu kuralla her konfigürasyon bütçeyi tam kullanır ve büyük chunk'lar haksız avantaj elde
  etmez. Kesme noktası tokenizer offset'leriyle karaktere çevrilir.
- **Kapsama:** Bağlama giren karakterlerin birleşimi üzerinden hesaplanır. Overlap yüzünden tekrar eden metin
  token bütçesini iki kez harcar ama kapsamayı bir kez sayar.
  - `hit_all`: her gold bölgenin ≥%50'si kapsanmış.
  - `hit_any`: en az bir gold bölgenin ≥%50'si kapsanmış.
  - `span_recall`: kapsanan gold karakterlerin toplam gold karakterlere oranı.
- **Testler (boşlukla bölen sahte tokenizer ile):**
  1. bütçe tam doluyor;
  2. bütçeyi aşan span kesiliyor;
  3. örtüşen iki chunk tekrar sayılmıyor ama iki kez token harcıyor;
  4. başka dokümandaki span kapsamaya katkı vermiyor;
  5. iki gold bölgeden biri kapsanmışsa `hit_any=1`, `hit_all=0`;
  6. %50 eşiğinde sınır durumu;
  7. boş sıralama.

### T6: Veri raporu ve oracle sağlaması
Dosyalar: `scripts/check_gold.py`, çıktı `results/m0_data_report.md` ve `results/m0_data_report.json`.
- **Sayımlar:** makale, chunk, soru (kategoriye göre), dev ve test. Ayrıca offset normalizasyonu sayıları
  (birebir / daraltılmış / hata).
- **Gold bölge istatistikleri:** soru başına bölge sayısı, bölge uzunluğu (karakter ve Qwen3 token cinsinden;
  p50, p90, p99, max).
- **Oracle sağlaması:** Sıralamada gold chunk'lar en başa konur ve bütçe sınırsız tutulur. Bu durumda
  `hit_all = %100` çıkmalı. Ayrıca B ∈ {512, 1024, 2048} için oracle hit_all oranı raporlanır; bu, metriğin
  tavanını gösterir. Bir de rastgele sıralamayla taban değer (5 seed ortalaması) raporlanır.
- **Bitti sayılır, eğer:** oracle sınırsız bütçede %100 veriyor, normalizasyon hatası 0 ve rapor yazılmış.

### T7: Review ve metriğin dondurulması
- Tüm M0 işi için `ren-reviewer` çalıştırılır. Çözülmemiş CRITICAL/HIGH bulgu varsa ilerlenmez.
- T6 raporuna bakılarak tasarım §4'teki eşik (%50) ve B değerleri kesinleşir, tasarımda "donduruldu" olarak
  işaretlenir. Bunun için Alper'in onayı gerekir.

## M0'da yapılmayanlar

Mevzuat parser'ı ve soruları (M1), embedding/BM25/reranker koşuları (M2+), GPU/WSL ortamı (M2 planı).

## Tahmini süre

Yarım gün ile bir gün arası. Uzun süren tek adım indirme olabilir: 2.790 küçük dosya, toplam büyük ihtimalle
<100 MB.

## Sonuç (2026-11-25)

- T1–T6 plana uygun tamamlandı. Testler: T6 sonunda 30, M0 kapanışında 39. Rapor: [results/m0_data_report.md](results/m0_data_report.md).
- **Yanlış çıkan tahmin:** "Çok chunk'lı gold'lar overlap yüzünden" tahmini tutmadı. Gerçek yapı şu: her
  makalenin 1. sorusu factual ve tek chunk'lı, 2. sorusu çoğunlukla interpretation ve 2–3 **ardışık** chunk'lı.
  Bu chunk'ların arasında yalnızca whitespace ya da bölüm başlığı var.
- **Metrik kararı (T7, Alper onayladı, seçenek A):** Sorunun gold span'ları tek bir grup olarak sayılır;
  Hit@B = toplam gold karakterlerin en az %50'si bağlamda. Ana değer B=1024. Ayrıntı tasarım §4'te.
  - İlk uygulamada boşluklar regex ile bölgeye katılıyordu. Bu yaklaşım iki sağlama vakasında başarısız oldu,
    bu yüzden metrik tarafında toplama yöntemine geçildi.
- **Süreç notu:** Bir `(green)` commit'i başarısız bir testle atıldı. Sebep, `pytest | tail` zincirinde çıkış
  kodunun kaybolmasıydı. Bir sonraki commit testi düzeltti. Bundan sonra commit'ler yalnızca pytest'in kendi
  çıkış koduna bağlanacak.

### Review 1 (`ren-reviewer`, 2026-11-25): REJECT, düzeltildi

- **HIGH, bulgu 1, metriğin chunk boyutuna bağımlılığı:** Gold chunk boyutunda geniş, ve hit bu bölgenin
  yarısını istiyor. Yalnızca en iyi tek chunk getirildiğinde Hit@1024: 64 token'da %1.4, 128'de %9.4, 256'da
  %68.0, 512'de %99.95 (reviewer ölçtü, ben yeniden çalıştırıp doğruladım). Bu, RQ1'in "büyük chunk daha iyi"
  sonucunu metrik yüzünden üretebileceği anlamına geliyor.
  - **Karar (Alper, seçenek A):** RQ1 için ikinci bir metrik eklendi: cevap-bağlamda@B (`answer_in_context`,
    `Question.answer_spans`). Bir chunking yalnızca iki metrikte de kazanırsa önerilir. Tek chunk tavanları
    M0 raporuna eklendi. RQ2–RQ5 bu biastan etkilenmiyor.
- **LOW, bulgu 2:** Yalnızca boşluktan oluşan chunk içeriği yükleyicide ters bir span üretebiliyordu (veride 0
  vaka). Test-first düzeltildi.
- **LOW, bulgu 3:** Rapordaki "0 hata" ifadesi sabit yazılmıştı. Artık script hata sayısını açıkça hesaplıyor
  ve T6 kriterlerini (`error == 0`, oracle sınırsız hit = %100) assert ediyor.
- **LOW, bulgu 4:** `abe4591` commit mesajı rastgele tabanı "%0" diyor; gerçek değer %0.008–0.012. Commit
  geçmişi değiştirilmedi, düzeltme bu not. Doküman içi rastgele taban M2'de eklenecek.
- **LOW, bulgu 5:** Metrik review'dan önce "donduruldu" olarak işaretlenmişti. Ayrıca T5'teki imza
  `(ranked, gold, budget, count_tokens)` olarak planlanmıştı, uygulamada
  `(ranked, gold, budget, texts, token_offsets, threshold)` oldu, çünkü kesme noktası için metin ve token
  offset'leri gerekiyor. Dondurma ancak Review 2 temiz geçerse kesinleşir.

### Review 2 (`ren-reviewer`, 2026-11-25): APPROVE

CRITICAL ya da HIGH bulgu yok. Her red/green commit çifti ayrı ayrı çalıştırılıp doğrulandı; rapor yeniden
üretildiğinde birebir aynı çıktı.

- **MEDIUM, bulgu 1, "iki metrikte de kazan" kuralı tek yönlü:** Hit küçük chunk'ları neredeyse her zaman veto
  ediyor, bu yüzden kural "küçük chunk daha iyi" diyemezdi.
  - **Karar (Alper, (a)):** RQ1'de ana metrik cevap-bağlamda@1024. Hit yardımcı metrik, veto hakkı yok.
- **MEDIUM, bulgu 2, uygunluk gereğinden katı:** Sondaki `.`/`!` artık atılıyor (test-first). Uygun soru sayısı
  1.041'den 1.607'ye çıktı (dev 201 → 332; aralarında 2 interpretation sorusu var). Sayıları kendim doğruladım.
- **LOW, bulgu 3, tekrar eden cevaplar:** Tek geçişli alt küme rapora sağlamlık kontrolü olarak eklendi.
- **LOW, bulgu 4, doküman:** Test sayısı düzeltildi. D2 cevap konumu şartı tasarım §3'e eklendi; M1 planı
  bunu içerecek.

**M0 kapandı. Metrik dondurma kesinleşti (tasarım §4).**
