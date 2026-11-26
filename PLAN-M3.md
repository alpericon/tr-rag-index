# M3 planı: RQ5, reranker (D1, yalnızca dev)

**Durum: ONAYLANDI 2026-11-26; TAMAMLANDI 2026-11-26 (T6 review APPROVE, LOW bulgular düzeltildi).** Tasarım: [docs/design.md](docs/design.md) (§4 metrikler dondurulmuş, ana bütçe 512).
Önceki aşama: [PLAN-M2.md](PLAN-M2.md), seçimler `results/m2/selection.json`.

## Neden

M2'nin sonunda en iyi tekil retriever e5 oldu (struct-256 üzerinde hit@512 %84.7). RQ5 şunu soruyor: aday
listesini bir cross-encoder ile yeniden sıralamak bunu iyileştirir mi? İngilizce bir reranker Türkçede ne kadar
işe yarıyor, Türkçeye ince ayarlı reranker'lar çok dilli olanlardan iyi mi? RQ3'te Türkçeye özel embedder'lar
geride kalmıştı; aynı soruyu reranker'larda da sorabiliyoruz.

Test setine dokunulmaz. Dev sonuçları seçimdir; iddialar M5'te kurulur.

## Yazmadan önce kontrol edilen gerçekler (2026-11-26)

- **Aday havuzu darboğaz değil.** e5'in ilk 50 sonucunda gold soruların %99.46'sında var (ilk 100'de %99.55).
  Hybrid havuzunda da benzer (%99.55). Yani reranker'ın işi yalnızca sırayı düzeltmek; N=50 yeterli.
- **Reranker'lar (HF, hepsi Apache-2.0, gated değil):**

  | Model | Revizyon | Parametre | Not |
  |---|---|---|---|
  | `cross-encoder/ms-marco-MiniLM-L12-v2` | `7b023523` | 33M | İngilizce, uncased BERT sözlüğü: Türkçe karakterler büyük ihtimalle bozuluyor (smoke testte ölçülecek) |
  | `BAAI/bge-reranker-v2-m3` | `953dc6f6` | 568M | çok dilli |
  | `Qwen/Qwen3-Reranker-0.6B` | `e61197ed` | 596M | çok dilli; model kartına göre sentence-transformers `CrossEncoder` ile çalışıyor |
  | `seroe/bge-reranker-v2-m3-turkish-triplet` | `5dbea7ef` | 568M | bge-reranker'ın Türkçe triplet ince ayarı |
  | `seroe/Qwen3-Reranker-0.6B-turkish-triplet` | `af58458f` | 596M | Qwen3-Reranker'ın Türkçe triplet ince ayarı |

- `sentence-transformers` 6.3 WSL venv'inde kurulu. Yeni bir paket gerekmiyor, yalnızca model indirmeleri
  (yaklaşık 4.5 GB).

## Sabit kararlar (önceden kayıtlı)

- **Chunking:** `struct-256` (M2 seçimi).
- **Aday havuzu:** M3 tabanının, yani e5'in ilk **N=50** sonucu. Reranker bu 50'yi yeniden sıralar; 51–100.
  sıralar olduğu gibi arkaya eklenir. Bu sayede MRR ve bütçe doldurma, M2 ile aynı 100'lük liste üzerinden
  hesaplanır.
- **Metrikler:** Ana metrik hit@512. Yardımcılar: answer@512, nDCG@10, MRR, @1024. Ayrıca reranker başına
  saniyedeki çift sayısı ve toplam süre.
- **M3 tabanı sorusunun çözümü (M2'de açık kalmıştı).** M2'de taban hit@512 ile seçildi. answer@512'ye bakılsaydı
  hybrid seçilirdi. Bunu tartışmak yerine ölçüyoruz: en iyi reranker, **hybrid'in (bm25-lemma + e5) ilk 50'si**
  üzerinde de koşulur.
- **Seçim kuralı (dev):** Şu adaylar arasından hit@512'si en yüksek olan seçilir:
  - e5 havuzu ile 5 reranker'ın her biri;
  - hybrid havuzu ile en iyi reranker;
  - hiç reranker kullanmamak (e5 tek başına).

  Eşitlikte listede önce gelen kazanır (reranker'sız, sonra e5 havuzu). Bu seçim M4'ün tabanı olur.
- **İstatistik:** Referansa göre (e5, reranker'sız) exact McNemar ve Holm düzeltmesi, betimsel olarak. Hem
  hit@512 hem answer@512 için.
- **Uzunluk:** Sorgu artı chunk girişi en fazla 512 token (struct-256 chunk'ları ≤256 Qwen token). Kesilen çift
  sayısı raporlanır.

## Görevler

### T1: Reranker modülü (`src/trrag/retrieval/rerank.py`)
- `rerank(rankings, queries, texts, scorer, top_n)`: her sorgunun ilk N adayını scorer'ın puanlarına göre yeniden
  sıralar, kalanını olduğu gibi ekler. Puan eşitliğinde ilk sıra korunur.
- `RERANKERS` tablosu: model id, tam revizyon, dtype, max uzunluk. Embedder'lardaki gibi tam commit'e sabitli.
- `CrossEncoderReranker`: sentence-transformers `CrossEncoder`, lazy import; `describe()` ve `n_truncated()`.
- **Testler (sahte scorer ile):**
  1. ilk N yeniden sıralanıyor, kalan değişmeden duruyor;
  2. eşit puanda ilk sıra korunuyor;
  3. N listeden uzunsa hata yok;
  4. scorer'a gönderilen çiftler doğru sorgu ve metinle eşleşiyor;
  5. tablo tam revizyonlara sabitli.

### T2: Model smoke testi (WSL)
- `scripts/smoke_rerankers.py`: her reranker'ı yükler; Türkçe bir sorgu için ilgili ve ilgisiz iki metni puanlar;
  dtype, max uzunluk ve tepe VRAM'i kaydeder; MiniLM tokenizer'ının Türkçe karakterleri nasıl işlediğini
  gösterir ("ş, ğ, ı, İ" tokenları). Çıktı: `results/m3/rerankers.json`.
- **Bitti sayılır, eğer:** her model ilgili metne ilgisizden yüksek puan veriyor. Vermeyen olursa koşudan önce
  durulur ve Alper'e sorulur.

### T3: Koşu scripti (`scripts/run_m3.py`)
- `run_m2.py`'deki yükleme, chunking, değerlendirme ve rapor yardımcılarını yeniden kullanır. Taban sıralamaları
  e5 ve hybrid için yeniden hesaplanır (embedding'ler cache'ten gelir).
- Komutlar:
  - `rq5`: e5 havuzu ile 5 reranker, ayrıca reranker'sız referans;
  - `rq5-hybrid`: en iyi reranker ile hybrid havuzu;
  - `report-rq5`: `results/m3_rq5_dev.md` ve `selection.json`'a `m4_base` alanı.
- Yalnızca dev soruları (`assert_dev_only`). Çıktı adları `result_paths` ile oluşturulur. CPU'da `--limit` ve
  `TRRAG_M2_OUT` ile uçtan uca smoke testi yapılır (GPU modeli yerine sahte bir scorer ile).

### T4: Görev review'ı
- GPU koşusundan önce T1–T3 için `ren-reviewer` çalıştırılır. MEDIUM ve üstü bulgular koşudan önce düzeltilir.

### T5: RQ5 koşusu (WSL, Terminal panelinde)
- `rq5`, ardından `rq5-hybrid`, ardından rapor. Tahmini süre: 5 × ~56 bin çift. Model başına 5–10 dakika, toplam
  1 saatin altında; indirmeler ayrıca.

### T6: M3 review ve kapanış
- Tüm M3 için `ren-reviewer`. Sonuç bölümü dev gözlemi diliyle yazılır, sapmalar kaydedilir. Ardından merge
  için Alper'e sorulur.

## Kurallar

Test-first, `(red)`/`(green)` commit'leri, `m3` dalında. Commit yalnızca pytest'in çıkış kodu 0 ise atılır. GPU
işleri Terminal panelinde koşulur. Test seti hiçbir scripte girmez.

## Kapsam dışı

Reranker ince ayarı, LLM tabanlı rerank (RAGTurk'te zaten var, maliyetli), 50'den farklı N değerleri, D2.

## Tahmini süre

Kod yarım gün, koşular ~1 saat (indirmeler hariç), review yarım gün.

## Plandan sapmalar

- **T2, Türkçe Qwen reranker'ı sentence-transformers yerine doğrudan transformers ile puanlanıyor.**
  `seroe/Qwen3-Reranker-0.6B-turkish-triplet` modeli, eski CrossEncoder ile düz `(sorgu, metin)` çiftleri
  üzerinde eğitilmiş bir Qwen3ForSequenceClassification. sentence-transformers 6.3 ise bu modeli chat-mesaj
  modunda yüklüyor ve çiftleri işleyemiyor. Bu yüzden model, eğitildiği biçimde `SeqClsPairReranker` ile
  puanlanıyor: `tokenizer(sorgu, metin)` → logit. Smoke testi temiz geçti: ilgili metin birinci, yeni başlatılmış
  ağırlık yok.
- **T4 review'ı (APPROVE, 1 MEDIUM):** İlk kodda bütün reranker'lar 512 token ile sınırlı değildi; şimdi
  planlandığı gibi 512 token'la sınırlı. Kesilen çift sayısı Qwen3'ün şablonunu tahmini olarak hesaba katıyor.
  LOW bulgular da düzeltildi: puan/çift hizası katı, çift/saniye yalnızca puanlama süresinden hesaplanıyor,
  sahte scorer gerçek sonuçlara karışamıyor, eski hybrid satırları aday sayılmıyor.
- **Yorum notu:** seroe modelleri, model kartına göre yalnızca telekom alanında ince ayarlanmış. RQ5'teki
  "Türkçeye özel ve çok dilli" karşılaştırması bu bilgiyle okunmalı.

## Sonuç (dev, 2026-11-26)

Aşağıdakiler dev gözlemleridir, bulgu değil. Rapor: [results/m3_rq5_dev.md](results/m3_rq5_dev.md). Taban: e5 tek
başına, hit@512 %84.7, answer@512 %91.9.

- **Çok dilli reranker'lar e5'i açıkça iyileştiriyor.**
  - bge-reranker-v2-m3: hit@512 %89.5 (81 kazanç, 27 kayıp, Holm p<0.0001), answer@512 %97.3 (19'a 1).
  - Qwen3-Reranker: hit@512 %87.2 (p=0.017), answer@512 %97.9 (21'e 1).
  - Kazancın büyük kısmı interpretation sorularında: bge-reranker ile %79.0'dan %86.0'ya çıkıyor.
- **İngilizce MiniLM e5'i kötüleştiriyor:** hit@512 %70.1 (35 kazanç, 198 kayıp). Smoke testinde görüldüğü gibi
  Türkçe karakterleri düşürüyor (ş→s, ğ→g, ç→c...). answer@512'de fark anlamlı değil (9'a 13).
- **Türkçeye ince ayarlı modeller:**
  - seroe/bge-reranker: tabanı olan bge-reranker ile pratikte aynı (%89.2 ve %89.5).
  - seroe/Qwen3: çöküyor (%40.6, 16 kazanç, 508 kayıp). Puanlayıcı için yapılan kontroller: Giriş biçimi eğitimdekiyle aynı (düz çiftler, ayraç
    yok). batch=1 ve batch=32 ile puanlar en fazla 0.16 farklı (bf16 gürültüsü). Model kendi model kartındaki
    örnekte parafrazı açık farkla birinci sıraya koyuyor (4.8'e karşı en fazla -5.9;
    `results/m3/seroe_qwen_check.json`). Modelin eğitim verisi soru–pasaj değil, telekom alanında
    parafraz cümle çiftleri. Bu yüzden sonuç "bu model bu görev için uygun değil" diye okunmalı, "Türkçe
    ince ayar zarar verir" diye değil.
- **Hız:** MiniLM saniyede 1.226 çift, bge 205, Qwen3 52. Qwen3 bge'den 4 kat yavaş ve hit@512'de bge'den geride.
- **M4 tabanı (önceden kayıtlı kural):** `hybrid:bm25-lemma+e5 + bge-reranker` (%89.8). e5 havuzu ile
  bge-reranker'dan (%89.5) ayırt edilemiyor: 4 kazanç, 1 kayıp, p=0.375. Yani seçim yalnızca 3 soruya dayanıyor.
  BM25 havuza reranker'dan önce giriyor. Reranker ile birlikte hybrid havuzu, M2'deki gibi e5'in gerisinde
  kalmıyor. `selection.json`'da tabanın yanında `m4_base_params` da var (top_n=50, pool_k=100, rrf_k=60);
  taban `parse_config` ile yeniden kurulabiliyor.
- **Kontrol:** Reranker'sız e5 satırı, M2 RQ3'teki e5 sonucuyla soru bazında birebir aynı (1.116 kaydın 0'ı farklı).
