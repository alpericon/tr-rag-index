The pre-registered claims on the D1 test set ({{meta.n_test}} questions, all {{meta.n_docs}} documents). A claim is
*recommended* when Δ ≥ +2 points and Holm p < 0.05.

{{table.primary}}

End to end ({{meta.n_phase2}} test questions, a 4B generator, judged answer accuracy):

- C0 (lemmatised BM25 + e5, then a reranker): {{p2.P2}}%
- C1 (the same over contextual indexes): {{p2.P3}}%
- the simple baseline: {{p2.B0}}%

C0 and C1 are both recommended over the baseline, and neither beats the other significantly.
