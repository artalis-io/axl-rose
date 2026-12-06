# Axl Rose

> Welcome to the jungle of documents. We've got fun and games, and *ranked evidence*.

Axl Rose is a C11 inference library for the **XLM-R** encoder family. It
produces dense embeddings, sparse lexical weights and reranking scores for
**BGE-M3** and **bge-reranker-v2-m3**. It is CPU-first (scalar reference,
AVX2/FMA, NEON), with CUDA for bulk ingestion and reranking. It has no Python
or framework dependency at runtime.

It is the retrieval engine of the Artalis stack:

- **Inkleberry Finn**: reasoning and generation
- **Jev Bush**: probabilistic decisions
- **Axl Rose**: retrieval intelligence

Status: **design** ([docs/design.md](docs/design.md)). The model selection,
storage format and scope are backed by the Phase 0 qualification in
`artalis-io/docintel-qualification`.

Storage, quantisation policy, candidate selection, fusion and provenance
belong to the application (Hull), not to this library.

Licence: [Apache-2.0](LICENSE). The model weights carry their own licences:
BGE-M3 is MIT, bge-reranker-v2-m3 is Apache-2.0.
