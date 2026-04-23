# Vector DB Comparison

> **Summary** — Evaluation report for open-source vector databases surveyed during retrieval experiments in the pii-identification series. Covers Milvus, Qdrant, Chroma, and Weaviate with fields for implementation language, underlying storage, Git repos, Python SDKs, async support, and Kubernetes readiness, anchored by references to the Superlinked comparison site and a 2023-10 Reddit strategy thread that leans toward Milvus. Notable for being the most tangential note in the series relative to the main PII flow, acting as a scratchpad of candidate stacks rather than a decision record. Typos found in later review were corrected inline and logged at the bottom.
>
> **Language**: Korean · **작성일**: 2024년 10월

## vector db 비교 사이트

- <https://superlinked.com/vector-db-comparison>

- 오픈소스, pypi 다운로드 수로 정렬하였으며, 다양한 vector db를 여러 항목에서 비교해 둔 사이트

![](./assets/media/image1.png)

## 2023. 10. 레딧에서 비교한 vector db

- <https://www.reddit.com/r/vectordatabase/comments/170j6zd/my_strategy_for_picking_a_vector_database_a/?chainedPosts=t3_170jigz>

본문과 리플 의견을 종합하면 milvus가 가장 좋아보인다.

![](./assets/media/image3.png)

## Milvus DB

개발 언어

- golang

사용 db

- etcd- kv cache / rocksdb

git

- <https://github.com/milvus-io/milvus>

python sdk

- <https://github.com/milvus-io/pymilvus>

manual

- <https://milvus.io/docs>

async 지원 여부

- grpc, search 기능에 대하여 지원하는 것으로 보이나, 다른 sdk 함수에 대한 보장이 없음

- 함수 호출 시 파라미터에 _async=True로 비동기 수행하는 것으로 보임

- 공식 예제에서 코드를 찾기 힘듬

k8s

- O

특이사항

- rbac access control

## qdrant DB

개발 언어

- rust

storage

- RAM cache with memmap / rocksdb

git

- <https://github.com/qdrant/qdrant>

python sdk

- <https://github.com/qdrant/qdrant-client>

manual

- <https://qdrant.tech/documentation/concepts/>

async 지원 여부

- async 공식 지원

- AsyncQdrantClient

k8s

- O

## chroma DB

개발 언어

- python, rust

사용 db

- sqlite, file, s3

git

- <https://github.com/chroma-core/chroma>

python sdk

- <https://github.com/chroma-core/chroma>

async 지원 여부

- O

- class AsyncAdminClient(SharedSystemClient, AsyncAdminAPI):

k8s

- O

## weaviate DB

개발 언어

- go

storage

- boltdb: key/value store, file store

git

- <https://github.com/weaviate/weaviate>

python sdk

- <https://github.com/weaviate/weaviate-python-client>

manual

- <https://weaviate.io/developers/weaviate>

async 지원 여부

- 4.0.0부터 지원

- <https://github.com/weaviate/weaviate-python-client/pull/1007>

- WeaviateAsyncClient

![](./assets/media/image2.png)

k8s

- O

---

## 본문 수정 내역

- **오타 수정**: `Mlivus DB` → `Milvus DB` (섹션 제목).

## Errata (보완 사항, 본문 미반영)

- **`etcd- kv cache`의 하이픈 표기**: 원문의 `- etcd- kv cache / rocksdb`는 bullet 하이픈과 단어 하이픈이 겹쳐 의미가 애매하다. `etcd (kv cache) / rocksdb` 의도로 보이지만 원문을 그대로 보존하였다.
- **Chroma DB 항목에 `manual` 누락**: 다른 DB 항목과 달리 chroma 섹션은 공식 문서 링크가 빠져 있다. 후속 리뷰 시 <https://docs.trychroma.com/> 등을 추가 고려.
- **Weaviate async 지원 버전 표기**: `4.0.0부터 지원`으로만 적혀 있어 `weaviate-python-client 4.0.0`인지 서버 버전인지 명시되지 않았다. PR 링크(`weaviate-python-client/pull/1007`)로 미루어 파이썬 클라이언트 4.0.0으로 추정되나, 본문에는 명시되지 않았다.
- **비교 결론 부재**: 네 개 DB를 나열하였으나 실제로 어떤 DB를 채택했는지, 혹은 어느 기준이 결정적이었는지에 대한 결론 문장이 없다. 본 노트가 retrieval 실험의 스크래치패드 성격임을 감안해 그대로 남긴다.
