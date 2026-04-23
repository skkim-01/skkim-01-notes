# PII Identification

> **Period**: 2024-05 ~ 2024-08
> **Summary** — End-to-end record of building a Korean-language PII
> (personally identifiable information) detection model for customer
> support tickets. Covers the full pipeline from GPU infrastructure to
> serving: Ubuntu/H100 driver setup, dataset collection (including a
> programmatic generator), model training, evaluation, and service
> deployment.
>
> **Language**: Korean (per the repository [language policy](../README.md#language-policy)).

## Documents

### Main

- **01** — [Ubuntu 22.04.3 LTS H100 Driver Settings](./01-ubuntu-22.04-h100-driver-settings/)
- **02** — [개인 정보 데이터셋 수집](./02-dataset-collection/)
- **03** — [개인 정보 식별 모델 학습](./03-model-training/)
- **04** — [개인 정보 식별 모델 평가](./04-model-evaluation/)
- **05** — [개인 정보 식별 서비스 제공](./05-service-deployment/)

### Appendix

- **Appendix 01** — [llama3 모델 코드 분석](./appendix-01-llama3-code-analysis/)
- **Appendix 02** — [LiMA: Effective fine tuning with small datasets](./appendix-02-lima-small-datasets/)
