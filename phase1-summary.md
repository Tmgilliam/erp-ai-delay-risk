# Delay risk | Evidence and deployment review

**December 16, 2026 · v1.1** · [Project overview](README.md)

## What can be inspected

- [API routes](app/main.py) cover health, individual scoring, batch scoring and monitoring.
- [Feature preparation and scoring](src/api.py) show order identifiers excluded from model features and columns aligned with the training schema.
- [Migration design](docs/azure-migration-architecture.md) describes a target environment.

## Verify before claiming deployment

Start the service using the local instructions in the README. Use only a trusted model artifact and synthetic orders. Record the code revision, model version, test date and environment.

1. Check the local health route and inspect the generated schema at `http://127.0.0.1:8001/docs`. If startup fails, record the dependency or model-loading error.
2. Score one synthetic order alone and in a batch. Verify matching identifiers, probability within 0 to 1 and consistent flags. Submit a malformed quantity and confirm rejection.
3. For a hosted claim, attach a sanitized revision record from the provider, a dated response from that revision, an authorization test and a rollback result. Keep private endpoints and account identifiers out of public artifacts.

| Platform | Proposed service | Evidence to collect |
|---|---|---|
| AWS | App Runner | Service revision and a synthetic prediction |
| Azure | Container Apps | Active revision and a synthetic prediction |
| Google Cloud | Cloud Run | Traffic allocation, revision and a synthetic prediction |

These are design alternatives. A repository URL cannot verify a running service. The earlier Cloud Run deployment statement remains unconfirmed. No production availability, commercial use or financial impact is asserted.

## Change record

v1.1 separates implemented scoring interfaces from hosted verification and replaces the circular deployment link. The prior history remains in Git.
