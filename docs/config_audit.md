# Configuration audit

| Field | Paper value | Code value | Status |
|---|---:|---:|---|
| Optimizer | Adam | Adam | OK |
| LR (SCM, CMNIST) | 3e-4 | 3e-4 | OK |
| LR (Waterbirds) | 1e-4 | 1e-4 | OK |
| Batch (SCM, CMNIST / Waterbirds) | 256 / 128 | 256 / 128 | OK |
| Epochs (SCM, CMNIST / Waterbirds) | 200 / 100 | 200 / 100 | OK |
| NT-Xent tau | 0.1 | 0.1 | OK |
| Projection output | 128 | 128 | OK |
| RFF features | 128 | 128 | OK |
| CIR lambda | 0.05 | 0.05 | OK |
| CIR target | projection | projection | OK |
| Backbone | ResNet-18 | ResNet-18 | OK |
| Waterbirds image size | 128 | 128 | OK |
| Seeds | 0,1,2 | runner default 0,1,2 | OK |
| Waterbirds pretraining | unspecified | True for every method | AUTHOR DECISION |
| Scheduler / warmup | unspecified | cosine / warmup field unused | AUTHOR DECISION |
