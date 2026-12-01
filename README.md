# ChequeGuard
ChequeGuard Check

Academic research into inconsistencies between Iranian financial-document images
and independently supplied text. Stages 1–3 contain the hardware, scientific and
architecture reports in [docs](docs/).

Stage 4 provides a CPU-only Python 3.11 Docker environment, dependency lock and
model-free runtime diagnostics. See [installation](docs/installation.md) and
[Docker setup and validation](docs/docker_setup.md).

PaddlePaddle 3.3.0 and 3.0.0 both raised an illegal-instruction signal on the
target i5-2400S. PaddlePaddle/PaddleOCR/PaddleX are therefore excluded from the
default image. Persian OCR and pretrained model inference remain unverified.
No document-analysis application or model acquisition has been implemented yet.
