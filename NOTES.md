# Phase 0 — Setup Notes

## QLoRA Smoke Test

- GPU: NVIDIA Tesla T4 (16 GB)
- Sequence length: 1024
- Training steps: 10
- Training loss: 2.2165
- Trainable parameters: 6,815,744
- Trainable parameter percentage: 0.0848%
- Peak GPU memory during training: Not captured.
- Current GPU memory after training: 3.88 GB allocated, 5.02 GB reserved.
- Note: Post-training memory is not a substitute for peak training memory.

## Dataset facts (fill from official sources)
| | WebQSP | Head2Tail | CRAG |
|---|---|---|---|
| Source/version | | | |
| Licence | | | |
| Total questions | | | |
| Gold answers | | | |
| Official splits | | | |

## TODO
- Capture QLoRA peak GPU memory (torch.cuda.max_memory_allocated) in Phase 5
- Test bootstrap on Colab; log one dummy W&B run
