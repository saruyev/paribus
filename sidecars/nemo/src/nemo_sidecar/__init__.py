"""NVIDIA NeMo ASR models as a paribus sidecar.

NeMo lives in its own environment (sidecars/nemo, its own lock), because its pins would
move packages of paribus's own environment. paribus reaches it through `type: sidecar`
like any engine in another process, so what is measured is NeMo as you would run it:
`ASRModel.transcribe` on the loaded model, nothing of ours inside the timing.
"""
