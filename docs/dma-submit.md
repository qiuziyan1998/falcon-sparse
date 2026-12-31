# Layerwise DMA submission

Falcon Sparse exposes `BankDmaSubmitter` for integrations that already own a
layerwise bank stream. It submits one closure per bank and returns a future
whose result is the device event recorded after submission. A single worker
per bank preserves the existing save/load FIFO.

LMCache-KV enables this adapter only when
`FALCON_SPARSE_ASYNC_COPY_SUBMIT=1`. The default remains synchronous. The
asynchronous mode is useful when the caller has independent device work between
submission and its existing event join. It does not wait for device completion
in the worker.
