---
reth-provider: patch
---

Fixed `ConsistentProvider` returning transactions and receipts by hash from blocks that were reorged out but not yet removed from storage.
