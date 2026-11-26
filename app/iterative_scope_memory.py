"""Bounded repeated retrieval using the same attention parameters."""
from app.scope_gated_candidate_readout import ScopeGatedCandidateReadout


class IterativeScopeMemory(ScopeGatedCandidateReadout):
    def __init__(self, *, retrieval_steps=1, **kwargs):
        super().__init__(**kwargs)
        if retrieval_steps not in (1,3): raise ValueError('Unsupported retrieval budget')
        self.retrieval_steps=retrieval_steps

    def _read_memory(self, query, bank):
        read,weights=super()._read_memory(query,bank)
        for _ in range(1,self.retrieval_steps):
            read,weights=super()._read_memory(query+read,bank)
        return read,weights
