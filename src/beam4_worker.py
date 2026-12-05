"""Unchanged production A-E worker plus fixed-query replay entry point."""
from large_de_worker import FullDEWorker
from attention_de_compact_replay import ReplayWorker

class Beam4Worker(FullDEWorker):
    def aisys_replay_beam4(self, ids, config, offload):
        return ReplayWorker.aisys_run_de(self, ids, config, offload)
