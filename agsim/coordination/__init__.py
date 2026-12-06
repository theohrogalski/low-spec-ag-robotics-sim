"""Fleet coordination: belief map, coordinators, allocators, comm model.

Importing this package registers:
  coordinator: market, decentralized
  allocator:   greedy, hungarian, auction (+ llm if agsim.coordination.llm_allocator imports)
"""
from agsim.coordination.base import Allocator, BeliefStatus, Coordinator, FruitBelief  # noqa: F401
from agsim.coordination.comm import CommModel  # noqa: F401
from agsim.coordination.belief import BeliefManager, FruitBeliefView  # noqa: F401
from agsim.coordination.allocators import (  # noqa: F401
    AuctionAllocator, GreedyAllocator, HungarianAllocator)
from agsim.coordination.coordinator import (  # noqa: F401
    DecentralizedCoordinator, MarketCoordinator)

try:  # owned by the agentic team; optional
    from agsim.coordination import llm_allocator  # noqa: F401
except Exception:  # noqa: BLE001
    llm_allocator = None
