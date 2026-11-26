"""KV Cache 分页内存管理子系统（Python 参考实现）。

入口约定（重要）:
    - PageTable + BlockAllocator 是契约 v1.0 冻结层：allocate 在池满时会
      静默换出活跃块而不通知页表（仅元数据、数据丢失语义），只适用于
      差分测试与容量无压力场景。
    - 需要换出/换入的正确语义时，请使用 SwappingPageTable +
      SwappingBlockAllocator（swap_manager.py）——它维护驻留位、缺页
      换入与内容校验，是所有实验的默认入口。
    - 伙伴/位图分配策略见 alloc_strategies.py。

未来将通过环境变量 KV_IMPL=python|rust 切换底层实现。
"""
from .block_allocator import (
    BlockAllocator,
    BlockMeta,
    BlockState,
    InvalidBlockError,
    OutOfBlocksError,
)
from .page_table import (
    PageTable,
    Sequence,
    SequenceNotFoundError
)
from .random_workload import (
    Operation,
    WorkloadGenerator,
    canonical_hash,
    load_golden,
    run_workload,
    save_golden,
)
from .alloc_strategies import BitmapAllocator, BuddyAllocator
from .tensor_backend import (
    TorchKVBlockStore,
    TensorShapeError,
    SwapSlotError,
    SwapCapacityError,
)
from .swap_manager import (
    CpuSwapSpace,
    SwappingBlockAllocator,
    SwappingPageTable,
    SwapContentError,
    SwapSpaceFullError,
)
from .tensor_swap_manager import TensorSwappingPageTable
from .hf_cache_adapter import HFKVCacheAdapter, HFCacheFormatError, hf_cache_geometry

__all__ = [
    "HFKVCacheAdapter",
    "HFCacheFormatError",
    "hf_cache_geometry",
    "TensorSwappingPageTable",
    "TorchKVBlockStore",
    "TensorShapeError",
    "SwapSlotError",
    "SwapCapacityError",
    "BlockAllocator",
    "BlockMeta",
    "BlockState",
    "InvalidBlockError",
    "OutOfBlocksError",
    "PageTable",
    "Sequence",
    "SequenceNotFoundError",
    "Operation",
    "WorkloadGenerator",
    "run_workload",
    "canonical_hash",
    "save_golden",
    "load_golden",
    "BuddyAllocator",
    "BitmapAllocator",
    "CpuSwapSpace",
    "SwappingBlockAllocator",
    "SwappingPageTable",
    "SwapContentError",
    "SwapSpaceFullError",
]

__version__ = "0.1.2"
