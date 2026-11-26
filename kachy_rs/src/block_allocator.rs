//! BlockAllocator 的 Rust 实现。
//!
//! 严格遵守 docs/interface_contract.md：
//!   - 方法签名、返回值类型、异常名与 Python 版逐字对应
//!   - snapshot() 返回的 dict 结构、字段顺序、排序规则完全一致
//!   - LRU 使用内部单调时钟（u64），与 Python 的 _clock 语义相同

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::errors::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockState {
    Free,
    Active,
}

impl BlockState {
    #[inline]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BlockState::Free => "free",
            BlockState::Active => "active",
        }
    }
}

#[derive(Clone)]
pub(crate) struct BlockMeta {
    pub(crate) id: usize,
    pub(crate) ref_count: usize,
    pub(crate) state: BlockState,
    pub(crate) last_access: u64,
    pub(crate) used_slots: usize,
}

#[pyclass(module = "kachy_rs")]
pub struct BlockAllocator {
    pub(crate) num_blocks: usize,
    pub(crate) block_size: usize,
    pub(crate) blocks: Vec<BlockMeta>,
    pub(crate) free: Vec<usize>,
    pub(crate) clock: u64,
    pub(crate) num_allocations: usize,
    pub(crate) num_frees: usize,
    pub(crate) num_evictions: usize,
    pub(crate) num_cow_copies: usize,
}

#[pymethods]
impl BlockAllocator {
    #[new]
    fn new(num_blocks: usize, block_size: usize) -> PyResult<Self> {
        if num_blocks == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "num_blocks 必须为正整数",
            ));
        }
        if block_size == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "block_size 必须为正整数",
            ));
        }

        let blocks = (0..num_blocks)
            .map(|i| BlockMeta {
                id: i,
                ref_count: 0,
                state: BlockState::Free,
                last_access: 0,
                used_slots: 0,
            })
            .collect();
        // 栈式空闲池，与 Python 的 list(range(n-1, -1, -1)) 语义一致
        let free: Vec<usize> = (0..num_blocks).rev().collect();

        Ok(Self {
            num_blocks,
            block_size,
            blocks,
            free,
            clock: 0,
            num_allocations: 0,
            num_frees: 0,
            num_evictions: 0,
            num_cow_copies: 0,
        })
    }

    /// 属性
    #[getter]
    fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    #[getter]
    fn block_size(&self) -> usize {
        self.block_size
    }

    #[getter]
    fn num_free(&self) -> usize {
        self.free.len()
    }

    #[getter]
    fn num_active(&self) -> usize {
        self.num_blocks - self.free.len()
    }

    pub(crate) fn block_ref_count(&self, block_id: usize) -> PyResult<usize> {
        self.check_bid(block_id)?;
        Ok(self.blocks[block_id].ref_count)
    }

    /// 分配
    pub(crate) fn allocate(&mut self, n: usize) -> PyResult<Vec<usize>> {
        if n > self.num_blocks {
            return Err(OutOfBlocksError::new_err(format!(
                "请求 {} 个块，但物理块总数只有 {}",
                n, self.num_blocks
            )));
        }
        if n == 0 {
            return Ok(Vec::new());
        }

        // 缺页处理：按需换出，与 Python 的 while 循环一一对应
        while self.free.len() < n {
            let victim = self.steal_for_eviction(self.clock as f64);
            if victim.is_none() {
                return Err(OutOfBlocksError::new_err(format!(
                    "请求 {} 个块，当前仅 {} 空闲，且无可换出块",
                    n,
                    self.free.len()
                )));
            }
        }

        self.clock += 1;
        let now = self.clock;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let bid = self.free.pop().expect("free non-empty after check");
            let m = &mut self.blocks[bid];
            m.state = BlockState::Active;
            m.ref_count = 1;
            m.last_access = now;
            m.used_slots = self.block_size; // 默认满块
            out.push(bid);
        }
        self.num_allocations += 1;
        Ok(out)
    }

    /// 释放
    pub(crate) fn free(&mut self, block_ids: Vec<usize>) -> PyResult<()> {
        if block_ids.is_empty() {
            return Ok(());
        }

        self.clock += 1;
        let now = self.clock;

        for &bid in &block_ids {
            self.check_bid(bid)?;

            if self.blocks[bid].state == BlockState::Free {
                return Err(InvalidBlockError::new_err(format!(
                    "块 {} 已处于 FREE 状态（double free？）",
                    bid
                )));
            }
            if self.blocks[bid].ref_count == 0 {
                return Err(InvalidBlockError::new_err(format!(
                    "块 {} ref_count=0，状态异常",
                    bid
                )));
            }

            self.blocks[bid].ref_count -= 1;
            self.blocks[bid].last_access = now;

            if self.blocks[bid].ref_count == 0 {
                self.blocks[bid].state = BlockState::Free;
                self.blocks[bid].used_slots = 0;
                self.free.push(bid);
            }
        }

        self.num_frees += 1;
        Ok(())
    }

    /// COW
    pub(crate) fn fork(&mut self, src: usize) -> PyResult<usize> {
        self.check_bid(src)?;
        if self.blocks[src].state != BlockState::Active {
            return Err(InvalidBlockError::new_err(format!(
                "无法 fork 块 {}：当前状态 {}",
                src,
                self.blocks[src].state.as_str()
            )));
        }
        self.clock += 1;
        self.blocks[src].ref_count += 1;
        self.blocks[src].last_access = self.clock;
        Ok(src)
    }

    pub(crate) fn cow_split(&mut self, src: usize) -> PyResult<usize> {
        self.check_bid(src)?;
        if self.blocks[src].state != BlockState::Active {
            return Err(InvalidBlockError::new_err(format!(
                "无法 cow_split 块 {}：当前状态 {}",
                src,
                self.blocks[src].state.as_str()
            )));
        }

        // 独占：无需分裂
        if self.blocks[src].ref_count <= 1 {
            self.clock += 1;
            self.blocks[src].last_access = self.clock;
            return Ok(src);
        }

        let used = self.blocks[src].used_slots;
        let new_bid = self.allocate(1)?[0];
        self.blocks[new_bid].used_slots = used;

        self.blocks[src].ref_count -= 1;
        self.clock += 1;
        self.blocks[src].last_access = self.clock;
        self.num_cow_copies += 1;

        Ok(new_bid)
    }

    /// 换出
    fn steal_for_eviction(&mut self, _now: f64) -> Option<usize> {
        // 契约: 选最久未访问、且 ref_count == 1 的 ACTIVE 块
        let mut victim: Option<usize> = None;
        let mut victim_clock = u64::MAX;

        for (i, m) in self.blocks.iter().enumerate() {
            if m.state != BlockState::Active {
                continue;
            }
            if m.ref_count != 1 {
                continue;
            }
            if m.last_access < victim_clock {
                victim = Some(i);
                victim_clock = m.last_access;
            }
        }

        if let Some(bid) = victim {
            self.blocks[bid].state = BlockState::Free;
            self.blocks[bid].ref_count = 0;
            self.blocks[bid].used_slots = 0;
            self.free.push(bid);
            self.num_evictions += 1;
        }

        victim
    }

    /// 度量
    pub(crate) fn record_usage(&mut self, block_id: usize, used_slots: usize) -> PyResult<()> {
        self.check_bid(block_id)?;
        if used_slots > self.block_size {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "used_slots={} 超出 [0, {}]",
                used_slots, self.block_size
            )));
        }
        if self.blocks[block_id].state != BlockState::Active {
            return Err(InvalidBlockError::new_err(format!(
                "无法 record_usage 块 {}：状态 {}",
                block_id,
                self.blocks[block_id].state.as_str()
            )));
        }
        self.clock += 1;
        self.blocks[block_id].used_slots = used_slots;
        self.blocks[block_id].last_access = self.clock;
        Ok(())
    }

    fn fragmentation_ratio(&self) -> f64 {
        let mut cap: usize = 0;
        let mut used: usize = 0;
        for m in &self.blocks {
            if m.state == BlockState::Active {
                cap += self.block_size;
                used += m.used_slots;
            }
        }
        if cap == 0 {
            return 0.0;
        }
        1.0 - (used as f64) / (cap as f64)
    }

    fn utilization(&self) -> f64 {
        (self.num_blocks - self.free.len()) as f64 / self.num_blocks as f64
    }

    /// 快照
    pub(crate) fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("num_blocks", self.num_blocks)?;
        d.set_item("block_size", self.block_size)?;

        // 契约: free 必须升序
        let mut free_sorted = self.free.clone();
        free_sorted.sort_unstable();
        d.set_item("free", free_sorted)?;

        // 契约: blocks 按 id 升序（我们的 Vec 天然有序）
        let blocks_list = PyList::empty(py);
        for m in &self.blocks {
            let bd = PyDict::new(py);
            bd.set_item("id", m.id)?;
            bd.set_item("ref", m.ref_count)?;
            bd.set_item("state", m.state.as_str())?;
            bd.set_item("used", m.used_slots)?;
            blocks_list.append(bd)?;
        }
        d.set_item("blocks", blocks_list)?;

        let counters = PyDict::new(py);
        counters.set_item("allocations", self.num_allocations)?;
        counters.set_item("frees", self.num_frees)?;
        counters.set_item("evictions", self.num_evictions)?;
        counters.set_item("cow_copies", self.num_cow_copies)?;
        d.set_item("counters", counters)?;

        Ok(d)
    }

    pub(crate) fn reset(&mut self) {
        for m in &mut self.blocks {
            m.ref_count = 0;
            m.state = BlockState::Free;
            m.last_access = 0;
            m.used_slots = 0;
        }
        self.free = (0..self.num_blocks).rev().collect();
        self.clock = 0;
        self.num_allocations = 0;
        self.num_frees = 0;
        self.num_evictions = 0;
        self.num_cow_copies = 0;
    }

    fn __repr__(&self) -> String {
        format!(
            "BlockAllocator(num_blocks={}, block_size={}, free={}, active={}, evictions={})",
            self.num_blocks,
            self.block_size,
            self.free.len(),
            self.num_blocks - self.free.len(),
            self.num_evictions
        )
    }
}

/// 私有辅助（不暴露给 Python）
impl BlockAllocator {
    #[inline]
    fn check_bid(&self, block_id: usize) -> PyResult<()> {
        if block_id >= self.num_blocks {
            return Err(InvalidBlockError::new_err(format!(
                "非法 block_id: {}",
                block_id
            )));
        }
        Ok(())
    }
}
