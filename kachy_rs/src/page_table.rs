//! PageTable 的 Rust 实现。
//!
//! 契约: 与 kv_cache.page_table.PageTable 逐字段对应。
//! 关键设计:
//!   - allocator 持有 Py<BlockAllocator>，保证 Python 侧 pt.allocator 是同一对象
//!   - 内部调用通过 borrow_mut 借出 &mut BlockAllocator，零 Python 回调
//!   - snapshot 按 id 排序，与 Python 版完全一致
//!   - HashMap 的迭代顺序不确定，snapshot 里显式排序

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::block_allocator::BlockAllocator;
use crate::errors::SequenceNotFoundError;

#[derive(Clone)]
struct Sequence {
    seq_id: usize,
    blocks: Vec<usize>,
    num_tokens: usize,
}

#[pyclass(module = "kachy_rs")]
pub struct PageTable {
    allocator: Py<BlockAllocator>,
    sequences: HashMap<usize, Sequence>,
    next_seq_id: usize,
}

#[pymethods]
impl PageTable {
    #[new]
    fn new(allocator: Bound<'_, BlockAllocator>) -> Self {
        Self {
            allocator: allocator.unbind(),
            sequences: HashMap::new(),
            next_seq_id: 0,
        }
    }

    // ---------------------------------------------------------------- 属性
    #[getter]
    fn allocator(&self, py: Python<'_>) -> Py<BlockAllocator> {
        self.allocator.clone_ref(py)
    }

    #[getter]
    fn num_sequences(&self) -> usize {
        self.sequences.len()
    }

    // ---------------------------------------------------------------- 创建
    fn new_sequence(&mut self) -> usize {
        let sid = self.next_seq_id;
        self.next_seq_id += 1;
        self.sequences.insert(
            sid,
            Sequence { seq_id: sid, blocks: Vec::new(), num_tokens: 0 },
        );
        sid
    }

    // ---------------------------------------------------------------- 追加
    fn append_token(&mut self, py: Python<'_>, seq_id: usize) -> PyResult<()> {
        // 借出 &mut BlockAllocator —— 不触发 Python 回调
        let allocator = self.allocator.clone_ref(py);
        let mut alloc = allocator.bind(py).borrow_mut();
        let bs = alloc.block_size;

        let seq = self.sequences.get_mut(&seq_id).ok_or_else(|| {
            SequenceNotFoundError::new_err(format!("序列 {} 不存在", seq_id))
        })?;

        let num = seq.num_tokens;
        let last: usize;

        if num == 0 || num % bs == 0 {
            // 缺页：分配新块
            let ids = alloc.allocate(1)?;
            last = ids[0];
            seq.blocks.push(last);
        } else {
            // 写入现有尾块：共享则先 COW
            let l = *seq.blocks.last().expect("num > 0 implies non-empty");
            if alloc.block_ref_count(l)? > 1 {
                let new_l = alloc.cow_split(l)?;
                *seq.blocks.last_mut().unwrap() = new_l;
                last = new_l;
            } else {
                last = l;
            }
        }

        seq.num_tokens += 1;
        let used = ((seq.num_tokens - 1) % bs) + 1;
        alloc.record_usage(last, used)?;

        Ok(())
    }

    // ---------------------------------------------------------------- 翻译
    fn translate(
        &self,
        py: Python<'_>,
        seq_id: usize,
        logical_idx: usize,
    ) -> PyResult<(usize, usize)> {
        let bs = self.allocator.bind(py).borrow().block_size;
        let seq = self.sequences.get(&seq_id).ok_or_else(|| {
            SequenceNotFoundError::new_err(format!("序列 {} 不存在", seq_id))
        })?;
        if logical_idx >= seq.num_tokens {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "seq {} 逻辑索引 {} 越界（num_tokens={}）",
                seq_id, logical_idx, seq.num_tokens
            )));
        }
        Ok((seq.blocks[logical_idx / bs], logical_idx % bs))
    }

    // ---------------------------------------------------------------- fork
    fn fork(&mut self, py: Python<'_>, src_seq: usize) -> PyResult<usize> {
        // 先取出源序列的克隆（释放对 self.sequences 的借用）
        let src = self
            .sequences
            .get(&src_seq)
            .ok_or_else(|| {
                SequenceNotFoundError::new_err(format!("序列 {} 不存在", src_seq))
            })?
            .clone();

        let new_id = self.next_seq_id;
        self.next_seq_id += 1;

        self.sequences.insert(
            new_id,
            Sequence {
                seq_id: new_id,
                blocks: src.blocks.clone(),
                num_tokens: src.num_tokens,
            },
        );

        // 逐块引用计数 +1
        let allocator = self.allocator.clone_ref(py);
        let mut alloc = allocator.bind(py).borrow_mut();
        for &blk in &src.blocks {
            alloc.fork(blk)?;
        }

        Ok(new_id)
    }

    // ---------------------------------------------------------------- 释放
    fn free(&mut self, py: Python<'_>, seq_id: usize) -> PyResult<()> {
        let seq = self.sequences.remove(&seq_id).ok_or_else(|| {
            SequenceNotFoundError::new_err(format!("序列 {} 不存在", seq_id))
        })?;

        if !seq.blocks.is_empty() {
            let allocator = self.allocator.clone_ref(py);
            let mut alloc = allocator.bind(py).borrow_mut();
            alloc.free(seq.blocks)?;
        }
        Ok(())
    }

    // ---------------------------------------------------------------- 查询
    fn num_tokens_of(&self, seq_id: usize) -> PyResult<usize> {
        self.sequences
            .get(&seq_id)
            .map(|s| s.num_tokens)
            .ok_or_else(|| {
                SequenceNotFoundError::new_err(format!("序列 {} 不存在", seq_id))
            })
    }

    fn blocks_of(&self, seq_id: usize) -> PyResult<Vec<usize>> {
        self.sequences
            .get(&seq_id)
            .map(|s| s.blocks.clone())
            .ok_or_else(|| {
                SequenceNotFoundError::new_err(format!("序列 {} 不存在", seq_id))
            })
    }

    // ---------------------------------------------------------------- 快照
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("next_seq_id", self.next_seq_id)?;

        // 序列按 id 升序（HashMap 迭代顺序不确定，必须显式排序）
        let mut sids: Vec<usize> = self.sequences.keys().copied().collect();
        sids.sort_unstable();

        let seqs_list = PyList::empty(py);
        for sid in sids {
            let s = &self.sequences[&sid];
            let sd = PyDict::new(py);
            sd.set_item("id", s.seq_id)?;
            sd.set_item("num_tokens", s.num_tokens)?;
            sd.set_item("blocks", s.blocks.clone())?;
            seqs_list.append(sd)?;
        }
        d.set_item("sequences", seqs_list)?;

        let alloc_snap = self.allocator.bind(py).borrow().snapshot(py)?;
        d.set_item("allocator", alloc_snap)?;

        Ok(d)
    }

    // ---------------------------------------------------------------- 复位
    fn reset(&mut self, py: Python<'_>) {
        self.sequences.clear();
        self.next_seq_id = 0;
        let a = self.allocator.clone_ref(py);
        a.bind(py).borrow_mut().reset();
    }

    fn __repr__(&self) -> String {
        format!(
            "PageTable(num_sequences={}, next_seq_id={})",
            self.sequences.len(),
            self.next_seq_id
        )
    }
}