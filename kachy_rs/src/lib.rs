use pyo3::{
    Bound, PyResult, pymodule,
    types::{PyModule, PyModuleMethods},
};

use crate::{
    block_allocator::BlockAllocator, errors::{InvalidBlockError, OutOfBlocksError, SequenceNotFoundError}, page_table::PageTable,
};

pub mod block_allocator;
pub mod page_table;
pub mod errors;

#[pymodule]
pub fn kachy_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BlockAllocator>()?;
    m.add_class::<PageTable>()?;

    let py = m.py();

    m.add("OutOfBlocksError", py.get_type::<OutOfBlocksError>())?;
    m.add("InvalidBlockError", py.get_type::<InvalidBlockError>())?;
    m.add("SequenceNotFoundError", py.get_type::<SequenceNotFoundError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
