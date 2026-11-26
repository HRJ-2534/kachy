use pyo3::create_exception;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};

create_exception!(kachy_rs, OutOfBlocksError, PyRuntimeError);
create_exception!(kachy_rs, InvalidBlockError, PyValueError);
create_exception!(kachy_rs, SequenceNotFoundError, PyKeyError);