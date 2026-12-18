//! Decode predicate columns in parallel, then gather only surviving records.
use super::{Buffers, Field, allocate, columns, fetch::gather_sorted, invalid, projection};
use binseq::cbq::{AttributeSet, MmapReader};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::{ops::Range, path::PathBuf};

// Bound read-ahead even when a file contains many tiny blocks. The byte
// target estimates decoded input including attributes gathered after filtering.
// Each range ends on a whole block, so a large block can exceed either target.
const MAX_RANGES: usize = 16;
const TARGET_BYTES: u64 = 32 << 20;
const TARGET_ROWS: usize = 8192;

type Batch = (usize, Vec<Buffers>);

#[pyclass]
pub struct FilteredScan {
    reader: MmapReader,
    fields: Vec<Field>,
    output: Vec<Field>,
    attrs: AttributeSet,
    block: usize,
}

#[pymethods]
impl FilteredScan {
    #[new]
    fn new(path: PathBuf, inputs: Vec<String>, names: Vec<String>) -> PyResult<Self> {
        let mut reader = MmapReader::new(path).map_err(invalid)?;
        let schema = columns(&reader.header());
        let (fields, attrs) = projection(&schema, &inputs)?;
        reader.set_decode(attrs);
        let (output, attrs) = projection(&schema, &names)?;
        Ok(Self {
            reader,
            fields,
            output,
            attrs,
            block: 0,
        })
    }

    fn next_batches(&mut self, py: Python<'_>) -> PyResult<Vec<Batch>> {
        py.detach(|| {
            let mut ranges = Vec::new();
            let mut bytes = 0u64;
            while self.block < self.reader.num_blocks()
                && ranges.len() < MAX_RANGES
                && bytes < TARGET_BYTES
            {
                let start = self.block;
                let mut rows = 0u64;
                while self.block < self.reader.num_blocks()
                    && rows < TARGET_ROWS as u64
                    && bytes < TARGET_BYTES
                {
                    let header = self.reader.block_header(self.block).map_err(invalid)?;
                    rows = rows.saturating_add(header.num_records);
                    for (_, column) in header.columns() {
                        bytes = bytes.saturating_add(column.raw_len);
                    }
                    self.block += 1;
                }
                ranges.push(start..self.block);
            }
            ranges
                .into_par_iter()
                .map(|range| self.decode(range))
                .collect()
        })
    }

    fn gather(&self, py: Python<'_>, ids: Vec<u64>) -> PyResult<Vec<Buffers>> {
        py.detach(|| {
            let mut reader = self.reader.clone();
            reader.set_decode(self.attrs);
            gather_sorted(&mut reader, &self.output, ids)
        })
    }
}

impl FilteredScan {
    fn decode(&self, range: Range<usize>) -> PyResult<Batch> {
        let mut reader = self.reader.clone();
        let mut buffers = allocate(&self.fields, TARGET_ROWS);
        let mut rows = 0;
        for i in range {
            let block = reader.read_block(i).map_err(invalid)?;
            for record in block.records() {
                for (&field, buffer) in self.fields.iter().zip(&mut buffers) {
                    field.append(&record, buffer)?;
                }
                rows += 1;
            }
        }
        Ok((rows, buffers))
    }
}
