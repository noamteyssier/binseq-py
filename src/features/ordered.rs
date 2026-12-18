//! Bounded parallel range evaluation. A wave joins before returning to Python,
//! so cancellation never leaves workers blocked on a consumer or holding the GIL.
use std::{mem, path::PathBuf, sync::Mutex};

use binseq::{
    ParallelProcessor, ParallelReader,
    cbq::{BlockRange, MmapReader},
};
use pyo3::exceptions::PyOSError;

use super::*;

struct Worker<'a> {
    plan: &'a Plan,
    completed: &'a Mutex<Vec<(u64, Output)>>,
    start: Option<u64>,
    batch: Batch,
}

impl Clone for Worker<'_> {
    fn clone(&self) -> Self {
        Self {
            plan: self.plan,
            completed: self.completed,
            start: None,
            batch: self.plan.batch(),
        }
    }
}

impl ParallelProcessor for Worker<'_> {
    fn process_record<R: BinseqRecord>(&mut self, record: R) -> binseq::Result<()> {
        self.start.get_or_insert(record.index());
        self.plan.evaluate(record, &mut self.batch)?;
        Ok(())
    }

    fn on_batch_complete(&mut self) -> binseq::Result<()> {
        // Use the first *input* ordinal, even for a completely filtered block.
        if let Some(first) = self.start.take() {
            let batch = mem::replace(&mut self.batch, self.plan.batch());
            self.completed.lock().unwrap().push((first, batch.output()));
        }
        Ok(())
    }
}

#[pyclass]
pub struct OrderedScan {
    reader: MmapReader,
    plan: Plan,
    threads: usize,
    block: usize,
    start: usize,
}

#[pymethods]
impl OrderedScan {
    #[new]
    #[pyo3(signature=(path, specs, predicate, ids, threads))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        specs: Vec<Spec>,
        predicate: Option<Spec>,
        ids: bool,
        threads: usize,
    ) -> PyResult<Self> {
        py.detach(|| {
            let mut reader = MmapReader::new(path).map_err(invalid)?;
            let plan = Plan::new(reader.num_segments(), specs, predicate, ids)?;
            reader.set_decode(plan.attributes());
            // process_parallel_range derives absolute ordinals by subtraction.
            // Check cumulative counts before trusting them, including later
            // entries that might otherwise overlap an earlier requested range.
            let mut total = 0u64;
            for (entry, header) in reader
                .index()
                .iter_blocks()
                .zip(reader.iter_block_headers())
            {
                total = total
                    .checked_add(header.map_err(invalid)?.num_records)
                    .ok_or_else(|| PyOSError::new_err("CBQ record count overflow"))?;
                if entry != BlockRange::new(entry.offset(), total)
                    || usize::try_from(total).is_err()
                {
                    return Err(PyOSError::new_err(
                        "CBQ index and block record counts differ",
                    ));
                }
            }
            Ok(Self {
                reader,
                plan,
                threads,
                block: 0,
                start: 0,
            })
        })
    }

    fn next_batches(&mut self, py: Python<'_>, blocks: usize) -> PyResult<Option<Vec<Output>>> {
        py.detach(|| {
            if self.block == self.reader.num_blocks() {
                return Ok(None);
            }
            let stop = self
                .block
                .saturating_add(blocks)
                .min(self.reader.num_blocks());
            let mut end = self.start;
            for i in self.block..stop {
                end += self.reader.block_header(i).map_err(invalid)?.num_records as usize;
            }
            let completed = Mutex::new(Vec::with_capacity(stop - self.block));
            let worker = Worker {
                plan: &self.plan,
                completed: &completed,
                start: None,
                batch: Batch::default(),
            };
            self.reader
                .clone()
                .process_parallel_range(worker, self.threads, self.start..end)
                .map_err(scan_error)?;
            self.start = end;
            self.block = stop;
            let mut results = completed.into_inner().unwrap();
            results.sort_unstable_by_key(|(id, _)| *id);
            Ok(Some(results.into_iter().map(|(_, batch)| batch).collect()))
        })
    }
}
