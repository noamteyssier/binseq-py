//! Evaluate projected features while a CBQ block is borrowed. Only the output
//! buffers outlive the block, so the reader can immediately reuse its storage.
mod ordered;
pub use ordered::OrderedScan;

use std::{fmt, fs::File, path::PathBuf};

use binseq::{
    BinseqRecord,
    cbq::{Attribute, AttributeSet, Reader},
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::invalid;

// Marks invalid UTF-8 inside the io::Error that binseq's parallel reader
// propagates, so both scan paths can raise ValueError rather than OSError.
#[derive(Debug)]
struct InvalidUtf8(String);

impl fmt::Display for InvalidUtf8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidUtf8 {}

fn scan_error(err: binseq::Error) -> PyErr {
    match err {
        binseq::Error::IoError(e) if e.get_ref().is_some_and(|r| r.is::<InvalidUtf8>()) => {
            PyValueError::new_err(e.to_string())
        }
        err => invalid(err),
    }
}

// One-based segment, character offset, optional length, optional search literal.
// No literal denotes GC. Duplicate requests are coalesced by the Python planner.
type Spec = (usize, u32, Option<u32>, Option<String>);

#[derive(Clone, Copy, PartialEq, Eq)]
struct Window {
    start: usize,
    length: Option<usize>,
}

impl Window {
    fn slice(self, sequence: &str) -> &str {
        let length = self.length.unwrap_or(usize::MAX);
        if sequence.is_ascii() {
            let start = self.start.min(sequence.len());
            return &sequence[start..start + length.min(sequence.len() - start)];
        }
        // Match Polars character slicing even on non-ASCII UTF-8 from other writers.
        let boundary = |s: &str, n| s.char_indices().nth(n).map_or(s.len(), |(i, _)| i);
        let tail = &sequence[boundary(sequence, self.start)..];
        &tail[..boundary(tail, length)]
    }
}

struct View {
    window: Window,
    gc: Option<usize>,
    searches: Vec<(String, usize)>,
}

struct Segment {
    index: usize,
    views: Vec<View>,
}

struct Plan {
    segments: Vec<Segment>,
    // A predicate, when present, always uses the first view of the first segment.
    predicate: Option<String>,
    columns: usize,
    ids: bool,
}

impl Plan {
    fn new(count: usize, specs: Vec<Spec>, predicate: Option<Spec>, ids: bool) -> PyResult<Self> {
        let mut plan = Self {
            segments: Vec::new(),
            predicate: None,
            columns: specs.len(),
            ids,
        };
        if let Some((number, start, length, literal)) = predicate {
            plan.view(count, number, start, length)?;
            plan.predicate = Some(
                literal
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| PyValueError::new_err("where requires a nonempty literal"))?,
            );
        }
        for (column, (number, start, length, literal)) in specs.into_iter().enumerate() {
            let view = plan.view(count, number, start, length)?;
            match literal {
                Some(s) if s.is_empty() => return Err(PyValueError::new_err("empty literal")),
                Some(s) => view.searches.push((s, column)),
                None => view.gc = Some(column),
            }
        }
        Ok(plan)
    }

    fn view(
        &mut self,
        count: usize,
        number: usize,
        start: u32,
        length: Option<u32>,
    ) -> PyResult<&mut View> {
        if !(1..=count).contains(&number) {
            return Err(PyValueError::new_err(format!("missing sequence_{number}")));
        }
        let index = number - 1;
        let window = Window {
            start: start as usize,
            length: length.map(|n| n as usize),
        };
        let seg = self
            .segments
            .iter()
            .position(|s| s.index == index)
            .unwrap_or_else(|| {
                self.segments.push(Segment {
                    index,
                    views: Vec::new(),
                });
                self.segments.len() - 1
            });
        let views = &mut self.segments[seg].views;
        let i = views
            .iter()
            .position(|v| v.window == window)
            .unwrap_or_else(|| {
                views.push(View {
                    window,
                    gc: None,
                    searches: Vec::new(),
                });
                views.len() - 1
            });
        Ok(&mut views[i])
    }

    fn attributes(&self) -> AttributeSet {
        AttributeSet::new(if self.segments.is_empty() {
            &[Attribute::SeqLen]
        } else {
            &[Attribute::Seq]
        })
    }

    fn batch(&self) -> Batch {
        Batch {
            columns: vec![Buffers::default(); self.columns],
            ..Default::default()
        }
    }

    fn evaluate(&self, record: impl BinseqRecord, batch: &mut Batch) -> binseq::Result<()> {
        let mut keep = true;
        let mut predicate = self.predicate.as_deref();
        for segment in &self.segments {
            // A rejected row must still report invalid strings in requested columns.
            let sequence = std::str::from_utf8(record.seg_seq(segment.index)).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    InvalidUtf8(format!(
                        "invalid UTF-8 in sequence_{} at record {}",
                        segment.index + 1,
                        record.index()
                    )),
                )
            })?;
            if !keep {
                continue;
            }
            for view in &segment.views {
                let window = view.window.slice(sequence);
                let test = predicate.take();
                if test.is_some_and(|pattern| !window.contains(pattern)) {
                    keep = false;
                    break;
                }
                if let Some(column) = view.gc {
                    let (valid, data) = &mut batch.columns[column];
                    let value = if window.is_empty() {
                        let bits = valid.get_or_insert_with(|| vec![0xff; batch.rows.div_ceil(8)]);
                        push_bit(bits, batch.rows, false);
                        0.0
                    } else {
                        if let Some(bits) = valid {
                            push_bit(bits, batch.rows, true);
                        }
                        let gc = window
                            .bytes()
                            .filter(|b| matches!(b, b'C' | b'G' | b'c' | b'g'))
                            .count();
                        gc as f64 / window.len() as f64
                    };
                    data.extend_from_slice(&value.to_ne_bytes());
                }
                for (pattern, column) in &view.searches {
                    let hit = test == Some(pattern.as_str()) || window.contains(pattern);
                    push_bit(&mut batch.columns[*column].1, batch.rows, hit);
                }
            }
        }
        if keep {
            if self.ids {
                batch.ids.extend_from_slice(&record.index().to_ne_bytes());
            }
            batch.rows += 1;
        }
        Ok(())
    }
}

pub(crate) fn push_bit(bits: &mut Vec<u8>, row: usize, value: bool) {
    if row.is_multiple_of(8) {
        bits.push(0);
    }
    let mask = 1 << (row % 8);
    if value {
        bits[row / 8] |= mask;
    } else {
        bits[row / 8] &= !mask;
    }
}

#[derive(Default)]
struct Batch {
    rows: usize,
    ids: Vec<u8>,
    // Arrow validity bitmap (only for nullable GC) and packed values.
    columns: Vec<Buffers>,
}

impl Batch {
    fn output(self) -> Output {
        (self.rows, self.ids, self.columns)
    }
}

// Validity (absent when no row is null) and values.
type Buffers = (Option<Vec<u8>>, Vec<u8>);
type Output = (usize, Vec<u8>, Vec<Buffers>);

#[pyclass]
pub struct FeatureScan {
    reader: Reader<File>,
    plan: Plan,
}

#[pymethods]
impl FeatureScan {
    #[new]
    #[pyo3(signature=(path, specs, predicate, ids))]
    fn new(path: PathBuf, specs: Vec<Spec>, predicate: Option<Spec>, ids: bool) -> PyResult<Self> {
        let mut reader = Reader::new(File::open(path)?).map_err(invalid)?;
        let plan = Plan::new(reader.header().num_segments(), specs, predicate, ids)?;
        reader.set_decode(plan.attributes());
        Ok(Self { reader, plan })
    }

    #[pyo3(signature=(blocks, limit=None))]
    fn next_batch(
        &mut self,
        py: Python<'_>,
        blocks: usize,
        limit: Option<usize>,
    ) -> PyResult<Option<Output>> {
        py.detach(|| {
            let mut batch = self.plan.batch();
            let limit = limit.unwrap_or(usize::MAX);
            // Only a terminal limit may stop midway through a borrowed block.
            'blocks: for i in 0..blocks {
                let Some(block) = self.reader.next_block().map_err(invalid)? else {
                    if i == 0 {
                        return Ok(None);
                    }
                    break;
                };
                for record in block.records() {
                    self.plan.evaluate(record, &mut batch).map_err(scan_error)?;
                    if batch.rows == limit {
                        break 'blocks;
                    }
                }
                if batch.rows >= 8192 {
                    break;
                }
            }
            Ok(Some(batch.output()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn character_windows() {
        for s in ["", "ACGT", "T🌱CéG", "🌱🌱🌱"] {
            for start in [0, 1, 2, 4, usize::MAX] {
                for length in [None, Some(0), Some(2), Some(usize::MAX)] {
                    let expected: String = s
                        .chars()
                        .skip(start)
                        .take(length.unwrap_or(usize::MAX))
                        .collect();
                    assert_eq!(Window { start, length }.slice(s), expected);
                }
            }
        }
    }

    #[test]
    fn late_null_across_bitmap_boundaries() {
        for first in 0usize..24 {
            let mut bits = vec![0xff; first.div_ceil(8)];
            for row in first..32 {
                push_bit(&mut bits, row, row % 3 == 1);
            }
            for row in 0..32 {
                assert_eq!(
                    bits[row / 8] & (1 << (row % 8)) != 0,
                    row < first || row % 3 == 1
                );
            }
        }
    }
}
