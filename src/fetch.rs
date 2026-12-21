use super::{Buffers, allocate, columns, invalid, projection, tags::TagSpec};
use binseq::{BinseqRecord, cbq::MmapReader};
use pyo3::{
    exceptions::{PyIndexError, PyOSError},
    prelude::*,
};
use std::path::PathBuf;

type Selection = (
    Vec<(String, &'static str)>,
    Vec<Buffers>,
    usize,
    Option<Vec<usize>>,
);

#[pyfunction]
pub fn fetch(
    py: Python<'_>,
    path: PathBuf,
    ids: Vec<u64>,
    names: Option<Vec<String>>,
    tags: Option<Vec<TagSpec>>,
) -> PyResult<Selection> {
    py.detach(|| {
        let mut reader = MmapReader::new(path).map_err(invalid)?;
        let schema = columns(&reader.header(), tags)?;
        let names = names.unwrap_or_else(|| schema.iter().map(|(name, _)| name.clone()).collect());
        let (fields, attrs) = projection(&schema, &names)?;
        reader.set_decode(attrs);

        // Gather each distinct row once in file order. Polars restores order
        // and multiplicity after the borrowed blocks have been released.
        let total = reader.num_records() as u64;
        if let Some(id) = ids.iter().find(|&&id| id >= total) {
            return Err(PyIndexError::new_err(format!(
                "record_id {id} out of bounds for {total} records"
            )));
        }
        let (unique, gather) = if ids.windows(2).all(|pair| pair[0] < pair[1]) {
            (ids, None)
        } else {
            let mut positions: Vec<_> = (0..ids.len()).collect();
            positions.sort_unstable_by_key(|&i| ids[i]);
            let mut gather = vec![0; ids.len()];
            let mut unique = Vec::new();
            for pos in positions {
                let id = ids[pos];
                if unique.last() != Some(&id) {
                    unique.push(id);
                }
                gather[pos] = unique.len() - 1;
            }
            (unique, Some(gather))
        };

        let size = unique.len();
        let buffers = gather_sorted(&mut reader, &fields, unique)?;
        let types = names
            .into_iter()
            .zip(fields.iter().map(|f| f.dtype()))
            .collect();
        Ok((types, buffers, size, gather))
    })
}

pub(crate) fn gather_sorted(
    reader: &mut MmapReader,
    fields: &[super::Field],
    unique: Vec<u64>,
) -> PyResult<Vec<Buffers>> {
    let size = unique.len();
    let mut buffers = allocate(fields, size);
    let mut wanted = unique.into_iter().peekable();
    while let Some(&id) = wanted.peek() {
        let missing = || PyOSError::new_err("Inconsistent CBQ record index");
        let i = reader.index().block_for_record(id).ok_or_else(missing)?;
        let block = reader.read_block(i).map_err(invalid)?;
        for record in block.records() {
            if wanted.peek() == Some(&record.index()) {
                for (field, buffer) in fields.iter().zip(&mut buffers) {
                    field.append(&record, buffer)?;
                }
                wanted.next();
                if wanted.peek().is_none() {
                    break;
                }
            }
        }
        if wanted.peek() == Some(&id) {
            return Err(missing());
        }
    }
    Ok(buffers)
}
