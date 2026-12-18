mod features;
mod grep;
mod write;
use std::{fs::File, path::PathBuf};

use binseq::{
    BinseqRecord,
    cbq::{Attribute, AttributeSet, Reader},
};
use pyo3::{
    exceptions::{PyOSError, PyValueError},
    prelude::*,
};

fn invalid(err: binseq::Error) -> PyErr {
    PyOSError::new_err(err.to_string())
}

#[derive(Clone, Copy)]
enum Field {
    RecordId,
    Flag,
    Length(usize),
    Sequence(usize),
    Quality(usize),
    Header(usize),
    Tags,
}

impl Field {
    fn attribute(self) -> Attribute {
        match self {
            Self::RecordId | Self::Length(_) => Attribute::SeqLen,
            Self::Flag => Attribute::Flags,
            Self::Sequence(_) => Attribute::Seq,
            Self::Quality(_) => Attribute::Quality,
            Self::Header(_) => Attribute::Headers,
            Self::Tags => Attribute::Tags,
        }
    }

    fn dtype(self) -> &'static str {
        match self {
            Self::RecordId | Self::Flag => "u64",
            Self::Length(_) => "u32",
            Self::Sequence(_) => "str",
            Self::Quality(_) | Self::Header(_) | Self::Tags => "binary",
        }
    }
}

// Arrow large binary offsets (absent for fixed-width columns) and values.
type Buffers = (Option<Vec<u8>>, Vec<u8>);

#[pyclass]
struct Scan {
    reader: Reader<File>,
    fields: Vec<Field>,
}

#[pymethods]
impl Scan {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        let reader = Reader::new(File::open(path)?).map_err(invalid)?;
        Ok(Self {
            reader,
            fields: Vec::new(),
        })
    }

    fn schema(&self) -> Vec<(String, &'static str)> {
        self.columns()
            .into_iter()
            .map(|(name, field)| (name, field.dtype()))
            .collect()
    }

    fn project(&mut self, names: Vec<String>) -> PyResult<()> {
        let columns = self.columns();
        self.fields = names
            .iter()
            .map(|name| {
                columns
                    .iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, field)| *field)
                    .ok_or_else(|| PyValueError::new_err(format!("Unknown CBQ column {name}")))
            })
            .collect::<PyResult<_>>()?;
        let attrs: Vec<_> = self.fields.iter().map(|field| field.attribute()).collect();
        self.reader.set_decode(AttributeSet::new(&attrs));
        Ok(())
    }

    #[pyo3(signature = (limit=None))]
    fn next_batch(
        &mut self,
        py: Python<'_>,
        limit: Option<usize>,
    ) -> PyResult<Option<(usize, Vec<Buffers>)>> {
        py.detach(|| {
            let Some(block) = self.reader.next_block().map_err(invalid)? else {
                return Ok(None);
            };
            let n = limit.unwrap_or(usize::MAX).min(block.num_records());
            let mut buffers = Vec::with_capacity(self.fields.len());
            for &field in &self.fields {
                let records = block.records().take(n);
                let mut data = Vec::new();
                let mut offsets = None;
                match field {
                    Field::RecordId => data.extend(records.flat_map(|r| r.index().to_ne_bytes())),
                    Field::Length(i) => {
                        data.extend(records.flat_map(|r| (r.seg_len(i) as u32).to_ne_bytes()))
                    }
                    Field::Flag => {
                        for record in records {
                            let flag = record
                                .flag()
                                .ok_or_else(|| PyValueError::new_err("Missing CBQ flag"))?;
                            data.extend_from_slice(&flag.to_ne_bytes());
                        }
                    }
                    _ => {
                        let mut starts = Vec::with_capacity((n + 1) * 8);
                        starts.extend_from_slice(&0i64.to_ne_bytes());
                        for record in records {
                            let bytes = match field {
                                Field::Sequence(i) => record.seg_seq(i),
                                Field::Quality(i) => record.seg_qual(i),
                                Field::Header(i) => record.seg_header(i),
                                Field::Tags => record.tags().as_bytes(),
                                _ => unreachable!(),
                            };
                            data.extend_from_slice(bytes);
                            starts.extend_from_slice(&(data.len() as i64).to_ne_bytes());
                        }
                        offsets = Some(starts);
                    }
                }
                buffers.push((offsets, data));
            }
            Ok(Some((n, buffers)))
        })
    }
}

impl Scan {
    fn columns(&self) -> Vec<(String, Field)> {
        use Field::*;
        let h = self.reader.header();
        let mut cols = vec![("record_id".into(), RecordId)];
        if h.has_flags() {
            cols.push(("flag".into(), Flag));
        }
        for i in 0..h.num_segments() {
            let mut add = |name: &str, attr| cols.push((format!("{name}_{}", i + 1), attr));
            add("length", Length(i));
            add("sequence", Sequence(i));
            if h.has_qualities() {
                add("quality", Quality(i));
            }
            if h.has_headers() {
                add("header", Header(i));
            }
        }
        cols.push(("tags".into(), Tags));
        cols
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(write::write, module)?)?;
    module.add_class::<features::FeatureScan>()?;
    module.add_class::<features::OrderedScan>()?;
    module.add_class::<grep::Matcher>()?;
    module.add_function(wrap_pyfunction!(inspect, module)?)?;
    module.add_class::<Scan>()
}

#[pyfunction]
fn inspect(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, pyo3::types::PyDict>> {
    use binseq::cbq::MmapReader;
    use pyo3::types::PyDict;
    // Open first so a missing file raises FileNotFoundError, like `scan_cbq`.
    File::open(&path)?;
    // No block is decoded, so the block-size cap (a decode-memory bound) does not apply.
    // ponytail: mmap, so a file truncated mid-inspect can SIGBUS; binseq has no public
    // `Read + Seek` index loader (`IndexHeader::decode` is crate-private). Don't modify
    // the file while inspecting it.
    let reader = MmapReader::with_max_block_size(path, u64::MAX).map_err(invalid)?;
    let header = reader.header();
    let info = PyDict::new(py);
    info.set_item("version", header.version)?;
    info.set_item("num_segments", header.num_segments())?;
    info.set_item("has_headers", header.has_headers())?;
    info.set_item("has_qualities", header.has_qualities())?;
    info.set_item("has_flags", header.has_flags())?;
    info.set_item("num_records", reader.num_records())?;
    info.set_item("num_blocks", reader.num_blocks())?;
    let metadata = PyDict::new(py);
    for (key, value) in reader.metadata().iter() {
        metadata.set_item(key, value)?;
    }
    info.set_item("metadata", metadata)?;
    Ok(info)
}
