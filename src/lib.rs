mod features;
mod fetch;
mod filtered;
mod grep;
mod threads;
mod write;
use std::{fs::File, path::PathBuf};

use binseq::{
    BinseqRecord,
    cbq::{Attribute, AttributeSet, FileHeader, Reader},
};
use pyo3::{
    exceptions::{PyOSError, PyValueError},
    prelude::*,
    pybacked::PyBackedBytes,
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
        columns(self.reader.header())
            .into_iter()
            .map(|(name, field)| (name, field.dtype()))
            .collect()
    }

    fn project(&mut self, names: Vec<String>) -> PyResult<()> {
        let columns = columns(self.reader.header());
        let (fields, attrs) = projection(&columns, &names)?;
        self.fields = fields;
        self.reader.set_decode(attrs);
        Ok(())
    }

    #[pyo3(signature = (limit=None))]
    fn next_batch(
        &mut self,
        py: Python<'_>,
        limit: Option<usize>,
    ) -> PyResult<Option<(usize, Vec<Buffers>)>> {
        py.detach(|| {
            // Amortize Python and Arrow dispatch on files with tiny blocks.
            // Keep each full block intact unless Polars pushed a row limit.
            let limit = limit.unwrap_or(usize::MAX);
            let mut rows = 0;
            let mut buffers = allocate(&self.fields, 0);
            while rows < limit.min(8192) {
                let Some(block) = self.reader.next_block().map_err(invalid)? else {
                    break;
                };
                let n = (limit - rows).min(block.num_records());
                for (&field, buffer) in self.fields.iter().zip(&mut buffers) {
                    for record in block.records().take(n) {
                        field.append(&record, buffer)?;
                    }
                }
                rows += n;
                let bytes: usize = buffers.iter().map(|(_, data)| data.len()).sum();
                if bytes >= 8 << 20 {
                    break;
                }
            }
            Ok((rows > 0).then_some((rows, buffers)))
        })
    }
}

fn columns(h: &FileHeader) -> Vec<(String, Field)> {
    use Field::*;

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

fn projection(
    columns: &[(String, Field)],
    names: &[String],
) -> PyResult<(Vec<Field>, AttributeSet)> {
    let fields: Vec<Field> = names
        .iter()
        .map(|name| {
            columns
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, field)| *field)
                .ok_or_else(|| PyValueError::new_err(format!("Unknown CBQ column {name}")))
        })
        .collect::<PyResult<_>>()?;
    let attrs: Vec<_> = fields.iter().map(|field| field.attribute()).collect();
    Ok((fields, AttributeSet::new(&attrs)))
}

fn allocate(fields: &[Field], n: usize) -> Vec<Buffers> {
    fields
        .iter()
        .map(|field| match field {
            Field::RecordId | Field::Flag => (None, Vec::with_capacity(n * 8)),
            Field::Length(_) => (None, Vec::with_capacity(n * 4)),
            _ => {
                let mut offsets = Vec::with_capacity((n + 1) * 8);
                offsets.extend_from_slice(&0i64.to_ne_bytes());
                (Some(offsets), Vec::new())
            }
        })
        .collect()
}

impl Field {
    fn append(self, record: &impl BinseqRecord, (offsets, data): &mut Buffers) -> PyResult<()> {
        let bytes = match self {
            Self::RecordId => &record.index().to_ne_bytes()[..],
            Self::Length(i) => &(record.seg_len(i) as u32).to_ne_bytes(),
            Self::Flag => &record
                .flag()
                .ok_or_else(|| PyValueError::new_err("Missing CBQ flag"))?
                .to_ne_bytes(),
            Self::Sequence(i) => record.seg_seq(i),
            Self::Quality(i) => record.seg_qual(i),
            Self::Header(i) => record.seg_header(i),
            Self::Tags => record.tags().as_bytes(),
        };
        data.extend_from_slice(bytes);
        if let Some(starts) = offsets {
            starts.extend_from_slice(&(data.len() as i64).to_ne_bytes());
        }
        Ok(())
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    threads::init()?;
    module.add_function(wrap_pyfunction!(threads::thread_pool_size, module)?)?;
    module.add_function(wrap_pyfunction!(write::write, module)?)?;
    module.add_function(wrap_pyfunction!(write::encode_cbq, module)?)?;
    module.add_class::<features::FeatureScan>()?;
    module.add_class::<features::OrderedScan>()?;
    module.add_class::<filtered::FilteredScan>()?;
    module.add_class::<grep::Matcher>()?;
    module.add_function(wrap_pyfunction!(inspect, module)?)?;
    module.add_function(wrap_pyfunction!(reverse_complement, module)?)?;
    module.add_function(wrap_pyfunction!(build_tags, module)?)?;
    module.add_class::<BaseComposition>()?;
    module.add_function(wrap_pyfunction!(fetch::fetch, module)?)?;
    module.add_class::<Scan>()
}

/// Reverse complement each value of an Arrow large string column.
/// Lengths are unchanged, so the caller reuses its offsets and validity.
#[pyfunction]
fn reverse_complement(py: Python<'_>, offsets: &[u8], data: &[u8]) -> PyResult<Vec<u8>> {
    if !data.is_ascii() {
        return Err(PyValueError::new_err(
            "Reverse complement expects ASCII sequences",
        ));
    }
    py.detach(|| {
        let mut out = data.to_vec();
        let mut starts = offsets
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_ne_bytes(*b) as usize);
        let mut start = starts.next().unwrap_or(0);
        for end in starts {
            let seq = out
                .get_mut(start..end)
                .ok_or_else(|| PyValueError::new_err("Invalid string offsets"))?;
            binseq::utils::reverse_complement(seq);
            start = end;
        }
        Ok(out)
    })
}

type TagField = (String, u8, PyBackedBytes, PyBackedBytes, PyBackedBytes);

/// Build SAM/BAM aux bytes per row, appended to `base` (offsets, data) when given.
/// Each field is (key, kind, validity bytes, offsets, values): kind `Z` reads
/// large string offsets, `i` reads i64 values and `f` reads f32 values. Rows whose
/// validity byte is 0 skip that tag. Returns large binary (offsets, data).
#[pyfunction]
#[pyo3(signature = (rows, base, fields))]
fn build_tags(
    py: Python<'_>,
    rows: usize,
    base: Option<(PyBackedBytes, PyBackedBytes)>,
    fields: Vec<TagField>,
) -> PyResult<(Vec<u8>, Vec<u8>)> {
    let fields = fields
        .iter()
        .map(|(key, kind, valid, offsets, values)| {
            let key: [u8; 2] = key
                .as_bytes()
                .try_into()
                .map_err(|_| PyValueError::new_err(format!("invalid tag key {key:?}")))?;
            let width = match kind {
                b'Z' => 0,
                b'i' => 8,
                b'f' => 4,
                _ => return Err(PyValueError::new_err("unknown tag kind")),
            };
            if valid.len() < rows || values.len() < rows * width {
                return Err(PyValueError::new_err("invalid tag buffer size"));
            }
            Ok((key, *kind, &valid[..], &offsets[..], &values[..]))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let err = |row: usize, msg: String| PyValueError::new_err(format!("tags at row {row}: {msg}"));
    py.detach(|| {
        let mut offsets = Vec::with_capacity((rows + 1) * 8);
        offsets.extend_from_slice(&0u64.to_ne_bytes());
        let mut data = Vec::new();
        let mut buf = binseq::TagBuf::new();
        for row in 0..rows {
            let old = match &base {
                Some((o, d)) => binseq::Tags::parse(grep::sequence(o, d, row)?)
                    .map_err(|e| err(row, e.to_string()))?,
                None => binseq::Tags::EMPTY,
            };
            buf.clear();
            for &(key, kind, valid, offs, values) in &fields {
                if valid[row] == 0 {
                    continue;
                }
                let name = String::from_utf8_lossy(&key);
                // ponytail: no replace; dropping an entry needs raw entry bounds from binseq
                if old.get(&key).is_some() {
                    return Err(err(row, format!("{name} is already set")));
                }
                match kind {
                    b'Z' => {
                        let s = grep::sequence(offs, values, row)?;
                        if s.contains(&0) {
                            return Err(err(row, format!("{name} contains NUL")));
                        }
                        buf.push_str(&key, s);
                    }
                    b'i' => {
                        let v =
                            i64::from_ne_bytes(values[row * 8..row * 8 + 8].try_into().unwrap());
                        if !(i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(&v) {
                            return Err(err(
                                row,
                                format!("{name} value {v} does not fit a BAM integer"),
                            ));
                        }
                        buf.push_int(&key, v);
                    }
                    _ => {
                        let v =
                            f32::from_ne_bytes(values[row * 4..row * 4 + 4].try_into().unwrap());
                        buf.push_float(&key, v);
                    }
                }
            }
            data.extend_from_slice(old.as_bytes());
            data.extend_from_slice(buf.as_bytes());
            offsets.extend_from_slice(&(data.len() as u64).to_ne_bytes());
        }
        Ok((offsets, data))
    })
}

/// Accumulates per-position A/C/G/T/N counts over Arrow string batches.
#[pyclass]
#[derive(Default)]
struct BaseComposition(binseq::utils::BaseComposition);

#[pymethods]
impl BaseComposition {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn push(&mut self, py: Python<'_>, offsets: &[u8], data: &[u8]) -> PyResult<()> {
        let rows = (offsets.len() / 8).saturating_sub(1);
        py.detach(|| {
            for row in 0..rows {
                self.0.push(grep::sequence(offsets, data, row)?);
            }
            Ok(())
        })
    }

    fn counts(&self) -> Vec<[usize; 5]> {
        self.0.counts().to_vec()
    }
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
