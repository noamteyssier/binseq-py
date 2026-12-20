use std::{
    collections::HashMap,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

use binseq::{
    BinseqWriter, BinseqWriterBuilder, SequencingRecord, SequencingSegment, Tags, write::Format,
};
use pyo3::{
    exceptions::{PyFileExistsError, PyValueError},
    prelude::*,
    pybacked::PyBackedBytes,
};

#[derive(FromPyObject)]
pub struct Layout {
    segments: u8,
    headers: bool,
    qualities: bool,
    flags: bool,
    tags: bool,
}

type Columns = HashMap<String, (PyBackedBytes, PyBackedBytes)>;

struct Column<'a> {
    offsets: &'a [u8],
    data: &'a [u8],
}

fn word(bytes: &[u8], i: usize) -> u64 {
    u64::from_ne_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap())
}

impl Column<'_> {
    fn get(&self, i: usize) -> PyResult<&[u8]> {
        self.data
            .get(word(self.offsets, i) as usize..word(self.offsets, i + 1) as usize)
            .ok_or_else(|| PyValueError::new_err("invalid Arrow offsets"))
    }
}

impl Layout {
    fn push<W: Write>(
        &self,
        writer: &mut BinseqWriter<W>,
        columns: &Columns,
        rows: usize,
        start: usize,
    ) -> PyResult<()> {
        let column = |name: &str| {
            let (offsets, data) = columns
                .get(name)
                .ok_or_else(|| PyValueError::new_err(format!("missing {name}")))?;
            let words = if name == "flag" {
                data.len() / 8
            } else {
                (offsets.len() / 8).saturating_sub(1)
            };
            if words != rows {
                return Err(PyValueError::new_err(format!(
                    "invalid buffer size for {name}"
                )));
            }
            Ok(Column { offsets, data })
        };
        let fields = (1..=self.segments)
            .map(|i| {
                Ok((
                    column(&format!("sequence_{i}"))?,
                    self.headers
                        .then(|| column(&format!("header_{i}")))
                        .transpose()?,
                    self.qualities
                        .then(|| column(&format!("quality_{i}")))
                        .transpose()?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let flags = self.flags.then(|| column("flag")).transpose()?;
        let tags = self.tags.then(|| column("tags")).transpose()?;
        let mut segments = Vec::with_capacity(fields.len());
        for i in 0..rows {
            let row = start + i;
            segments.clear();
            for (j, (sequence, header, quality)) in fields.iter().enumerate() {
                let n = j + 1;
                let seq = sequence.get(i)?;
                if !seq.is_ascii() || seq.len() > u32::MAX as usize {
                    return Err(PyValueError::new_err(format!(
                        "sequence_{n} at row {row} must be ASCII and fit UInt32"
                    )));
                }
                let qual = quality.as_ref().map(|c| c.get(i)).transpose()?;
                if qual.is_some_and(|q| q.len() != seq.len()) {
                    return Err(PyValueError::new_err(format!(
                        "quality_{n} length differs from sequence_{n} at row {row}"
                    )));
                }
                segments.push(SequencingSegment {
                    seq,
                    qual,
                    header: header.as_ref().map(|c| c.get(i)).transpose()?,
                });
            }
            let mut record = SequencingRecord::from_segments(
                &segments,
                flags.as_ref().map(|flag| word(flag.data, i)),
            );
            if let Some(tags) = &tags {
                let bytes = tags.get(i)?;
                Tags::parse(bytes)
                    .map_err(|err| PyValueError::new_err(format!("tags at row {row}: {err}")))?;
                record = record.tags(bytes);
            }
            writer.push(record).map_err(super::invalid)?;
        }
        Ok(())
    }
}

#[pyfunction]
pub fn write(
    py: Python<'_>,
    path: PathBuf,
    layout: Layout,
    metadata: Vec<(String, String)>,
    overwrite: bool,
    batches: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if layout.segments == 0 {
        return Err(PyValueError::new_err("expected at least one segment"));
    }
    let mut builder = BinseqWriterBuilder::new(Format::Cbq)
        .segments(layout.segments)
        .headers(layout.headers)
        .quality(layout.qualities)
        .flags(layout.flags);
    for (key, value) in metadata {
        builder = builder.metadata(key, value);
    }
    atomic_write(&path, overwrite, |file| {
        let mut writer = builder.build(file).map_err(super::invalid)?;
        let mut start = 0;
        for batch in batches.try_iter()? {
            let (rows, columns): (usize, Columns) = batch?.extract()?;
            py.detach(|| layout.push(&mut writer, &columns, rows, start))?;
            start += rows;
        }
        py.detach(|| writer.finish()).map_err(super::invalid)
    })
}

/// Encodes FASTA/FASTQ files (plain or compressed) to CBQ: one input per
/// segment, or one input holding `segments` interleaved records per sample.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn encode_fastx(
    py: Python<'_>,
    inputs: Vec<PathBuf>,
    path: PathBuf,
    segments: u8,
    headers: bool,
    qualities: bool,
    metadata: Vec<(String, String)>,
    threads: usize,
    ordered: bool,
    overwrite: bool,
) -> PyResult<()> {
    let mut builder = BinseqWriterBuilder::new(Format::Cbq)
        .segments(segments)
        .headers(headers)
        .quality(qualities);
    for (key, value) in metadata {
        builder = builder.metadata(key, value);
    }
    atomic_write(&path, overwrite, |file| {
        let encoder = builder.encode_fastx(file).threads(threads).ordered(ordered);
        let encoder = match inputs.as_slice() {
            [input] => encoder.input(input),
            _ => encoder.inputs(&inputs),
        };
        py.detach(|| encoder.run()).map_err(super::invalid)
    })
}

/// Writes to a temporary sibling of `path`, then renames it into place.
fn atomic_write(
    path: &Path,
    overwrite: bool,
    write: impl FnOnce(&mut File) -> PyResult<()>,
) -> PyResult<()> {
    if !overwrite && path.try_exists()? {
        return Err(PyFileExistsError::new_err(path.to_path_buf()));
    }
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    let dir = dir.unwrap_or_else(|| Path::new("."));
    // File::create_new uses mode 0666 & !umask; NamedTempFile::new_in would force 0600.
    let mut temp = tempfile::Builder::new().make_in(dir, |p| File::create_new(p))?;
    write(temp.as_file_mut())?;
    temp.as_file().sync_all()?;
    if overwrite {
        temp.persist(path)
    } else {
        temp.persist_noclobber(path)
    }
    .map_err(|e| e.error)?;
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}
