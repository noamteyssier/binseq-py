//! Typed columns for SAM/BAM tags.
use super::invalid;
use binseq::{
    BinseqRecord, Tag, TagValue, Tags,
    cbq::{Attribute, AttributeSet, Reader},
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::{collections::BTreeMap, fs::File, path::PathBuf};

/// Two-character key and the name of its `TagKind`.
pub type TagSpec = (String, String);

/// The stored types a tag column holds.
#[derive(Clone, Copy, PartialEq)]
pub enum TagKind {
    /// `Z`, as inferred.
    Z,
    /// `Z`, `A` or `H`, when String is requested.
    Text,
    /// Any integer type.
    Int,
    /// `f`
    Float,
}

impl TagKind {
    /// The kind inferred from a value, `None` if it stays in `tags_other`.
    fn of(value: TagValue) -> Option<Self> {
        match value {
            TagValue::String(s) if std::str::from_utf8(s).is_ok() => Some(Self::Z),
            TagValue::Int(_) => Some(Self::Int),
            TagValue::Float(_) => Some(Self::Float),
            _ => None,
        }
    }

    pub fn dtype(self) -> &'static str {
        match self {
            Self::Z | Self::Text => "str",
            Self::Int => "i64",
            Self::Float => "f32",
        }
    }

    /// Bytes per value, or 0 for strings.
    pub fn width(self) -> usize {
        match self {
            Self::Z | Self::Text => 0,
            Self::Int => 8,
            Self::Float => 4,
        }
    }
}

pub fn parse(key: &str, kind: &str) -> PyResult<([u8; 2], TagKind)> {
    let kind = match kind {
        "Z" => TagKind::Z,
        "str" => TagKind::Text,
        "i64" => TagKind::Int,
        "f32" => TagKind::Float,
        _ => return Err(PyValueError::new_err(format!("unknown tag kind {kind}"))),
    };
    let key = key
        .as_bytes()
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("invalid tag key {key:?}")))?;
    Ok((key, kind))
}

/// Each tag with its stored bytes (key, type and value).
pub fn entries(tags: Tags<'_>) -> impl Iterator<Item = (Tag<'_>, &[u8])> {
    let mut iter = tags.iter();
    std::iter::from_fn(move || {
        let before = iter.as_bytes();
        let tag = iter.next()?;
        Some((tag, &before[..before.len() - iter.as_bytes().len()]))
    })
}

pub fn mismatch(key: &[u8; 2], record: u64) -> PyErr {
    let key = String::from_utf8_lossy(key);
    PyValueError::new_err(format!(
        "tag {key} of record {record} does not fit the type of column tag_{key}; \
         choose the typed tags with tags=, any tag left out of it stays in tags_other"
    ))
}

/// Keys and kinds of the tags in the first `limit` records of each file, rounded up to
/// whole blocks. Keys with several kinds, or one without a column type, are left out.
#[pyfunction]
pub fn infer_tags(
    py: Python<'_>,
    paths: Vec<PathBuf>,
    limit: Option<usize>,
) -> PyResult<Vec<(String, &'static str)>> {
    py.detach(|| {
        let mut kinds = BTreeMap::new();
        for path in paths {
            let mut reader = Reader::new(File::open(path)?).map_err(invalid)?;
            // Leave a missing index for the scan to report, if it gets that far.
            reader.allow_truncated(true);
            reader.set_decode(AttributeSet::new(&[Attribute::Tags]));
            let mut rows = 0;
            while rows < limit.unwrap_or(usize::MAX) {
                let Some(block) = reader.next_block().map_err(invalid)? else {
                    break;
                };
                for record in block.records() {
                    for tag in &record.tags() {
                        let kind = TagKind::of(tag.value);
                        let seen = kinds.entry(tag.key).or_insert(kind);
                        if *seen != kind {
                            *seen = None;
                        }
                    }
                }
                rows += block.num_records();
            }
        }
        Ok(kinds
            .into_iter()
            .filter_map(|(key, kind)| {
                let kind = match kind? {
                    TagKind::Z => "Z",
                    kind => kind.dtype(),
                };
                Some((String::from_utf8_lossy(&key).into_owned(), kind))
            })
            .collect())
    })
}
