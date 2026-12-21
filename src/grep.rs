use aho_corasick::{AhoCorasick, AhoCorasickKind};
use pyo3::types::PyBytes;
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use regex::bytes::RegexSet;
use sassy::{
    EncodedPatterns, Searcher,
    profiles::{Iupac, Profile},
};
use seqhash::{SeqHash, SeqHashBuilder};
use std::collections::HashMap;

// Rows matched per rayon task. Polars can pass a whole decoded batch in one call, so
// the split happens here. A multiple of 8 keeps each task on whole bitmap bytes.
const CHUNK_ROWS: usize = 1024;

enum Engine {
    Fixed(AhoCorasick),
    Regex(RegexSet),
    Fuzzy {
        encoded: Box<EncodedPatterns<Iupac>>,
        edits: usize,
        inexact: bool,
        max_n_frac: f32,
    },
    // seqhash rejects duplicate parents, so `ids` maps each unique parent
    // back to every library position that holds it.
    Mismatch {
        index: Box<SeqHash>,
        ids: Vec<Vec<u32>>,
    },
}

#[pyclass(frozen)]
pub struct Matcher {
    engine: Engine,
    count: usize,
}

#[pymethods]
impl Matcher {
    #[new]
    #[pyo3(signature=(patterns, mode, edits, inexact, max_n_frac))]
    fn new(
        patterns: Vec<String>,
        mode: &str,
        edits: usize,
        inexact: bool,
        max_n_frac: Option<f32>,
    ) -> PyResult<Self> {
        let count = patterns.len();
        if count == 0 || patterns.iter().any(String::is_empty) {
            return Err(PyValueError::new_err(
                "Provide at least one nonempty pattern and no empty patterns",
            ));
        }
        let engine = match mode {
            "fixed" | "ids" => {
                let mut builder = AhoCorasick::builder();
                // Dense transitions speed up repeated scans. Limit their cost
                // by bounding both the trie size and alphabet for cached matchers.
                if mode == "ids"
                    && patterns.iter().map(String::len).sum::<usize>() <= 32_768
                    && patterns
                        .iter()
                        .all(|p| p.bytes().all(|b| b"ACGT".contains(&b)))
                {
                    builder.kind(Some(AhoCorasickKind::DFA));
                }
                Engine::Fixed(
                    builder
                        .build(patterns)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                )
            }
            "regex" => Engine::Regex(
                RegexSet::new(patterns).map_err(|e| PyValueError::new_err(e.to_string()))?,
            ),
            "fuzzy" => {
                let len = patterns[0].len();
                if len > 64 {
                    return Err(PyValueError::new_err(
                        "Sassy supports fuzzy patterns up to 64 bases",
                    ));
                }
                if patterns
                    .iter()
                    .any(|p| p.len() != len || !Iupac::valid_seq(p.as_bytes()))
                {
                    return Err(PyValueError::new_err(
                        "Sassy requires equal-length IUPAC patterns",
                    ));
                }
                if edits >= len || (inexact && edits == 0) {
                    return Err(PyValueError::new_err(
                        "max_edits must be smaller than pattern length and positive for inexact matching",
                    ));
                }
                let max_n_frac = max_n_frac.unwrap_or(edits as f32 / len as f32);
                if !(0.0..=1.0).contains(&max_n_frac) {
                    return Err(PyValueError::new_err("max_n_frac must be between 0 and 1"));
                }
                let patterns = patterns
                    .into_iter()
                    .map(String::into_bytes)
                    .collect::<Vec<_>>();
                let encoded = Searcher::<Iupac>::new_fwd().encode_patterns(&patterns);
                Engine::Fuzzy {
                    encoded: Box::new(encoded),
                    edits,
                    inexact,
                    max_n_frac,
                }
            }
            "mismatch" => {
                if let Some(p) = patterns
                    .iter()
                    .find(|p| !p.bytes().all(|b| b"ACGTN".contains(&b)))
                {
                    return Err(PyValueError::new_err(format!(
                        "max_mismatches=1 requires uppercase ACGTN patterns, got {p:?}"
                    )));
                }
                let mut unique: HashMap<&str, usize> = HashMap::new();
                let mut parents = Vec::new();
                let mut ids: Vec<Vec<u32>> = Vec::new();
                for (id, p) in patterns.iter().enumerate() {
                    let slot = *unique.entry(p).or_insert_with(|| {
                        parents.push(p.as_bytes());
                        ids.push(Vec::new());
                        parents.len() - 1
                    });
                    ids[slot].push(id as u32);
                }
                // keep_case: reads are matched case-sensitively, as with
                // Aho-Corasick, so lowercase patterns are rejected, not
                // silently uppercased.
                let index = SeqHashBuilder::default()
                    .keep_case()
                    .threads(rayon::current_num_threads())
                    .build(&parents)
                    .map_err(|e| {
                        PyValueError::new_err(format!(
                            "max_mismatches=1 requires equal-length patterns: {e}"
                        ))
                    })?;
                Engine::Mismatch {
                    index: Box::new(index),
                    ids,
                }
            }
            _ => return Err(PyValueError::new_err("Unknown grep mode")),
        };
        Ok(Self { engine, count })
    }

    // Input columns contain Arrow large binary/string offsets and values.
    // The returned bytes are an Arrow boolean bitmap, least significant bit first.
    fn evaluate(
        &self,
        py: Python<'_>,
        columns: Vec<(Bound<'_, PyBytes>, Bound<'_, PyBytes>)>,
        rows: usize,
        any: bool,
    ) -> PyResult<Vec<u8>> {
        let columns: Vec<_> = columns
            .iter()
            .map(|(a, b)| (a.as_bytes(), b.as_bytes()))
            .collect();
        py.detach(|| {
            validate_columns(&columns, rows)?;
            let mut result = vec![0u8; rows.div_ceil(8)];
            result
                .par_chunks_mut(CHUNK_ROWS / 8)
                .enumerate()
                .try_for_each_init(
                    // Encoded patterns are shared. Each task owns its scratch space.
                    || {
                        let searcher = match self.engine {
                            Engine::Fuzzy { max_n_frac, .. } => {
                                Some(Searcher::new_fwd().with_max_n_frac(max_n_frac))
                            }
                            _ => None,
                        };
                        (searcher, vec![usize::MAX; self.count])
                    },
                    |(searcher, seen), (chunk, bits)| {
                        let start = chunk * CHUNK_ROWS;
                        for row in start..rows.min(start + CHUNK_ROWS) {
                            if self.matches(&columns, row, any, searcher, seen)? {
                                bits[(row - start) / 8] |= 1 << (row % 8);
                            }
                        }
                        Ok::<_, PyErr>(())
                    },
                )?;
            Ok(result)
        })
    }

    // Return Arrow LargeList<UInt32> buffers so Python never builds per-row lists.
    fn match_ids(
        &self,
        py: Python<'_>,
        columns: Vec<(Bound<'_, PyBytes>, Bound<'_, PyBytes>)>,
        rows: usize,
    ) -> PyResult<(Vec<u8>, Vec<u8>)> {
        if matches!(self.engine, Engine::Regex(_) | Engine::Fuzzy { .. }) {
            return Err(PyValueError::new_err(
                "Matching IDs requires fixed or mismatch patterns",
            ));
        }
        let columns: Vec<_> = columns
            .iter()
            .map(|(a, b)| (a.as_bytes(), b.as_bytes()))
            .collect();
        validate_columns(&columns, rows)?;
        py.detach(|| {
            let chunks: Vec<(Vec<usize>, Vec<u32>)> = (0..rows.div_ceil(CHUNK_ROWS))
                .into_par_iter()
                .map_init(
                    || vec![usize::MAX; self.count],
                    |seen, chunk| {
                        let start = chunk * CHUNK_ROWS;
                        let mut ends = Vec::with_capacity(CHUNK_ROWS);
                        let mut ids = Vec::new();
                        for row in start..rows.min(start + CHUNK_ROWS) {
                            self.row_ids(&columns, row, seen, &mut ids)?;
                            ends.push(ids.len());
                        }
                        Ok((ends, ids))
                    },
                )
                .collect::<PyResult<_>>()?;
            let mut offsets = Vec::with_capacity((rows + 1) * 8);
            let mut values = Vec::with_capacity(chunks.iter().map(|(_, ids)| ids.len() * 4).sum());
            offsets.extend_from_slice(&0i64.to_ne_bytes());
            for (ends, ids) in chunks {
                let base = values.len() / 4;
                for end in ends {
                    offsets.extend_from_slice(&((base + end) as i64).to_ne_bytes());
                }
                for id in ids {
                    values.extend_from_slice(&id.to_ne_bytes());
                }
            }
            Ok((offsets, values))
        })
    }
}

impl Matcher {
    // `seen` holds the last row that hit each pattern, so it needs no reset per row.
    fn matches(
        &self,
        columns: &[(&[u8], &[u8])],
        row: usize,
        any: bool,
        searcher: &mut Option<Searcher<Iupac>>,
        seen: &mut [usize],
    ) -> PyResult<bool> {
        let mut remaining = if any { 1 } else { self.count };
        let mut hit = |id: usize| {
            if seen[id] != row {
                seen[id] = row;
                remaining -= 1;
            }
            remaining == 0
        };
        for &(offsets, values) in columns {
            let seq = sequence(offsets, values, row)?;
            if seq.is_empty() {
                continue;
            }
            let matched = match &self.engine {
                Engine::Fixed(ac) if any => ac.is_match(seq),
                Engine::Fixed(ac) => ac
                    .find_overlapping_iter(seq)
                    .any(|m| hit(m.pattern().as_usize())),
                Engine::Regex(re) if any => re.is_match(seq),
                Engine::Regex(re) => re.matches(seq).iter().any(&mut hit),
                Engine::Fuzzy {
                    encoded,
                    edits,
                    inexact,
                    ..
                } => searcher
                    .as_mut()
                    .unwrap()
                    .search_encoded_patterns(encoded, seq, *edits)
                    .iter()
                    .any(|m| (!inexact || m.cost != 0) && hit(m.pattern_idx)),
                Engine::Mismatch { .. } => {
                    return Err(PyValueError::new_err(
                        "grep does not support mismatch matching",
                    ));
                }
            };
            if matched {
                return Ok(true);
            }
        }
        Ok(false)
    }

    // Append the row's distinct pattern IDs to `ids` in ascending order.
    fn row_ids(
        &self,
        columns: &[(&[u8], &[u8])],
        row: usize,
        seen: &mut [usize],
        ids: &mut Vec<u32>,
    ) -> PyResult<()> {
        let first = ids.len();
        let mut push = |id: u32| {
            if seen[id as usize] != row {
                seen[id as usize] = row;
                ids.push(id);
            }
        };
        for &(starts, data) in columns {
            let seq = sequence(starts, data, row)?;
            match &self.engine {
                Engine::Fixed(ac) => ac
                    .find_overlapping_iter(seq)
                    .for_each(|m| push(m.pattern().as_u32())),
                // Every window is queried; ambiguous windows are dropped.
                Engine::Mismatch { index, ids: lib } => index
                    .query_sliding_iter(seq)
                    .for_each(|(m, _)| lib[m.parent_idx()].iter().copied().for_each(&mut push)),
                _ => unreachable!(),
            }
        }
        ids[first..].sort_unstable();
        Ok(())
    }
}

fn validate_columns(columns: &[(&[u8], &[u8])], rows: usize) -> PyResult<()> {
    if columns.is_empty()
        || columns
            .iter()
            .any(|(offsets, _)| offsets.len() / 8 != rows.saturating_add(1))
    {
        return Err(PyValueError::new_err("Invalid grep column length"));
    }
    Ok(())
}

pub(crate) fn sequence<'a>(offsets: &[u8], values: &'a [u8], row: usize) -> PyResult<&'a [u8]> {
    let offset =
        |i: usize| u64::from_ne_bytes(offsets[i * 8..i * 8 + 8].try_into().unwrap()) as usize;
    values
        .get(offset(row)..offset(row + 1))
        .ok_or_else(|| PyValueError::new_err("Invalid grep offsets"))
}
