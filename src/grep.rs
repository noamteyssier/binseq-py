use aho_corasick::{AhoCorasick, AhoCorasickKind};
use pyo3::types::PyBytes;
use pyo3::{exceptions::PyValueError, prelude::*};
use regex::bytes::RegexSet;
use sassy::{
    EncodedPatterns, Searcher,
    profiles::{Iupac, Profile},
};

enum Engine {
    Fixed(AhoCorasick),
    Regex(RegexSet),
    Fuzzy {
        encoded: Box<EncodedPatterns<Iupac>>,
        edits: usize,
        inexact: bool,
        max_n_frac: f32,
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
            // Encoded patterns are shared. Each simultaneous batch owns its scratch space.
            let mut searcher = match self.engine {
                Engine::Fuzzy { max_n_frac, .. } => {
                    Some(Searcher::new_fwd().with_max_n_frac(max_n_frac))
                }
                _ => None,
            };
            let mut result = vec![0u8; rows.div_ceil(8)];
            let mut seen = vec![usize::MAX; self.count];
            for row in 0..rows {
                let mut remaining = if any { 1 } else { self.count };
                let mut hit = |id: usize| {
                    if seen[id] != row {
                        seen[id] = row;
                        remaining -= 1;
                    }
                    remaining == 0
                };
                for &(offsets, values) in &columns {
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
                    };
                    if matched {
                        result[row / 8] |= 1 << (row % 8);
                        break;
                    }
                }
            }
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
        let Engine::Fixed(ac) = &self.engine else {
            return Err(PyValueError::new_err(
                "Matching IDs requires fixed patterns",
            ));
        };
        let columns: Vec<_> = columns
            .iter()
            .map(|(a, b)| (a.as_bytes(), b.as_bytes()))
            .collect();
        validate_columns(&columns, rows)?;
        py.detach(|| {
            let mut offsets = Vec::with_capacity((rows + 1) * 8);
            let mut values = Vec::new();
            let mut seen = vec![usize::MAX; self.count];
            let mut ids = Vec::new();
            offsets.extend_from_slice(&0i64.to_ne_bytes());
            for row in 0..rows {
                ids.clear();
                for &(starts, data) in &columns {
                    for m in ac.find_overlapping_iter(sequence(starts, data, row)?) {
                        let id = m.pattern();
                        if seen[id.as_usize()] != row {
                            seen[id.as_usize()] = row;
                            ids.push(id.as_u32());
                        }
                    }
                }
                ids.sort_unstable();
                for id in &ids {
                    values.extend_from_slice(&id.to_ne_bytes());
                }
                offsets.extend_from_slice(&((values.len() / 4) as i64).to_ne_bytes());
            }
            Ok((offsets, values))
        })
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
