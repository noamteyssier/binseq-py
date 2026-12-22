//! Map batches of reads with minibwa and return the results as Arrow buffers.
use std::{
    ffi::{CStr, CString, c_char},
    fs::File,
    hash::{DefaultHasher, Hash, Hasher},
    io::{Read, Seek, SeekFrom, Write},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    slice,
};

use minibwa_sys as sys;
use pyo3::{
    exceptions::{PyOSError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use rayon::prelude::*;

// Records mapped per rayon task. Polars can pass a whole decoded batch in one call,
// so the split happens here.
const CHUNK_ROWS: usize = 512;

/// Scratch space of one rayon task.
struct Scratch(*mut sys::mb_tbuf_t);

// SAFETY: the buffer has no thread affinity and is used by one task at a time.
unsafe impl Send for Scratch {}

impl Scratch {
    fn new() -> Self {
        // SAFETY: no preconditions. Zero selects the pooled allocator that batches need.
        Self(unsafe { sys::mb_tbuf_init(0) })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // SAFETY: created by `mb_tbuf_init` and destroyed once.
        unsafe { sys::mb_tbuf_destroy(self.0) }
    }
}

/// The primary alignment of one read.
struct Hit {
    tid: u32,
    start: i64,
    end: i64,
    mapq: u8,
    reverse: bool,
    proper: bool,
    cigar: Vec<u8>,
}

impl Hit {
    /// # Safety
    /// `hit.p` must be null or point to a valid `mb_extra_t`.
    unsafe fn new(hit: &sys::mb_hit_t, read_len: i32) -> Self {
        let reverse = hit.rev() != 0;
        let mut clips = (hit.qs, read_len - hit.qe);
        if reverse {
            clips = (clips.1, clips.0);
        }
        let mut cigar = Vec::new();
        let mut push = |len: u32, op: u8| {
            if len > 0 {
                write!(cigar, "{len}{}", op as char).expect("writing to a Vec cannot fail");
            }
        };
        if !hit.p.is_null() {
            // SAFETY: the caller guarantees a valid `mb_extra_t`, which holds `n_cigar` words.
            let words = unsafe {
                let extra = &*hit.p;
                extra.cigar.as_slice(extra.n_cigar.max(0) as usize)
            };
            push(clips.0 as u32, b'S');
            for word in words {
                push(word >> 4, b"MIDNSHP=X"[(word & 0xf) as usize]);
            }
            push(clips.1 as u32, b'S');
        }
        Self {
            tid: hit.tid as u32,
            start: hit.ts,
            end: hit.te,
            mapq: hit.mapq.clamp(0, 255) as u8,
            reverse,
            proper: hit.proper_pair() != 0,
            cigar,
        }
    }
}

/// Reads to map in one minibwa call, and where each result belongs.
#[derive(Default)]
struct Reads<'a> {
    seqs: Vec<&'a [u8]>,
    names: Vec<CString>,
    slots: Vec<usize>,
}

// Arrow validity, contig IDs, starts, ends, reverse bitmap, MAPQs, CIGAR offsets and values.
type Segment = (
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
);

#[pyclass(frozen)]
struct Index(*mut sys::mb_idx_t);

// SAFETY: minibwa only reads a loaded index, and its CLI shares one between threads.
unsafe impl Send for Index {}
unsafe impl Sync for Index {}

impl Drop for Index {
    fn drop(&mut self) {
        // SAFETY: created by `mb_idx_load_mmap` and destroyed once.
        unsafe { sys::mb_idx_destroy(self.0) }
    }
}

#[pymethods]
impl Index {
    #[new]
    fn new(py: Python<'_>, prefix: PathBuf, threads: usize) -> PyResult<Self> {
        // Fails only if the pool already started; it keeps its size.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
        let path = c_path(&prefix)?;
        check_headers(&prefix)?;
        // Mapping the files checks their lengths, unlike `mb_idx_load`.
        // SAFETY: `path` is NUL-terminated and outlives the call.
        let index = py.detach(|| Self(unsafe { sys::mb_idx_load_mmap(path.as_ptr(), 0, 1) }));
        if index.0.is_null() {
            return Err(invalid(&prefix));
        }
        Ok(index)
    }

    fn contigs(&self) -> Vec<String> {
        (0..)
            // SAFETY: the index is loaded and minibwa returns null past the last contig.
            .map(|tid| unsafe { sys::mb_idx_ctg_name(self.0, tid) })
            .take_while(|name| !name.is_null())
            // SAFETY: names are NUL-terminated and live as long as the index.
            .map(|name| unsafe { CStr::from_ptr(name) })
            .map(|name| name.to_string_lossy().into_owned())
            .collect()
    }

    // Input columns contain Arrow large string offsets and values, one per segment.
    // Also returns a bitmap of the proper pairs.
    fn map(
        &self,
        py: Python<'_>,
        columns: Vec<(Bound<'_, PyBytes>, Bound<'_, PyBytes>)>,
        rows: usize,
        insert_size: (i32, i32),
    ) -> PyResult<(Vec<Segment>, Vec<u8>)> {
        let columns: Vec<_> = columns
            .iter()
            .map(|(offsets, data)| (offsets.as_bytes(), data.as_bytes()))
            .collect();
        if !(1..=2).contains(&columns.len())
            || columns
                .iter()
                .any(|(offsets, _)| offsets.len() / 8 != rows + 1)
        {
            return Err(PyValueError::new_err("Invalid read columns"));
        }
        // SAFETY: `mb_opt_t` is plain data that `mb_opt_init` fills in.
        let mut opt = unsafe {
            let mut opt = std::mem::zeroed();
            sys::mb_opt_init(&mut opt);
            opt
        };
        // Same bounds as `minibwa map -I mean,sd`.
        let (mean, sd) = insert_size;
        (opt.pe_avg, opt.pe_std) = (mean, sd);
        opt.pe_lo = mean.saturating_sub(sd.saturating_mul(4)).max(1);
        opt.pe_hi = mean.saturating_add(sd.saturating_mul(4));

        py.detach(|| {
            let chunks: Vec<Vec<Option<Hit>>> = (0..rows.div_ceil(CHUNK_ROWS))
                .into_par_iter()
                .map_init(Scratch::new, |scratch, chunk| {
                    let start = chunk * CHUNK_ROWS;
                    self.map_rows(&opt, scratch, &columns, start..rows.min(start + CHUNK_ROWS))
                })
                .collect::<PyResult<_>>()?;
            let hits: Vec<_> = chunks.into_iter().flatten().collect();
            let width = columns.len();
            let segments = (0..width)
                .map(|i| segment(hits.iter().skip(i).step_by(width).map(Option::as_ref), rows))
                .collect();
            let proper = bitmap(
                hits.chunks(width)
                    .map(|row| row.iter().all(|hit| hit.as_ref().is_some_and(|h| h.proper))),
            );
            Ok((segments, proper))
        })
    }
}

impl Index {
    /// Map a range of records. Results are record-major, one per segment.
    fn map_rows(
        &self,
        opt: &sys::mb_opt_t,
        scratch: &mut Scratch,
        columns: &[(&[u8], &[u8])],
        rows: std::ops::Range<usize>,
    ) -> PyResult<Vec<Option<Hit>>> {
        let width = columns.len();
        let mut hits: Vec<Option<Hit>> = (0..rows.len() * width).map(|_| None).collect();
        let mut pairs = Reads::default();
        let mut singles = Reads::default();
        for (i, row) in rows.enumerate() {
            let record = columns
                .iter()
                .map(|(offsets, data)| sequence(offsets, data, row))
                .collect::<PyResult<Vec<_>>>()?;
            // minibwa breaks ties between equal hits by read name. Naming a record after
            // its content spreads repeats over their copies, independent of batches.
            let mut hasher = DefaultHasher::new();
            record.hash(&mut hasher);
            let name = CString::new(format!("{:x}", hasher.finish())).expect("hex has no NUL");
            // Null and empty reads stay unmapped, and their mates map as single reads.
            let paired = width == 2 && record.iter().all(|seq| !seq.is_empty());
            let reads = if paired { &mut pairs } else { &mut singles };
            for (segment, seq) in record.into_iter().enumerate() {
                if !seq.is_empty() {
                    reads.seqs.push(seq);
                    reads.names.push(name.clone());
                    reads.slots.push(i * width + segment);
                }
            }
        }
        self.align(opt, true, scratch, &pairs, &mut hits)?;
        self.align(opt, false, scratch, &singles, &mut hits)?;
        Ok(hits)
    }

    fn align(
        &self,
        opt: &sys::mb_opt_t,
        paired: bool,
        scratch: &mut Scratch,
        reads: &Reads,
        out: &mut [Option<Hit>],
    ) -> PyResult<()> {
        if reads.seqs.is_empty() {
            return Ok(());
        }
        let mut opt = *opt;
        if paired {
            opt.flag |= sys::MB_F_PE as u64;
        } else {
            opt.flag &= !(sys::MB_F_PE as u64);
        }
        let lens = reads
            .seqs
            .iter()
            .map(|seq| i32::try_from(seq.len()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| PyValueError::new_err("Read is too long for minibwa"))?;
        let mut seqs: Vec<_> = reads
            .seqs
            .iter()
            .map(|seq| seq.as_ptr().cast::<c_char>())
            .collect();
        let mut names: Vec<_> = reads.names.iter().map(|name| name.as_ptr()).collect();
        let mut counts = vec![0i32; seqs.len()];
        // SAFETY: every array has one entry per read, `lens` bounds each sequence, and all
        // inputs outlive the call. minibwa returns one malloc'd hit array per read, each hit
        // with an optional malloc'd `p`, all owned by the caller and freed once here.
        unsafe {
            let raw = sys::mb_map_batch(
                &opt,
                self.0,
                seqs.len() as i32,
                lens.as_ptr(),
                seqs.as_mut_ptr(),
                counts.as_mut_ptr(),
                scratch.0,
                names.as_mut_ptr(),
            );
            if raw.is_null() {
                return Err(PyValueError::new_err("minibwa could not map the reads"));
            }
            for (i, &slot) in reads.slots.iter().enumerate() {
                let array = *raw.add(i);
                if array.is_null() {
                    continue;
                }
                let hits = slice::from_raw_parts(array, counts[i].max(0) as usize);
                out[slot] = hits
                    .iter()
                    .find(|hit| hit.parent == hit.id && hit.sam_pri() != 0)
                    .map(|hit| Hit::new(hit, lens[i]));
                for hit in hits {
                    libc::free(hit.p.cast());
                }
                libc::free(array.cast());
            }
            libc::free(raw.cast());
            // Return large blocks to the system, as the minibwa CLI does.
            sys::mb_tbuf_reset(scratch.0, opt.cap_kalloc);
        }
        Ok(())
    }
}

fn segment<'a>(hits: impl Iterator<Item = Option<&'a Hit>> + Clone, rows: usize) -> Segment {
    let mut tids = Vec::with_capacity(rows * 4);
    let mut starts = Vec::with_capacity(rows * 8);
    let mut ends = Vec::with_capacity(rows * 8);
    let mut mapqs = Vec::with_capacity(rows);
    let mut offsets = Vec::with_capacity((rows + 1) * 8);
    let mut cigars = Vec::new();
    offsets.extend_from_slice(&0i64.to_ne_bytes());
    for hit in hits.clone() {
        tids.extend_from_slice(&hit.map_or(0, |h| h.tid).to_ne_bytes());
        starts.extend_from_slice(&hit.map_or(0, |h| h.start).to_ne_bytes());
        ends.extend_from_slice(&hit.map_or(0, |h| h.end).to_ne_bytes());
        mapqs.push(hit.map_or(0, |h| h.mapq));
        cigars.extend_from_slice(hit.map_or(&[], |h| &h.cigar));
        offsets.extend_from_slice(&(cigars.len() as i64).to_ne_bytes());
    }
    let valid = bitmap(hits.clone().map(|hit| hit.is_some()));
    let reverse = bitmap(hits.map(|hit| hit.is_some_and(|h| h.reverse)));
    (valid, tids, starts, ends, reverse, mapqs, offsets, cigars)
}

/// Pack bits into an Arrow bitmap, least significant bit first.
fn bitmap(bits: impl Iterator<Item = bool>) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, bit) in bits.enumerate() {
        if i % 8 == 0 {
            out.push(0);
        }
        out[i / 8] |= u8::from(bit) << (i % 8);
    }
    out
}

fn sequence<'a>(offsets: &[u8], data: &'a [u8], row: usize) -> PyResult<&'a [u8]> {
    let offsets = offsets.as_chunks::<8>().0;
    let offset = |i: usize| u64::from_ne_bytes(offsets[i]) as usize;
    data.get(offset(row)..offset(row + 1))
        .ok_or_else(|| PyValueError::new_err("Invalid string offsets"))
}

fn invalid(prefix: &Path) -> PyErr {
    PyOSError::new_err(format!("Invalid minibwa index {}", prefix.display()))
}

/// Reject an empty reference and files from different references, which crash minibwa.
fn check_headers(prefix: &Path) -> PyResult<()> {
    let length = |suffix: &str, offset: u64| -> PyResult<u64> {
        let mut path = prefix.as_os_str().to_owned();
        path.push(suffix);
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = [0; 8];
        file.read_exact(&mut bytes).map_err(|_| invalid(prefix))?;
        Ok(u64::from_ne_bytes(bytes))
    };
    // Total contig length, and the length of the BWT over both strands.
    let (reference, bwt) = (length(".l2b", 16)?, length(".mbw", 40)?);
    if reference == 0 || reference.checked_mul(2) != Some(bwt) {
        return Err(invalid(prefix));
    }
    Ok(())
}

fn c_path(path: &Path) -> PyResult<CString> {
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

/// Build an index. minibwa aborts the process on bad input, so call this from a child.
#[pyfunction]
fn build(fasta: PathBuf, prefix: PathBuf, threads: i32) -> PyResult<()> {
    let (fasta, prefix) = (c_path(&fasta)?, c_path(&prefix)?);
    // SAFETY: both paths are NUL-terminated and outlive the call.
    match unsafe { sys::mb_index_build(fasta.as_ptr(), prefix.as_ptr(), 0, threads) } {
        0 => Ok(()),
        _ => Err(PyOSError::new_err("minibwa could not build the index")),
    }
}

#[pymodule]
fn binseq_minibwa(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(build, module)?)?;
    module.add_class::<Index>()
}
