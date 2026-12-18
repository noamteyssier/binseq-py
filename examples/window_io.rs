//! Report per-attribute directory sizes and bytes read for the window benchmark.
//! The mapped header pass is separate from the counted sequential pass.
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read},
};

use binseq::{
    BinseqRecord, Result,
    cbq::{Attribute, AttributeSet, MmapReader, Reader},
};

struct Counted {
    file: File,
    bytes: u64,
}

impl Read for Counted {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(buffer)?;
        self.bytes += n as u64;
        Ok(n)
    }
}

fn main() -> Result<()> {
    for path in std::env::args_os().skip(1) {
        let mapped = MmapReader::new(&path)?;
        println!(
            "{path:?} blocks={} records={}",
            mapped.num_blocks(),
            mapped.num_records()
        );
        let mut columns = BTreeMap::new();
        for header in mapped.iter_block_headers() {
            let header = header?;
            for (attribute, column) in header.columns() {
                let (stored, raw) = columns
                    .entry(format!("{attribute:?}"))
                    .or_insert((0u128, Some(0u128)));
                *stored += u128::from(column.z_len);
                if attribute == Attribute::Headers && header.version() == 1 {
                    *raw = None;
                } else if let Some(raw) = raw {
                    *raw += u128::from(column.raw_len);
                }
            }
        }
        for (attribute, (stored, raw)) in columns {
            let raw = raw.map_or_else(|| "unknown".to_owned(), |size| size.to_string());
            println!("{attribute} stored={stored} raw={raw}");
        }

        let mut input = Counted {
            file: File::open(&path)?,
            bytes: 0,
        };
        let mut reader = Reader::new(&mut input)?;
        reader.set_decode(AttributeSet::new(&[Attribute::Seq]));
        let mut bases = vec![0u128; reader.header().num_segments()];
        while let Some(block) = reader.next_block()? {
            for record in block.records() {
                for (i, total) in bases.iter_mut().enumerate() {
                    *total += record.seg_seq(i).len() as u128;
                }
            }
        }
        println!("stream_bytes={} sequence_bytes={bases:?}", input.bytes);
    }
    Ok(())
}
