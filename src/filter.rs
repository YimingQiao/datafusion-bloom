use std::sync::atomic::{AtomicU32, Ordering};

use datafusion::arrow::array::{
    Array, ArrayRef, BooleanArray, Int8Array, Int16Array, Int32Array, Int64Array, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use datafusion::arrow::buffer::BooleanBuffer;
use datafusion::common::{Result, internal_err};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};

/// A compact membership structure produced by transfer.
///
/// Most instances are temporary; a terminal Direct handoff may retain one in
/// the formal scan. Its storage therefore remains registered with DataFusion's
/// memory pool for exactly as long as the structure is reachable.
#[derive(Debug)]
pub(crate) struct TransferBloomFilter {
    storage: FilterStorage,
    pub(crate) component_constants: Vec<(usize, i128)>,
    _reservation: Option<MemoryReservation>,
}

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
enum FilterStorage {
    SmallFingerprints(Box<[u64]>),
    Sector(Box<[SectorWord]>),
    Bloom {
        words: Box<[u64]>,
        bit_mask: usize,
        probes: u32,
        is_empty: bool,
    },
    DenseInteger {
        words: Box<[u64]>,
        minimum: i128,
        maximum: i128,
    },
}

#[derive(Debug)]
struct SectorWord(AtomicU32);
#[cfg(test)]
impl PartialEq for SectorWord {
    fn eq(&self, other: &Self) -> bool {
        self.0.load(Ordering::Relaxed) == other.0.load(Ordering::Relaxed)
    }
}
#[cfg(test)]
impl Eq for SectorWord {}

// Two sector probes within one 64-byte block, following DuckDB Bloom's
// CacheSectorizedBF. The low and high hash halves select seven bits.
#[inline]
fn sectors(hash: u64, count: usize) -> (usize, u32, usize, u32) {
    let lo = hash as u32;
    let hi = (hash >> 32) as u32;
    let a = ((lo & 0x1ffff) | ((hi << 14) & (0x1ff << 17))) as usize & (count - 1);
    let b = a ^ (8 + (hi & 7) as usize);
    let mask = |key: u32, shift: u32| 1u32 << ((key >> shift) & 31);
    (
        a,
        mask(lo, 17) | mask(lo, 22) | mask(lo, 27),
        b,
        mask(hi, 12) | mask(hi, 17) | mask(hi, 22) | mask(hi, 27),
    )
}

/// Probe an open-addressed set of precomputed composite-key fingerprints.
#[inline]
fn fingerprint_slot(slots: &[u64], hash: u64) -> usize {
    let mask = slots.len() - 1;
    let mut index = hash as usize & mask;
    while slots[index] != 0 && slots[index] != hash {
        index = (index + 1) & mask;
    }
    index
}

impl TransferBloomFilter {
    /// Retain one fingerprint per composite key in small serial builds.
    pub(crate) fn try_small_fingerprints(rows: usize, context: &TaskContext) -> Result<Self> {
        let capacity = (2 * rows).next_power_of_two();
        let reservation = reserve_filter_bytes(capacity * size_of::<u64>(), context)?;
        Ok(Self {
            storage: FilterStorage::SmallFingerprints(vec![0; capacity].into_boxed_slice()),
            component_constants: Vec::new(),
            _reservation: Some(reservation),
        })
    }

    /// Count an exact one-word domain without scanning a larger filter.
    pub(crate) fn compact_integer_ndv(&self) -> Option<usize> {
        match &self.storage {
            FilterStorage::DenseInteger { words, .. } if words.len() == 1 => {
                Some(words[0].count_ones() as usize)
            }
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_capacity(expected_items: usize, false_positive_rate: f64) -> Self {
        let (bit_count, probes) = bloom_shape(expected_items, false_positive_rate);
        Self {
            storage: FilterStorage::Bloom {
                words: vec![0; bit_count / 64].into_boxed_slice(),
                bit_mask: bit_count - 1,
                probes,
                is_empty: true,
            },
            component_constants: Vec::new(),
            _reservation: None,
        }
    }

    /// Allocate a probabilistic membership structure under DataFusion's query
    /// memory limit, so transfer can fail safely before untracked allocation.
    pub(crate) fn try_with_capacity(
        expected_items: usize,
        false_positive_rate: f64,
        context: &TaskContext,
    ) -> Result<Self> {
        let (bit_count, probes) = bloom_shape(expected_items, false_positive_rate);
        let reservation = reserve_filter_bytes(bit_count.div_ceil(8), context)?;
        // The two-sector layout uses seven probe bits and at most 26 address
        // bits. Keep the configurable layout for small or tightly sized
        // filters, where the sector layout can exceed the requested rate.
        if false_positive_rate == 0.01
            && bit_count / expected_items.max(1) >= 12
            && (8 * 1024 * 1024..=1usize << 31).contains(&bit_count)
        {
            return Ok(Self {
                storage: FilterStorage::Sector(
                    (0..bit_count / 32)
                        .map(|_| SectorWord(AtomicU32::new(0)))
                        .collect(),
                ),
                component_constants: Vec::new(),
                _reservation: Some(reservation),
            });
        }
        Ok(Self {
            storage: FilterStorage::Bloom {
                words: vec![0; bit_count / 64].into_boxed_slice(),
                bit_mask: bit_count - 1,
                probes,
                is_empty: true,
            },
            component_constants: Vec::new(),
            _reservation: Some(reservation),
        })
    }

    /// Build an exact bitmap when an integer domain is compact enough.
    #[cfg(test)]
    pub(crate) fn dense_integer(minimum: i128, maximum: i128, max_bits: usize) -> Option<Self> {
        let span = maximum.checked_sub(minimum)?.checked_add(1)?;
        let bit_count = usize::try_from(span).ok()?;
        if bit_count == 0 || bit_count > max_bits {
            return None;
        }
        Some(Self {
            storage: FilterStorage::DenseInteger {
                words: vec![0; bit_count.div_ceil(64)].into_boxed_slice(),
                minimum,
                maximum,
            },
            component_constants: Vec::new(),
            _reservation: None,
        })
    }

    /// Prefer exact membership when the key domain itself is compact. A wide
    /// or overflowing domain declines this representation rather than turning
    /// an optimization into an unbounded allocation.
    pub(crate) fn try_dense_integer(
        minimum: i128,
        maximum: i128,
        max_bits: usize,
        context: &TaskContext,
    ) -> Result<Option<Self>> {
        let Some(span) = maximum
            .checked_sub(minimum)
            .and_then(|span| span.checked_add(1))
        else {
            return Ok(None);
        };
        let Ok(bit_count) = usize::try_from(span) else {
            return Ok(None);
        };
        if bit_count == 0 || bit_count > max_bits {
            return Ok(None);
        }
        let word_count = bit_count.div_ceil(64);
        let reservation = reserve_filter_bytes(word_count.saturating_mul(8), context)?;
        Ok(Some(Self {
            storage: FilterStorage::DenseInteger {
                words: vec![0; word_count].into_boxed_slice(),
                minimum,
                maximum,
            },
            component_constants: Vec::new(),
            _reservation: Some(reservation),
        }))
    }

    pub(crate) fn is_dense_integer(&self) -> bool {
        matches!(self.storage, FilterStorage::DenseInteger { .. })
    }

    /// Inclusive bounds of an exact integer bitmap. These bounds are a sound,
    /// redundant Parquet pruning hint; membership remains the semantic row
    /// predicate regardless of whether it runs inside or above the reader.
    pub(crate) fn integer_bounds(&self) -> Option<(i128, i128)> {
        match &self.storage {
            FilterStorage::DenseInteger {
                minimum, maximum, ..
            } => Some((*minimum, *maximum)),
            FilterStorage::Bloom { .. }
            | FilterStorage::Sector(_)
            | FilterStorage::SmallFingerprints(_) => None,
        }
    }

    #[inline]
    pub(crate) fn insert_integer(&mut self, value: i128) {
        let FilterStorage::DenseInteger {
            words,
            minimum,
            maximum,
        } = &mut self.storage
        else {
            return;
        };
        if value < *minimum || value > *maximum {
            return;
        }
        let bit = (value - *minimum) as usize;
        words[bit >> 6] |= 1_u64 << (bit & 63);
    }

    /// Evaluate an exact integer bitmap without hashing. `None` means the
    /// array type is not an integer type supported by the bitmap.
    pub(crate) fn integer_mask(&self, array: &ArrayRef) -> Option<BooleanArray> {
        let FilterStorage::DenseInteger {
            words,
            minimum,
            maximum,
            ..
        } = &self.storage
        else {
            return None;
        };
        macro_rules! mask {
            ($array_type:ty) => {{
                let values = array.as_any().downcast_ref::<$array_type>()?;
                let mask = BooleanBuffer::collect_bool(values.len(), |index| {
                    if !values.is_valid(index) {
                        return false;
                    }
                    let value = values.value(index) as i128;
                    if value < *minimum || value > *maximum {
                        return false;
                    }
                    let bit = (value - *minimum) as usize;
                    words[bit >> 6] & (1_u64 << (bit & 63)) != 0
                });
                Some(BooleanArray::new(mask, None))
            }};
        }
        match array.data_type() {
            datafusion::arrow::datatypes::DataType::Int8 => mask!(Int8Array),
            datafusion::arrow::datatypes::DataType::Int16 => mask!(Int16Array),
            datafusion::arrow::datatypes::DataType::Int32 => mask!(Int32Array),
            datafusion::arrow::datatypes::DataType::Int64 => mask!(Int64Array),
            datafusion::arrow::datatypes::DataType::UInt8 => mask!(UInt8Array),
            datafusion::arrow::datatypes::DataType::UInt16 => mask!(UInt16Array),
            datafusion::arrow::datatypes::DataType::UInt32 => mask!(UInt32Array),
            datafusion::arrow::datatypes::DataType::UInt64 => mask!(UInt64Array),
            _ => None,
        }
    }

    pub(crate) fn supports_shared_build(&self) -> bool {
        matches!(self.storage, FilterStorage::Sector(_))
    }

    pub(crate) fn insert_shared_sector(&self, hash: u64) {
        let FilterStorage::Sector(words) = &self.storage else {
            unreachable!()
        };
        let (a, m, b, n) = sectors(hash, words.len());
        words[a].0.fetch_or(m, Ordering::Relaxed);
        words[b].0.fetch_or(n, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn insert(&mut self, hash: u64) {
        if let FilterStorage::SmallFingerprints(slots) = &mut self.storage {
            let index = fingerprint_slot(slots, hash);
            slots[index] = hash;
            return;
        }
        if let FilterStorage::Sector(words) = &mut self.storage {
            let (a, m, b, n) = sectors(hash, words.len());
            *words[a].0.get_mut() |= m;
            *words[b].0.get_mut() |= n;
            return;
        }
        let FilterStorage::Bloom {
            words,
            bit_mask,
            probes,
            is_empty,
        } = &mut self.storage
        else {
            return;
        };
        *is_empty = false;
        let (first, step) = split_hash(hash);
        for probe in 0..*probes {
            let bit = first.wrapping_add((probe as u64).wrapping_mul(step)) as usize & *bit_mask;
            words[bit >> 6] |= 1_u64 << (bit & 63);
        }
    }

    #[inline]
    pub(crate) fn might_contain(&self, hash: u64) -> bool {
        if let FilterStorage::SmallFingerprints(slots) = &self.storage {
            // Zero is conservatively accepted when it denotes an empty slot.
            return slots[fingerprint_slot(slots, hash)] == hash;
        }
        if let FilterStorage::Sector(words) = &self.storage {
            let (a, m, b, n) = sectors(hash, words.len());
            return (words[a].0.load(Ordering::Relaxed) & m == m)
                & (words[b].0.load(Ordering::Relaxed) & n == n);
        }
        let FilterStorage::Bloom {
            words,
            bit_mask,
            probes,
            is_empty,
        } = &self.storage
        else {
            return false;
        };
        if *is_empty {
            return false;
        }

        let (first, step) = split_hash(hash);
        for probe in 0..*probes {
            let bit = first.wrapping_add((probe as u64).wrapping_mul(step)) as usize & *bit_mask;
            if words[bit >> 6] & (1_u64 << (bit & 63)) == 0 {
                return false;
            }
        }
        true
    }

    /// Union a worker-local membership structure into this one. Parallel
    /// builders allocate identical shapes, so the merge is a linear OR with
    /// no hashing and preserves the serial filter exactly.
    pub(crate) fn merge_from(&mut self, other: &Self) -> Result<()> {
        match (&mut self.storage, &other.storage) {
            (FilterStorage::Sector(a), FilterStorage::Sector(b)) if a.len() == b.len() => {
                for (dst, src) in a.iter_mut().zip(b.iter()) {
                    *dst.0.get_mut() |= src.0.load(Ordering::Relaxed);
                }
                Ok(())
            }
            (
                FilterStorage::Bloom {
                    words,
                    bit_mask,
                    probes,
                    is_empty,
                },
                FilterStorage::Bloom {
                    words: other_words,
                    bit_mask: other_bit_mask,
                    probes: other_probes,
                    is_empty: other_is_empty,
                },
            ) if words.len() == other_words.len()
                && bit_mask == other_bit_mask
                && probes == other_probes =>
            {
                for (word, other_word) in words.iter_mut().zip(other_words) {
                    *word |= *other_word;
                }
                *is_empty &= *other_is_empty;
                Ok(())
            }
            (
                FilterStorage::DenseInteger {
                    words,
                    minimum,
                    maximum,
                },
                FilterStorage::DenseInteger {
                    words: other_words,
                    minimum: other_minimum,
                    maximum: other_maximum,
                },
            ) if words.len() == other_words.len()
                && minimum == other_minimum
                && maximum == other_maximum =>
            {
                for (word, other_word) in words.iter_mut().zip(other_words) {
                    *word |= *other_word;
                }
                Ok(())
            }
            _ => internal_err!("cannot merge differently shaped Bloom transfer filters"),
        }
    }

    /// Bytes charged to the query memory pool by this structure.
    pub(crate) fn allocated_bytes(&self) -> usize {
        match &self.storage {
            FilterStorage::Sector(words) => words.len() * size_of::<u32>(),
            FilterStorage::SmallFingerprints(words)
            | FilterStorage::Bloom { words, .. }
            | FilterStorage::DenseInteger { words, .. } => {
                words.len().saturating_mul(std::mem::size_of::<u64>())
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn bit_count(&self) -> usize {
        match &self.storage {
            FilterStorage::Sector(words) => words.len() * 32,
            FilterStorage::SmallFingerprints(words)
            | FilterStorage::Bloom { words, .. }
            | FilterStorage::DenseInteger { words, .. } => words.len() * 64,
        }
    }
}

/// Derive a power-of-two bit domain so double hashing can cover it cheaply and
/// consistently across build and probe.
fn bloom_shape(expected_items: usize, false_positive_rate: f64) -> (usize, u32) {
    let item_count = expected_items.max(1);
    let ln_2 = std::f64::consts::LN_2;
    let ideal_bits = -((item_count as f64) * false_positive_rate.ln()) / (ln_2 * ln_2);
    let bit_count = (ideal_bits.ceil() as usize).max(64).next_power_of_two();
    let probes = (((bit_count as f64 / item_count as f64) * ln_2).round() as u32).clamp(1, 16);
    (bit_count, probes)
}

fn reserve_filter_bytes(bytes: usize, context: &TaskContext) -> Result<MemoryReservation> {
    let reservation =
        MemoryConsumer::new("BloomTransferMembership").register(context.memory_pool());
    reservation.try_grow(bytes)?;
    Ok(reservation)
}

#[inline]
fn split_hash(hash: u64) -> (u64, u64) {
    let first = avalanche(hash ^ 0x9e37_79b9_7f4a_7c15);
    // An odd step visits every position when the number of bits is a power of two.
    let step = avalanche(hash.rotate_left(31) ^ 0xd6e8_feb8_6659_fd93) | 1;
    (first, step)
}

#[inline]
fn avalanche(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, BooleanArray, Int32Array};

    use super::{AtomicU32, FilterStorage, SectorWord, TransferBloomFilter};

    #[test]
    fn compact_fingerprint_probe_wraps_and_accepts_duplicate_and_zero_keys() {
        let mut f = TransferBloomFilter {
            storage: super::FilterStorage::SmallFingerprints(vec![0; 4096].into_boxed_slice()),
            component_constants: Vec::new(),
            _reservation: None,
        };
        for i in 0..2048u64 {
            let hash = 4095 + i * 4096;
            f.insert(hash);
            f.insert(hash);
        }
        f.insert(0);
        assert!(f.might_contain(0));
        for i in 0..2048u64 {
            assert!(f.might_contain(4095 + i * 4096));
        }
        assert!(!f.might_contain(4095 + 2048 * 4096));
        assert!(!f.might_contain(8));
    }

    #[test]
    fn sector_membership_preserves_insertions_and_worker_union() {
        let make = || TransferBloomFilter {
            storage: FilterStorage::Sector(
                (0..1 << 15)
                    .map(|_| SectorWord(AtomicU32::new(0)))
                    .collect(),
            ),
            component_constants: Vec::new(),
            _reservation: None,
        };
        let mut a = make();
        let mut b = make();
        let mut serial = make();
        let mut state = 9u64;
        let mut hashes = vec![];
        for i in 0..80000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            hashes.push(state);
            if i % 2 == 0 {
                a.insert(state);
            } else {
                b.insert(state);
            }
            serial.insert(state);
        }
        a.merge_from(&b).unwrap();
        assert_eq!(a.storage, serial.storage);
        assert!(hashes.iter().all(|h| a.might_contain(*h)));
        assert!(hashes.iter().filter(|h| a.might_contain(!**h)).count() < hashes.len() / 100);
    }

    #[test]
    fn concurrent_sector_build_matches_serial() {
        let shared = TransferBloomFilter {
            storage: FilterStorage::Sector(
                (0..1024).map(|_| SectorWord(AtomicU32::new(0))).collect(),
            ),
            component_constants: Vec::new(),
            _reservation: None,
        };
        let mut serial = TransferBloomFilter {
            storage: FilterStorage::Sector(
                (0..1024).map(|_| SectorWord(AtomicU32::new(0))).collect(),
            ),
            component_constants: Vec::new(),
            _reservation: None,
        };
        let hash = |i: u64| i.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17);
        std::thread::scope(|scope| {
            for worker in 0..4 {
                let filter = &shared;
                scope.spawn(move || {
                    for i in (worker..16000).step_by(4) {
                        filter.insert_shared_sector(hash(i));
                    }
                });
            }
        });
        for i in 0..16000 {
            serial.insert(hash(i));
        }
        assert_eq!(serial.storage, shared.storage);
    }

    #[test]
    fn inserted_hashes_are_never_rejected() {
        let mut filter = TransferBloomFilter::with_capacity(10_000, 0.01);
        for value in 0..10_000_u64 {
            filter.insert(value.wrapping_mul(17));
        }
        for value in 0..10_000_u64 {
            assert!(filter.might_contain(value.wrapping_mul(17)));
        }
        assert!(filter.bit_count().is_power_of_two());
    }

    #[test]
    fn an_empty_filter_rejects_everything() {
        let filter = TransferBloomFilter::with_capacity(0, 0.01);
        assert!(!filter.might_contain(0));
        assert!(!filter.might_contain(u64::MAX));
    }

    #[test]
    fn dense_integer_filter_is_exact_and_null_safe() {
        let mut filter = TransferBloomFilter::dense_integer(10, 20, 64).unwrap();
        filter.insert_integer(10);
        filter.insert_integer(17);
        filter.insert_integer(20);
        let values = Arc::new(Int32Array::from(vec![
            Some(9),
            Some(10),
            None,
            Some(17),
            Some(18),
            Some(20),
            Some(21),
        ])) as ArrayRef;
        assert_eq!(
            filter.integer_mask(&values).unwrap(),
            BooleanArray::from(vec![false, true, false, true, false, true, false])
        );
    }

    #[test]
    fn worker_local_filters_merge_without_false_negatives() {
        let mut left = TransferBloomFilter::with_capacity(10_000, 0.01);
        let mut right = TransferBloomFilter::with_capacity(10_000, 0.01);
        let mut serial = TransferBloomFilter::with_capacity(10_000, 0.01);
        for value in 0..5_000_u64 {
            left.insert(value.wrapping_mul(17));
            serial.insert(value.wrapping_mul(17));
        }
        for value in 5_000..10_000_u64 {
            right.insert(value.wrapping_mul(17));
            serial.insert(value.wrapping_mul(17));
        }

        left.merge_from(&right).unwrap();
        assert_eq!(left.storage, serial.storage);
        for value in 0..10_000_u64 {
            assert!(left.might_contain(value.wrapping_mul(17)));
        }
    }

    #[test]
    fn worker_local_dense_filters_merge_exactly() {
        let mut left = TransferBloomFilter::dense_integer(10, 20, 64).unwrap();
        let mut right = TransferBloomFilter::dense_integer(10, 20, 64).unwrap();
        left.insert_integer(10);
        right.insert_integer(20);
        left.merge_from(&right).unwrap();
        let mut serial = TransferBloomFilter::dense_integer(10, 20, 64).unwrap();
        serial.insert_integer(10);
        serial.insert_integer(20);
        assert_eq!(left.storage, serial.storage);

        let values = Arc::new(Int32Array::from(vec![10, 15, 20])) as ArrayRef;
        assert_eq!(
            left.integer_mask(&values).unwrap(),
            BooleanArray::from(vec![true, false, true])
        );
    }
}
