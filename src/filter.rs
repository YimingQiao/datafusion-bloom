mod bloom;
use self::bloom::{BloomFilter, BloomShape};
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
    /// Exact integer values at positions in a composite join key.
    pub(crate) component_constants: Vec<(usize, i128)>,
    _reservation: Option<MemoryReservation>,
}

#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
enum FilterStorage {
    Bloom(BloomFilter),
    SingleHash(u64),
    SmallFingerprints(Box<[u64]>),
    Sector(Box<[SectorWord]>),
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

/// The precomputed DataFusion hash also selects the initial slot. Each set has
/// at least twice as many slots as input rows, so probing always finds a vacancy.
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
            component_constants: vec![],
            _reservation: Some(reservation),
        })
    }

    /// A single source tuple needs just one fingerprint. It has the same
    /// collision semantics as the hash used by the ordinary Bloom probe.
    pub(crate) fn single_hash(hash: u64) -> Self {
        Self {
            storage: FilterStorage::SingleHash(hash),
            component_constants: Vec::new(),
            _reservation: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_capacity(expected_items: usize, false_positive_rate: f64) -> Self {
        let shape = BloomShape::for_capacity(expected_items, false_positive_rate).unwrap();
        Self {
            storage: FilterStorage::Bloom(BloomFilter::new(shape).unwrap()),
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
        let shape = BloomShape::for_capacity(expected_items, false_positive_rate)
            .map_err(datafusion::common::DataFusionError::Execution)?;
        let reservation = reserve_filter_bytes(shape.bits / 8, context)?;
        // The two-sector layout uses seven probe bits and at most 26 address
        // bits. Keep the configurable layout for small or tightly sized
        // filters, where the sector layout can exceed the requested rate.
        if false_positive_rate == 0.01
            && shape.bits / expected_items.max(1) >= 12
            && (8 * 1024 * 1024..=1usize << 31).contains(&shape.bits)
        {
            return Ok(Self {
                storage: FilterStorage::Sector(
                    (0..shape.bits / 32)
                        .map(|_| SectorWord(AtomicU32::new(0)))
                        .collect(),
                ),
                component_constants: Vec::new(),
                _reservation: Some(reservation),
            });
        }
        Ok(Self {
            storage: FilterStorage::Bloom(
                BloomFilter::new(shape).map_err(datafusion::common::DataFusionError::Execution)?,
            ),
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
            _ => None,
        }
    }

    pub(crate) fn representation(&self) -> &'static str {
        match self.storage {
            FilterStorage::Bloom(_) => "bloom",
            FilterStorage::Sector(_) => "sector-bloom",
            FilterStorage::SingleHash(_) => "single-hash",
            FilterStorage::SmallFingerprints(_) => "small-fingerprints",
            FilterStorage::DenseInteger { .. } => "exact-bitmap",
        }
    }

    pub(crate) fn exact_singleton(&self) -> Option<i128> {
        match &self.storage {
            FilterStorage::DenseInteger {
                words,
                minimum,
                maximum,
            } if minimum == maximum && words[0] == 1 => Some(*minimum),
            _ => None,
        }
    }

    /// Sufficient coverage of keys inserted into an earlier filter built with
    /// the same ordered key expressions and hash seed. For Bloom storage, the
    /// smaller power-of-two mask folds every old probe onto a new probe. The
    /// incoming filter must use no more probes than the earlier filter.
    pub(crate) fn covers_inserted_keys(&self, other: &Self) -> bool {
        match (&self.storage, &other.storage) {
            (FilterStorage::DenseInteger { .. }, FilterStorage::DenseInteger { .. }) => {
                self.covers_integer_keys(other)
            }
            (FilterStorage::Bloom(incoming), FilterStorage::Bloom(previous)) => {
                let incoming_shape = incoming.shape();
                let previous_shape = previous.shape();
                if incoming_shape.bits > previous_shape.bits
                    || incoming_shape.probes > previous_shape.probes
                {
                    return false;
                }
                let mask = incoming.words().len() - 1;
                previous
                    .words()
                    .iter()
                    .enumerate()
                    .all(|(index, required)| required & !incoming.words()[index & mask] == 0)
            }
            _ => false,
        }
    }

    /// Sufficient coverage certificate for exact integer keys, not NULL rows.
    pub(crate) fn covers_integer_keys(&self, other: &Self) -> bool {
        let (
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
        ) = (&self.storage, &other.storage)
        else {
            return false;
        };
        if other_minimum < minimum || other_maximum > maximum {
            return false;
        }
        let Some(offset) = other_minimum
            .checked_sub(*minimum)
            .and_then(|value| usize::try_from(value).ok())
        else {
            return false;
        };
        let shift = offset % 64;
        other_words.iter().enumerate().all(|(index, &required)| {
            let word = offset / 64 + index;
            let mut available = words.get(word).copied().unwrap_or(0) >> shift;
            if shift != 0 {
                available |= words.get(word + 1).copied().unwrap_or(0) << (64 - shift);
            }
            required & !available == 0
        })
    }

    /// Expose small exact sets to native predicates, allowing the storage
    /// engine to use equality/list statistics as well as row-level filtering.
    pub(crate) fn small_integer_values(&self, limit: usize) -> Option<Vec<i128>> {
        let FilterStorage::DenseInteger { words, minimum, .. } = &self.storage else {
            return None;
        };
        let mut values = Vec::new();
        for (index, &word) in words.iter().enumerate() {
            if values.len() + word.count_ones() as usize > limit {
                return None;
            }
            let mut remaining = word;
            while remaining != 0 {
                values.push(*minimum + (index * 64 + remaining.trailing_zeros() as usize) as i128);
                remaining &= remaining - 1;
            }
        }
        Some(values)
    }

    #[cfg(test)]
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

    /// Insert a batch with one storage/type dispatch, retaining native-width
    /// arithmetic for compact integer domains. Null keys are never inserted.
    pub(crate) fn insert_integer_array(&mut self, array: &ArrayRef) -> bool {
        let FilterStorage::DenseInteger {
            words,
            minimum,
            maximum,
        } = &mut self.storage
        else {
            return false;
        };
        macro_rules! insert {
            ($array_type:ty, $native:ty) => {{
                let Some(values) = array.as_any().downcast_ref::<$array_type>() else {
                    return false;
                };
                if let (Ok(minimum), Ok(maximum)) =
                    (<$native>::try_from(*minimum), <$native>::try_from(*maximum))
                {
                    let mut insert = |value: $native| {
                        if value >= minimum && value <= maximum {
                            let bit = (value as u64).wrapping_sub(minimum as u64) as usize;
                            words[bit >> 6] |= 1_u64 << (bit & 63);
                        }
                    };
                    if values.null_count() == 0 {
                        for &value in values.values() {
                            insert(value);
                        }
                    } else {
                        for value in values.iter().flatten() {
                            insert(value);
                        }
                    }
                } else {
                    for value in values.iter().flatten() {
                        let value = value as i128;
                        if value >= *minimum && value <= *maximum {
                            let bit = (value - *minimum) as usize;
                            words[bit >> 6] |= 1_u64 << (bit & 63);
                        }
                    }
                }
                true
            }};
        }
        match array.data_type() {
            datafusion::arrow::datatypes::DataType::Int8 => insert!(Int8Array, i8),
            datafusion::arrow::datatypes::DataType::Int16 => insert!(Int16Array, i16),
            datafusion::arrow::datatypes::DataType::Int32 => insert!(Int32Array, i32),
            datafusion::arrow::datatypes::DataType::Int64 => insert!(Int64Array, i64),
            datafusion::arrow::datatypes::DataType::UInt8 => insert!(UInt8Array, u8),
            datafusion::arrow::datatypes::DataType::UInt16 => insert!(UInt16Array, u16),
            datafusion::arrow::datatypes::DataType::UInt32 => insert!(UInt32Array, u32),
            datafusion::arrow::datatypes::DataType::UInt64 => insert!(UInt64Array, u64),
            _ => false,
        }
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
            ($array_type:ty, $native:ty) => {{
                let values = array.as_any().downcast_ref::<$array_type>()?;
                let raw = values.values();
                // Stay in the Arrow key's native width in the hot loop. Keep
                // the wide fallback for probes whose type cannot represent
                // the source bounds (for example, mixed integer join types).
                let mask = if let (Ok(minimum), Ok(maximum)) =
                    (<$native>::try_from(*minimum), <$native>::try_from(*maximum))
                {
                    BooleanBuffer::collect_bool(raw.len(), |index| {
                        let value = raw[index];
                        if value < minimum || value > maximum {
                            return false;
                        }
                        let bit = (value as u64).wrapping_sub(minimum as u64) as usize;
                        words[bit >> 6] & (1_u64 << (bit & 63)) != 0
                    })
                } else {
                    BooleanBuffer::collect_bool(raw.len(), |index| {
                        let value = raw[index] as i128;
                        if value < *minimum || value > *maximum {
                            return false;
                        }
                        let bit = (value - *minimum) as usize;
                        words[bit >> 6] & (1_u64 << (bit & 63)) != 0
                    })
                };
                // SQL equijoins reject null keys. Combine validity word-wise
                // instead of checking it for every value; sliced buffers keep
                // their offsets through BooleanBuffer's bitwise operation.
                let mask = match values.nulls() {
                    Some(nulls) => &mask & nulls.inner(),
                    None => mask,
                };
                Some(BooleanArray::new(mask, None))
            }};
        }
        match array.data_type() {
            datafusion::arrow::datatypes::DataType::Int8 => mask!(Int8Array, i8),
            datafusion::arrow::datatypes::DataType::Int16 => mask!(Int16Array, i16),
            datafusion::arrow::datatypes::DataType::Int32 => mask!(Int32Array, i32),
            datafusion::arrow::datatypes::DataType::Int64 => mask!(Int64Array, i64),
            datafusion::arrow::datatypes::DataType::UInt8 => mask!(UInt8Array, u8),
            datafusion::arrow::datatypes::DataType::UInt16 => mask!(UInt16Array, u16),
            datafusion::arrow::datatypes::DataType::UInt32 => mask!(UInt32Array, u32),
            datafusion::arrow::datatypes::DataType::UInt64 => mask!(UInt64Array, u64),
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
        match &mut self.storage {
            FilterStorage::Bloom(filter) => filter.insert(hash),
            FilterStorage::SmallFingerprints(slots) => {
                let index = fingerprint_slot(slots, hash);
                slots[index] = hash;
            }
            FilterStorage::Sector(words) => {
                let (a, m, b, n) = sectors(hash, words.len());
                *words[a].0.get_mut() |= m;
                *words[b].0.get_mut() |= n;
            }
            _ => {}
        }
    }

    #[inline]
    pub(crate) fn might_contain(&self, hash: u64) -> bool {
        match &self.storage {
            FilterStorage::SingleHash(value) => *value == hash,
            FilterStorage::SmallFingerprints(slots) => {
                // Zero is the vacancy marker and is conservatively accepted.
                slots[fingerprint_slot(slots, hash)] == hash
            }
            FilterStorage::Bloom(filter) => filter.might_contain(hash),
            FilterStorage::Sector(words) => {
                let (a, m, b, n) = sectors(hash, words.len());
                (words[a].0.load(Ordering::Relaxed) & m == m)
                    & (words[b].0.load(Ordering::Relaxed) & n == n)
            }
            _ => false,
        }
    }

    /// Represent the conjunction of two receiver probes. Both inputs must use
    /// the same ordered keys and query hash seed. The original filters remain
    /// available to other receivers and to the propagation scheduler.
    pub(crate) fn probe_intersection(&self, other: &Self) -> Option<Self> {
        let (left, right, shape) = match (&self.storage, &other.storage) {
            (FilterStorage::Bloom(a), FilterStorage::Bloom(b))
                if a.shape().probes == b.shape().probes =>
            {
                let shape = if a.shape().bits >= b.shape().bits {
                    a.shape()
                } else {
                    b.shape()
                };
                (a.words(), b.words(), Some(shape))
            }
            (
                FilterStorage::DenseInteger {
                    words: a,
                    minimum,
                    maximum,
                },
                FilterStorage::DenseInteger {
                    words: b,
                    minimum: lo,
                    maximum: hi,
                },
            ) if minimum == lo && maximum == hi => (a.as_ref(), b.as_ref(), None),
            _ => return None,
        };
        let n = left.len().max(right.len());
        let reservation = self._reservation.as_ref().map(MemoryReservation::new_empty);
        if let Some(r) = &reservation {
            r.try_grow(n * size_of::<u64>()).ok()?;
        }
        // A smaller power-of-two Bloom table repeats in the larger index
        // space. Dense bitmaps reach this path only with identical bounds.
        let words: Vec<u64> = left
            .iter()
            .cycle()
            .zip(right.iter().cycle())
            .take(n)
            .map(|(a, b)| a & b)
            .collect();
        let storage = match shape {
            Some(shape) => FilterStorage::Bloom(BloomFilter::from_words(shape, words).ok()?),
            None => {
                let (minimum, maximum) = self.integer_bounds()?;
                FilterStorage::DenseInteger {
                    words: words.into_boxed_slice(),
                    minimum,
                    maximum,
                }
            }
        };
        let mut component_constants = self.component_constants.clone();
        component_constants.extend_from_slice(&other.component_constants);
        component_constants.sort_unstable();
        component_constants.dedup();
        Some(Self {
            storage,
            component_constants,
            _reservation: reservation,
        })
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
            (FilterStorage::Bloom(filter), FilterStorage::Bloom(other)) => filter
                .merge_from(other)
                .map_err(datafusion::common::DataFusionError::Internal),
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
            FilterStorage::SingleHash(_) => 0,
            FilterStorage::SmallFingerprints(slots) => slots.len() * size_of::<u64>(),
            FilterStorage::Sector(words) => words.len() * 4,
            FilterStorage::Bloom(filter) => filter.allocated_bytes(),
            FilterStorage::DenseInteger { words, .. } => {
                words.len().saturating_mul(std::mem::size_of::<u64>())
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn bit_count(&self) -> usize {
        match &self.storage {
            FilterStorage::SingleHash(_) => 64,
            FilterStorage::SmallFingerprints(slots) => slots.len() * u64::BITS as usize,
            FilterStorage::Sector(words) => words.len() * 32,
            FilterStorage::Bloom(filter) => filter.shape().bits,
            FilterStorage::DenseInteger { words, .. } => words.len() * 64,
        }
    }
}

fn reserve_filter_bytes(bytes: usize, context: &TaskContext) -> Result<MemoryReservation> {
    let reservation =
        MemoryConsumer::new("BloomTransferMembership").register(context.memory_pool());
    reservation.try_grow(bytes)?;
    Ok(reservation)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{
        Array, ArrayRef, BooleanArray, Int8Array, Int32Array, Int64Array, UInt8Array, UInt64Array,
    };

    use super::{AtomicU32, FilterStorage, SectorWord, TransferBloomFilter};

    #[test]
    fn compact_fingerprint_probe_wraps_and_accepts_duplicate_and_zero_keys() {
        let mut f = TransferBloomFilter {
            storage: FilterStorage::SmallFingerprints(vec![0; 4096].into_boxed_slice()),
            component_constants: vec![],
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
    fn exact_coverage_matches_sets_across_word_boundaries() {
        use std::collections::BTreeSet;
        for offset in 0..64 {
            for width in [1, 63, 64, 65, 129] {
                for omit_required in [false, true] {
                    let minimum = -100 + offset;
                    let maximum = minimum + width - 1;
                    let required: BTreeSet<i128> =
                        (minimum..=maximum).filter(|v| v % 3 != 0).collect();
                    let mut available: BTreeSet<i128> =
                        (-100..=300).filter(|v| v % 3 != 0).collect();
                    if omit_required && let Some(first) = required.first() {
                        available.remove(first);
                    }
                    let mut receiver =
                        TransferBloomFilter::dense_integer(minimum, maximum, 512).unwrap();
                    let mut sender = TransferBloomFilter::dense_integer(-100, 300, 512).unwrap();
                    for &key in &required {
                        receiver.insert_integer(key);
                    }
                    for &key in &available {
                        sender.insert_integer(key);
                    }
                    assert_eq!(
                        sender.covers_integer_keys(&receiver),
                        required.is_subset(&available)
                    );
                }
            }
        }
        let bitmap = TransferBloomFilter::dense_integer(1, 128, 128).unwrap();
        let outside = TransferBloomFilter::dense_integer(0, 129, 256).unwrap();
        assert!(!bitmap.covers_integer_keys(&outside));
        assert!(!bitmap.covers_integer_keys(&TransferBloomFilter::with_capacity(128, 0.01)));
    }

    #[test]
    fn receiver_intersection_preserves_both_probe_results() {
        use super::{BloomFilter, BloomShape, FilterStorage};
        let make = |bits, probes| TransferBloomFilter {
            storage: FilterStorage::Bloom(BloomFilter::new(BloomShape { bits, probes }).unwrap()),
            component_constants: Vec::new(),
            _reservation: None,
        };
        for (small, large) in [(64, 64), (64, 1024), (512, 128)] {
            let mut a = make(small, 3);
            let mut b = make(large, 3);
            for hash in 0..256 {
                if hash % 3 == 0 {
                    a.insert(hash);
                }
                if hash % 5 == 0 {
                    b.insert(hash);
                }
            }
            let combined = a.probe_intersection(&b).unwrap();
            for hash in 0..4096 {
                assert_eq!(
                    combined.might_contain(hash),
                    a.might_contain(hash) && b.might_contain(hash)
                );
            }
            assert!(a.probe_intersection(&make(large, 4)).is_none());
        }
        let mut a = TransferBloomFilter::dense_integer(-3, 5, 64).unwrap();
        let mut b = TransferBloomFilter::dense_integer(-3, 5, 64).unwrap();
        for v in [-3, 0, 2] {
            a.insert_integer(v);
        }
        for v in [-3, 2, 4] {
            b.insert_integer(v);
        }
        assert_eq!(
            a.probe_intersection(&b).unwrap().small_integer_values(5),
            Some(vec![-3, 2])
        );
        assert!(
            a.probe_intersection(&TransferBloomFilter::dense_integer(-2, 6, 64).unwrap())
                .is_none()
        );
    }

    #[test]
    fn bloom_coverage_folds_probe_bits_without_false_negatives() {
        use super::{BloomFilter, BloomShape, FilterStorage};
        // Vary masks and probe counts independently rather than depending on
        // the capacity heuristic to happen to produce compatible shapes.
        for old_bits in [64, 128, 512, 4096] {
            for new_bits in [64, 128, 512] {
                if new_bits > old_bits {
                    continue;
                }
                for old_probes in [1, 3, 7, 16] {
                    for new_probes in [1, 3, 7, 16] {
                        if new_probes > old_probes {
                            continue;
                        }
                        let mut old = BloomFilter::new(BloomShape {
                            bits: old_bits,
                            probes: old_probes,
                        })
                        .unwrap();
                        for hash in (0..31_u64).map(|x| x.wrapping_mul(0x9e3779b97f4a7c15)) {
                            old.insert(hash);
                        }
                        let mut words = vec![0; new_bits / 64];
                        let mask = words.len() - 1;
                        for (index, word) in old.words().iter().enumerate() {
                            words[index & mask] |= word;
                        }
                        let new = BloomFilter::from_words(
                            BloomShape {
                                bits: new_bits,
                                probes: new_probes,
                            },
                            words,
                        )
                        .unwrap();
                        let old = TransferBloomFilter {
                            storage: FilterStorage::Bloom(old),
                            component_constants: Vec::new(),
                            _reservation: None,
                        };
                        let new = TransferBloomFilter {
                            storage: FilterStorage::Bloom(new),
                            component_constants: Vec::new(),
                            _reservation: None,
                        };
                        assert!(new.covers_inserted_keys(&old));
                        for hash in (0..4096_u64).map(|x| x.wrapping_mul(0xd6e8feb86659fd93)) {
                            assert!(!old.might_contain(hash) || new.might_contain(hash));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bloom_coverage_declines_incompatible_or_uncovered_bits() {
        use super::{BloomFilter, BloomShape, FilterStorage};
        let make = |bits, probes, word| TransferBloomFilter {
            storage: FilterStorage::Bloom(
                BloomFilter::from_words(BloomShape { bits, probes }, vec![word; bits / 64])
                    .unwrap(),
            ),
            component_constants: Vec::new(),
            _reservation: None,
        };
        assert!(make(64, 3, 7).covers_inserted_keys(&make(256, 7, 3)));
        assert!(!make(64, 3, 1).covers_inserted_keys(&make(256, 7, 3)));
        assert!(!make(512, 3, u64::MAX).covers_inserted_keys(&make(256, 7, 3)));
        assert!(!make(64, 8, u64::MAX).covers_inserted_keys(&make(256, 7, 3)));
        assert!(make(64, 3, 0).covers_inserted_keys(&make(256, 7, 0)));
        assert!(!make(64, 3, 0).covers_inserted_keys(&make(256, 7, 1)));
        let dense = TransferBloomFilter::dense_integer(0, 63, 64).unwrap();
        assert!(!make(64, 3, u64::MAX).covers_inserted_keys(&dense));
        assert!(!dense.covers_inserted_keys(&make(64, 3, 0)));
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
    fn dense_integer_masks_handle_boundaries_slices_and_mixed_widths() {
        let cases: Vec<(i128, i128, ArrayRef)> = vec![
            (
                -128,
                127,
                Arc::new(Int8Array::from(vec![
                    Some(-128),
                    Some(-1),
                    None,
                    Some(0),
                    Some(127),
                ])),
            ),
            (
                -2,
                256,
                Arc::new(UInt8Array::from(vec![
                    Some(0),
                    Some(1),
                    None,
                    Some(254),
                    Some(255),
                ])),
            ),
            (
                i64::MIN as i128,
                i64::MIN as i128 + 4,
                Arc::new(Int64Array::from(vec![
                    Some(i64::MIN),
                    None,
                    Some(i64::MIN + 2),
                    Some(i64::MIN + 4),
                    Some(i64::MAX),
                ])),
            ),
            (
                u64::MAX as i128 - 4,
                u64::MAX as i128,
                Arc::new(UInt64Array::from(vec![
                    Some(u64::MAX - 4),
                    None,
                    Some(u64::MAX - 2),
                    Some(u64::MAX),
                    Some(0),
                ])),
            ),
        ];
        for (minimum, maximum, values) in cases {
            let mut filter = TransferBloomFilter::dense_integer(minimum, maximum, 512).unwrap();
            for value in minimum..=maximum {
                if (value - minimum) % 2 == 0 {
                    filter.insert_integer(value);
                }
            }
            // The reference uses widened scalar arithmetic and Arrow's
            // validity-aware iterator, independent of the bitmap kernel.
            let expected: Vec<bool> = match values.data_type() {
                datafusion::arrow::datatypes::DataType::Int8 => values
                    .as_any()
                    .downcast_ref::<Int8Array>()
                    .unwrap()
                    .iter()
                    .map(|v| v.map(i128::from))
                    .collect::<Vec<_>>(),
                datafusion::arrow::datatypes::DataType::UInt8 => values
                    .as_any()
                    .downcast_ref::<UInt8Array>()
                    .unwrap()
                    .iter()
                    .map(|v| v.map(i128::from))
                    .collect::<Vec<_>>(),
                datafusion::arrow::datatypes::DataType::Int64 => values
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .iter()
                    .map(|v| v.map(i128::from))
                    .collect::<Vec<_>>(),
                _ => values
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .iter()
                    .map(|v| v.map(i128::from))
                    .collect::<Vec<_>>(),
            }
            .into_iter()
            .map(|v| v.is_some_and(|v| v >= minimum && v <= maximum && (v - minimum) % 2 == 0))
            .collect();
            for offset in 0..values.len() {
                let sliced = values.slice(offset, values.len() - offset);
                assert_eq!(
                    filter.integer_mask(&sliced).unwrap(),
                    BooleanArray::from(expected[offset..].to_vec())
                );
            }
        }
    }

    #[test]
    fn bulk_integer_insert_matches_scalar_for_all_widths() {
        use datafusion::arrow::array::{Int16Array, UInt16Array, UInt32Array};
        macro_rules! check {
            ($array:ty, $native:ty) => {{
                let values = vec![
                    Some(<$native>::MIN),
                    None,
                    Some(0),
                    Some(1),
                    Some(17),
                    Some(<$native>::MAX),
                    None,
                    Some(1),
                ];
                for (minimum, maximum) in [
                    (-2_i128, 256_i128),
                    (<$native>::MIN as i128, <$native>::MIN as i128 + 32),
                    (<$native>::MAX as i128 - 32, <$native>::MAX as i128),
                ] {
                    for nullable in [false, true] {
                        let source: ArrayRef = if nullable {
                            Arc::new(<$array>::from(values.clone()))
                        } else {
                            Arc::new(<$array>::from(
                                values.iter().flatten().copied().collect::<Vec<_>>(),
                            ))
                        };
                        for offset in 0..=source.len() {
                            let sliced = source.slice(offset, source.len() - offset);
                            let mut bulk =
                                TransferBloomFilter::dense_integer(minimum, maximum, 512).unwrap();
                            let mut scalar =
                                TransferBloomFilter::dense_integer(minimum, maximum, 512).unwrap();
                            for value in sliced
                                .as_any()
                                .downcast_ref::<$array>()
                                .unwrap()
                                .iter()
                                .flatten()
                            {
                                scalar.insert_integer(value as i128);
                            }
                            assert!(bulk.insert_integer_array(&sliced));
                            assert_eq!(bulk.storage, scalar.storage);
                        }
                    }
                }
            }};
        }
        check!(Int8Array, i8);
        check!(Int16Array, i16);
        check!(Int32Array, i32);
        check!(Int64Array, i64);
        check!(UInt8Array, u8);
        check!(UInt16Array, u16);
        check!(UInt32Array, u32);
        check!(UInt64Array, u64);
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
