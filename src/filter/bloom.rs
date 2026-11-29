/// Bit capacity and probe count of a Bloom filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BloomShape {
    pub(super) bits: usize,
    pub(super) probes: u32,
}

impl BloomShape {
    pub(super) fn for_capacity(items: usize, false_positive_rate: f64) -> Result<Self, String> {
        if !false_positive_rate.is_finite()
            || false_positive_rate <= 0.0
            || false_positive_rate >= 1.0
        {
            return Err("false_positive_rate must be finite and in (0, 1)".into());
        }
        let items = items.max(1);
        let ln_2 = std::f64::consts::LN_2;
        let ideal_bits = -(items as f64 * false_positive_rate.ln()) / (ln_2 * ln_2);
        let bits = (ideal_bits.ceil() as usize)
            .max(64)
            .checked_next_power_of_two()
            .ok_or("Bloom capacity overflow")?;
        let probes = ((bits as f64 / items as f64 * ln_2).round() as u32).clamp(1, 16);
        Ok(Self { bits, probes })
    }

    pub(super) fn validate(self) -> Result<(), String> {
        if self.bits < 64 || !self.bits.is_power_of_two() || !(1..=16).contains(&self.probes) {
            return Err("invalid Bloom shape".into());
        }
        Ok(())
    }
}

/// Power-of-two Bloom filter over precomputed join-key hashes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BloomFilter {
    shape: BloomShape,
    words: Vec<u64>,
    is_empty: bool,
}

impl BloomFilter {
    pub(super) fn from_words(shape: BloomShape, words: Vec<u64>) -> Result<Self, String> {
        shape.validate()?;
        if words.len() != shape.bits / 64 {
            return Err("Bloom word count differs from its shape".into());
        }
        Ok(Self {
            shape,
            is_empty: words.iter().all(|word| *word == 0),
            words,
        })
    }

    pub(super) fn words(&self) -> &[u64] {
        &self.words
    }

    /// Callers should reserve/account for `shape.bits / 8` before allocating.
    pub(super) fn new(shape: BloomShape) -> Result<Self, String> {
        shape.validate()?;
        Ok(Self {
            shape,
            words: vec![0; shape.bits / 64],
            is_empty: true,
        })
    }

    pub(super) fn shape(&self) -> BloomShape {
        self.shape
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        self.words.len() * 8
    }

    #[inline]
    pub(super) fn insert(&mut self, hash: u64) {
        self.is_empty = false;
        let (first, step) = split_hash(hash);
        for probe in 0..self.shape.probes {
            let bit = first.wrapping_add((probe as u64).wrapping_mul(step)) as usize
                & (self.shape.bits - 1);
            self.words[bit >> 6] |= 1_u64 << (bit & 63);
        }
    }

    #[inline]
    pub(super) fn might_contain(&self, hash: u64) -> bool {
        if self.is_empty {
            return false;
        }
        let (first, step) = split_hash(hash);
        for probe in 0..self.shape.probes {
            let bit = first.wrapping_add((probe as u64).wrapping_mul(step)) as usize
                & (self.shape.bits - 1);
            if self.words[bit >> 6] & (1_u64 << (bit & 63)) == 0 {
                return false;
            }
        }
        true
    }

    pub(super) fn merge_from(&mut self, other: &Self) -> Result<(), String> {
        if self.shape != other.shape {
            return Err("cannot merge differently shaped Bloom filters".into());
        }
        for (word, other) in self.words.iter_mut().zip(&other.words) {
            *word |= other;
        }
        self.is_empty &= other.is_empty;
        Ok(())
    }
}

#[inline]
fn split_hash(hash: u64) -> (u64, u64) {
    (
        avalanche(hash ^ 0x9e37_79b9_7f4a_7c15),
        avalanche(hash.rotate_left(31) ^ 0xd6e8_feb8_6659_fd93) | 1,
    )
}

#[inline]
fn avalanche(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}
