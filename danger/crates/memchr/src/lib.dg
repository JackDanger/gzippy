pub mod memmem {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGHS: u64 = 0x8080_8080_8080_8080;

    #[derive(Clone, Copy, Debug)]
    pub struct Finder<'n> {
        needle: &'n [u8],
    }

    impl<'n> Finder<'n> {
        pub fn new(needle: &'n [u8]) -> Finder<'n> {
            Finder { needle }
        }

        pub fn needle(&self) -> &[u8] {
            self.needle
        }

        pub fn find(&self, haystack: &[u8]) -> Option<usize> {
            let needle = self.needle;
            let Some((&first, rest)) = needle.split_first() else {
                return Some(0);
            };
            if needle.len() > haystack.len() {
                return None;
            }
            let last_start = haystack.len() - needle.len();
            let mut from = 0;
            while from <= last_start {
                let at = from + first_byte(first, &haystack[from..=last_start])?;
                if haystack[at + 1..at + needle.len()] == *rest {
                    return Some(at);
                }
                from = at + 1;
            }
            None
        }
    }

    pub fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        Finder::new(needle).find(haystack)
    }

    fn first_byte(byte: u8, haystack: &[u8]) -> Option<usize> {
        let repeated = ONES.wrapping_mul(byte as u64);
        let mut start = 0;
        while start + 8 <= haystack.len() {
            let mut word = [0u8; 8];
            word.copy_from_slice(&haystack[start..start + 8]);
            let differs = u64::from_le_bytes(word) ^ repeated;
            let zero_bytes = differs.wrapping_sub(ONES) & !differs & HIGHS;
            if zero_bytes != 0 {
                return Some(start + (zero_bytes.trailing_zeros() / 8) as usize);
            }
            start += 8;
        }
        haystack[start..].iter().position(|&b| b == byte).map(|at| start + at)
    }
}
