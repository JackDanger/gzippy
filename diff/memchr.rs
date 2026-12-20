use memchr::memmem::Finder;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> usize {
        (self.next() % bound) as usize
    }
}

fn bytes(random: &mut Random, len: usize, alphabet: u64) -> Vec<u8> {
    (0..len).map(|_| 0x1d + random.below(alphabet) as u8).collect()
}

fn scan(data: &[u8], needle: &[u8]) -> (usize, u64) {
    let finder = Finder::new(needle);
    let (mut count, mut sum, mut from) = (0usize, 0u64, 0usize);
    while from <= data.len() {
        let Some(at) = finder.find(&data[from..]) else {
            break;
        };
        count += 1;
        sum = sum.wrapping_mul(31).wrapping_add((from + at) as u64);
        from += at + 1;
    }
    (count, sum)
}

fn main() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for case in 0..4000 {
        let alphabet = 1 + random.below(4) as u64;
        let len = random.below(160);
        let haystack = bytes(&mut random, len, alphabet);
        let needle = if case % 3 == 0 && haystack.len() > 2 {
            let start = random.below(haystack.len() as u64);
            let end = (start + random.below(7)).min(haystack.len());
            haystack[start..end].to_vec()
        } else {
            let len = random.below(7);
            bytes(&mut random, len, alphabet)
        };
        println!("random {case} {:?}", Finder::new(&needle).find(&haystack));
    }
    let magic: &[u8] = &[0x1f, 0x8b, 0x08];
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).expect("read corpus file");
        let (count, sum) = scan(&data, magic);
        println!("file {path} {} magic {count} {sum}", data.len());
    }
}
