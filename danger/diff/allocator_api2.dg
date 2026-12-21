use allocator_api2::alloc::Global;
use allocator_api2::vec::Vec;

fn main() {
    let mut bytes: Vec<u8, Global> = Vec::with_capacity_in(3, Global);
    println!("empty {} {} {:?}", bytes.len(), bytes.capacity() >= 3, bytes);
    for value in 0..200u8 {
        bytes.push(value);
    }
    bytes.extend_from_slice(&[7, 8, 9]);
    println!("pushed {} sum {}", bytes.len(), bytes.iter().map(|&b| b as u64).sum::<u64>());
    let tail = bytes.split_off(150);
    println!("split {} {} {:?}", bytes.len(), tail.len(), &tail[..5]);
    let copy = tail.clone();
    println!("clone {:?}", copy.as_slice() == tail.as_slice());
    bytes.truncate(10);
    bytes.resize(14, 42);
    println!("resized {:?}", bytes);
    bytes.extend([1u8, 2, 3]);
    bytes.clear();
    println!("cleared {} {}", bytes.len(), bytes.is_empty());

    let mut wide: Vec<u16, Global> = Vec::new_in(Global);
    for value in 0..5000u16 {
        wide.push(value.wrapping_mul(31));
    }
    wide.reserve(10_000);
    println!("wide {} {} {}", wide.len(), wide.capacity() >= 15_000, wide.iter().map(|&w| w as u64).sum::<u64>());
    unsafe { wide.set_len(100) };
    println!("set_len {} {:?}", wide.len(), &wide[95..]);
    let mut strings: Vec<String, Global> = Vec::new_in(Global);
    for index in 0..50 {
        strings.push(format!("item {index}"));
    }
    strings.truncate(3);
    println!("strings {:?}", strings);
}
