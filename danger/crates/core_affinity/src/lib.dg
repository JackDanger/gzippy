use std::os::linux;

const MASK_BYTES: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoreId {
    pub id: usize,
}

pub fn get_core_ids() -> Option<Vec<CoreId>> {
    let mut mask = [0u8; MASK_BYTES as usize];
    let answer = linux::sched_getaffinity(0, MASK_BYTES, &mut mask);
    if answer < 0 {
        return None;
    }
    let mut ids = Vec::new();
    for (index, byte) in mask.iter().enumerate() {
        for bit in 0..8 {
            if byte & (1 << bit) != 0 {
                ids.push(CoreId { id: index * 8 + bit });
            }
        }
    }
    Some(ids)
}

pub fn set_for_current(core_id: CoreId) -> bool {
    let mut mask = [0u8; MASK_BYTES as usize];
    match mask.get_mut(core_id.id / 8) {
        Some(byte) => *byte = 1 << (core_id.id % 8),
        None => return false,
    }
    linux::sched_setaffinity(0, MASK_BYTES, Some(&mask)) == 0
}
