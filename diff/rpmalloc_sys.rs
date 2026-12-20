fn main() {
    unsafe {
        println!("initialize {}", rpmalloc_sys::rpmalloc_initialize());
        rpmalloc_sys::rpmalloc_thread_initialize();
        let mut live = Vec::new();
        for round in 0..400usize {
            let size = 1 + (round * 7919) % 70_000;
            let alignment = [16usize, 32, 64, 128, 4096][round % 5];
            let block = if round % 2 == 0 {
                rpmalloc_sys::rpmalloc(size) as *mut u8
            } else {
                rpmalloc_sys::rpaligned_alloc(alignment, size) as *mut u8
            };
            let aligned = if round % 2 == 0 { block as usize % 16 == 0 } else { block as usize % alignment == 0 };
            if block.is_null() || !aligned {
                println!("round {round} null {} aligned {aligned}", block.is_null());
            }
            for offset in [0, size / 2, size - 1] {
                block.add(offset).write((round + offset) as u8);
            }
            live.push((block, size, round));
            if round % 3 == 0 {
                let (old, _, _) = live.remove(0);
                rpmalloc_sys::rpfree(old as *mut _);
            }
        }
        let mut intact = 0;
        for &(block, size, round) in &live {
            if [0, size / 2, size - 1].iter().all(|&offset| block.add(offset).read() == (round + offset) as u8) {
                intact += 1;
            }
            rpmalloc_sys::rpfree(block as *mut _);
        }
        println!("live {} intact {intact}", live.len());
        rpmalloc_sys::rpfree(std::ptr::null_mut());
        rpmalloc_sys::rpmalloc_thread_finalize();
        println!("finished");
    }
}
