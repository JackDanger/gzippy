use std::alloc::{alloc, dealloc, Layout};

pub type c_void = u8;

const HEADER: usize = 16;

pub unsafe fn rpmalloc_initialize() -> i32 {
    0
}

pub unsafe fn rpmalloc_thread_initialize() {}

pub unsafe fn rpmalloc_thread_finalize() {}

pub unsafe fn rpmalloc(size: usize) -> *mut c_void {
    rpaligned_alloc(HEADER, size)
}

pub unsafe fn rpaligned_alloc(alignment: usize, size: usize) -> *mut c_void {
    let align = if alignment < HEADER { HEADER } else { alignment };
    let total = size + align;
    let base = alloc(Layout::from_size_align(total, align).unwrap());
    if base.is_null() {
        return base;
    }
    let user = base.add(align);
    let header = user.sub(HEADER) as *mut usize;
    header.write(total);
    header.add(1).write(align);
    user
}

pub unsafe fn rpfree(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let header = ptr.sub(HEADER) as *mut usize;
    let total = header.read();
    let align = header.add(1).read();
    dealloc(ptr.sub(align), Layout::from_size_align(total, align).unwrap());
}
