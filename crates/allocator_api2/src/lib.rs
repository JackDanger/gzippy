pub mod alloc {
    pub use std::alloc::Layout;
    use std::ptr::{self, NonNull};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AllocError;

    pub unsafe trait Allocator {
        fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError>;

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout);

        unsafe fn grow(&self, ptr: NonNull<u8>, old_layout: Layout, new_layout: Layout) -> Result<NonNull<u8>, AllocError> {
            let moved = self.allocate(new_layout)?;
            ptr::copy_nonoverlapping(ptr.as_ptr(), moved.as_ptr(), old_layout.size());
            self.deallocate(ptr, old_layout);
            Ok(moved)
        }

        unsafe fn shrink(&self, ptr: NonNull<u8>, old_layout: Layout, new_layout: Layout) -> Result<NonNull<u8>, AllocError> {
            let moved = self.allocate(new_layout)?;
            ptr::copy_nonoverlapping(ptr.as_ptr(), moved.as_ptr(), new_layout.size());
            self.deallocate(ptr, old_layout);
            Ok(moved)
        }
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct Global;

    unsafe impl Allocator for Global {
        fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
            if layout.size() == 0 {
                return NonNull::new(layout.align() as *mut u8).ok_or(AllocError);
            }
            NonNull::new(unsafe { std::alloc::alloc(layout) }).ok_or(AllocError)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            if layout.size() != 0 {
                std::alloc::dealloc(ptr.as_ptr(), layout);
            }
        }
    }
}

pub mod vec {
    use super::alloc::{Allocator, Layout};
    use std::fmt;
    use std::mem;
    use std::ops::{Deref, DerefMut};
    use std::ptr::{self, NonNull};

    pub struct Vec<T, A: Allocator> {
        start: NonNull<T>,
        len: usize,
        capacity: usize,
        allocator: A,
    }

    unsafe impl<T: Send, A: Allocator + Send> Send for Vec<T, A> {}

    unsafe impl<T: Sync, A: Allocator + Sync> Sync for Vec<T, A> {}

    fn layout_of<T>(capacity: usize) -> Layout {
        let bytes = mem::size_of::<T>().checked_mul(capacity).expect("capacity overflow");
        Layout::from_size_align(bytes, mem::align_of::<T>()).expect("capacity overflow")
    }

    impl<T, A: Allocator> Vec<T, A> {
        pub fn new_in(allocator: A) -> Vec<T, A> {
            Vec { start: NonNull::dangling(), len: 0, capacity: 0, allocator }
        }

        pub fn with_capacity_in(capacity: usize, allocator: A) -> Vec<T, A> {
            let mut made = Vec::new_in(allocator);
            made.reserve_exact(capacity);
            made
        }

        pub fn allocator(&self) -> &A {
            &self.allocator
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn capacity(&self) -> usize {
            self.capacity
        }

        pub fn as_ptr(&self) -> *const T {
            self.start.as_ptr()
        }

        pub fn as_mut_ptr(&mut self) -> *mut T {
            self.start.as_ptr()
        }

        pub fn as_slice(&self) -> &[T] {
            unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.len) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [T] {
            unsafe { std::slice::from_raw_parts_mut(self.start.as_ptr(), self.len) }
        }

        pub unsafe fn set_len(&mut self, len: usize) {
            self.len = len;
        }

        pub fn reserve(&mut self, additional: usize) {
            let needed = self.len.checked_add(additional).expect("capacity overflow");
            if needed > self.capacity {
                self.resize_capacity(needed.max(self.capacity * 2).max(8));
            }
        }

        pub fn reserve_exact(&mut self, additional: usize) {
            let needed = self.len.checked_add(additional).expect("capacity overflow");
            if needed > self.capacity {
                self.resize_capacity(needed);
            }
        }

        pub fn push(&mut self, value: T) {
            if self.len == self.capacity {
                self.reserve(1);
            }
            unsafe { self.start.as_ptr().add(self.len).write(value) };
            self.len += 1;
        }

        pub fn truncate(&mut self, len: usize) {
            while self.len > len {
                self.len -= 1;
                unsafe { ptr::drop_in_place(self.start.as_ptr().add(self.len)) };
            }
        }

        pub fn clear(&mut self) {
            self.truncate(0);
        }

        fn resize_capacity(&mut self, capacity: usize) {
            let new_layout = layout_of::<T>(capacity);
            let moved = if self.capacity == 0 {
                self.allocator.allocate(new_layout)
            } else {
                let old_layout = layout_of::<T>(self.capacity);
                let old = self.start.cast::<u8>();
                unsafe {
                    if capacity > self.capacity {
                        self.allocator.grow(old, old_layout, new_layout)
                    } else {
                        self.allocator.shrink(old, old_layout, new_layout)
                    }
                }
            };
            match moved {
                Ok(start) => {
                    self.start = start.cast::<T>();
                    self.capacity = capacity;
                }
                Err(_) => std::alloc::handle_alloc_error(new_layout),
            }
        }
    }

    impl<T: Clone, A: Allocator> Vec<T, A> {
        pub fn resize(&mut self, len: usize, value: T) {
            if len <= self.len {
                self.truncate(len);
                return;
            }
            self.reserve(len - self.len);
            while self.len < len {
                self.push(value.clone());
            }
        }

        pub fn extend_from_slice(&mut self, other: &[T]) {
            self.reserve(other.len());
            for item in other {
                self.push(item.clone());
            }
        }
    }

    impl<T, A: Allocator + Clone> Vec<T, A> {
        pub fn split_off(&mut self, at: usize) -> Vec<T, A> {
            assert!(at <= self.len, "`at` split index is out of bounds");
            let moved = self.len - at;
            let mut tail = Vec::with_capacity_in(moved, self.allocator.clone());
            unsafe {
                ptr::copy_nonoverlapping(self.start.as_ptr().add(at), tail.start.as_ptr(), moved);
                tail.len = moved;
            }
            self.len = at;
            tail
        }
    }

    impl<T: Clone, A: Allocator + Clone> Clone for Vec<T, A> {
        fn clone(&self) -> Vec<T, A> {
            let mut copy = Vec::with_capacity_in(self.len, self.allocator.clone());
            copy.extend_from_slice(self.as_slice());
            copy
        }
    }

    impl<T: fmt::Debug, A: Allocator> fmt::Debug for Vec<T, A> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_list().entries(self.as_slice().iter()).finish()
        }
    }

    impl<T, A: Allocator> Extend<T> for Vec<T, A> {
        fn extend<I: IntoIterator<Item = T>>(&mut self, items: I) {
            for item in items {
                self.push(item);
            }
        }
    }

    impl<T, A: Allocator> Deref for Vec<T, A> {
        type Target = [T];
        fn deref(&self) -> &[T] {
            self.as_slice()
        }
    }

    impl<T, A: Allocator> DerefMut for Vec<T, A> {
        fn deref_mut(&mut self) -> &mut [T] {
            self.as_mut_slice()
        }
    }

    impl<T, A: Allocator> Drop for Vec<T, A> {
        fn drop(&mut self) {
            self.clear();
            if self.capacity != 0 {
                unsafe { self.allocator.deallocate(self.start.cast::<u8>(), layout_of::<T>(self.capacity)) };
            }
        }
    }
}

pub use vec::Vec;
